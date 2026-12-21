use std::convert::Infallible;

use axum::Json;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

use super::parse_stop;
use crate::api::AppState;
use crate::engine::{GenerationEvent, GenerationParams};
use crate::error::{BluekeeError, Result};
use crate::structured::{
    StreamSegment, ThinkingStreamSplitter, ToolCallStreamBuffer, ToolStreamEvent, extract_thinking,
    extract_tool_calls, json_format_instruction, sanitize_json_output, tools_system_instruction,
};
use crate::tokenizer::ChatMessage;

#[derive(Debug, Deserialize)]
pub struct OpenAiMessage {
    pub role: String,
    pub content: Option<serde_json::Value>,
}

impl OpenAiMessage {
    fn text_content(&self) -> String {
        match &self.content {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<OpenAiMessage>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    pub seed: Option<u64>,
    pub stop: Option<serde_json::Value>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub response_format: Option<serde_json::Value>,
    pub tools: Option<Vec<serde_json::Value>>,
}

#[derive(Debug, Serialize)]
pub struct OpenAiToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Serialize)]
pub struct OpenAiToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: OpenAiToolCallFunction,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChoice {
    pub index: usize,
    pub message: ChatCompletionRespMessage,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionRespMessage {
    pub role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAiToolCall>>,
}

#[derive(Debug, Serialize, Clone)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: i64,
    model: String,
    choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
}

#[derive(Debug, Serialize)]
struct ChunkChoice {
    index: usize,
    delta: ChunkDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
struct OpenAiChunkToolCall {
    index: usize,
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiToolCallFunction,
}

#[derive(Debug, Serialize)]
struct ChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAiChunkToolCall>>,
}

pub async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response> {
    if req.messages.is_empty() {
        return Err(BluekeeError::BadRequest(
            "messages must not be empty".into(),
        ));
    }

    let mut extra_sys = Vec::new();
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    if let Some(tools) = &req.tools
        && let Some(ti) = tools_system_instruction(tools)
    {
        extra_sys.push(ti);
    }
    let format_instr = json_format_instruction(req.response_format.as_ref());
    let wants_json = format_instr.is_some();
    if let Some(fi) = format_instr {
        extra_sys.push(fi);
    }

    let mut messages: Vec<ChatMessage> = Vec::with_capacity(req.messages.len() + 1);
    if !extra_sys.is_empty() {
        messages.push(ChatMessage {
            role: "system".into(),
            content: extra_sys.join("\n\n"),
        });
    }
    for m in &req.messages {
        messages.push(ChatMessage {
            role: m.role.clone(),
            content: m.text_content(),
        });
    }

    let penalty = req
        .frequency_penalty
        .or(req.presence_penalty)
        .map(|p| (1.0 + p).clamp(0.5, 2.0));

    let params = GenerationParams {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: None,
        seed: req.seed,
        num_predict: req.max_completion_tokens.or(req.max_tokens),
        num_ctx: None,
        repeat_penalty: penalty,
        repeat_last_n: None,
        stop: parse_stop(req.stop),
        system: None,
        context_tokens: None,
    };

    let stream = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
    let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = Utc::now().timestamp();

    let (info, mut rx) = state
        .engine
        .chat_stream(&req.model, messages, params, None)
        .await?;

    if !stream {
        let mut full = String::new();
        let mut stats = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token(t) => full.push_str(&t),
                GenerationEvent::Done(st) => {
                    stats = Some(st);
                    break;
                }
                GenerationEvent::Error(e) => return Err(BluekeeError::Inference(e)),
            }
        }
        let st = stats.ok_or_else(|| {
            BluekeeError::Inference("generation ended unexpectedly without stats".into())
        })?;

        let (reasoning_content, after_think) = extract_thinking(&full);
        let (tool_calls, content_str, finish_reason) = if has_tools {
            let (calls, rem) = extract_tool_calls(&after_think);
            if !calls.is_empty() {
                let mapped = calls
                    .into_iter()
                    .map(|c| OpenAiToolCall {
                        id: c.id,
                        kind: "function",
                        function: OpenAiToolCallFunction {
                            name: c.name,
                            arguments: c.arguments.to_string(),
                        },
                    })
                    .collect();
                (
                    Some(mapped),
                    if rem.is_empty() { None } else { Some(rem) },
                    "tool_calls".to_string(),
                )
            } else {
                let r = if st.done_reason == "stop" {
                    "stop"
                } else {
                    "length"
                };
                let cleaned = if wants_json {
                    sanitize_json_output(&rem)
                } else {
                    rem
                };
                (None, Some(cleaned), r.to_string())
            }
        } else {
            let r = if st.done_reason == "stop" {
                "stop"
            } else {
                "length"
            };
            let cleaned = if wants_json {
                sanitize_json_output(&after_think)
            } else {
                after_think
            };
            (None, Some(cleaned), r.to_string())
        };

        return Ok(Json(ChatCompletionResponse {
            id: completion_id,
            object: "chat.completion",
            created,
            model: info.name,
            choices: vec![ChatCompletionChoice {
                index: 0,
                message: ChatCompletionRespMessage {
                    role: "assistant",
                    content: content_str,
                    reasoning_content,
                    tool_calls,
                },
                finish_reason,
            }],
            usage: Usage {
                prompt_tokens: st.prompt_eval_count,
                completion_tokens: st.eval_count,
                total_tokens: st.prompt_eval_count + st.eval_count,
            },
        })
        .into_response());
    }

    let model_name = info.name;
    let (tx, out_rx) = mpsc::channel::<std::result::Result<Event, Infallible>>(64);
    tokio::spawn(async move {
        let initial = ChatCompletionChunk {
            id: completion_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model_name.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: Some("assistant"),
                    content: Some(String::new()),
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            usage: None,
        };
        if let Ok(json) = serde_json::to_string(&initial) {
            let _ = tx.send(Ok(Event::default().data(json))).await;
        }

        let mut think_splitter = ThinkingStreamSplitter::new();
        let mut tool_buf = has_tools.then(ToolCallStreamBuffer::new);
        let mut tool_idx = 0usize;
        let mut emitted_tool_call = false;

        let send_delta = async |delta: ChunkDelta, finish_reason: Option<String>| -> bool {
            let chunk = ChatCompletionChunk {
                id: completion_id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_name.clone(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta,
                    finish_reason,
                }],
                usage: None,
            };
            if let Ok(json) = serde_json::to_string(&chunk) {
                return tx.send(Ok(Event::default().data(json))).await.is_ok();
            }
            true
        };

        let mut emit_tool_event = async |te: ToolStreamEvent| -> bool {
            match te {
                ToolStreamEvent::Content(txt) => {
                    send_delta(
                        ChunkDelta {
                            role: None,
                            content: Some(txt),
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        None,
                    )
                    .await
                }
                ToolStreamEvent::ToolCall(tc) => {
                    emitted_tool_call = true;
                    let idx = tool_idx;
                    tool_idx += 1;
                    send_delta(
                        ChunkDelta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: Some(vec![OpenAiChunkToolCall {
                                index: idx,
                                id: tc.id,
                                kind: "function",
                                function: OpenAiToolCallFunction {
                                    name: tc.name,
                                    arguments: tc.arguments.to_string(),
                                },
                            }]),
                        },
                        None,
                    )
                    .await
                }
            }
        };

        let mut emit_segment = async |seg: StreamSegment| -> bool {
            match seg {
                StreamSegment::Thinking(t) => {
                    send_delta(
                        ChunkDelta {
                            role: None,
                            content: None,
                            reasoning_content: Some(t),
                            tool_calls: None,
                        },
                        None,
                    )
                    .await
                }
                StreamSegment::Content(c) => {
                    let events = if let Some(ref mut tb) = tool_buf {
                        tb.push(&c)
                    } else {
                        vec![ToolStreamEvent::Content(c)]
                    };
                    for te in events {
                        if !emit_tool_event(te).await {
                            return false;
                        }
                    }
                    true
                }
            }
        };

        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token(tok) => {
                    for seg in think_splitter.push(&tok) {
                        if !emit_segment(seg).await {
                            return;
                        }
                    }
                }
                GenerationEvent::Done(st) => {
                    for seg in think_splitter.finish() {
                        if !emit_segment(seg).await {
                            return;
                        }
                    }
                    if let Some(ref mut tb) = tool_buf {
                        for te in tb.finish() {
                            if !emit_tool_event(te).await {
                                return;
                            }
                        }
                    }
                    let reason = if emitted_tool_call {
                        "tool_calls"
                    } else if st.done_reason == "stop" {
                        "stop"
                    } else {
                        "length"
                    };
                    let _ = send_delta(
                        ChunkDelta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        Some(reason.into()),
                    )
                    .await;
                    if include_usage {
                        let usage_chunk = ChatCompletionChunk {
                            id: completion_id.clone(),
                            object: "chat.completion.chunk",
                            created,
                            model: model_name.clone(),
                            choices: vec![],
                            usage: Some(Usage {
                                prompt_tokens: st.prompt_eval_count,
                                completion_tokens: st.eval_count,
                                total_tokens: st.prompt_eval_count + st.eval_count,
                            }),
                        };
                        if let Ok(json) = serde_json::to_string(&usage_chunk) {
                            let _ = tx.send(Ok(Event::default().data(json))).await;
                        }
                    }
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    break;
                }
                GenerationEvent::Error(e) => {
                    let err_json = serde_json::json!({
                        "error": { "message": e, "type": "server_error" }
                    })
                    .to_string();
                    let _ = tx.send(Ok(Event::default().data(err_json))).await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    break;
                }
            }
        }
    });

    Ok(Sse::new(ReceiverStream::new(out_rx))
        .keep_alive(KeepAlive::default())
        .into_response())
}
