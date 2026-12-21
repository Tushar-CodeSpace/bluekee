use std::convert::Infallible;
use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use super::{OllamaOptions, ndjson_response};
use crate::api::{AppState, parse_keep_alive_json};
use crate::engine::GenerationEvent;
use crate::error::{BluekeeError, Result};
use crate::structured::{
    ParsedToolCall, StreamSegment, ThinkingStreamSplitter, ToolCallStreamBuffer, ToolStreamEvent,
    extract_thinking, extract_tool_calls, json_format_instruction, sanitize_json_output,
    tools_system_instruction,
};
use crate::tokenizer::ChatMessage;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OllamaToolCallFunction {
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OllamaToolCall {
    pub function: OllamaToolCallFunction,
}

impl From<ParsedToolCall> for OllamaToolCall {
    fn from(c: ParsedToolCall) -> Self {
        Self {
            function: OllamaToolCallFunction {
                name: c.name,
                arguments: c.arguments,
            },
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OllamaChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OllamaToolCall>>,
}

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    #[serde(default)]
    pub messages: Vec<OllamaChatMessage>,
    #[serde(default)]
    pub tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub format: Option<serde_json::Value>,
    #[serde(default)]
    pub think: Option<bool>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub keep_alive: Option<serde_json::Value>,
    #[serde(default)]
    pub options: Option<OllamaOptions>,
}

#[derive(Debug, Serialize)]
pub struct ChatResponse {
    pub model: String,
    pub created_at: DateTime<Utc>,
    pub message: OllamaChatMessage,
    pub done: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub done_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_duration: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_duration: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_eval_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_eval_duration: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_duration: Option<u64>,
}

pub async fn chat(State(state): State<AppState>, Json(req): Json<ChatRequest>) -> Result<Response> {
    let keep_alive =
        parse_keep_alive_json(req.keep_alive.as_ref()).map_err(BluekeeError::BadRequest)?;

    if keep_alive == Some(Some(Duration::ZERO)) {
        state.engine.unload(&req.model).await?;
        return Ok(Json(ChatResponse {
            model: req.model,
            created_at: Utc::now(),
            message: OllamaChatMessage {
                role: "assistant".into(),
                content: String::new(),
                thinking: None,
                tool_calls: None,
            },
            done: true,
            done_reason: Some("unload".into()),
            total_duration: None,
            load_duration: None,
            prompt_eval_count: None,
            prompt_eval_duration: None,
            eval_count: None,
            eval_duration: None,
        })
        .into_response());
    }

    if req.messages.is_empty() {
        let (_, info) = state.engine.get_or_load(&req.model, keep_alive).await?;
        return Ok(Json(ChatResponse {
            model: info.name,
            created_at: Utc::now(),
            message: OllamaChatMessage {
                role: "assistant".into(),
                content: String::new(),
                thinking: None,
                tool_calls: None,
            },
            done: true,
            done_reason: Some("load".into()),
            total_duration: None,
            load_duration: None,
            prompt_eval_count: None,
            prompt_eval_duration: None,
            eval_count: None,
            eval_duration: None,
        })
        .into_response());
    }

    let mut extra_sys = Vec::new();
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    if let Some(tools) = &req.tools
        && let Some(ti) = tools_system_instruction(tools)
    {
        extra_sys.push(ti);
    }
    let format_instr = json_format_instruction(req.format.as_ref());
    let wants_json = format_instr.is_some();
    if let Some(fi) = format_instr {
        extra_sys.push(fi);
    }
    let system_inject = if extra_sys.is_empty() {
        None
    } else {
        Some(extra_sys.join("\n\n"))
    };

    let mut messages: Vec<ChatMessage> = Vec::with_capacity(req.messages.len() + 1);
    if let Some(sys) = &system_inject {
        messages.push(ChatMessage {
            role: "system".into(),
            content: sys.clone(),
        });
    }
    for m in req.messages {
        messages.push(ChatMessage {
            role: m.role,
            content: m.content,
        });
    }

    let think_enabled = req.think.unwrap_or(false);
    let params = req.options.unwrap_or_default().into_params(None, None);
    let stream = req.stream.unwrap_or(true);

    let (info, mut rx) = state
        .engine
        .chat_stream(&req.model, messages, params, keep_alive)
        .await?;

    if !stream {
        let mut full = String::new();
        let mut final_stats = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token(t) => full.push_str(&t),
                GenerationEvent::Done(st) => {
                    final_stats = Some(st);
                    break;
                }
                GenerationEvent::Error(e) => return Err(BluekeeError::Inference(e)),
            }
        }
        let st = final_stats.ok_or_else(|| {
            BluekeeError::Inference("generation ended unexpectedly without stats".into())
        })?;
        let (thinking, after_think) = if think_enabled {
            extract_thinking(&full)
        } else {
            (None, full)
        };
        let (tool_calls, mut content) = if has_tools {
            let (calls, rem) = extract_tool_calls(&after_think);
            let opt = if calls.is_empty() {
                None
            } else {
                Some(calls.into_iter().map(OllamaToolCall::from).collect())
            };
            (opt, rem)
        } else {
            (None, after_think)
        };
        if wants_json && tool_calls.is_none() {
            content = sanitize_json_output(&content);
        }

        return Ok(Json(ChatResponse {
            model: info.name,
            created_at: Utc::now(),
            message: OllamaChatMessage {
                role: "assistant".into(),
                content,
                thinking,
                tool_calls,
            },
            done: true,
            done_reason: Some(st.done_reason),
            total_duration: Some(st.total_duration_ns),
            load_duration: Some(st.load_duration_ns),
            prompt_eval_count: Some(st.prompt_eval_count),
            prompt_eval_duration: Some(st.prompt_eval_duration_ns),
            eval_count: Some(st.eval_count),
            eval_duration: Some(st.eval_duration_ns),
        })
        .into_response());
    }

    let model_name = info.name;
    let (out_tx, out_rx) = mpsc::channel::<std::result::Result<String, Infallible>>(64);
    tokio::spawn(async move {
        let mut think_splitter = think_enabled.then(ThinkingStreamSplitter::new);
        let mut tool_buf = has_tools.then(ToolCallStreamBuffer::new);

        let build_chunk = |model_name: &str,
                           content: String,
                           thinking: Option<String>,
                           tool_calls: Option<Vec<OllamaToolCall>>| {
            serde_json::to_string(&ChatResponse {
                model: model_name.to_string(),
                created_at: Utc::now(),
                message: OllamaChatMessage {
                    role: "assistant".into(),
                    content,
                    thinking,
                    tool_calls,
                },
                done: false,
                done_reason: None,
                total_duration: None,
                load_duration: None,
                prompt_eval_count: None,
                prompt_eval_duration: None,
                eval_count: None,
                eval_duration: None,
            })
        };

        let mut emit_segment = async |seg: StreamSegment| -> bool {
            match seg {
                StreamSegment::Thinking(t) => {
                    if let Ok(line) = build_chunk(&model_name, String::new(), Some(t), None) {
                        return out_tx.send(Ok(format!("{line}\n"))).await.is_ok();
                    }
                }
                StreamSegment::Content(c) => {
                    let events = if let Some(ref mut tb) = tool_buf {
                        tb.push(&c)
                    } else {
                        vec![ToolStreamEvent::Content(c)]
                    };
                    for te in events {
                        let line = match te {
                            ToolStreamEvent::Content(txt) => {
                                build_chunk(&model_name, txt, None, None)
                            }
                            ToolStreamEvent::ToolCall(tc) => build_chunk(
                                &model_name,
                                String::new(),
                                None,
                                Some(vec![OllamaToolCall::from(tc)]),
                            ),
                        };
                        if let Ok(l) = line
                            && out_tx.send(Ok(format!("{l}\n"))).await.is_err()
                        {
                            return false;
                        }
                    }
                }
            }
            true
        };

        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token(tok) => {
                    let segs = if let Some(ref mut sp) = think_splitter {
                        sp.push(&tok)
                    } else {
                        vec![StreamSegment::Content(tok)]
                    };
                    for seg in segs {
                        if !emit_segment(seg).await {
                            return;
                        }
                    }
                }
                GenerationEvent::Done(st) => {
                    if let Some(ref mut sp) = think_splitter {
                        for seg in sp.finish() {
                            if !emit_segment(seg).await {
                                return;
                            }
                        }
                    }
                    if let Some(ref mut tb) = tool_buf {
                        for te in tb.finish() {
                            let line = match te {
                                ToolStreamEvent::Content(txt) => {
                                    build_chunk(&model_name, txt, None, None)
                                }
                                ToolStreamEvent::ToolCall(tc) => build_chunk(
                                    &model_name,
                                    String::new(),
                                    None,
                                    Some(vec![OllamaToolCall::from(tc)]),
                                ),
                            };
                            if let Ok(l) = line
                                && out_tx.send(Ok(format!("{l}\n"))).await.is_err()
                            {
                                return;
                            }
                        }
                    }
                    let line = serde_json::to_string(&ChatResponse {
                        model: model_name.clone(),
                        created_at: Utc::now(),
                        message: OllamaChatMessage {
                            role: "assistant".into(),
                            content: String::new(),
                            thinking: None,
                            tool_calls: None,
                        },
                        done: true,
                        done_reason: Some(st.done_reason),
                        total_duration: Some(st.total_duration_ns),
                        load_duration: Some(st.load_duration_ns),
                        prompt_eval_count: Some(st.prompt_eval_count),
                        prompt_eval_duration: Some(st.prompt_eval_duration_ns),
                        eval_count: Some(st.eval_count),
                        eval_duration: Some(st.eval_duration_ns),
                    });
                    if let Ok(json_line) = line {
                        let _ = out_tx.send(Ok(format!("{json_line}\n"))).await;
                    }
                    break;
                }
                GenerationEvent::Error(e) => {
                    let json_line = serde_json::json!({ "error": e }).to_string();
                    let _ = out_tx.send(Ok(format!("{json_line}\n"))).await;
                    break;
                }
            }
        }
    });

    Ok(ndjson_response(out_rx))
}
