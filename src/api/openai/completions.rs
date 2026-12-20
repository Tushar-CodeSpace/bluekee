use std::convert::Infallible;

use axum::Json;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use chrono::Utc;
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

use super::parse_stop;
use crate::api::AppState;
use crate::engine::{GenerationEvent, GenerationParams};
use crate::error::{BluekeeError, Result};

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: serde_json::Value,
    #[serde(default)]
    pub stream: Option<bool>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub max_tokens: Option<usize>,
    pub seed: Option<u64>,
    pub stop: Option<serde_json::Value>,
}

pub async fn completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Result<Response> {
    let prompt = match req.prompt {
        serde_json::Value::String(s) => s,
        serde_json::Value::Array(arr) => arr
            .into_iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => return Err(BluekeeError::BadRequest("'prompt' must be a string".into())),
    };

    let params = GenerationParams {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: None,
        seed: req.seed,
        num_predict: req.max_tokens,
        num_ctx: None,
        repeat_penalty: None,
        repeat_last_n: None,
        stop: parse_stop(req.stop),
        system: None,
        context_tokens: None,
    };

    let completion_id = format!("cmpl-{}", Uuid::new_v4().simple());
    let created = Utc::now().timestamp();
    let stream = req.stream.unwrap_or(false);

    let (info, mut rx) = state
        .engine
        .generate_stream(&req.model, prompt, params, None)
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
        let finish_reason = if st.done_reason == "stop" {
            "stop"
        } else {
            "length"
        };
        return Ok(Json(serde_json::json!({
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": info.name,
            "choices": [{
                "text": full,
                "index": 0,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": st.prompt_eval_count,
                "completion_tokens": st.eval_count,
                "total_tokens": st.prompt_eval_count + st.eval_count,
            }
        }))
        .into_response());
    }

    let model_name = info.name;
    let (tx, out_rx) = mpsc::channel::<std::result::Result<Event, Infallible>>(64);
    tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token(tok) => {
                    let payload = serde_json::json!({
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "text": tok,
                            "index": 0,
                            "finish_reason": serde_json::Value::Null,
                        }]
                    });
                    if tx
                        .send(Ok(Event::default().data(payload.to_string())))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
                GenerationEvent::Done(st) => {
                    let reason = if st.done_reason == "stop" {
                        "stop"
                    } else {
                        "length"
                    };
                    let payload = serde_json::json!({
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "text": "",
                            "index": 0,
                            "finish_reason": reason,
                        }]
                    });
                    let _ = tx
                        .send(Ok(Event::default().data(payload.to_string())))
                        .await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    break;
                }
                GenerationEvent::Error(e) => {
                    let err_json = serde_json::json!({
                        "error": { "message": e, "type": "server_error" }
                    });
                    let _ = tx
                        .send(Ok(Event::default().data(err_json.to_string())))
                        .await;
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

#[derive(Debug, Deserialize)]
pub struct OpenAiEmbeddingsRequest {
    pub model: String,
    pub input: serde_json::Value,
}

pub async fn embeddings(
    State(state): State<AppState>,
    Json(req): Json<OpenAiEmbeddingsRequest>,
) -> Result<Json<serde_json::Value>> {
    let inputs: Vec<String> = match req.input {
        serde_json::Value::String(s) => vec![s],
        serde_json::Value::Array(arr) => arr
            .into_iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect(),
        _ => {
            return Err(BluekeeError::BadRequest(
                "'input' must be a string or array of strings".into(),
            ));
        }
    };
    if inputs.is_empty() {
        return Err(BluekeeError::BadRequest("'input' must not be empty".into()));
    }
    let (info, vectors, total_tokens, _) = state.engine.embed(&req.model, inputs, None).await?;
    let data: Vec<serde_json::Value> = vectors
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| {
            serde_json::json!({
                "object": "embedding",
                "embedding": embedding,
                "index": index,
            })
        })
        .collect();
    Ok(Json(serde_json::json!({
        "object": "list",
        "data": data,
        "model": info.name,
        "usage": {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens,
        }
    })))
}
