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
    StreamSegment, ThinkingStreamSplitter, extract_thinking, json_format_instruction,
    sanitize_json_output,
};

#[derive(Debug, Deserialize)]
pub struct GenerateRequest {
    pub model: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub suffix: Option<String>,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default)]
    pub format: Option<serde_json::Value>,
    #[serde(default)]
    pub raw: Option<bool>,
    #[serde(default)]
    pub think: Option<bool>,
    #[serde(default)]
    pub images: Option<Vec<String>>,
    #[serde(default)]
    pub context: Option<Vec<u32>>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub keep_alive: Option<serde_json::Value>,
    #[serde(default)]
    pub options: Option<OllamaOptions>,
}

#[derive(Debug, Serialize)]
pub struct GenerateResponse {
    pub model: String,
    pub created_at: DateTime<Utc>,
    pub response: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    pub done: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub done_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<Vec<u32>>,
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

pub async fn generate(
    State(state): State<AppState>,
    Json(req): Json<GenerateRequest>,
) -> Result<Response> {
    if req.images.as_ref().is_some_and(|v| !v.is_empty()) {
        return Err(BluekeeError::Unsupported(
            "vision/image inputs are not yet supported in CPU text-only mode".into(),
        ));
    }

    let keep_alive =
        parse_keep_alive_json(req.keep_alive.as_ref()).map_err(BluekeeError::BadRequest)?;

    if keep_alive == Some(Some(Duration::ZERO)) {
        state.engine.unload(&req.model).await?;
        return Ok(Json(GenerateResponse {
            model: req.model,
            created_at: Utc::now(),
            response: String::new(),
            thinking: None,
            done: true,
            done_reason: Some("unload".into()),
            context: None,
            total_duration: None,
            load_duration: None,
            prompt_eval_count: None,
            prompt_eval_duration: None,
            eval_count: None,
            eval_duration: None,
        })
        .into_response());
    }

    if req.prompt.is_empty() && req.context.is_none() {
        let (_, info) = state.engine.get_or_load(&req.model, keep_alive).await?;
        return Ok(Json(GenerateResponse {
            model: info.name,
            created_at: Utc::now(),
            response: String::new(),
            thinking: None,
            done: true,
            done_reason: Some("load".into()),
            context: None,
            total_duration: None,
            load_duration: None,
            prompt_eval_count: None,
            prompt_eval_duration: None,
            eval_count: None,
            eval_duration: None,
        })
        .into_response());
    }

    let mut prompt = if let Some(suf) = req.suffix.as_deref()
        && !suf.is_empty()
    {
        format!(
            "<|fim_prefix|>{}<|fim_suffix|>{suf}<|fim_middle|>",
            req.prompt
        )
    } else {
        req.prompt.clone()
    };

    let format_instr = json_format_instruction(req.format.as_ref());
    let wants_json = format_instr.is_some();
    if !req.raw.unwrap_or(false) {
        let mut sys_parts = Vec::new();
        if let Some(sys) = &req.system
            && !sys.trim().is_empty()
        {
            sys_parts.push(sys.trim().to_string());
        }
        if let Some(fmt_instr) = format_instr {
            sys_parts.push(fmt_instr);
        }
        if !sys_parts.is_empty() {
            prompt = format!("{}\n\n{prompt}", sys_parts.join("\n\n"));
        }
    }

    let think_enabled = req.think.unwrap_or(false);
    let params = req
        .options
        .unwrap_or_default()
        .into_params(req.system, req.context);
    let stream = req.stream.unwrap_or(true);

    let (info, mut rx) = state
        .engine
        .generate_stream(&req.model, prompt, params, keep_alive)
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
        let (thinking, mut response) = if think_enabled {
            extract_thinking(&full)
        } else {
            (None, full)
        };
        if wants_json {
            response = sanitize_json_output(&response);
        }
        return Ok(Json(GenerateResponse {
            model: info.name,
            created_at: Utc::now(),
            response,
            thinking,
            done: true,
            done_reason: Some(st.done_reason),
            context: Some(st.context),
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
        let send_seg = |seg: StreamSegment, model_name: &str| {
            let (response, thinking) = match seg {
                StreamSegment::Content(c) => (c, None),
                StreamSegment::Thinking(t) => (String::new(), Some(t)),
            };
            serde_json::to_string(&GenerateResponse {
                model: model_name.to_string(),
                created_at: Utc::now(),
                response,
                thinking,
                done: false,
                done_reason: None,
                context: None,
                total_duration: None,
                load_duration: None,
                prompt_eval_count: None,
                prompt_eval_duration: None,
                eval_count: None,
                eval_duration: None,
            })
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
                        if let Ok(json_line) = send_seg(seg, &model_name)
                            && out_tx.send(Ok(format!("{json_line}\n"))).await.is_err()
                        {
                            return;
                        }
                    }
                }
                GenerationEvent::Done(st) => {
                    if let Some(ref mut sp) = think_splitter {
                        for seg in sp.finish() {
                            if let Ok(json_line) = send_seg(seg, &model_name)
                                && out_tx.send(Ok(format!("{json_line}\n"))).await.is_err()
                            {
                                return;
                            }
                        }
                    }
                    let line = serde_json::to_string(&GenerateResponse {
                        model: model_name.clone(),
                        created_at: Utc::now(),
                        response: String::new(),
                        thinking: None,
                        done: true,
                        done_reason: Some(st.done_reason),
                        context: Some(st.context),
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
