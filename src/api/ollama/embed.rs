use axum::Json;
use axum::extract::State;
use serde::Deserialize;

use crate::api::{AppState, parse_keep_alive_json};
use crate::error::{BluekeeError, Result};

#[derive(Debug, Deserialize)]
pub struct EmbedRequest {
    pub model: String,
    pub input: serde_json::Value,
    #[serde(default)]
    pub keep_alive: Option<serde_json::Value>,
}

pub async fn embed(
    State(state): State<AppState>,
    Json(req): Json<EmbedRequest>,
) -> Result<Json<serde_json::Value>> {
    let keep_alive =
        parse_keep_alive_json(req.keep_alive.as_ref()).map_err(BluekeeError::BadRequest)?;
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
    let (info, embeddings, prompt_eval_count, total_duration) =
        state.engine.embed(&req.model, inputs, keep_alive).await?;
    Ok(Json(serde_json::json!({
        "model": info.name,
        "embeddings": embeddings,
        "total_duration": total_duration,
        "prompt_eval_count": prompt_eval_count,
    })))
}

#[derive(Debug, Deserialize)]
pub struct LegacyEmbeddingsRequest {
    pub model: String,
    pub prompt: String,
    #[serde(default)]
    pub keep_alive: Option<serde_json::Value>,
}

pub async fn embeddings_legacy(
    State(state): State<AppState>,
    Json(req): Json<LegacyEmbeddingsRequest>,
) -> Result<Json<serde_json::Value>> {
    let keep_alive =
        parse_keep_alive_json(req.keep_alive.as_ref()).map_err(BluekeeError::BadRequest)?;
    let (_, mut embeddings, _, _) = state
        .engine
        .embed(&req.model, vec![req.prompt], keep_alive)
        .await?;
    let embedding = embeddings.pop().unwrap_or_default();
    Ok(Json(serde_json::json!({ "embedding": embedding })))
}

#[derive(Debug, Deserialize)]
pub struct TokenizeRequest {
    pub model: String,
    pub text: String,
}

pub async fn tokenize(
    State(state): State<AppState>,
    Json(req): Json<TokenizeRequest>,
) -> Result<Json<serde_json::Value>> {
    let tokens = state.engine.tokenize(&req.model, req.text).await?;
    Ok(Json(serde_json::json!({ "tokens": tokens })))
}

#[derive(Debug, Deserialize)]
pub struct DetokenizeRequest {
    pub model: String,
    pub tokens: Vec<u32>,
}

pub async fn detokenize(
    State(state): State<AppState>,
    Json(req): Json<DetokenizeRequest>,
) -> Result<Json<serde_json::Value>> {
    let text = state.engine.detokenize(&req.model, req.tokens).await?;
    Ok(Json(serde_json::json!({ "text": text })))
}
