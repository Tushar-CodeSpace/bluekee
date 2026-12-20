mod chat;
mod completions;

use axum::Json;
use axum::extract::{Path, State};
use serde::Serialize;

use crate::api::AppState;
use crate::error::Result;

pub use chat::chat_completions;
pub use completions::{completions, embeddings};

#[derive(Debug, Serialize)]
pub struct OpenAiModel {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub owned_by: &'static str,
}

#[derive(Debug, Serialize)]
pub struct OpenAiModelList {
    pub object: &'static str,
    pub data: Vec<OpenAiModel>,
}

pub async fn list_models(State(state): State<AppState>) -> Result<Json<OpenAiModelList>> {
    let models = state.engine.store().list_models()?;
    let data = models
        .into_iter()
        .map(|m| OpenAiModel {
            id: m.name,
            object: "model",
            created: m.modified_at.timestamp(),
            owned_by: "bluekee",
        })
        .collect();
    Ok(Json(OpenAiModelList {
        object: "list",
        data,
    }))
}

pub async fn get_model(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<OpenAiModel>> {
    let m = state.engine.store().resolve(&id)?;
    Ok(Json(OpenAiModel {
        id: m.name,
        object: "model",
        created: m.modified_at.timestamp(),
        owned_by: "bluekee",
    }))
}


pub(crate) fn parse_stop(val: Option<serde_json::Value>) -> Vec<String> {
    match val {
        Some(serde_json::Value::String(s)) => vec![s],
        Some(serde_json::Value::Array(arr)) => arr
            .into_iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

