mod chat;
mod embed;
mod generate;
mod models;

use std::convert::Infallible;

use axum::Json;
use axum::body::{Body, Bytes};
use axum::http::{StatusCode, header};
use axum::response::Response;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;

use crate::config::VERSION;
use crate::engine::GenerationParams;
use crate::model_store::ResolvedModel;

pub use chat::chat;
pub use embed::{detokenize, embed, embeddings_legacy, tokenize};
pub use generate::generate;
pub use models::{
    blob_exists, blob_upload, copy, create, delete_model, ps, pull, push, show, stop, tags,
};

pub async fn root() -> &'static str {
    "Bluekee is running"
}

pub async fn version() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "version": VERSION }))
}

#[derive(Debug, Serialize)]
pub struct ModelDetails {
    pub parent_model: String,
    pub format: String,
    pub family: String,
    pub families: Vec<String>,
    pub parameter_size: String,
    pub quantization_level: String,
}

impl From<&ResolvedModel> for ModelDetails {
    fn from(m: &ResolvedModel) -> Self {
        let family = if m.architecture.is_empty() {
            "unknown".into()
        } else {
            m.architecture.clone()
        };
        Self {
            parent_model: m.parent_model.clone().unwrap_or_default(),
            format: "gguf".into(),
            family: family.clone(),
            families: vec![family],
            parameter_size: m.general_name.clone().unwrap_or_else(|| "unknown".into()),
            quantization_level: m.quantization.clone(),
        }
    }
}

#[derive(Debug, Deserialize, Default)]
pub struct OllamaOptions {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<usize>,
    pub seed: Option<u64>,
    pub num_predict: Option<isize>,
    pub num_ctx: Option<usize>,
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<usize>,
    #[serde(default)]
    pub stop: Vec<String>,
}

impl OllamaOptions {
    pub fn into_params(
        self,
        system: Option<String>,
        context_tokens: Option<Vec<u32>>,
    ) -> GenerationParams {
        let num_predict = self
            .num_predict
            .map(|n| if n < 0 { 4096 } else { n as usize });
        GenerationParams {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            seed: self.seed,
            num_predict,
            num_ctx: self.num_ctx,
            repeat_penalty: self.repeat_penalty,
            repeat_last_n: self.repeat_last_n,
            stop: self.stop,
            system,
            context_tokens,
        }
    }
}

pub(crate) fn ndjson_response(
    rx: mpsc::Receiver<std::result::Result<String, Infallible>>,
) -> Response {
    let stream = ReceiverStream::new(rx).map(|r| r.map(Bytes::from));
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap()
}
