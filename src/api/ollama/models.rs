use std::convert::Infallible;

use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{Path, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use super::{ModelDetails, ndjson_response};
use crate::api::AppState;
use crate::error::{BluekeeError, Result};
use crate::model_store::PullProgress;
use crate::modelfile::{ParsedModelfile, StoredMessage};

#[derive(Debug, Serialize)]
pub struct TagModel {
    pub name: String,
    pub model: String,
    pub modified_at: DateTime<Utc>,
    pub size: u64,
    pub digest: String,
    pub details: ModelDetails,
}

#[derive(Debug, Serialize)]
pub struct TagsResponse {
    pub models: Vec<TagModel>,
}

pub async fn tags(State(state): State<AppState>) -> Result<Json<TagsResponse>> {
    let list = state.engine.store().list_models()?;
    let models = list
        .iter()
        .map(|m| TagModel {
            name: m.name.clone(),
            model: m.name.clone(),
            modified_at: m.modified_at,
            size: m.size,
            digest: m.digest.clone(),
            details: ModelDetails::from(m),
        })
        .collect();
    Ok(Json(TagsResponse { models }))
}

#[derive(Debug, Serialize)]
pub struct PsModel {
    pub name: String,
    pub model: String,
    pub size: u64,
    pub digest: String,
    pub details: ModelDetails,
    pub expires_at: DateTime<Utc>,
    pub size_vram: u64,
    pub context_length: usize,
    pub mode: String,
}

#[derive(Debug, Serialize)]
pub struct PsResponse {
    pub models: Vec<PsModel>,
}

pub async fn ps(State(state): State<AppState>) -> Json<PsResponse> {
    let running = state.engine.list_running().await;
    let models = running
        .into_iter()
        .map(|r| PsModel {
            name: r.info.name.clone(),
            model: r.info.name.clone(),
            size: r.info.size,
            digest: r.info.digest.clone(),
            details: ModelDetails::from(&r.info),
            expires_at: r.expires_at,
            size_vram: 0,
            context_length: r.context_length,
            mode: r.mode_label,
        })
        .collect();
    Json(PsResponse { models })
}

#[derive(Debug, Deserialize)]
pub struct ModelNameRequest {
    pub model: Option<String>,
    pub name: Option<String>,
    #[serde(default)]
    pub verbose: Option<bool>,
}

impl ModelNameRequest {
    fn resolve_name(&self) -> Result<&str> {
        self.model
            .as_deref()
            .or(self.name.as_deref())
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| BluekeeError::BadRequest("missing 'model' field".into()))
    }
}

pub async fn show(
    State(state): State<AppState>,
    Json(req): Json<ModelNameRequest>,
) -> Result<Json<serde_json::Value>> {
    let name = req.resolve_name()?;
    let m = state.engine.store().resolve(name)?;
    let details = ModelDetails::from(&m);

    let mut model_info = serde_json::Map::new();
    model_info.insert(
        "general.architecture".into(),
        serde_json::Value::String(m.architecture.clone()),
    );
    if let Some(gn) = &m.general_name {
        model_info.insert(
            "general.name".into(),
            serde_json::Value::String(gn.clone()),
        );
    }
    if let Some(ctx) = m.context_length {
        model_info.insert(
            format!("{}.context_length", m.architecture),
            serde_json::Value::Number(ctx.into()),
        );
    }

    let mut modelfile = format!("FROM {}\n", m.gguf_path.display());
    if let Some(sys) = &m.system
        && !sys.is_empty()
    {
        modelfile.push_str(&format!("SYSTEM \"\"\"{sys}\"\"\"\n"));
    }
    if let Some(serde_json::Value::Object(params)) = &m.parameters {
        for (k, v) in params {
            if let Some(arr) = v.as_array() {
                for item in arr {
                    modelfile.push_str(&format!("PARAMETER {k} {item}\n"));
                }
            } else {
                modelfile.push_str(&format!("PARAMETER {k} {v}\n"));
            }
        }
    }

    let _ = req.verbose;
    let params_str = m
        .parameters
        .as_ref()
        .and_then(|v| v.as_object())
        .map(|obj| {
            obj.iter()
                .map(|(k, v)| format!("{k} {v}"))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();

    Ok(Json(serde_json::json!({
        "license": m.license.unwrap_or_default(),
        "modelfile": modelfile,
        "parameters": params_str,
        "template": m.template.unwrap_or_default(),
        "system": m.system.unwrap_or_default(),
        "details": details,
        "model_info": model_info,
        "capabilities": ["completion", "tools", "thinking", "embedding"],
        "modified_at": m.modified_at,
    })))
}

#[derive(Debug, Deserialize)]
pub struct CopyRequest {
    pub source: String,
    pub destination: String,
}

pub async fn copy(
    State(state): State<AppState>,
    Json(req): Json<CopyRequest>,
) -> Result<StatusCode> {
    state
        .engine
        .store()
        .copy_model(&req.source, &req.destination)?;
    Ok(StatusCode::OK)
}

#[derive(Debug, Deserialize)]
pub struct CreateRequest {
    pub model: Option<String>,
    pub name: Option<String>,
    #[serde(default)]
    pub modelfile: Option<String>,
    #[serde(default)]
    pub from: Option<String>,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default)]
    pub template: Option<String>,
    #[serde(default)]
    pub license: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(default)]
    pub messages: Option<Vec<StoredMessage>>,
    #[serde(default)]
    pub stream: Option<bool>,
}

pub async fn create(
    State(state): State<AppState>,
    Json(req): Json<CreateRequest>,
) -> Result<Response> {
    let name = req
        .model
        .or(req.name)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| BluekeeError::BadRequest("missing 'model' field".into()))?;

    let store = state.engine.store().clone();
    let (_, warnings) = if let Some(mf) = req.modelfile {
        store.create_from_modelfile(&name, &mf, None)?
    } else if let Some(from) = req.from {
        let parsed = ParsedModelfile {
            from,
            system: req.system,
            template: req.template,
            license: req.license,
            parameters: req.parameters.unwrap_or_default(),
            messages: req.messages.unwrap_or_default(),
            warnings: Vec::new(),
        };
        store.create_from_parsed(&name, parsed, None)?
    } else {
        return Err(BluekeeError::BadRequest(
            "provide either 'modelfile' or 'from'".into(),
        ));
    };

    let status_json = serde_json::json!({
        "status": "success",
        "warnings": warnings,
    });
    if req.stream.unwrap_or(true) {
        let body = format!("{status_json}\n");
        Ok(Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/x-ndjson")
            .body(Body::from(body))
            .unwrap())
    } else {
        Ok(Json(status_json).into_response())
    }
}

pub async fn delete_model(
    State(state): State<AppState>,
    Json(req): Json<ModelNameRequest>,
) -> Result<StatusCode> {
    let name = req.resolve_name()?;
    state.engine.store().delete(name)?;
    let _ = state.engine.unload(name).await;
    Ok(StatusCode::OK)
}

pub async fn stop(
    State(state): State<AppState>,
    Json(req): Json<ModelNameRequest>,
) -> Result<Json<serde_json::Value>> {
    let name = req.resolve_name()?;
    let unloaded = state.engine.unload(name).await?;
    Ok(Json(serde_json::json!({
        "model": name,
        "unloaded": unloaded,
    })))
}

pub async fn blob_exists(
    State(state): State<AppState>,
    Path(digest): Path<String>,
) -> StatusCode {
    if state.engine.store().has_blob(&digest) {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }
}

pub async fn blob_upload(
    State(state): State<AppState>,
    Path(digest): Path<String>,
    body: Bytes,
) -> Result<StatusCode> {
    state.engine.store().store_blob_bytes(&digest, &body).await?;
    Ok(StatusCode::CREATED)
}

pub async fn push() -> Result<Response> {
    Err(BluekeeError::Unsupported(
        "remote registry push is not yet implemented (requires Ollama registry authentication)".into(),
    ))
}

#[derive(Debug, Deserialize)]
pub struct PullRequest {
    pub model: Option<String>,
    pub name: Option<String>,
    #[serde(default)]
    pub stream: Option<bool>,
}

pub async fn pull(
    State(state): State<AppState>,
    Json(req): Json<PullRequest>,
) -> Result<Response> {
    let name = req
        .model
        .or(req.name)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| BluekeeError::BadRequest("missing 'model' field".into()))?;
    let stream = req.stream.unwrap_or(true);
    let store = state.engine.store().clone();

    if !stream {
        store.pull(&name, None).await?;
        return Ok(Json(PullProgress {
            status: "success".into(),
            digest: None,
            total: None,
            completed: None,
        })
        .into_response());
    }

    let (tx, rx) = mpsc::channel::<PullProgress>(32);
    let (out_tx, out_rx) = mpsc::channel::<std::result::Result<String, Infallible>>(32);

    tokio::spawn(async move {
        let pull_task = tokio::spawn({
            let store = store.clone();
            let name = name.clone();
            async move { store.pull(&name, Some(tx)).await }
        });

        let mut progress_rx = rx;
        while let Some(ev) = progress_rx.recv().await {
            if let Ok(line) = serde_json::to_string(&ev) {
                let _ = out_tx.send(Ok(format!("{line}\n"))).await;
            }
        }

        if let Ok(Err(e)) = pull_task.await {
            let err_line = serde_json::json!({ "error": e.to_string() }).to_string();
            let _ = out_tx.send(Ok(format!("{err_line}\n"))).await;
        }
    });

    Ok(ndjson_response(out_rx))
}

