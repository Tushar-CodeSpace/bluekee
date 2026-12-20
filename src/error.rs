use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BluekeeError {
    #[error("model '{0}' not found")]
    ModelNotFound(String),

    #[error("invalid model reference '{0}': {1}")]
    InvalidModelRef(String, String),

    #[error("model '{0}' is in a read-only external Ollama store and cannot be deleted by bluekee")]
    ReadOnlyModel(String),

    #[error("bad request: {0}")]
    BadRequest(String),

    #[error("unsupported: {0}")]
    Unsupported(String),

    #[error("registry error: {0}")]
    Registry(String),

    #[error("inference error: {0}")]
    Inference(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("http client error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("{0}")]
    Other(#[from] anyhow::Error),
}

pub type Result<T> = std::result::Result<T, BluekeeError>;

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: String,
}

impl BluekeeError {
    pub fn status_code(&self) -> StatusCode {
        match self {
            BluekeeError::ModelNotFound(_) => StatusCode::NOT_FOUND,
            BluekeeError::InvalidModelRef(_, _) | BluekeeError::BadRequest(_) => {
                StatusCode::BAD_REQUEST
            }
            BluekeeError::ReadOnlyModel(_) => StatusCode::FORBIDDEN,
            BluekeeError::Unsupported(_) => StatusCode::NOT_IMPLEMENTED,
            BluekeeError::Registry(_) => StatusCode::BAD_GATEWAY,
            BluekeeError::Inference(_)
            | BluekeeError::Io(_)
            | BluekeeError::Json(_)
            | BluekeeError::Http(_)
            | BluekeeError::Other(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

impl IntoResponse for BluekeeError {
    fn into_response(self) -> Response {
        let status = self.status_code();
        let body = Json(ErrorBody {
            error: self.to_string(),
        });
        (status, body).into_response()
    }
}
