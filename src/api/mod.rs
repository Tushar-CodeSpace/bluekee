pub mod ollama;
pub mod openai;

use std::net::SocketAddr;
use std::time::Duration;

use axum::Router;
use axum::extract::Request;
use axum::http::{HeaderValue, header};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{delete, get, head, post};
use tower_http::cors::{Any, CorsLayer};

use crate::engine::EngineManager;
use crate::error::Result;

#[derive(Clone)]
pub struct AppState {
    pub engine: EngineManager,
}

pub fn build_router(engine: EngineManager) -> Router {
    let state = AppState { engine };
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    Router::new()
        // Ollama-compatible endpoints
        .route("/", get(ollama::root).head(ollama::root))
        .route("/api/version", get(ollama::version).head(ollama::version))
        .route("/api/tags", get(ollama::tags))
        .route("/api/ps", get(ollama::ps))
        .route("/api/show", post(ollama::show))
        .route("/api/copy", post(ollama::copy))
        .route("/api/create", post(ollama::create))
        .route("/api/delete", delete(ollama::delete_model))
        .route("/api/pull", post(ollama::pull))
        .route("/api/push", post(ollama::push))
        .route("/api/generate", post(ollama::generate))
        .route("/api/chat", post(ollama::chat))
        .route("/api/embed", post(ollama::embed))
        .route("/api/embeddings", post(ollama::embeddings_legacy))
        .route("/api/tokenize", post(ollama::tokenize))
        .route("/api/detokenize", post(ollama::detokenize))
        .route(
            "/api/blobs/{digest}",
            head(ollama::blob_exists).post(ollama::blob_upload),
        )
        .route("/api/stop", post(ollama::stop))
        // OpenAI-compatible endpoints
        .route("/v1/models", get(openai::list_models))
        .route("/v1/models/{*id}", get(openai::get_model))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/completions", post(openai::completions))
        .route("/v1/embeddings", post(openai::embeddings))
        .layer(middleware::from_fn(default_json_content_type))
        .layer(cors)
        .with_state(state)
}

/// Ollama allows `curl http://localhost:11434/api/generate -d '{...}'` without an explicit
/// `Content-Type: application/json` header (curl defaults to `application/x-www-form-urlencoded`).
async fn default_json_content_type(mut req: Request, next: Next) -> Response {
    let path = req.uri().path();
    if path.starts_with("/api/") || path.starts_with("/v1/") {
        let should_override = match req.headers().get(header::CONTENT_TYPE) {
            None => true,
            Some(val) => val
                .to_str()
                .is_ok_and(|s| s.starts_with("application/x-www-form-urlencoded")),
        };
        if should_override && !path.starts_with("/api/blobs/") {
            req.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
        }
    }
    next.run(req).await
}

pub async fn serve(engine: EngineManager, bind_addr: &str) -> Result<()> {
    engine.spawn_reaper();
    let app = build_router(engine);

    let addr: SocketAddr = bind_addr.parse().map_err(|e| {
        crate::error::BluekeeError::BadRequest(format!("invalid bind address '{bind_addr}': {e}"))
    })?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(addr = %addr, "bluekee server listening");
    println!("bluekee is running at http://{addr}");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    Ok(())
}

/// Helper to parse Ollama's polymorphic `keep_alive` field (number of seconds or duration string).
pub fn parse_keep_alive_json(
    val: Option<&serde_json::Value>,
) -> std::result::Result<Option<Option<Duration>>, String> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    if let Some(n) = v.as_i64() {
        if n < 0 {
            return Ok(Some(None));
        }
        return Ok(Some(Some(Duration::from_secs(n as u64))));
    }
    if let Some(f) = v.as_f64() {
        if f < 0.0 {
            return Ok(Some(None));
        }
        return Ok(Some(Some(Duration::from_secs_f64(f))));
    }
    if let Some(s) = v.as_str() {
        return crate::config::parse_keep_alive(s).map(Some);
    }
    Err(format!("invalid keep_alive value: {v}"))
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("shutdown signal received, stopping server");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::model_store::ModelStore;

    #[tokio::test]
    async fn api_endpoints_respond_with_expected_schemas() {
        let tmp = std::env::temp_dir().join(format!("bluekee-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let cfg = Config {
            models_dir: tmp.clone(),
            external_ollama_dirs: vec![],
            host: "127.0.0.1:0".into(),
            default_keep_alive: Duration::from_secs(60),
            threads: 2,
            max_loaded_models: 1,
            prefill_chunk: 128,
            streaming: false,
            streaming_layers: None,
        };
        let engine = EngineManager::new(ModelStore::new(cfg));
        let app = build_router(engine);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        let root_text = client
            .get(format!("{base}/"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert_eq!(root_text, "Bluekee is running");

        let ver: serde_json::Value = client
            .get(format!("{base}/api/version"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(ver["version"], crate::config::VERSION);

        let tags: serde_json::Value = client
            .get(format!("{base}/api/tags"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(tags["models"].as_array().unwrap().len(), 0);

        let ps: serde_json::Value = client
            .get(format!("{base}/api/ps"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(ps["models"].as_array().unwrap().len(), 0);

        let oai_models: serde_json::Value = client
            .get(format!("{base}/v1/models"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(oai_models["object"], "list");
        assert_eq!(oai_models["data"].as_array().unwrap().len(), 0);

        let missing = client
            .post(format!("{base}/api/show"))
            .json(&serde_json::json!({ "model": "does-not-exist:latest" }))
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), reqwest::StatusCode::NOT_FOUND);

        let head_ver = client
            .head(format!("{base}/api/version"))
            .send()
            .await
            .unwrap();
        assert_eq!(head_ver.status(), reqwest::StatusCode::OK);

        let blob_missing = client
            .head(format!("{base}/api/blobs/sha256:0000"))
            .send()
            .await
            .unwrap();
        assert_eq!(blob_missing.status(), reqwest::StatusCode::NOT_FOUND);

        let push_status = client
            .post(format!("{base}/api/push"))
            .json(&serde_json::json!({ "model": "foo:latest" }))
            .send()
            .await
            .unwrap();
        assert_eq!(push_status.status(), reqwest::StatusCode::NOT_IMPLEMENTED);

        let payload = b"hello blob".to_vec();
        let digest = format!(
            "sha256:{}",
            hex::encode(<sha2::Sha256 as sha2::Digest>::digest(&payload))
        );
        let upload = client
            .post(format!("{base}/api/blobs/{digest}"))
            .body(payload)
            .send()
            .await
            .unwrap();
        assert_eq!(upload.status(), reqwest::StatusCode::CREATED);

        let exists = client
            .head(format!("{base}/api/blobs/{digest}"))
            .send()
            .await
            .unwrap();
        assert_eq!(exists.status(), reqwest::StatusCode::OK);

        server.abort();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parse_keep_alive_json_handles_int_and_string() {
        assert_eq!(
            parse_keep_alive_json(Some(&serde_json::json!(0))).unwrap(),
            Some(Some(Duration::ZERO))
        );
        assert_eq!(
            parse_keep_alive_json(Some(&serde_json::json!(-1))).unwrap(),
            Some(None)
        );
        assert_eq!(
            parse_keep_alive_json(Some(&serde_json::json!("10m"))).unwrap(),
            Some(Some(Duration::from_secs(600)))
        );
        assert_eq!(parse_keep_alive_json(None).unwrap(), None);
    }
}
