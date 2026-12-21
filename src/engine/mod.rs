mod backend;
mod loaded;
mod sampling;
pub mod streaming;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use tokio::sync::{Mutex, RwLock, mpsc};

use crate::error::{BluekeeError, Result};
use crate::model_store::{ModelStore, ResolvedModel};
use crate::tokenizer::ChatMessage;
pub use loaded::LoadedModel;

pub const DEFAULT_MAX_TOKENS: usize = 512;

#[derive(Debug, Clone, Default)]
pub struct GenerationParams {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<usize>,
    pub seed: Option<u64>,
    pub num_predict: Option<usize>,
    pub num_ctx: Option<usize>,
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<usize>,
    pub stop: Vec<String>,
    pub system: Option<String>,
    pub context_tokens: Option<Vec<u32>>,
}

#[derive(Debug, Clone)]
pub struct GenerationStats {
    pub done_reason: String,
    pub total_duration_ns: u64,
    pub load_duration_ns: u64,
    pub prompt_eval_count: usize,
    pub prompt_eval_duration_ns: u64,
    pub eval_count: usize,
    pub eval_duration_ns: u64,
    pub kv_reused_tokens: usize,
    pub context: Vec<u32>,
}

#[derive(Debug, Clone)]
pub enum GenerationEvent {
    Token(String),
    Done(GenerationStats),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct RunningModelInfo {
    pub info: ResolvedModel,
    pub expires_at: DateTime<Utc>,
    pub context_length: usize,
    pub mode_label: String,
}

struct ManagedModel {
    inner: Arc<Mutex<LoadedModel>>,
    info: ResolvedModel,
    context_length: usize,
    mode_label: String,
    expires_at: Option<Instant>,
    expires_at_utc: DateTime<Utc>,
    last_used: Instant,
}

#[derive(Clone)]
pub struct EngineManager {
    store: ModelStore,
    loaded: Arc<RwLock<HashMap<String, ManagedModel>>>,
}

impl EngineManager {
    pub fn new(store: ModelStore) -> Self {
        Self {
            store,
            loaded: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub fn store(&self) -> &ModelStore {
        &self.store
    }

    /// Periodically unload models whose keep-alive deadline has expired.
    pub fn spawn_reaper(&self) {
        let loaded = Arc::clone(&self.loaded);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(15));
            loop {
                ticker.tick().await;
                let now = Instant::now();
                let mut map = loaded.write().await;
                let expired: Vec<String> = map
                    .iter()
                    .filter(|(_, m)| m.expires_at.is_some_and(|dl| now >= dl))
                    .map(|(k, _)| k.clone())
                    .collect();
                let mut dropped = false;
                for key in expired {
                    tracing::info!(model = %key, "unloading expired model");
                    map.remove(&key);
                    dropped = true;
                }
                drop(map);
                if dropped {
                    trim_freed_heap();
                }
            }
        });
    }

    pub async fn list_running(&self) -> Vec<RunningModelInfo> {
        let map = self.loaded.read().await;
        map.values()
            .map(|m| RunningModelInfo {
                info: m.info.clone(),
                expires_at: m.expires_at_utc,
                context_length: m.context_length,
                mode_label: m.mode_label.clone(),
            })
            .collect()
    }

    pub async fn unload(&self, name: &str) -> Result<bool> {
        let resolved = self.store.resolve(name)?;
        let removed = {
            let mut map = self.loaded.write().await;
            map.remove(&resolved.name).is_some()
        };
        if removed {
            trim_freed_heap();
        }
        Ok(removed)
    }

    pub async fn get_or_load(
        &self,
        name: &str,
        keep_alive: Option<Option<Duration>>,
    ) -> Result<(Arc<Mutex<LoadedModel>>, ResolvedModel)> {
        let resolved = self.store.resolve(name)?;
        let cfg = self.store.config();
        let ka = keep_alive.unwrap_or(Some(cfg.default_keep_alive));
        let (expires_at, expires_at_utc) = compute_expiry(ka);

        {
            let mut map = self.loaded.write().await;
            if let Some(entry) = map.get_mut(&resolved.name) {
                entry.expires_at = expires_at;
                entry.expires_at_utc = expires_at_utc;
                entry.last_used = Instant::now();
                return Ok((Arc::clone(&entry.inner), entry.info.clone()));
            }

            // Evict least-recently-used models before loading a new one so low-RAM laptops don't swap.
            let max_loaded = cfg.max_loaded_models.max(1);
            let mut evicted = false;
            while map.len() >= max_loaded {
                let lru_key = map
                    .iter()
                    .min_by_key(|(_, m)| m.last_used)
                    .map(|(k, _)| k.clone());
                if let Some(key) = lru_key {
                    tracing::info!(model = %key, "evicting LRU model to keep RAM free");
                    map.remove(&key);
                    evicted = true;
                } else {
                    break;
                }
            }
            drop(map);
            if evicted {
                trim_freed_heap();
            }
        }

        tracing::info!(
            model = %resolved.name,
            path = %resolved.gguf_path.display(),
            threads = cfg.threads,
            prefill_chunk = cfg.prefill_chunk,
            "loading model weights"
        );
        let resolved_clone = resolved.clone();
        let prefill_chunk = cfg.prefill_chunk;
        let force_streaming = cfg.streaming;
        let streaming_layers = cfg.streaming_layers;
        let loaded = tokio::task::spawn_blocking(move || {
            LoadedModel::load(
                resolved_clone,
                prefill_chunk,
                force_streaming,
                streaming_layers,
            )
        })
        .await
        .map_err(|e| BluekeeError::Inference(format!("loader task panicked: {e}")))??;

        let ctx_len = loaded.context_length;
        let mode_label = loaded.mode_label.clone();
        let arc = Arc::new(Mutex::new(loaded));
        {
            let mut map = self.loaded.write().await;
            map.insert(
                resolved.name.clone(),
                ManagedModel {
                    inner: Arc::clone(&arc),
                    info: resolved.clone(),
                    context_length: ctx_len,
                    mode_label,
                    expires_at,
                    expires_at_utc,
                    last_used: Instant::now(),
                },
            );
        }

        Ok((arc, resolved))
    }

    pub async fn generate_stream(
        &self,
        model_name: &str,
        prompt: String,
        mut params: GenerationParams,
        keep_alive: Option<Option<Duration>>,
    ) -> Result<(ResolvedModel, mpsc::Receiver<GenerationEvent>)> {
        let (model_arc, info) = self.get_or_load(model_name, keep_alive).await?;
        apply_model_defaults(&mut params, &info);
        let (tx, rx) = mpsc::channel(64);

        tokio::spawn(async move {
            let mut guard = model_arc.lock_owned().await;
            let tx_err = tx.clone();
            let res =
                tokio::task::spawn_blocking(move || guard.generate(&prompt, &params, &tx)).await;
            match res {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    let _ = tx_err.send(GenerationEvent::Error(e.to_string())).await;
                }
                Err(e) => {
                    let _ = tx_err
                        .send(GenerationEvent::Error(format!(
                            "inference task panicked: {e}"
                        )))
                        .await;
                }
            }
        });

        Ok((info, rx))
    }

    pub async fn chat_stream(
        &self,
        model_name: &str,
        messages: Vec<ChatMessage>,
        mut params: GenerationParams,
        keep_alive: Option<Option<Duration>>,
    ) -> Result<(ResolvedModel, mpsc::Receiver<GenerationEvent>)> {
        let (model_arc, info) = self.get_or_load(model_name, keep_alive).await?;
        apply_model_defaults(&mut params, &info);
        let sys_override = params.system.clone().or_else(|| info.system.clone());

        // Prepend Modelfile few-shot MESSAGE entries when present and not already included.
        let mut full_messages = Vec::with_capacity(info.messages.len() + messages.len());
        if !info.messages.is_empty() {
            for m in &info.messages {
                full_messages.push(ChatMessage {
                    role: m.role.clone(),
                    content: m.content.clone(),
                });
            }
        }
        full_messages.extend(messages);

        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(async move {
            let mut guard = model_arc.lock_owned().await;
            let tx_err = tx.clone();
            let res = tokio::task::spawn_blocking(move || {
                guard.generate_chat(&full_messages, sys_override.as_deref(), &params, &tx)
            })
            .await;
            match res {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    let _ = tx_err.send(GenerationEvent::Error(e.to_string())).await;
                }
                Err(e) => {
                    let _ = tx_err
                        .send(GenerationEvent::Error(format!(
                            "inference task panicked: {e}"
                        )))
                        .await;
                }
            }
        });

        Ok((info, rx))
    }

    pub async fn embed(
        &self,
        model_name: &str,
        inputs: Vec<String>,
        keep_alive: Option<Option<Duration>>,
    ) -> Result<(ResolvedModel, Vec<Vec<f32>>, usize, u64)> {
        let (model_arc, info) = self.get_or_load(model_name, keep_alive).await?;
        let started = Instant::now();
        let (vectors, total_tokens) = tokio::task::spawn_blocking(move || {
            let mut guard = model_arc.blocking_lock();
            let mut vecs = Vec::with_capacity(inputs.len());
            let mut total = 0usize;
            for text in inputs {
                let (v, count) = guard.embed(&text)?;
                vecs.push(v);
                total += count;
            }
            Ok::<_, BluekeeError>((vecs, total))
        })
        .await
        .map_err(|e| BluekeeError::Inference(format!("embed task panicked: {e}")))??;
        let elapsed_ns = started.elapsed().as_nanos() as u64;
        Ok((info, vectors, total_tokens, elapsed_ns))
    }

    pub async fn tokenize(&self, model_name: &str, text: String) -> Result<Vec<u32>> {
        let (model_arc, _) = self.get_or_load(model_name, None).await?;
        let guard = model_arc.lock().await;
        Ok(guard.tokenizer.encode(&text, true))
    }

    pub async fn detokenize(&self, model_name: &str, tokens: Vec<u32>) -> Result<String> {
        let (model_arc, _) = self.get_or_load(model_name, None).await?;
        let guard = model_arc.lock().await;
        Ok(guard.tokenizer.decode_lossy(&tokens))
    }
}

fn apply_model_defaults(params: &mut GenerationParams, info: &ResolvedModel) {
    let Some(serde_json::Value::Object(map)) = &info.parameters else {
        return;
    };
    if params.temperature.is_none()
        && let Some(v) = map.get("temperature").and_then(|x| x.as_f64())
    {
        params.temperature = Some(v);
    }
    if params.top_p.is_none()
        && let Some(v) = map.get("top_p").and_then(|x| x.as_f64())
    {
        params.top_p = Some(v);
    }
    if params.top_k.is_none()
        && let Some(v) = map.get("top_k").and_then(|x| x.as_u64())
    {
        params.top_k = Some(v as usize);
    }
    if params.seed.is_none()
        && let Some(v) = map.get("seed").and_then(|x| x.as_u64())
    {
        params.seed = Some(v);
    }
    if params.num_predict.is_none()
        && let Some(v) = map.get("num_predict").and_then(|x| x.as_i64())
        && v > 0
    {
        params.num_predict = Some(v as usize);
    }
    if params.num_ctx.is_none()
        && let Some(v) = map.get("num_ctx").and_then(|x| x.as_u64())
    {
        params.num_ctx = Some(v as usize);
    }
    if params.repeat_penalty.is_none()
        && let Some(v) = map.get("repeat_penalty").and_then(|x| x.as_f64())
    {
        params.repeat_penalty = Some(v as f32);
    }
    if params.repeat_last_n.is_none()
        && let Some(v) = map.get("repeat_last_n").and_then(|x| x.as_u64())
    {
        params.repeat_last_n = Some(v as usize);
    }
    if let Some(serde_json::Value::Array(stops)) = map.get("stop") {
        for s in stops.iter().filter_map(|v| v.as_str()) {
            if !params.stop.iter().any(|existing| existing == s) {
                params.stop.push(s.to_string());
            }
        }
    }
}

fn compute_expiry(keep_alive: Option<Duration>) -> (Option<Instant>, DateTime<Utc>) {
    match keep_alive {
        Some(d) => {
            let inst = Instant::now() + d;
            let utc = Utc::now() + chrono::Duration::from_std(d).unwrap_or_default();
            (Some(inst), utc)
        }
        None => {
            let far = Utc::now() + chrono::Duration::days(365 * 10);
            (None, far)
        }
    }
}

/// Ask glibc to return freed model-weight heap pages back to the OS immediately.
fn trim_freed_heap() {
    #[cfg(all(unix, target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}
