use std::io::BufReader;
use std::time::Instant;

use candle_core::quantized::{QTensor, gguf_file};
use candle_core::{Device, Tensor};
use candle_transformers::utils::apply_repeat_penalty;
use tokio::sync::mpsc;

use super::backend::ModelBackend;
use super::sampling::{build_logits_processor, find_stop, longest_stop_prefix_suffix};
use super::streaming::StreamingModel;
use super::{DEFAULT_MAX_TOKENS, GenerationEvent, GenerationParams, GenerationStats};
use crate::error::{BluekeeError, Result};
use crate::memory::{ExecutionMode, ModelMemoryProfile, SystemMemory, plan_model_load};
use crate::model_store::ResolvedModel;
use crate::tokenizer::{ChatMessage, GgufTokenizer, IncrementalDecoder};

const GGUF_READ_BUFFER_BYTES: usize = 8 * 1024 * 1024;

/// Tracks the exact chat conversation currently represented inside the backend KV cache
/// so follow-up turns can append ONLY the new user message tokens without re-prefilling history.
struct ChatKvState {
    messages: Vec<ChatMessage>,
    system: Option<String>,
    /// True if the last turn stopped on an EOS/stop token (meaning the assistant turn
    /// still needs its turn-end marker appended before the next user message).
    needs_turn_close: bool,
}

pub struct LoadedModel {
    pub tokenizer: GgufTokenizer,
    backend: ModelBackend,
    device: Device,
    gguf_path: std::path::PathBuf,
    pub load_duration_ns: u64,
    pub context_length: usize,
    pub prefill_chunk: usize,
    pub mode_label: String,
    /// Exact sequence of token IDs whose K/V states are currently stored in the backend KV cache.
    kv_tokens: Vec<u32>,
    /// Logits produced after evaluating the final token of `kv_tokens` (used when prefix matches exactly).
    last_logits: Option<Tensor>,
    /// Exact chat conversation currently matching `kv_tokens` (for zero-re-prefill Turn 2+ chat).
    chat_kv: Option<ChatKvState>,
    /// Lazily loaded quantized token embedding matrix (`token_embd.weight`) for `/api/embed`.
    embd_qtensor: Option<QTensor>,
}

impl LoadedModel {
    pub fn load(
        info: ResolvedModel,
        prefill_chunk: usize,
        force_streaming: bool,
        streaming_layers_override: Option<usize>,
    ) -> Result<Self> {
        let start = Instant::now();
        let device = Device::Cpu;
        let file = std::fs::File::open(&info.gguf_path)?;
        let mut reader = BufReader::with_capacity(GGUF_READ_BUFFER_BYTES, file);
        let content = gguf_file::Content::read(&mut reader).map_err(|e| {
            BluekeeError::Inference(format!(
                "failed to read GGUF '{}': {e}",
                info.gguf_path.display()
            ))
        })?;

        let tokenizer = GgufTokenizer::from_gguf(&content)?;
        let arch = content
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .map(|s| s.to_lowercase())
            .unwrap_or_else(|| "llama".into());

        let mem = SystemMemory::probe();
        let model_max_ctx = info.context_length.unwrap_or(2048).clamp(256, 32768) as usize;
        // Clamp eager RoPE/KV allocation to a laptop-friendly default (2048 on <=12 GB RAM,
        // 4096 otherwise) unless the user/Modelfile explicitly overrides `num_ctx`.
        let requested_ctx = mem.default_load_ctx().min(model_max_ctx);
        let plan = ModelMemoryProfile::from_gguf(&info.gguf_path, info.size).map(|profile| {
            plan_model_load(
                &profile,
                mem,
                requested_ctx,
                prefill_chunk,
                force_streaming,
                streaming_layers_override,
            )
        });

        let (context_length, tuned_chunk, backend) = match plan {
            Some(p) => {
                tracing::info!(
                    model = %info.name,
                    mode = ?p.mode,
                    ctx = p.ctx,
                    chunk = p.prefill_chunk,
                    reason = %p.reason,
                    "memory load plan selected"
                );
                let b = match p.mode {
                    ExecutionMode::Streaming { cache_layers } => {
                        drop(content);
                        drop(reader);
                        let sm = StreamingModel::from_gguf(
                            info.gguf_path.clone(),
                            cache_layers,
                            p.ctx,
                            &device,
                        )?;
                        ModelBackend::Streaming(Box::new(sm))
                    }
                    ExecutionMode::FullRam => {
                        ModelBackend::from_gguf(&arch, content, &mut reader, &device)?
                    }
                };
                (p.ctx, p.prefill_chunk, b)
            }
            None => {
                let b = ModelBackend::from_gguf(&arch, content, &mut reader, &device)?;
                (requested_ctx, prefill_chunk.max(16), b)
            }
        };

        let mode_label = backend.mode_label();
        let load_duration_ns = start.elapsed().as_nanos() as u64;

        Ok(Self {
            tokenizer,
            backend,
            device,
            gguf_path: info.gguf_path,
            load_duration_ns,
            context_length,
            prefill_chunk: tuned_chunk.max(16),
            mode_label,
            kv_tokens: Vec::new(),
            last_logits: None,
            chat_kv: None,
            embd_qtensor: None,
        })
    }

    /// Compute an L2-normalized mean-pooled embedding directly from the quantized
    /// `token_embd.weight` table (fast on CPU, minimal RAM; loaded lazily on first call).
    pub fn embed(&mut self, text: &str) -> Result<(Vec<f32>, usize)> {
        if self.embd_qtensor.is_none() {
            let file = std::fs::File::open(&self.gguf_path)?;
            let mut reader = BufReader::with_capacity(GGUF_READ_BUFFER_BYTES, file);
            let content = gguf_file::Content::read(&mut reader).map_err(|e| {
                BluekeeError::Inference(format!("failed to read GGUF for embeddings: {e}"))
            })?;
            let q = content
                .tensor(&mut reader, "token_embd.weight", &self.device)
                .map_err(|e| {
                    BluekeeError::Unsupported(format!(
                        "model has no compatible token_embd.weight tensor: {e}"
                    ))
                })?;
            self.embd_qtensor = Some(q);
        }

        let ids = self.tokenizer.encode(text, true);
        let token_count = ids.len();
        if ids.is_empty() {
            return Err(BluekeeError::BadRequest(
                "embedding input tokenized to zero tokens".into(),
            ));
        }

        let q = self.embd_qtensor.as_ref().unwrap();
        let id_tensor = Tensor::new(ids.as_slice(), &self.device)
            .map_err(|e| BluekeeError::Inference(e.to_string()))?;
        let rows = q
            .embedding(&id_tensor)
            .map_err(|e| BluekeeError::Inference(format!("embedding lookup failed: {e}")))?;
        let mean = rows
            .mean(0)
            .map_err(|e| BluekeeError::Inference(format!("embedding pooling failed: {e}")))?;
        let mut vec = mean
            .to_vec1::<f32>()
            .map_err(|e| BluekeeError::Inference(e.to_string()))?;

        // L2-normalize so dot product == cosine similarity.
        let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 1e-12 {
            for v in &mut vec {
                *v /= norm;
            }
        }
        Ok((vec, token_count))
    }

    fn reset_kv_cache(&mut self) {
        self.backend.clear_kv_cache();
        self.kv_tokens.clear();
        self.last_logits = None;
        self.chat_kv = None;
    }

    fn squeeze_last_logits(logits: Tensor) -> Result<Tensor> {
        let logits = logits
            .squeeze(0)
            .map_err(|e| BluekeeError::Inference(e.to_string()))?;
        if logits.dims().len() == 2 {
            let last = logits
                .dim(0)
                .map_err(|e| BluekeeError::Inference(e.to_string()))?
                - 1;
            logits
                .get(last)
                .map_err(|e| BluekeeError::Inference(e.to_string()))
        } else {
            Ok(logits)
        }
    }

    /// Run prefill over `tokens` starting at `start_pos`, split into cache-friendly chunks
    /// so peak attention allocations stay small on low-RAM laptops.
    fn prefill_chunked(&mut self, tokens: &[u32], mut pos: usize) -> Result<Tensor> {
        let mut last_logits = None;
        for chunk in tokens.chunks(self.prefill_chunk) {
            let input = Tensor::new(chunk, &self.device)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| BluekeeError::Inference(e.to_string()))?;
            let out = self.backend.forward(&input, pos).map_err(|e| {
                self.reset_kv_cache();
                BluekeeError::Inference(format!("prefill failed: {e}"))
            })?;
            self.kv_tokens.extend_from_slice(chunk);
            pos += chunk.len();
            last_logits = Some(Self::squeeze_last_logits(out)?);
        }
        last_logits.ok_or_else(|| BluekeeError::Inference("prefill received empty tokens".into()))
    }

    pub fn generate(
        &mut self,
        prompt: &str,
        params: &GenerationParams,
        tx: &mpsc::Sender<GenerationEvent>,
    ) -> Result<()> {
        let prompt_tokens = if let Some(ctx) = &params.context_tokens {
            let mut full = ctx.clone();
            full.extend(self.tokenizer.encode(prompt, ctx.is_empty()));
            full
        } else {
            self.tokenizer.encode(prompt, true)
        };
        if prompt_tokens.is_empty() {
            return Err(BluekeeError::BadRequest(
                "prompt tokenized to zero tokens".into(),
            ));
        }
        self.generate_tokens(prompt_tokens, params, None, tx)
    }

    pub fn generate_chat(
        &mut self,
        messages: &[ChatMessage],
        system: Option<&str>,
        params: &GenerationParams,
        tx: &mpsc::Sender<GenerationEvent>,
    ) -> Result<()> {
        let sys_owned = system
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        // Check if this chat strictly continues the conversation already inside our KV cache.
        let continuation_suffix: Option<Vec<u32>> = if let Some(prev) = &self.chat_kv
            && prev.system == sys_owned
            && prev.needs_turn_close
            && messages.len() > prev.messages.len()
            && messages[..prev.messages.len()] == prev.messages[..]
            && !self.kv_tokens.is_empty()
        {
            let appended = &messages[prev.messages.len()..];
            let suffix_text = self.tokenizer.format_chat_continuation(appended);
            let suffix_ids = self.tokenizer.encode(&suffix_text, false);
            if !suffix_ids.is_empty() {
                Some(suffix_ids)
            } else {
                None
            }
        } else {
            None
        };

        let prompt_tokens = if let Some(suffix) = continuation_suffix {
            let mut full = Vec::with_capacity(self.kv_tokens.len() + suffix.len());
            full.extend_from_slice(&self.kv_tokens);
            full.extend_from_slice(&suffix);
            full
        } else {
            let formatted = self.tokenizer.format_chat(messages, sys_owned.as_deref());
            self.tokenizer.encode(&formatted, true)
        };

        if prompt_tokens.is_empty() {
            return Err(BluekeeError::BadRequest(
                "chat prompt tokenized to zero tokens".into(),
            ));
        }

        self.generate_tokens(
            prompt_tokens,
            params,
            Some((messages.to_vec(), sys_owned)),
            tx,
        )
    }

    fn generate_tokens(
        &mut self,
        prompt_tokens: Vec<u32>,
        params: &GenerationParams,
        chat_meta: Option<(Vec<ChatMessage>, Option<String>)>,
        tx: &mpsc::Sender<GenerationEvent>,
    ) -> Result<()> {
        let total_start = Instant::now();
        let max_ctx = params.num_ctx.unwrap_or(self.context_length).max(64);
        let max_new = params.num_predict.unwrap_or(DEFAULT_MAX_TOKENS);
        if max_new == 0 {
            let _ = tx.blocking_send(GenerationEvent::Done(GenerationStats {
                done_reason: "length".into(),
                total_duration_ns: total_start.elapsed().as_nanos() as u64,
                load_duration_ns: self.load_duration_ns,
                prompt_eval_count: prompt_tokens.len(),
                prompt_eval_duration_ns: 0,
                eval_count: 0,
                eval_duration_ns: 0,
                kv_reused_tokens: 0,
                context: prompt_tokens,
            }));
            return Ok(());
        }

        // Truncate prompt from the left if it exceeds context window.
        let keep_prompt = max_ctx.saturating_sub(1).max(1);
        let prompt_slice = if prompt_tokens.len() > keep_prompt {
            &prompt_tokens[prompt_tokens.len() - keep_prompt..]
        } else {
            &prompt_tokens[..]
        };

        // Check if we can reuse the existing KV cache as an exact prefix of this prompt.
        let prompt_start = Instant::now();
        let (mut logits, kv_reused_tokens) = if self.backend.supports_incremental_prefill()
            && !self.kv_tokens.is_empty()
            && prompt_slice.len() >= self.kv_tokens.len()
            && prompt_slice.starts_with(&self.kv_tokens)
        {
            let reused = self.kv_tokens.len();
            if reused == prompt_slice.len() {
                if let Some(prev) = self.last_logits.take() {
                    (prev, reused)
                } else {
                    self.reset_kv_cache();
                    let l = self.prefill_chunked(prompt_slice, 0)?;
                    (l, 0)
                }
            } else {
                let suffix = &prompt_slice[reused..];
                let l = self.prefill_chunked(suffix, reused)?;
                (l, reused)
            }
        } else {
            self.reset_kv_cache();
            let l = self.prefill_chunked(prompt_slice, 0)?;
            (l, 0)
        };
        let prompt_eval_duration_ns = prompt_start.elapsed().as_nanos() as u64;

        let mut sampler = build_logits_processor(params);
        let mut all_tokens: Vec<u32> = prompt_slice.to_vec();
        let mut reply_text = String::new();
        let repeat_penalty = params.repeat_penalty.unwrap_or(1.1);
        let use_repeat_penalty = (repeat_penalty - 1.0).abs() > f32::EPSILON;
        let repeat_last_n = params.repeat_last_n.unwrap_or(64);

        let mut stop_strings = self.tokenizer.default_stop_strings();
        for s in &params.stop {
            if !s.is_empty() && !stop_strings.contains(s) {
                stop_strings.push(s.clone());
            }
        }

        let mut decoder = IncrementalDecoder::new();
        let mut stream_buf = String::new();
        let mut done_reason = "length".to_string();
        let mut eval_count: usize = 0;
        let eval_start = Instant::now();

        let available_space = max_ctx.saturating_sub(prompt_slice.len()).max(1);
        let steps = max_new.min(available_space);

        for step in 0..steps {
            let penalized_buf;
            let sample_logits = if use_repeat_penalty && repeat_last_n > 0 {
                let start = all_tokens.len().saturating_sub(repeat_last_n);
                penalized_buf = apply_repeat_penalty(&logits, repeat_penalty, &all_tokens[start..])
                    .map_err(|e| BluekeeError::Inference(e.to_string()))?;
                &penalized_buf
            } else {
                &logits
            };

            let next_token = sampler
                .sample(sample_logits)
                .map_err(|e| BluekeeError::Inference(format!("sampling failed: {e}")))?;

            all_tokens.push(next_token);
            eval_count += 1;

            if self.tokenizer.is_eos(next_token) {
                done_reason = "stop".into();
                break;
            }

            let bytes = self.tokenizer.decode_token_bytes(next_token);
            let piece = decoder.push(&bytes);
            if !piece.is_empty() {
                stream_buf.push_str(&piece);
                if let Some((hit_pos, _)) = find_stop(&stream_buf, &stop_strings) {
                    let emit_part = stream_buf[..hit_pos].to_string();
                    stream_buf.clear();
                    if !emit_part.is_empty() {
                        reply_text.push_str(&emit_part);
                        let _ = tx.blocking_send(GenerationEvent::Token(emit_part));
                    }
                    done_reason = "stop".into();
                    break;
                }

                // Only hold back a suffix that could actually start a stop sequence,
                // so normal tokens stream immediately with zero lag.
                let hold_bytes = longest_stop_prefix_suffix(&stream_buf, &stop_strings);
                if stream_buf.len() > hold_bytes {
                    let mut flush_end = stream_buf.len() - hold_bytes;
                    while flush_end > 0 && !stream_buf.is_char_boundary(flush_end) {
                        flush_end -= 1;
                    }
                    if flush_end > 0 {
                        let chunk = stream_buf[..flush_end].to_string();
                        stream_buf.drain(..flush_end);
                        reply_text.push_str(&chunk);
                        if tx.blocking_send(GenerationEvent::Token(chunk)).is_err() {
                            // Client disconnected; preserve valid KV cache state and return.
                            self.last_logits = Some(logits);
                            self.chat_kv = None;
                            return Ok(());
                        }
                    }
                }
            }

            if step + 1 < steps {
                let next_input = Tensor::new(&[next_token], &self.device)
                    .and_then(|t| t.unsqueeze(0))
                    .map_err(|e| BluekeeError::Inference(e.to_string()))?;
                let next_pos = self.kv_tokens.len();
                let next_logits = self.backend.forward(&next_input, next_pos).map_err(|e| {
                    self.reset_kv_cache();
                    BluekeeError::Inference(format!("decode failed: {e}"))
                })?;
                self.kv_tokens.push(next_token);
                logits = Self::squeeze_last_logits(next_logits)?;
            }
        }

        // Save the logits for the final token inside `kv_tokens` so an exact replay can skip prefill.
        self.last_logits = Some(logits);

        // Flush any buffered UTF-8 / held stop-prefix tail (including when EOS fired).
        let tail = decoder.flush();
        if !tail.is_empty() {
            stream_buf.push_str(&tail);
        }
        if !stream_buf.is_empty() {
            if let Some((hit_pos, _)) = find_stop(&stream_buf, &stop_strings) {
                stream_buf.truncate(hit_pos);
                done_reason = "stop".into();
            }
            if !stream_buf.is_empty() {
                reply_text.push_str(&stream_buf);
                let _ = tx.blocking_send(GenerationEvent::Token(stream_buf));
            }
        }

        // Record the exact chat history currently inside `kv_tokens` so Turn N+1
        // appends only the new user message instead of re-prefilling the whole chat.
        self.chat_kv = chat_meta.map(|(mut msgs, sys)| {
            msgs.push(ChatMessage {
                role: "assistant".into(),
                content: reply_text,
            });
            ChatKvState {
                messages: msgs,
                system: sys,
                needs_turn_close: true,
            }
        });

        let eval_duration_ns = eval_start.elapsed().as_nanos() as u64;
        let _ = tx.blocking_send(GenerationEvent::Done(GenerationStats {
            done_reason,
            total_duration_ns: total_start.elapsed().as_nanos() as u64,
            load_duration_ns: self.load_duration_ns,
            prompt_eval_count: prompt_slice.len(),
            prompt_eval_duration_ns,
            eval_count,
            eval_duration_ns,
            kv_reused_tokens,
            context: self.kv_tokens.clone(),
        }));

        Ok(())
    }
}
