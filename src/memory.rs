use std::path::Path;

use candle_core::quantized::gguf_file;

const MIB: u64 = 1024 * 1024;
/// Leave headroom so the OS/desktop stays responsive instead of swapping/freezing.
const OS_RESERVE_BYTES: u64 = 768 * MIB;
const MIN_KV_CTX: usize = 256;

#[derive(Debug, Clone, Copy)]
pub struct SystemMemory {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub swap_total_bytes: u64,
    pub swap_free_bytes: u64,
}

impl SystemMemory {
    pub fn probe() -> Self {
        #[cfg(target_os = "linux")]
        if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
            let parse_kb = |key: &str| -> u64 {
                content
                    .lines()
                    .find(|l| l.starts_with(key))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|v| v.parse::<u64>().ok())
                    .map(|kb| kb * 1024)
                    .unwrap_or(0)
            };
            let total = parse_kb("MemTotal:");
            let avail = parse_kb("MemAvailable:");
            if total > 0 {
                return Self {
                    total_bytes: total,
                    available_bytes: avail.max(total / 8),
                    swap_total_bytes: parse_kb("SwapTotal:"),
                    swap_free_bytes: parse_kb("SwapFree:"),
                };
            }
        }
        // Fallback when /proc/meminfo is unavailable.
        Self {
            total_bytes: 8 * 1024 * MIB,
            available_bytes: 4 * 1024 * MIB,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        }
    }

    /// Choose a conservative default context length (matching Ollama's 2048/4096 defaults)
    /// so models don't eagerly allocate 32K RoPE/KV tables on low-RAM laptops.
    pub fn default_load_ctx(&self) -> usize {
        if self.total_bytes <= 12 * 1024 * 1024 * 1024 {
            2048
        } else {
            4096
        }
    }

    pub fn budget_bytes(&self) -> u64 {
        self.available_bytes
            .saturating_sub(OS_RESERVE_BYTES)
            .max(512 * MIB)
    }
}

#[derive(Debug, Clone)]
pub struct ModelMemoryProfile {
    pub file_bytes: u64,
    pub architecture: String,
    pub block_count: usize,
    /// Estimated f32 KV-cache bytes per single token across all layers (K + V).
    pub kv_bytes_per_token: u64,
    /// Approximate size of a single transformer block in quantized GGUF bytes.
    pub approx_layer_bytes: u64,
}

impl ModelMemoryProfile {
    pub fn from_gguf(path: &Path, file_bytes: u64) -> Option<Self> {
        let file = std::fs::File::open(path).ok()?;
        let mut reader = std::io::BufReader::with_capacity(256 * 1024, file);
        let ct = gguf_file::Content::read(&mut reader).ok()?;

        let arch = ct
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .map(|s| s.to_lowercase())
            .unwrap_or_else(|| "llama".into());

        let get_u64 = |suffix: &str| -> Option<u64> {
            let key = format!("{arch}.{suffix}");
            let v = ct.metadata.get(&key)?;
            v.to_u64()
                .ok()
                .or_else(|| v.to_u32().ok().map(u64::from))
                .or_else(|| v.to_i32().ok().map(|x| x as u64))
        };

        let block_count = get_u64("block_count").unwrap_or(24) as usize;
        let embd = get_u64("embedding_length").unwrap_or(1024) as usize;
        let n_head = get_u64("attention.head_count").unwrap_or(8) as usize;
        let n_kv_head = get_u64("attention.head_count_kv").unwrap_or(n_head as u64) as usize;
        let head_dim = get_u64("attention.key_length")
            .map(|x| x as usize)
            .unwrap_or_else(|| embd / n_head.max(1));
        let _default_ctx = get_u64("context_length").unwrap_or(2048) as usize;

        // K + V stored as f32 (4 bytes each) across all layers.
        let kv_bytes_per_token =
            (block_count as u64) * 2 * (n_kv_head as u64) * (head_dim as u64) * 4;
        // Rough quantized layer size (subtract ~15% for embeddings + output head).
        let approx_layer_bytes = ((file_bytes as f64 * 0.85) / block_count.max(1) as f64) as u64;

        Some(Self {
            file_bytes,
            architecture: arch,
            block_count: block_count.max(1),
            kv_bytes_per_token: kv_bytes_per_token.max(1024),
            approx_layer_bytes: approx_layer_bytes.max(MIB),
        })
    }

    pub fn supports_streaming(&self) -> bool {
        matches!(
            self.architecture.as_str(),
            "llama" | "mistral" | "smollm" | "smollm2" | "tinyllama" | "qwen2" | "qwen3"
        )
    }

    pub fn estimate_total_full_ram(&self, ctx: usize) -> u64 {
        // Candle 0.11.1 lazily caches repacked SIMD tensors inside QTensor::repacked_qs
        // on first forward(), roughly 1.9x raw Q4_K/Q6_K weight bytes in resident RAM.
        let weights = repacked_weight_bytes(self.file_bytes);
        let kv = self.kv_bytes_per_token.saturating_mul(ctx as u64);
        let scratch = 256 * MIB;
        weights.saturating_add(kv).saturating_add(scratch)
    }
}

#[derive(Debug, Clone)]
pub enum ExecutionMode {
    /// All weights reside in RAM (fastest throughput).
    FullRam,
    /// Layer-by-layer streaming from disk with an LRU hot-layer cache sized to free RAM.
    Streaming { cache_layers: usize },
}

#[derive(Debug, Clone)]
pub struct LoadPlan {
    pub mode: ExecutionMode,
    pub ctx: usize,
    pub prefill_chunk: usize,
    pub reason: String,
    pub estimated_ram_bytes: u64,
}

/// Choose the safest fast execution mode (`FullRam` vs `Streaming`), context length,
/// and prefill chunk size based on live available RAM.
pub fn plan_model_load(
    profile: &ModelMemoryProfile,
    mem: SystemMemory,
    requested_ctx: usize,
    requested_chunk: usize,
    force_streaming: bool,
    streaming_layers_override: Option<usize>,
) -> LoadPlan {
    let budget = mem.budget_bytes();
    let target_ctx = requested_ctx.clamp(MIN_KV_CTX, 32768);
    let scratch = 256 * MIB;

    if force_streaming && profile.supports_streaming() {
        let cache_layers =
            compute_cache_layers(profile, budget, target_ctx, streaming_layers_override);
        let ctx = fit_ctx(
            profile,
            budget.saturating_sub(pinned_streaming_bytes(profile, cache_layers) + scratch),
            target_ctx,
        );
        let est = pinned_streaming_bytes(profile, cache_layers)
            + profile.kv_bytes_per_token * ctx as u64
            + scratch;
        return LoadPlan {
            mode: ExecutionMode::Streaming { cache_layers },
            ctx,
            prefill_chunk: requested_chunk.clamp(16, 64),
            reason: format!(
                "streaming forced ({cache_layers}/{} layers cached in RAM)",
                profile.block_count
            ),
            estimated_ram_bytes: est,
        };
    }

    // 1. Check if full model + requested ctx fits comfortably in RAM.
    //    For streaming-capable architectures (`qwen2`, `llama` family), prefer the
    //    quantized-embedding resident backend (`cache_layers = block_count`):
    //    it loads 3–10x faster, uses ~2x less RSS on small models, and matches or beats
    //    Candle's eager f32-embedding `quantized_qwen2`/`quantized_llama` decode speed.
    let full_needed = profile.estimate_total_full_ram(target_ctx);
    if profile.supports_streaming() && full_needed <= budget {
        return LoadPlan {
            mode: ExecutionMode::Streaming {
                cache_layers: profile.block_count,
            },
            ctx: target_ctx,
            prefill_chunk: requested_chunk,
            reason: format!(
                "resident quant-embd ({}/{} layers pinned)",
                profile.block_count, profile.block_count
            ),
            estimated_ram_bytes: full_needed,
        };
    }
    if full_needed <= budget {
        return LoadPlan {
            mode: ExecutionMode::FullRam,
            ctx: target_ctx,
            prefill_chunk: requested_chunk,
            reason: "fits comfortably in RAM".into(),
            estimated_ram_bytes: full_needed,
        };
    }

    // 2. Check if full model fits with a smaller, auto-tuned KV-cache context window.
    let repacked_weights = repacked_weight_bytes(profile.file_bytes);
    if repacked_weights + scratch + profile.kv_bytes_per_token * MIN_KV_CTX as u64 <= budget {
        let kv_budget = budget.saturating_sub(repacked_weights + scratch);
        let tuned_ctx = fit_ctx(profile, kv_budget, target_ctx);
        let chunk = if tuned_ctx <= 1024 {
            requested_chunk.clamp(16, 64)
        } else {
            requested_chunk
        };
        if profile.supports_streaming() {
            return LoadPlan {
                mode: ExecutionMode::Streaming {
                    cache_layers: profile.block_count,
                },
                ctx: tuned_ctx,
                prefill_chunk: chunk,
                reason: format!(
                    "resident quant-embd ({}/{}, auto-tuned ctx {target_ctx} -> {tuned_ctx})",
                    profile.block_count, profile.block_count
                ),
                estimated_ram_bytes: profile.estimate_total_full_ram(tuned_ctx),
            };
        }
        return LoadPlan {
            mode: ExecutionMode::FullRam,
            ctx: tuned_ctx,
            prefill_chunk: chunk,
            reason: format!("auto-tuned ctx {target_ctx} -> {tuned_ctx} to fit RAM"),
            estimated_ram_bytes: profile.estimate_total_full_ram(tuned_ctx),
        };
    }

    // 3. Model weights exceed available RAM -> automatically switch to layer-by-layer streaming!
    if profile.supports_streaming() {
        let tuned_ctx = target_ctx.min(2048);
        let cache_layers =
            compute_cache_layers(profile, budget, tuned_ctx, streaming_layers_override);
        let final_ctx = fit_ctx(
            profile,
            budget.saturating_sub(pinned_streaming_bytes(profile, cache_layers) + scratch),
            tuned_ctx,
        );
        let est = pinned_streaming_bytes(profile, cache_layers)
            + profile.kv_bytes_per_token * final_ctx as u64
            + scratch;
        return LoadPlan {
            mode: ExecutionMode::Streaming { cache_layers },
            ctx: final_ctx,
            prefill_chunk: requested_chunk.clamp(16, 32),
            reason: format!(
                "exceeds RAM -> layer-by-layer streaming ({cache_layers}/{} layers cached)",
                profile.block_count
            ),
            estimated_ram_bytes: est,
        };
    }

    // 4. Architecture doesn't have a streaming backend yet; warn and clamp ctx hard.
    LoadPlan {
        mode: ExecutionMode::FullRam,
        ctx: MIN_KV_CTX,
        prefill_chunk: 32,
        reason:
            "exceeds RAM (arch lacks streaming backend; recommend smaller quant or remote offload)"
                .into(),
        estimated_ram_bytes: profile.estimate_total_full_ram(MIN_KV_CTX),
    }
}

// Empirical multiplier for Candle 0.11.1's lazy QTensor::repacked_qs SIMD GEMV cache.
const CANDLE_REPACKED_OVERHEAD_NUM: u64 = 19;
const CANDLE_REPACKED_OVERHEAD_DEN: u64 = 10;

fn repacked_weight_bytes(raw_bytes: u64) -> u64 {
    raw_bytes.saturating_mul(CANDLE_REPACKED_OVERHEAD_NUM) / CANDLE_REPACKED_OVERHEAD_DEN
}

fn pinned_streaming_bytes(profile: &ModelMemoryProfile, cache_layers: usize) -> u64 {
    let pinned_emb_head = repacked_weight_bytes((profile.file_bytes as f64 * 0.15) as u64);
    let layer_bytes = repacked_weight_bytes(profile.approx_layer_bytes);
    pinned_emb_head.saturating_add(layer_bytes.saturating_mul(cache_layers as u64))
}

fn compute_cache_layers(
    profile: &ModelMemoryProfile,
    budget: u64,
    ctx: usize,
    override_n: Option<usize>,
) -> usize {
    if let Some(n) = override_n {
        return n.clamp(1, profile.block_count);
    }
    let pinned_emb_head = repacked_weight_bytes((profile.file_bytes as f64 * 0.15) as u64);
    let kv = profile.kv_bytes_per_token * ctx as u64;
    let scratch = 256 * MIB;
    let avail_for_layers = budget.saturating_sub(pinned_emb_head + kv + scratch);
    let layer_bytes = repacked_weight_bytes(profile.approx_layer_bytes).max(1);
    let fit = (avail_for_layers / layer_bytes) as usize;
    fit.clamp(1, profile.block_count)
}

fn fit_ctx(profile: &ModelMemoryProfile, kv_budget: u64, max_ctx: usize) -> usize {
    let raw = (kv_budget / profile.kv_bytes_per_token.max(1)) as usize;
    let rounded = (raw / 128) * 128;
    rounded.clamp(MIN_KV_CTX, max_ctx)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_profile(gb: f64, blocks: usize, kv_per_tok: u64) -> ModelMemoryProfile {
        let file_bytes = (gb * 1024.0 * 1024.0 * 1024.0) as u64;
        ModelMemoryProfile {
            file_bytes,
            architecture: "llama".into(),
            block_count: blocks,
            kv_bytes_per_token: kv_per_tok,
            approx_layer_bytes: ((file_bytes as f64 * 0.85) / blocks as f64) as u64,
        }
    }

    #[test]
    fn small_model_uses_resident_quant_embd() {
        let mem = SystemMemory {
            total_bytes: 10 * 1024 * MIB,
            available_bytes: 5 * 1024 * MIB,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        };
        let p = fake_profile(0.4, 24, 12 * 1024);
        let plan = plan_model_load(&p, mem, 2048, 128, false, None);
        assert!(matches!(
            plan.mode,
            ExecutionMode::Streaming { cache_layers: 24 }
        ));
        assert_eq!(plan.ctx, 2048);
    }

    #[test]
    fn huge_model_auto_switches_to_streaming() {
        let mem = SystemMemory {
            total_bytes: 10 * 1024 * MIB,
            available_bytes: 5 * 1024 * MIB,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        };
        // 14B Q4_K_M (~8.5 GB) cannot fit in 5 GB available RAM.
        let p = fake_profile(8.5, 48, 192 * 1024);
        let plan = plan_model_load(&p, mem, 4096, 128, false, None);
        match plan.mode {
            ExecutionMode::Streaming { cache_layers } => {
                assert!((1..48).contains(&cache_layers));
            }
            _ => panic!("expected Streaming mode for 8.5GB model in 5GB available RAM"),
        }
    }

    #[test]
    fn force_streaming_respects_layer_override() {
        let mem = SystemMemory {
            total_bytes: 10 * 1024 * MIB,
            available_bytes: 5 * 1024 * MIB,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        };
        let p = fake_profile(0.4, 24, 12 * 1024);
        let plan = plan_model_load(&p, mem, 2048, 128, true, Some(2));
        assert!(matches!(
            plan.mode,
            ExecutionMode::Streaming { cache_layers: 2 }
        ));
    }

    #[test]
    fn estimates_repacked_weight_overhead_for_3b_model() {
        let mem = SystemMemory {
            total_bytes: 10 * 1024 * MIB,
            available_bytes: 3500 * MIB,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        };
        // qwen2.5:3b Q4_K_M is ~1.8 GB on disk, ~3.7-4.0 GB resident after repacked_qs.
        let p = ModelMemoryProfile {
            file_bytes: (1.8 * 1024.0 * 1024.0 * 1024.0) as u64,
            architecture: "qwen3".into(),
            block_count: 36,
            kv_bytes_per_token: 36 * 1024,
            approx_layer_bytes: ((1.8 * 0.85 * 1024.0 * 1024.0 * 1024.0) / 36.0) as u64,
        };
        assert!(p.supports_streaming());
        let est_gb = p.estimate_total_full_ram(2048) as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!(
            (3.5..=4.2).contains(&est_gb),
            "unexpected est_gb={est_gb:.2}"
        );
        let plan = plan_model_load(&p, mem, 2048, 128, false, None);
        match plan.mode {
            ExecutionMode::Streaming { cache_layers } => {
                assert!(cache_layers < 36, "should stream instead of full-ram");
            }
            ExecutionMode::FullRam => panic!("expected streaming on 3.5 GiB available RAM"),
        }
    }
}
