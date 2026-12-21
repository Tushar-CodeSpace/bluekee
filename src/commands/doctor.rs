use super::human_bytes;
use crate::config::Config;
use crate::error::Result;
use crate::memory::{ExecutionMode, ModelMemoryProfile, SystemMemory, plan_model_load};
use crate::model_store::ModelStore;

pub fn execute(store: &ModelStore, config: &Config) -> Result<()> {
    let mem = SystemMemory::probe();
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(config.threads);

    println!("bluekee system doctor");
    println!("  physical cores:  {} (logical: {logical})", config.threads);
    println!(
        "  RAM total/avail: {} / {}",
        human_bytes(mem.total_bytes),
        human_bytes(mem.available_bytes)
    );
    println!(
        "  safe model cap:  {} (reserves 768 MB for OS)",
        human_bytes(mem.budget_bytes())
    );
    if mem.swap_total_bytes > 0 {
        println!(
            "  swap total/free: {} / {}",
            human_bytes(mem.swap_total_bytes),
            human_bytes(mem.swap_free_bytes)
        );
    }

    // Accounts for Candle's ~1.9x resident weight footprint (~1.18 GB per 1B Q4_K_M params).
    let approx_max_q4_b = (mem.budget_bytes() as f64 / (1.18 * 1024.0 * 1024.0 * 1024.0)).max(0.1);
    println!("  max comfortable Q4_K_M model (full RAM): ~{approx_max_q4_b:.1}B params");
    println!(
        "  larger models:   auto-switch to layer-by-layer streaming (llama/qwen2/qwen3) or MoE (qwen3moe)"
    );

    let models = store.list_models()?;
    if models.is_empty() {
        println!("\nNo models installed yet.");
        return Ok(());
    }

    println!(
        "\n{:<26} {:<9} {:<8} {:<9} {:<9} MODE / PLAN",
        "MODEL", "SIZE", "ARCH", "AUTO CTX", "EST RAM"
    );
    for m in models {
        let model_max_ctx = m.context_length.unwrap_or(2048).clamp(256, 32768) as usize;
        let req_ctx = mem.default_load_ctx().min(model_max_ctx);
        if let Some(profile) = ModelMemoryProfile::from_gguf(&m.gguf_path, m.size) {
            let plan = plan_model_load(
                &profile,
                mem,
                req_ctx,
                config.prefill_chunk,
                config.streaming,
                config.streaming_layers,
            );
            let mode = match plan.mode {
                ExecutionMode::FullRam => format!("full-ram ({})", plan.reason),
                ExecutionMode::Streaming { cache_layers }
                    if cache_layers >= profile.block_count =>
                {
                    format!(
                        "full-ram quant-embd ({cache_layers}/{} layers)",
                        profile.block_count
                    )
                }
                ExecutionMode::Streaming { cache_layers } => {
                    format!("streaming {cache_layers}/{} layers", profile.block_count)
                }
            };
            println!(
                "{:<26} {:<9} {:<8} {:<9} {:<9} {}",
                m.name,
                human_bytes(m.size),
                m.architecture,
                plan.ctx,
                human_bytes(plan.estimated_ram_bytes),
                mode
            );
        } else {
            println!(
                "{:<26} {:<9} {:<8} {:<9} {:<9} unknown GGUF layout",
                m.name,
                human_bytes(m.size),
                m.architecture,
                req_ctx,
                "?"
            );
        }
    }

    Ok(())
}
