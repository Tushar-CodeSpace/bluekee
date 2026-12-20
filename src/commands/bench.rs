use super::human_bytes;
use super::run::drain_silent;
use crate::config::Config;
use crate::engine::{EngineManager, GenerationParams};
use crate::error::Result;
use crate::tokenizer::ChatMessage;

pub async fn run_bench(
    engine: &EngineManager,
    config: &Config,
    model: &str,
    tokens: usize,
    ctx: Option<usize>,
) -> Result<()> {
    println!("bluekee CPU benchmark");
    println!(
        "  model:         {model}\n  threads:       {}\n  prefill chunk: {}\n  gen tokens:    {tokens}",
        config.threads, config.prefill_chunk
    );

    let (_, info) = engine.get_or_load(model, Some(None)).await?;
    println!(
        "  arch / quant:  {} / {} ({})",
        info.architecture,
        info.quantization,
        human_bytes(info.size)
    );

    let params = GenerationParams {
        temperature: Some(0.0),
        num_predict: Some(tokens),
        num_ctx: ctx,
        repeat_penalty: Some(1.0),
        ..Default::default()
    };

    // Turn 1: cold prefill
    let mut history = vec![ChatMessage {
        role: "user".into(),
        content:
            "Write a short, clear paragraph explaining how CPU caches speed up local LLM inference."
                .into(),
    }];
    let (_, mut rx1) = engine
        .chat_stream(model, history.clone(), params.clone(), Some(None))
        .await?;
    let (reply1, st1) = drain_silent(&mut rx1).await?;

    let load_ms = st1.load_duration_ns as f64 / 1e6;
    let p1_ms = st1.prompt_eval_duration_ns as f64 / 1e6;
    let p1_tps =
        st1.prompt_eval_count as f64 / (st1.prompt_eval_duration_ns as f64 / 1e9).max(1e-9);
    let g1_tps = st1.eval_count as f64 / (st1.eval_duration_ns as f64 / 1e9).max(1e-9);

    println!("\nTurn 1 (cold prefill):");
    println!("  load time:     {load_ms:.0} ms");
    println!(
        "  prefill:       {} tokens in {p1_ms:.1} ms ({p1_tps:.1} tok/s)",
        st1.prompt_eval_count
    );
    println!(
        "  generate:      {} tokens ({g1_tps:.1} tok/s)",
        st1.eval_count
    );

    // Turn 2: warm KV-cache prefix reuse
    history.push(ChatMessage {
        role: "assistant".into(),
        content: reply1,
    });
    history.push(ChatMessage {
        role: "user".into(),
        content: "Summarize that in one sentence.".into(),
    });
    let (_, mut rx2) = engine
        .chat_stream(model, history, params, Some(None))
        .await?;
    let (_, st2) = drain_silent(&mut rx2).await?;

    let new_p2 = st2.prompt_eval_count.saturating_sub(st2.kv_reused_tokens);
    let p2_ms = st2.prompt_eval_duration_ns as f64 / 1e6;
    let g2_tps = st2.eval_count as f64 / (st2.eval_duration_ns as f64 / 1e9).max(1e-9);

    println!("\nTurn 2 (warm KV-cache):");
    println!(
        "  kv reused:     {} / {} prompt tokens (prefilled only {new_p2} new)",
        st2.kv_reused_tokens, st2.prompt_eval_count
    );
    println!("  prefill time:  {p2_ms:.1} ms");
    println!(
        "  generate:      {} tokens ({g2_tps:.1} tok/s)",
        st2.eval_count
    );

    Ok(())
}
