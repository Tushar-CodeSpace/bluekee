use std::io::{self, IsTerminal, Read, Write};
use std::path::Path;

use tokio::sync::mpsc;

use super::models::pull_with_progress;
use super::repl::run_repl;
use crate::client::ApiClient;
use crate::config::{Config, parse_keep_alive};
use crate::engine::{EngineManager, GenerationEvent, GenerationParams, GenerationStats};
use crate::error::{BluekeeError, Result};
use crate::model_store::ModelStore;
use crate::structured::{extract_thinking, json_format_instruction};
use crate::tokenizer::ChatMessage;

#[allow(clippy::too_many_arguments)]
pub async fn execute(
    store: &ModelStore,
    engine: &EngineManager,
    config: &Config,
    model: String,
    prompt: Vec<String>,
    system: Option<String>,
    format: Option<String>,
    keepalive: Option<String>,
    temperature: Option<f64>,
    max_tokens: Option<usize>,
    ctx: Option<usize>,
    raw: bool,
    think: bool,
    local: bool,
    verbose: bool,
) -> Result<()> {
            if !Path::new(&model).is_file() && store.resolve(&model).is_err() {
                eprintln!("Model '{model}' not found locally; pulling from registry...");
                pull_with_progress(&store, &model).await?;
            }

            let ka_opt = match keepalive {
                Some(ref s) => Some(parse_keep_alive(s).map_err(BluekeeError::BadRequest)?),
                None => Some(None),
            };

            let client = ApiClient::new(config.base_url());
            let use_server = !local && client.is_server_up().await;

            // Collect prompt from CLI args and/or piped stdin.
            let mut joined_prompt = prompt.join(" ");
            if !io::stdin().is_terminal() {
                let mut piped = String::new();
                io::stdin().read_to_string(&mut piped)?;
                let piped = piped.trim();
                if !piped.is_empty() {
                    if joined_prompt.is_empty() {
                        joined_prompt = piped.to_string();
                    } else {
                        joined_prompt = format!("{joined_prompt}\n\n{piped}");
                    }
                }
            }

            let format_val = format.map(serde_json::Value::String);
            let effective_sys = match (system, json_format_instruction(format_val.as_ref())) {
                (Some(s), Some(j)) => Some(format!("{s}\n\n{j}")),
                (Some(s), None) => Some(s),
                (None, Some(j)) => Some(j),
                (None, None) => None,
            };

            if !joined_prompt.is_empty() {
                if use_server {
                    if raw {
                        client
                            .stream_generate(
                                &model,
                                &joined_prompt,
                                effective_sys.as_deref(),
                                temperature,
                                max_tokens,
                                ctx,
                            )
                            .await?;
                    } else {
                        let mut msgs = Vec::new();
                        if let Some(sys) = &effective_sys {
                            msgs.push(ChatMessage {
                                role: "system".into(),
                                content: sys.clone(),
                            });
                        }
                        msgs.push(ChatMessage {
                            role: "user".into(),
                            content: joined_prompt,
                        });
                        client
                            .stream_chat(&model, &msgs, temperature, max_tokens, ctx)
                            .await?;
                    }
                } else {
                    let params = GenerationParams {
                        temperature,
                        num_predict: max_tokens,
                        num_ctx: ctx,
                        system: effective_sys,
                        ..Default::default()
                    };
                    let (text, stats) = if raw {
                        let (_, mut rx) = engine
                            .generate_stream(&model, joined_prompt, params, ka_opt)
                            .await?;
                        if think {
                            drain_silent_opt(&mut rx).await?
                        } else {
                            drain_stream_to_stdout(&mut rx).await?
                        }
                    } else {
                        let msgs = vec![ChatMessage {
                            role: "user".into(),
                            content: joined_prompt,
                        }];
                        let (_, mut rx) = engine
                            .chat_stream(&model, msgs, params, ka_opt)
                            .await?;
                        if think {
                            drain_silent_opt(&mut rx).await?
                        } else {
                            drain_stream_to_stdout(&mut rx).await?
                        }
                    };
                    if think {
                        let (th, ans) = extract_thinking(&text);
                        if let Some(t) = th {
                            eprintln!("[thinking]\n{t}\n[/thinking]");
                        }
                        println!("{ans}");
                    }
                    if verbose
                        && let Some(st) = stats
                    {
                        print_stats(&st);
                    }
                }
                return Ok(());
            }

            // Interactive chat REPL
            run_repl(
                &model,
                effective_sys,
                temperature,
                max_tokens,
                ctx,
                verbose,
                if use_server { Some(client) } else { None },
                engine.clone(),
            )
            .await?;
    Ok(())
}

pub async fn drain_stream_to_stdout(
    rx: &mut mpsc::Receiver<GenerationEvent>,
) -> Result<(String, Option<GenerationStats>)> {
    let mut full = String::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Token(tok) => {
                print!("{tok}");
                let _ = io::stdout().flush();
                full.push_str(&tok);
            }
            GenerationEvent::Done(stats) => {
                println!();
                return Ok((full, Some(stats)));
            }
            GenerationEvent::Error(e) => {
                println!();
                return Err(BluekeeError::Inference(e));
            }
        }
    }
    println!();
    Ok((full, None))
}

pub async fn drain_silent_opt(
    rx: &mut mpsc::Receiver<GenerationEvent>,
) -> Result<(String, Option<GenerationStats>)> {
    let mut full = String::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Token(tok) => full.push_str(&tok),
            GenerationEvent::Done(stats) => return Ok((full, Some(stats))),
            GenerationEvent::Error(e) => return Err(BluekeeError::Inference(e)),
        }
    }
    Ok((full, None))
}

pub async fn drain_silent(
    rx: &mut mpsc::Receiver<GenerationEvent>,
) -> Result<(String, GenerationStats)> {
    let (full, st) = drain_silent_opt(rx).await?;
    let stats = st.ok_or_else(|| {
        BluekeeError::Inference("benchmark generation ended without stats".into())
    })?;
    Ok((full, stats))
}

pub fn print_stats(st: &GenerationStats) {
    let load_ms = st.load_duration_ns as f64 / 1e6;
    let prompt_s = st.prompt_eval_duration_ns as f64 / 1e9;
    let eval_s = st.eval_duration_ns as f64 / 1e9;
    let new_prompt = st.prompt_eval_count.saturating_sub(st.kv_reused_tokens);
    let prefill_tps = if prompt_s > 0.0 && new_prompt > 0 {
        new_prompt as f64 / prompt_s
    } else {
        0.0
    };
    let gen_tps = if eval_s > 0.0 {
        st.eval_count as f64 / eval_s
    } else {
        0.0
    };
    eprintln!(
        "[load: {load_ms:.0}ms | prefill: {new_prompt} tok @ {prefill_tps:.1} tok/s (kv reused: {}) | gen: {} tok @ {gen_tps:.1} tok/s]",
        st.kv_reused_tokens, st.eval_count
    );
}
