use super::human_bytes;
use super::line_editor::{LineEditor, ReadOutcome};
use super::run::{drain_stream_to_stdout, print_stats};
use crate::client::ApiClient;
use crate::engine::{EngineManager, GenerationParams};
use crate::error::Result;
use crate::tokenizer::ChatMessage;

#[allow(clippy::too_many_arguments)]
pub async fn run_repl(
    model: &str,
    mut system: Option<String>,
    mut temperature: Option<f64>,
    mut max_tokens: Option<usize>,
    mut ctx: Option<usize>,
    verbose: bool,
    client: Option<ApiClient>,
    engine: EngineManager,
) -> Result<()> {
    if client.is_none() {
        eprintln!("Loading {model}...");
        let (_, info) = engine.get_or_load(model, Some(None)).await?;
        eprintln!("Ready ({}, {})", info.architecture, info.quantization);
    } else {
        println!("Connected to bluekee server for '{model}'.");
    }
    println!("Type /bye to exit, /help for commands. Use ↑/↓ for prompt history.\n");

    let mut history: Vec<ChatMessage> = Vec::new();
    let mut editor = LineEditor::new(LineEditor::default_history_path());

    loop {
        let line = match editor.read_line(">>> ")? {
            ReadOutcome::Line(s) => s,
            ReadOutcome::Interrupted => continue,
            ReadOutcome::Eof => {
                println!();
                break;
            }
        };
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        editor.push_history(input);

        match input {
            "/bye" | "/exit" | "/quit" => break,
            "/clear" => {
                history.clear();
                println!("Context cleared.");
                continue;
            }
            "/help" => {
                println!("Commands:");
                println!("  /bye, /exit, /quit             Exit chat");
                println!("  /clear                         Reset conversation history");
                println!("  /system <text>                 Set system prompt");
                println!(
                    "  /set parameter <k> <v>         Set temperature, num_predict, or num_ctx"
                );
                println!("  /show info|system|parameters|template|license");
                println!("  /help                          Show this help");
                println!(
                    "Keys: ↑/↓ history, ←/→ move, Home/End, Ctrl-W delete word, Ctrl-C clear line, Ctrl-D exit"
                );
                continue;
            }
            _ if input.starts_with("/system ") => {
                let s = input.trim_start_matches("/system ").trim().to_string();
                system = if s.is_empty() { None } else { Some(s) };
                println!("System prompt updated.");
                continue;
            }
            _ if input.starts_with("/set parameter ") => {
                let rest = input.trim_start_matches("/set parameter ").trim();
                let mut parts = rest.split_whitespace();
                match (parts.next(), parts.next()) {
                    (Some("temperature"), Some(v)) => {
                        temperature = v.parse().ok();
                        println!("temperature = {temperature:?}");
                    }
                    (Some("num_predict"), Some(v)) => {
                        max_tokens = v.parse().ok();
                        println!("num_predict = {max_tokens:?}");
                    }
                    (Some("num_ctx"), Some(v)) => {
                        ctx = v.parse().ok();
                        println!("num_ctx = {ctx:?}");
                    }
                    _ => println!("Usage: /set parameter temperature|num_predict|num_ctx <value>"),
                }
                continue;
            }
            _ if input.starts_with("/show ") => {
                let what = input.trim_start_matches("/show ").trim();
                if let Ok(info) = engine.store().resolve(model) {
                    match what {
                        "info" => {
                            println!(
                                "  arch: {} | quant: {} | size: {} | ctx: {:?}",
                                info.architecture,
                                info.quantization,
                                human_bytes(info.size),
                                info.context_length
                            );
                        }
                        "system" => {
                            println!("{}", system.clone().or(info.system).unwrap_or_default())
                        }
                        "parameters" => println!(
                            "{}",
                            info.parameters.map(|p| p.to_string()).unwrap_or_default()
                        ),
                        "template" => println!("{}", info.template.unwrap_or_default()),
                        "license" => println!("{}", info.license.unwrap_or_default()),
                        _ => println!("Unknown /show target '{what}'"),
                    }
                }
                continue;
            }
            _ => {}
        }

        history.push(ChatMessage {
            role: "user".into(),
            content: input.to_string(),
        });

        let reply = if let Some(ref c) = client {
            let mut msgs = Vec::with_capacity(history.len() + 1);
            if let Some(ref sys) = system {
                msgs.push(ChatMessage {
                    role: "system".into(),
                    content: sys.clone(),
                });
            }
            msgs.extend(history.iter().cloned());
            c.stream_chat(model, &msgs, temperature, max_tokens, ctx)
                .await?
        } else {
            let params = GenerationParams {
                temperature,
                num_predict: max_tokens,
                num_ctx: ctx,
                system: system.clone(),
                ..Default::default()
            };
            let (_, mut rx) = engine
                .chat_stream(model, history.clone(), params, Some(None))
                .await?;
            let (text, stats) = drain_stream_to_stdout(&mut rx).await?;
            if verbose && let Some(st) = stats {
                print_stats(&st);
            }
            text
        };

        history.push(ChatMessage {
            role: "assistant".into(),
            content: reply,
        });
    }

    Ok(())
}
