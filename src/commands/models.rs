use std::io::{self, Write};
use std::path::PathBuf;

use tokio::sync::mpsc;

use super::human_bytes;
use crate::client::ApiClient;
use crate::config::Config;
use crate::engine::EngineManager;
use crate::error::{BluekeeError, Result};
use crate::model_store::{ModelSource, ModelStore, PullProgress, short_digest};

pub async fn list(store: &ModelStore) -> Result<()> {
            let models = store.list_models()?;
            if models.is_empty() {
                println!("No models found.");
                println!("  bluekee pull <model>              # pull from Ollama registry");
                println!("  bluekee import <name> <file.gguf> # register a local GGUF");
                println!("  bluekee create <name> -f Modelfile");
                return Ok(());
            }
            println!(
                "{:<32} {:<14} {:<10} {:<10} {:<12}",
                "NAME", "ID", "SIZE", "ARCH", "SOURCE"
            );
            for m in models {
                let src = match m.source {
                    ModelSource::Bluekee => "bluekee",
                    ModelSource::BluekeeLocal => "local",
                    ModelSource::ExternalOllama => "ollama",
                };
                println!(
                    "{:<32} {:<14} {:<10} {:<10} {:<12}",
                    m.name,
                    short_digest(&m.digest),
                    human_bytes(m.size),
                    m.architecture,
                    src
                );
            }
    Ok(())
}

pub fn show(
    store: &ModelStore,
    model: &str,
    modelfile: bool,
    system: bool,
    template: bool,
    parameters: bool,
    license: bool,
) -> Result<()> {
            let m = store.resolve(&model)?;
            if modelfile {
                println!("FROM {}", m.gguf_path.display());
                if let Some(sys) = &m.system {
                    println!("SYSTEM \"\"\"{sys}\"\"\"");
                }
                if let Some(serde_json::Value::Object(params)) = &m.parameters {
                    for (k, v) in params {
                        println!("PARAMETER {k} {v}");
                    }
                }
                return Ok(());
            }
            if system {
                println!("{}", m.system.unwrap_or_default());
                return Ok(());
            }
            if template {
                println!("{}", m.template.unwrap_or_default());
                return Ok(());
            }
            if parameters {
                if let Some(serde_json::Value::Object(params)) = &m.parameters {
                    for (k, v) in params {
                        println!("{k} {v}");
                    }
                }
                return Ok(());
            }
            if license {
                println!("{}", m.license.unwrap_or_default());
                return Ok(());
            }

            println!("Name:         {}", m.name);
            println!("ID:           {}", short_digest(&m.digest));
            println!("Size:         {}", human_bytes(m.size));
            println!("Architecture: {}", m.architecture);
            println!("Quantization: {}", m.quantization);
            if let Some(ctx) = m.context_length {
                println!("Context:      {ctx}");
            }
            if let Some(gn) = &m.general_name {
                println!("Model Name:   {gn}");
            }
            if let Some(parent) = &m.parent_model {
                println!("Parent:       {parent}");
            }
            println!("Path:         {}", m.gguf_path.display());
            println!("Source:       {:?}", m.source);
            if let Some(sys) = &m.system
                && !sys.is_empty()
            {
                println!("\nSystem:\n{sys}");
            }
            if let Some(serde_json::Value::Object(params)) = &m.parameters
                && !params.is_empty()
            {
                println!("\nParameters:");
                for (k, v) in params {
                    println!("  {k} {v}");
                }
            }
    Ok(())
}

pub fn create(store: &ModelStore, name: &str, file: &PathBuf) -> Result<()> {
            let text = std::fs::read_to_string(&file).map_err(|e| {
                BluekeeError::BadRequest(format!("cannot read Modelfile '{}': {e}", file.display()))
            })?;
            let base_dir = file.parent().filter(|p| !p.as_os_str().is_empty());
            let (m, warnings) = store.create_from_modelfile(&name, &text, base_dir)?;
            for w in warnings {
                eprintln!("warning: {w}");
            }
            println!(
                "Created '{}' ({}, {}, {})",
                m.name,
                m.architecture,
                m.quantization,
                human_bytes(m.size)
            );
    Ok(())
}

pub fn copy(store: &ModelStore, source: &str, destination: &str) -> Result<()> {
            let m = store.copy_model(&source, &destination)?;
            println!("Copied '{source}' to '{}'", m.name);
    Ok(())
}

pub fn import(
    store: &ModelStore,
    name: &str,
    path: &PathBuf,
    copy: bool,
    system: Option<String>,
    template: Option<String>,
) -> Result<()> {
            let m = store.import_gguf(&name, &path, copy, system, template)?;
            println!(
                "Imported '{}' ({}, {}, {})",
                m.name,
                m.architecture,
                m.quantization,
                human_bytes(m.size)
            );
    Ok(())
}

pub async fn embed(engine: &EngineManager, model: &str, text: Vec<String>) -> Result<()> {
            let input = text.join(" ");
            if input.trim().is_empty() {
                return Err(BluekeeError::BadRequest("provide text to embed".into()));
            }
            let (_, mut vecs, tokens, elapsed_ns) =
                engine.embed(&model, vec![input], Some(None)).await?;
            let v = vecs.pop().unwrap_or_default();
            let json = serde_json::to_string(&serde_json::json!({
                "model": model,
                "dimensions": v.len(),
                "tokens": tokens,
                "duration_ms": elapsed_ns as f64 / 1e6,
                "embedding": v,
            }))?;
            if let Err(e) = writeln!(io::stdout(), "{json}")
                && e.kind() != io::ErrorKind::BrokenPipe
            {
                return Err(e.into());
            }
    Ok(())
}

pub async fn ps(config: &Config) -> Result<()> {
            let client = ApiClient::new(config.base_url());
            if !client.is_server_up().await {
                println!(
                    "No bluekee server is running at {} (start with `bluekee serve`).",
                    config.base_url()
                );
                return Ok(());
            }
            let models = client.ps().await?;
            if models.is_empty() {
                println!("No models currently loaded.");
                return Ok(());
            }
            println!(
                "{:<28} {:<14} {:<10} {:<8} {:<24} {}",
                "NAME", "ID", "SIZE", "CTX", "MODE", "EXPIRES AT"
            );
            for m in models {
                let mode = if m.mode.is_empty() { "full-ram" } else { m.mode.as_str() };
                println!(
                    "{:<28} {:<14} {:<10} {:<8} {:<24} {}",
                    m.name,
                    short_digest(&m.digest),
                    human_bytes(m.size),
                    m.context_length,
                    mode,
                    m.expires_at
                );
            }
    Ok(())
}

pub async fn stop(config: &Config, model: &str) -> Result<()> {
            let client = ApiClient::new(config.base_url());
            if !client.is_server_up().await {
                println!("No bluekee server is running at {}.", config.base_url());
                return Ok(());
            }
            client.stop(&model).await?;
            println!("Stopped '{model}'");
    Ok(())
}

pub async fn pull_with_progress(store: &ModelStore, model: &str) -> Result<()> {
    let (tx, mut rx) = mpsc::channel::<PullProgress>(64);
    let printer = tokio::spawn(async move {
        let mut last_status = String::new();
        let mut on_progress_line = false;
        while let Some(ev) = rx.recv().await {
            if let (Some(done), Some(total)) = (ev.completed, ev.total)
                && total > 0
            {
                let pct = (done as f64 / total as f64 * 100.0).min(100.0);
                eprint!(
                    "\r{:<28} {:>5.1}%  {} / {}   ",
                    ev.status,
                    pct,
                    human_bytes(done),
                    human_bytes(total)
                );
                let _ = io::stderr().flush();
                on_progress_line = true;
                last_status = ev.status;
                if done >= total {
                    eprintln!();
                    on_progress_line = false;
                }
            } else if ev.status != last_status {
                if on_progress_line {
                    eprintln!();
                    on_progress_line = false;
                }
                eprintln!("{}", ev.status);
                last_status = ev.status;
            }
        }
        if on_progress_line {
            eprintln!();
        }
    });

    let res = store.pull(model, Some(tx)).await;
    let _ = printer.await;
    let pulled = res?;
    println!("Pulled '{}' ({})", pulled.name, human_bytes(pulled.size));
    Ok(())
}
