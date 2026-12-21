mod api;
mod cli;
mod client;
mod commands;
mod config;
mod engine;
mod error;
mod memory;
mod model_store;
mod modelfile;
mod structured;
mod tokenizer;

use clap::Parser;
use tracing_subscriber::EnvFilter;

use crate::cli::{Cli, Command};
use crate::config::Config;
use crate::engine::EngineManager;
use crate::error::{BluekeeError, Result};
use crate::model_store::ModelStore;

fn main() {
    // Must execute before Tokio/tracing/Rayon spawn any worker threads.
    config::apply_early_allocator_tuning();

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("bluekee=info,warn")),
        )
        .with_target(false)
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let config = Config::from_env()
        .with_host(cli.host)
        .with_threads(cli.threads)
        .with_prefill_chunk(cli.prefill_chunk)
        .with_streaming(cli.streaming, cli.streaming_layers);
    // Must run before Candle/Rayon initializes its global thread pool.
    config::apply_thread_env(config.threads);

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to initialize tokio runtime");
    if let Err(err) = rt.block_on(dispatch(cli.command, config)) {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}

async fn dispatch(command: Command, config: Config) -> Result<()> {
    let store = ModelStore::new(config.clone());
    let engine = EngineManager::new(store.clone());

    match command {
        Command::Serve { bind } => {
            let bind_addr = bind
                .map(|b| config::resolve_host(Some(b)))
                .unwrap_or_else(|| config.host.clone());
            api::serve(engine, &bind_addr).await?;
        }
        Command::List => commands::models::list(&store).await?,
        Command::Show {
            model,
            modelfile,
            system,
            template,
            parameters,
            license,
        } => commands::models::show(
            &store, &model, modelfile, system, template, parameters, license,
        )?,
        Command::Create { name, file } => commands::models::create(&store, &name, &file)?,
        Command::Cp {
            source,
            destination,
        } => commands::models::copy(&store, &source, &destination)?,
        Command::Import {
            name,
            path,
            copy,
            system,
            template,
        } => commands::models::import(&store, &name, &path, copy, system, template)?,
        Command::Rm { model } => {
            store.delete(&model)?;
            println!("Deleted '{model}'");
        }
        Command::Pull { model } => commands::models::pull_with_progress(&store, &model).await?,
        Command::Push { model } => {
            return Err(BluekeeError::Unsupported(format!(
                "cannot push '{model}': remote registry push requires Ollama authentication and is not yet implemented"
            )));
        }
        Command::Embed { model, text } => commands::models::embed(&engine, &model, text).await?,
        Command::Ps => commands::models::ps(&config).await?,
        Command::Stop { model } => commands::models::stop(&config, &model).await?,
        Command::Run {
            model,
            prompt,
            system,
            format,
            keepalive,
            temperature,
            max_tokens,
            ctx,
            raw,
            think,
            local,
            verbose,
        } => {
            commands::run::execute(
                &store,
                &engine,
                &config,
                model,
                prompt,
                system,
                format,
                keepalive,
                temperature,
                max_tokens,
                ctx,
                raw,
                think,
                local,
                verbose,
            )
            .await?;
        }
        Command::Bench { model, tokens, ctx } => {
            commands::bench::run_bench(&engine, &config, &model, tokens, ctx).await?;
        }
        Command::Doctor => commands::doctor::execute(&store, &config)?,
    }

    Ok(())
}
