use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "bluekee",
    version,
    about = "Pure-Rust local LLM runtime and Ollama replacement powered by Candle"
)]
pub struct Cli {
    /// Override server host:port (defaults to BLUEKEE_HOST / OLLAMA_HOST / 127.0.0.1:11434)
    #[arg(long, global = true)]
    pub host: Option<String>,

    /// Number of CPU inference threads (defaults to physical core count / BLUEKEE_THREADS)
    #[arg(long, global = true)]
    pub threads: Option<usize>,

    /// Prompt prefill chunk size in tokens (defaults to 128 / BLUEKEE_PREFILL_CHUNK)
    #[arg(long, global = true)]
    pub prefill_chunk: Option<usize>,

    /// Force layer-by-layer disk streaming (AirLLM-style; never loads full model into RAM)
    #[arg(long, global = true)]
    pub streaming: bool,

    /// Number of transformer layers to keep cached in RAM in streaming mode
    #[arg(long, global = true)]
    pub streaming_layers: Option<usize>,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Start the Ollama- and OpenAI-compatible HTTP API server
    Serve {
        /// Address to bind to (overrides --host)
        #[arg(long)]
        bind: Option<String>,
    },

    /// Run a model (one-shot prompt, piped stdin, or interactive streaming chat)
    Run {
        /// Model name (e.g. qwen2.5:0.5b) or direct path to a .gguf file
        model: String,
        /// Optional prompt for one-shot generation; omit for interactive chat (or pipe stdin)
        prompt: Vec<String>,
        /// Optional system prompt override
        #[arg(long, short)]
        system: Option<String>,
        /// Output format (e.g. `json`)
        #[arg(long)]
        format: Option<String>,
        /// Keep model loaded for this duration (e.g. 5m, 0, -1)
        #[arg(long)]
        keepalive: Option<String>,
        /// Sampling temperature (0 = greedy)
        #[arg(long)]
        temperature: Option<f64>,
        /// Maximum tokens to generate
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Context window size override
        #[arg(long)]
        ctx: Option<usize>,
        /// Raw completion mode (skip chat template)
        #[arg(long)]
        raw: bool,
        /// Separate `<think>...</think>` blocks if present
        #[arg(long)]
        think: bool,
        /// Force in-process execution even if a server is running
        #[arg(long)]
        local: bool,
        /// Print timing, tokens/sec, and KV-cache reuse stats after generation
        #[arg(long, short)]
        verbose: bool,
    },

    /// Benchmark cold load, prefill tok/s, decode tok/s, and KV-cache reuse on this CPU
    Bench {
        /// Model name or direct path to a .gguf file
        model: String,
        /// Tokens to generate per pass
        #[arg(long, default_value_t = 64)]
        tokens: usize,
        /// Context window size override
        #[arg(long)]
        ctx: Option<usize>,
    },

    /// Inspect CPU, RAM, swap, and check which installed models fit in full RAM vs streaming
    Doctor,

    /// Create a custom model from an Ollama Modelfile
    Create {
        /// Name (and optional :tag) for the new model
        name: String,
        /// Path to the Modelfile (defaults to ./Modelfile)
        #[arg(short = 'f', long = "file", default_value = "Modelfile")]
        file: PathBuf,
    },

    /// Copy/alias an existing model to a new name (zero weight duplication)
    Cp {
        source: String,
        destination: String,
    },

    /// Pull a model from the Ollama registry (registry.ollama.ai)
    Pull {
        /// Model reference, e.g. llama3.2:1b or qwen2.5:0.5b
        model: String,
    },

    /// Push a model to a remote registry (requires auth; currently unimplemented)
    Push {
        model: String,
    },

    /// Generate an embedding vector for text using a model's quantized token embeddings
    Embed {
        model: String,
        text: Vec<String>,
    },

    /// List installed models (including reused local Ollama models)
    #[command(visible_alias = "ls")]
    List,

    /// Show metadata and details for a model
    Show {
        model: String,
        /// Show Modelfile contents
        #[arg(long)]
        modelfile: bool,
        /// Show system prompt
        #[arg(long)]
        system: bool,
        /// Show template
        #[arg(long)]
        template: bool,
        /// Show parameters
        #[arg(long)]
        parameters: bool,
        /// Show license
        #[arg(long)]
        license: bool,
    },

    /// Remove a model from bluekee's local store
    #[command(visible_alias = "delete")]
    Rm {
        model: String,
    },

    /// List models currently loaded in the running server
    Ps,

    /// Unload a running model from the server
    Stop {
        model: String,
    },

    /// Import/register a local GGUF file into bluekee's model store
    Import {
        /// Name (and optional :tag) to register the model under
        name: String,
        /// Path to the .gguf file
        path: PathBuf,
        /// Copy the GGUF file into bluekee's blob store instead of referencing it in place
        #[arg(long)]
        copy: bool,
        /// Default system prompt
        #[arg(long)]
        system: Option<String>,
        /// Optional chat template override
        #[arg(long)]
        template: Option<String>,
    },
}
