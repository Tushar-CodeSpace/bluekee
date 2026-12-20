# Architecture

`bluekee` is structured as a modular, pure-Rust local LLM runtime built on Candle (`candle-core`, `candle-nn`, `candle-transformers` 0.11.1) and Axum 0.8.

## Request & Inference Flow

```mermaid
flowchart LR
    CLI["CLI (cli.rs / commands/)"] --> Store["ModelStore (model_store/)"]
    CLI --> Client["ApiClient (client.rs)"]
    HTTP["HTTP API (api/ollama + api/openai)"] --> Engine["EngineManager (engine/)"]
    Client --> HTTP
    CLI --> Engine
    Engine --> Memory["Memory Planner (memory.rs)"]
    Memory -->|"fits RAM"| Full["FullRam / quant-embd\n(qwen2, llama, qwen3,\nqwen3moe, phi3, gemma3)"]
    Memory -->|"exceeds RAM / --streaming"| Stream["StreamingModel\n(LRU layer cache + prefetch)"]
    Engine --> Tok["GgufTokenizer (tokenizer/)"]
    Engine --> Struct["Structured Helpers\n(structured.rs)"]
    Full --> Store
    Stream --> Store
```

## Module Map

| Module | Responsibility |
| --- | --- |
| [src/main.rs](../src/main.rs) | Entrypoint, `tracing` setup (writes logs to `stderr`), early thread-pool env config, CLI dispatch |
| [src/cli.rs](../src/cli.rs) | `clap` CLI definition for all commands and global flags (`--host`, `--threads`, `--prefill-chunk`, `--streaming`, `--streaming-layers`) |
| [src/client.rs](../src/client.rs) | Lightweight HTTP client used by `run`, `ps`, and `stop` when a `bluekee serve` daemon is running |
| [src/config.rs](../src/config.rs) | Environment/CLI configuration, host normalization, `keep_alive` parsing, physical-core detection, `MALLOC_ARENA_MAX=2` default, external Ollama store discovery |
| [src/error.rs](../src/error.rs) | Unified `BluekeeError` mapped to HTTP status codes via `IntoResponse` |
| [src/memory.rs](../src/memory.rs) | Live `/proc/meminfo` probe, GGUF KV-cache byte estimation, default `ctx` clamping (`2048` on ≤12 GB RAM / `4096` otherwise), and `plan_model_load()` (`FullRam` vs `quant-embd` resident vs `Streaming`) |
| [src/modelfile.rs](../src/modelfile.rs) | Ollama Modelfile parser (`FROM`, `SYSTEM`, `TEMPLATE`, `PARAMETER`, `MESSAGE`, `LICENSE`) |
| [src/structured.rs](../src/structured.rs) | `<think>...</think>` extraction, JSON/schema format instructions, `sanitize_json_output()`, and `<tool_call>` prompt/parser helpers |
| [src/model_store/](../src/model_store/mod.rs) | `mod.rs` (store scan/resolve/GC), `model_ref.rs` (ref parser), `manifest.rs` (types & GGUF header inspection), `registry.rs` (`registry.ollama.ai` pull/resume/SHA-256), `local_ops.rs` (import/copy/create/delete/blob upload) |
| [src/tokenizer/](../src/tokenizer/mod.rs) | `mod.rs` (`GgufTokenizer` built directly from GGUF metadata, SentencePiece & GPT-2 BPE), `bpe.rs` (pre-tokenizer, byte maps, `IncrementalDecoder`), `chat_template.rs` (template detection, formatting, continuation) |
| [src/engine/](../src/engine/mod.rs) | `mod.rs` (`EngineManager`, LRU eviction, keep-alive reaper, `embed`, `tokenize`, `detokenize`), `backend.rs` (Candle architecture dispatch), `loaded.rs` (`LoadedModel`, chunked prefill, `ChatKvState`, lazy quantized embeddings), `streaming.rs` (`StreamingModel` layer-by-layer disk loader, `Arc<QTensor>` tied embeddings, `quant-embd` resident mode + scoped prefetch), `sampling.rs` (`LogitsProcessor`, stop-prefix lookahead) |
| [src/api/mod.rs](../src/api/mod.rs) | Axum router, CORS, `default_json_content_type` middleware (headerless `curl -d` compatibility), graceful shutdown, polymorphic `keep_alive` JSON parser |
| [src/api/ollama/](../src/api/ollama/mod.rs) | `mod.rs`, `models.rs`, `generate.rs`, `chat.rs`, `embed.rs` |
| [src/api/openai/](../src/api/openai/mod.rs) | `mod.rs`, `chat.rs`, `completions.rs` |
| [src/commands/](../src/commands/mod.rs) | `mod.rs`, `models.rs`, `run.rs`, `repl.rs`, `bench.rs`, `doctor.rs` |

## Key Design Decisions

1. **Zero C++/CMake build dependencies**: Uses Candle directly plus a pure-Rust GGUF tokenizer, so `cargo build --release` works with just `rustc`, `cargo`, and `gcc`.
2. **Exact-prefix & chat KV-cache continuation (`ChatKvState`)**:
   - Re-encoding an assistant's text reply across turns can shift BPE token boundaries and miss exact token-prefix checks.
   - `LoadedModel` tracks the exact prior chat `(system, messages)` alongside `kv_tokens` and appends only the turn-close token + newly added user message tokens.
3. **Zero-lag stop-string streaming**:
   - `longest_stop_prefix_suffix()` holds back only trailing bytes that actually match a prefix of a stop string, streaming normal tokens immediately.
   - Any remaining buffered bytes are always flushed on EOS stop.
4. **Resident `quant-embd` & Layer-by-Layer Streaming (`StreamingModel`)**:
   - Pins only the quantized `token_embd.weight` table (`QTensor::embedding`), final `RMSNorm`, and output `QMatMul`, sharing a single `Arc<QTensor>` when embeddings are tied.
   - Default resident mode for `qwen2` and `llama` families when fitting in RAM: pins all layers and skips LRU bookkeeping (`is_fully_cached()`), cutting cold load time **~6×** on `qwen2.5:3b` and cutting `qwen2.5:0.5b` RSS **2×**.
   - In streaming mode, loads `blk.0..blk.N-1` on demand into a bounded LRU cache while keeping per-layer KV caches separate, overlapping layer `i + 1` reads on a scoped prefetch thread (`std::thread::scope`) with CPU compute on layer `i`.
5. **Read-only Ollama store compatibility**:
   - Automatically discovers `$OLLAMA_MODELS`, `~/.ollama/models`, `~/snap/ollama/common/.ollama/models`, and `/usr/share/ollama/.ollama/models`.
   - Reuses manifests and blobs without duplication and refuses to delete models owned by external Ollama stores.
6. **Clean stdout/stderr separation**:
   - All `tracing` logs go to `stderr` so piped CLI commands (`embed`, `show`, `run`) emit clean data on `stdout`.

## Storage Layout

```text
~/.bluekee/models/   # override with BLUEKEE_MODELS
├── blobs/
│   └── sha256-<hex>           # identical naming to Ollama
├── manifests/
│   └── registry.ollama.ai/library/<model>/<tag>
└── local/
    └── library/<name>/<tag>.json   # imported / created / copied models
```
