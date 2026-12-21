# Features & Complete CLI Reference

## Full Feature Overview

### 1. Pure-Rust GGUF Inference Engine
- Powered by Candle (`candle-core`, `candle-nn`, `candle-transformers` 0.11.1) — zero C++/CMake build dependencies.
- Automatic architecture dispatch from GGUF `general.architecture`:
  - `llama` (plus `mistral`, `smollm`, `smollm2`, `tinyllama`)
  - `qwen2`
  - `qwen3`
  - `qwen3moe` (`GGUFQWenMoE` sparse Mixture-of-Experts)
  - `phi3`
  - `gemma`, `gemma2`, `gemma3`
- Pure-Rust GGUF tokenizer built straight from GGUF metadata (no external `tokenizer.json` needed):
  - SentencePiece (`llama` model with `▁` prefix, score-ranked merges, `<0xXX>` byte fallback)
  - GPT-2 / Llama-3 / Qwen byte-level BPE with zero-allocation scratch buffers in merge loops
  - Automatic chat template detection (`ChatML`, `Llama 3`, `Gemma`, `Phi-3`, `Mistral`, `Plain`)
  - UTF-8-safe streaming (`IncrementalDecoder`) and zero-lag stop-prefix lookahead buffering

### 2. CPU-First & Big-Model Features
- **Resident `quant-embd` Mode**: Default for `qwen2`, `qwen3`, and `llama` models that fit in RAM — shares a single `Arc<QTensor>` for tied embeddings, skips LRU overhead when all layers are pinned, clamps default `ctx` (`2048` on ≤12 GB RAM / `4096` otherwise), accounts for Candle's lazy `repacked_qs` overhead (~1.9×), tunes glibc arenas early via `mallopt(M_ARENA_MAX, 2)`, and calls `malloc_trim(0)` on unload/eviction.
- **Native SIMD**: `.cargo/config.toml` builds with `-C target-cpu=native` + fat LTO (`codegen-units = 1`, `panic = "abort"`).
- **Physical-Core Auto-Tuning**: Sets `RAYON_NUM_THREADS` and `CANDLE_NUM_THREADS` to physical CPU cores to prevent SMT thrashing.
- **Multi-Turn KV-Cache Continuation (`ChatKvState`)**: Appends only new user turn tokens on follow-up turns (6× faster Turn 2 prefill on `qwen2.5:0.5b`).
- **Chunked Prefill**: Splits long prompts into cache-friendly chunks (default `128` tokens) to keep peak attention RAM low.
- **Live Memory Planner (`bluekee doctor`)**: Reads `/proc/meminfo` and GGUF metadata to compute safe `num_ctx` and `prefill_chunk` sizes while reserving 768 MB for the OS.
- **Layer-by-Layer Disk Streaming (`--streaming`)**: AirLLM-style engine (`llama` family & `qwen2`) that pins only quantized embeddings/norm/head and streams transformer blocks on demand into a bounded LRU cache with scoped background prefetch.
- **Low-RAM LRU Eviction**: Defaults to `BLUEKEE_MAX_LOADED=1` so switching models won't swap.
- **Lazy Quantized Embeddings**: Keeps `token_embd.weight` quantized in RAM (`QTensor::embedding`), consuming 0 extra RAM until embeddings are requested.

### 3. Model Management & Compatibility
- **Ollama Registry Pull**: Resumable `Range` downloads, SHA-256 verification, and hardlink reuse of existing Ollama blobs.
- **Read-Only External Ollama Reuse**: Automatically discovers and serves models already pulled by Ollama.
- **Modelfile Support**: `FROM`, `SYSTEM`, `TEMPLATE`, `PARAMETER`, `MESSAGE`, `LICENSE` (with `ADAPTER` warning).
- **Local GGUF Import & Zero-Copy Aliasing**: `bluekee import` (reference in place or `--copy`) and `bluekee cp` (alias manifest without duplicating weights).
- **Ollama & OpenAI HTTP APIs**: Full drop-in `/api/*` and `/v1/*` endpoints (including headerless `curl -d` compatibility), JSON mode with `sanitize_json_output()` cleanup on non-streaming responses, `<think>...</think>` separation, tool-call extraction, and `tokenize`/`detokenize`.
- **Live-Tested Model Families**: End-to-end verified on `qwen2.5:0.5b`, `qwen2.5-coder:1.5b`, `qwen2.5:3b`, `qwen3:0.6b` (including streaming `<think>` & `quant-embd`/streaming QK-Norm), `llama3.2:1b`, and `gemma3:1b` (`phi3` and `qwen3moe` dispatch cleanly; more live GGUF tests planned).
- **Clean Piping**: All logs route to `stderr`, keeping piped `stdout` clean and handling broken pipes gracefully.

---

## Global Flags

| Flag | Env Var | Default | Description |
| --- | --- | --- | --- |
| `--host <HOST>` | `BLUEKEE_HOST` / `OLLAMA_HOST` | `127.0.0.1:11434` | Server bind address or target URL |
| `--threads <N>` | `BLUEKEE_THREADS` | physical cores | CPU inference threads |
| `--prefill-chunk <N>` | `BLUEKEE_PREFILL_CHUNK` | `128` | Prompt prefill chunk size in tokens |
| `--streaming` | `BLUEKEE_STREAMING` | `false` | Force layer-by-layer disk streaming |
| `--streaming-layers <N>` | `BLUEKEE_STREAMING_LAYERS` | auto | Cached transformer layers in streaming mode |

---

## Commands

### `bluekee serve [--bind <ADDR>]`
Start the Ollama- and OpenAI-compatible HTTP server with CORS and graceful `SIGINT`/`SIGTERM` shutdown.

### `bluekee run <model> [prompt...]`
Run a model (auto-pulls from `registry.ollama.ai` if missing locally; also accepts direct `.gguf` file paths). Connects to a running `bluekee serve` daemon automatically, or runs in-process if none is listening.

Flags:
- `-s, --system <TEXT>` — System prompt override
- `--format json` — Guide output as valid JSON
- `--keepalive <DUR>` — Keep-alive duration (`5m`, `0`, `-1`)
- `--temperature <FLOAT>` — Sampling temperature (`0` = greedy)
- `--max-tokens <N>` — Maximum generated tokens
- `--ctx <N>` — Context window override
- `--raw` — Skip chat template formatting
- `--think` — Separate `<think>...</think>` blocks onto `stderr`
- `--local` — Force in-process execution even if a server is running
- `-v, --verbose` — Print load time, prefill tok/s, reused KV tokens, and decode tok/s

Supports **piped stdin**:
```bash
echo "Explain this error: E0382" | bluekee run qwen2.5:0.5b
```

**Interactive REPL commands** (when no prompt is passed):
- `/bye`, `/exit`, `/quit` — Exit chat
- `/clear` — Reset conversation history
- `/system <text>` — Update system prompt
- `/set parameter temperature|num_predict|num_ctx <val>` — Live-tune sampling/context
- `/show info|system|parameters|template|license` — Inspect current model metadata
- `/help` — List REPL commands

### `bluekee doctor`
Inspect CPU physical/logical cores, RAM/swap, safe model RAM cap, and per-model Full-RAM vs Streaming load plans with `EST RAM`.

### `bluekee bench <model> [--tokens <N>] [--ctx <N>]`
Run a standardized two-turn CPU benchmark measuring cold load, Turn 1 prefill/decode tok/s, and Turn 2 warm KV-cache reuse.

### `bluekee pull <model>`
Pull a model manifest and blobs from `registry.ollama.ai` with streaming progress, resume, and SHA-256 verification.

### `bluekee list` (alias: `ls`)
List all models in Bluekee's store and discovered external Ollama stores.

### `bluekee show <model> [--modelfile|--system|--template|--parameters|--license]`
Display full model metadata or print a single field for scripting.

### `bluekee create <name> [-f <Modelfile>]`
Create a custom model from an Ollama-compatible `Modelfile`.

### `bluekee cp <source> <destination>`
Create a zero-duplication alias of an existing model.

### `bluekee import <name> <path.gguf> [--copy] [--system <S>] [--template <T>]`
Register a local GGUF file in Bluekee's store (referenced in place by default; `--copy` stores a blob copy).

### `bluekee rm <model>` (alias: `delete`)
Delete a Bluekee-owned model and garbage-collect unreferenced blobs (refuses to delete read-only external Ollama models).

### `bluekee ps` / `bluekee stop <model>`
List loaded models (including `mode`) in the running server, or unload one immediately.

### `bluekee embed <model> <text...>`
Compute an L2-normalized embedding vector using lazy quantized `token_embd.weight` mean-pooling and print JSON to `stdout`.

### `bluekee push <model>`
Reserved for future authenticated registry uploads (currently returns an explicit unimplemented error).
