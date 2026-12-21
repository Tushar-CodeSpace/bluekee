<p align="center">
  <img src="docs/images/hero-banner.png" alt="bluekee — Pure-Rust Local LLM Runtime & Ollama Drop-In Replacement" width="100%">
</p>

<h1 align="center">bluekee — Pure-Rust Local LLM Runtime</h1>

<p align="center">
  A lightweight, CPU-first, Ollama-compatible local LLM runtime written in <strong>Rust</strong> using <strong>Candle</strong>.<br>
  11 MB binary · Zero C++/CMake deps · Layer-by-Layer Disk Streaming · MoE Support · Ollama &amp; OpenAI HTTP APIs
</p>

<p align="center">
  <a href="https://tushar-codespace.github.io/bluekee/"><strong>Website</strong></a> ·
  <a href="docs/installation.md">Install</a> ·
  <a href="docs/features-and-cli.md">Features &amp; CLI</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="docs/api.md">API Reference</a> ·
  <a href="docs/cpu-and-big-models.md">CPU &amp; Big Models</a> ·
  <a href="docs/modelfile.md">Modelfile</a>
</p>

`bluekee` ships as a **single 11 MB native Rust binary** built for **CPU-only and low-RAM laptops**, with **zero C++/CMake/OpenSSL build dependencies**, automatic **layer-by-layer disk streaming** for models larger than RAM, **multi-turn KV-cache continuation**, and automatic read-only reuse of existing `~/.ollama/models` blobs.

---

## Highlights

- **Tiny Footprint & Zero C++ Build Deps:** Single `11 MB` binary (~236× smaller than Ollama's `2.54 GB` snap install) with **`7.1 MB` idle server RSS**.
- **CPU-First Optimizations:** Physical-core thread auto-tuning (avoids SMT thrashing), `-C target-cpu=native` (AVX2/FMA/F16C) with fat LTO, chunked prefill, 8 MiB buffered GGUF loading, and LRU resident model cap (`BLUEKEE_MAX_LOADED=1`).
- **Layer-by-Layer Disk Streaming (`--streaming`):** Run models larger than RAM (AirLLM-style) by pinning quantized embeddings/norm/head and caching only `N` transformer layers in RAM with **scoped background disk prefetch**.
- **Multi-Turn KV-Cache Continuation (`ChatKvState`):** Appends only new user turn tokens on follow-up turns — **6× faster Turn-2 prefill** on `qwen2.5:0.5b` (`1,819.7 ms` → `307.2 ms`).
- **Live Memory Planner (`bluekee doctor`):** Reads `/proc/meminfo` and GGUF metadata to auto-tune `num_ctx`/`prefill_chunk` and switch automatically from `FullRam` to `Streaming` before OOMing.
- **Broad Architecture Dispatch:** `llama` (and `mistral`/`smollm`/`smollm2`/`tinyllama`), `qwen2`, `qwen3` (including `quant-embd` & streaming QK-Norm), `qwen3moe` (`GGUFQWenMoE`), `phi3`, and `gemma`/`gemma2`/`gemma3`.
- **Drop-In Ollama & OpenAI APIs:** `/api/*` and `/v1/*` HTTP endpoints, real-time streaming `<think>` and `<tool_call>` separation, Modelfile support, structured JSON mode, and lazy quantized embeddings.
- **Zero-Duplication Ollama Reuse:** Reads `$OLLAMA_MODELS`, `~/.ollama/models`, `~/snap/ollama/common/.ollama/models`, `/var/snap/ollama/common/models`, and `/usr/share/ollama/.ollama/models` read-only.

---

## Architecture

<p align="center">
  <img src="docs/images/architecture-overview.png" alt="bluekee Architecture: CLI and Ollama/OpenAI APIs through EngineManager and Memory Planner to Full-RAM Candle or StreamingModel backends" width="100%">
</p>

See [docs/architecture.md](docs/architecture.md) for the full module map, KV-cache continuation mechanics, and storage layout.

---

## Benchmarks (`bluekee` vs Ollama)

<p align="center">
  <img src="docs/images/benchmark-infographic.png" alt="bluekee 0.1.0 vs Ollama 0.40.21 CPU Benchmarks on AMD Ryzen 5 5500U" width="100%">
</p>

Measured on an **AMD Ryzen 5 5500U** (6 physical cores / 12 threads, CPU-only, 10.5 GB RAM) with **`qwen2.5:3b` (`Q4_K_M`)**, same prompt, `temperature: 0`, `num_predict: 48`, `repeat_penalty: 1.0`, `num_ctx: 2048`. Full report in [docs/benchmarks.md](docs/benchmarks.md).

| Metric | Ollama `0.40.21` (snap) | `bluekee 0.1.0` (`quant-embd` 36/36)* | `bluekee 0.1.0` (Streaming 6/36)* |
| --- | --- | --- | --- |
| Install footprint | `2.54 GB` (`44 MB` + `2.5 GB` libs) | **`11 MB`** (`3.2 MB` `.deb`) | **`11 MB`** |
| Idle server RSS | `21.6–22.8 MB` | **`7.1 MB`** | **`7.1 MB`** |
| Cold load time | `4,630 ms` | **`783 ms`** *(5.9× faster)* | **`793 ms`** *(5.8× faster)* |
| Turn 1 prefill | **`51.9 tok/s`** | `10.3 tok/s` | `8.9 tok/s` |
| Turn 1 decode | **`12.1 tok/s`** | **`8.5 tok/s`** | `0.6 tok/s` |
| Turn 2 warm KV prefill | **`409.4 ms`** | **`412.4 ms`** *(~tied)* | — |
| Loaded / Peak RSS | `2.02 GB` | `3.74 GB` *(`run`, `MALLOC_ARENA_MAX=2`)* | **`1.24 GB`** *(38% lower)* |

*\*`quant-embd` keeps `token_embd.weight` quantized and shares tied `Arc<QTensor>` weights (default for `qwen2`/`qwen3`/`llama`). Also live-tested: `qwen2.5:0.5b` (**`35.7 tok/s`**, `575 ms` load, `566.8 MB` RSS), `qwen3:0.6b` (**`25.5 tok/s`**, `715 ms` load, `440 MB` streaming 4/28), `llama3.2:1b` (**`17.5 tok/s`**, `1.04 GB` streaming 4/16), `qwen2.5-coder:1.5b` (**`703 ms`** API load vs Ollama's `2,312 ms`, **`232.9 ms`** warm Turn-2 prefill), and `gemma3:1b` (**`16.2 tok/s`**).*

---

## When to Choose Each Mode

<p align="center">
  <img src="docs/images/comparison-decision-guide.png" alt="When to Choose Each Local LLM Mode and Runtime" width="100%">
</p>

- **Choose `bluekee` (Full RAM)** for 0.5B–3B models on CPU laptops when you want a tiny `11 MB` pure-Rust binary, zero C++ build dependencies, and fast warm multi-turn chat.
- **Choose `bluekee` (Layer Streaming)** when a model exceeds your available RAM — keeps only `N` transformer layers resident with background SSD prefetch.
- **Choose `bluekee` (MoE)** for sparse `qwen3moe` models that activate only a small fraction of parameters per token.
- **Choose `Ollama`** when you need maximum raw CPU/GPU `llama.cpp` AVX2/CUDA throughput or multimodal vision models right now. Both share `~/.ollama/models` read-only with zero duplication.

---

## Installation & Quick Start

### Debian / Ubuntu (`apt install` & `apt update`)

```bash
curl -fsSL https://tushar-codespace.github.io/bluekee/install-apt.sh | sudo bash
```

See [docs/installation.md](docs/installation.md) for manual keyring setup and `systemd` service configuration.

### Build from Source (Recommended for Best CPU Speed)

```bash
git clone https://github.com/Tushar-CodeSpace/bluekee.git
cd bluekee
cargo build --release
```

```bash
# Inspect CPU, RAM, swap, and per-model Full-RAM vs Streaming plans
./target/release/bluekee doctor

# Run (auto-pulls from registry.ollama.ai or reuses ~/.ollama/models)
./target/release/bluekee run qwen2.5:0.5b "Explain ownership in Rust."

# Interactive chat with speed & KV-cache reuse stats
./target/release/bluekee run qwen2.5:0.5b -v

# Pipe stdin (logs go cleanly to stderr)
echo "Reply with only: PONG" | ./target/release/bluekee run qwen2.5:0.5b

# Force layer-by-layer streaming (only 2/24 layers cached in RAM)
./target/release/bluekee --streaming --streaming-layers 2 run qwen2.5:0.5b -v "hi"

# Benchmark cold load, prefill tok/s, decode tok/s, and Turn-2 KV reuse
./target/release/bluekee bench qwen2.5:3b --tokens 48 --threads 6

# Create a custom model from a Modelfile / alias / import GGUF
./target/release/bluekee create rust-helper -f Modelfile
./target/release/bluekee cp qwen2.5:0.5b qwen-fast
./target/release/bluekee import my-model:q4 /path/to/model-Q4_K_M.gguf

# Start the Ollama- and OpenAI-compatible HTTP server (127.0.0.1:11434)
./target/release/bluekee serve
```

---

## Ollama Parity Matrix

| Feature / Endpoint | Status | Notes |
| --- | --- | --- |
| `GET /`, `GET/HEAD /api/version` | Done | `Bluekee is running` + crate version |
| `GET /api/tags`, `GET /api/ps`, `POST /api/stop` | Done | Includes runtime `mode` in `/api/ps` |
| `POST /api/show` (`--modelfile`, `--system`, `--template`, `--parameters`, `--license`) | Done | Full metadata, model info & capabilities |
| `POST /api/copy` / `bluekee cp` | Done | Zero-duplication alias copy |
| `POST /api/create` / `bluekee create -f Modelfile` | Done | `FROM`, `SYSTEM`, `TEMPLATE`, `PARAMETER`, `MESSAGE`, `LICENSE` |
| `POST /api/pull` / `bluekee pull` (auto-pull on `run`) | Done | Resumable `Range` download, SHA-256 verify, Ollama blob reuse |
| `DELETE /api/delete` / `bluekee rm` | Done | Unreferenced blob GC; protects external Ollama stores |
| `HEAD/POST /api/blobs/{digest}` | Done | Digest verification & blob upload |
| `POST /api/generate`, `POST /api/chat` | Done | NDJSON/JSON, `context` round-trip, `raw`, `suffix`, `format`, `tools`, `think`, `keep_alive` |
| `POST /api/embed`, `POST /api/embeddings`, `bluekee embed` | Partial | Lazy quantized `token_embd.weight` mean-pooled + L2-normalized |
| `POST /api/tokenize`, `POST /api/detokenize` | Done | Exact model tokenizer access |
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `GET /v1/models` | Done | SSE streaming, `response_format`, `tools`, `reasoning_content`, `include_usage` |
| `POST /api/push`, vision `images` | Planned (501) | Requires registry auth / multimodal vision encoders |

---

## Environment Variables

| Variable | Description |
| --- | --- |
| `BLUEKEE_HOST` / `OLLAMA_HOST` | Default server address (`127.0.0.1:11434`) |
| `BLUEKEE_MODELS` | Bluekee model store directory (`~/.bluekee/models`) |
| `OLLAMA_MODELS` | Additional read-only Ollama models directory |
| `BLUEKEE_THREADS` | CPU inference threads (default: physical CPU cores) |
| `BLUEKEE_PREFILL_CHUNK` | Prompt prefill chunk size in tokens (default: `128`) |
| `BLUEKEE_STREAMING` | Set to `1`/`true`/`yes` to force layer-by-layer streaming |
| `BLUEKEE_STREAMING_LAYERS` | Override cached transformer layer count in streaming mode |
| `BLUEKEE_MAX_LOADED` | Max models kept resident in RAM simultaneously (default: `1`) |
| `BLUEKEE_KEEP_ALIVE` | Default loaded-model keep-alive duration (`5m`) |
| `RUST_LOG` | Tracing log filter (default: `bluekee=info,warn`) |

> Note: `.cargo/config.toml` enables `-C target-cpu=native` for maximum AVX2/FMA/F16C speed on your local CPU. Comment it out if distributing binaries to older CPUs.

---

## License

MIT © [Tushar Kanti Acharyya](https://github.com/Tushar-CodeSpace)
