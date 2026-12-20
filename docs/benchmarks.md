# Benchmarks: `bluekee` vs Ollama

All numbers below were measured directly on the same laptop with **no GPU** and **exact matching prompts and sampling settings**.

## Test Machine & Software

- **CPU**: AMD Ryzen 5 5500U (6 physical cores / 12 threads, Zen 2, AVX2 + FMA + F16C, 8 MiB L3 cache)
- **RAM**: 10.5 GB total (~4.5 GB available before runs), 9.3 GB swap (6.6 GB free)
- **OS**: Linux (Ubuntu)
- **`bluekee`**: `0.1.0` release build (`-C target-cpu=native`, fat LTO, `codegen-units = 1`, `threads = 6`)
- **Ollama**: `0.40.21` (snap, `llama-server` CPU backend)

---

## Install Footprint & Idle Memory

| Metric | `bluekee 0.1.0` | Ollama `0.40.21` (snap) | Comparison |
| --- | --- | --- | --- |
| Main binary | **`11 MB`** | `44 MB` | **4× smaller** |
| Supporting runtime libs | **`0 MB`** | `2.5 GB` (`/snap/ollama/current/lib`) | — |
| Total install footprint | **`11 MB`** | `2.54 GB` | **~236× smaller** |
| Idle server RSS (`serve`) | **`7.1 MB`** | `21.6–22.8 MB` | **~3× lower** |

---

## Head-to-Head: `qwen2.5:3b` (`Q4_K_M`, CPU)

Same HTTP API (`/api/chat`, `stream: false`), same prompt:
> *"Write a short, clear paragraph explaining how CPU caches speed up local LLM inference."*

Same options: `temperature: 0`, `num_predict: 48`, `repeat_penalty: 1.0`, `num_ctx: 2048`.
Turn 2 appends Turn 1's assistant reply + *"Summarize that in one sentence."*

| Metric | Ollama `0.40.21` | `bluekee 0.1.0` (Full RAM) | `bluekee 0.1.0` (Streaming 6/36 layers)* |
| --- | --- | --- | --- |
| Cold model load | **`4,630.0 ms`** | `4,717.3 ms` | **`1,104 ms`** (4.2× faster) |
| Turn 1 prefill (`46 tok`) | **`51.9 tok/s`** (`886.3 ms`) | `11.5 tok/s` (`4,005.5 ms`) | `7.8 tok/s` (30 tok) |
| Turn 1 decode | **`12.1 tok/s`** (`3,973.9 ms`, 48 tok) | `7.4 tok/s` (`6,492.7 ms`, 48 tok) | `0.4 tok/s` (10 tok) |
| Turn 2 warm KV prefill | **`409.4 ms`** (`273.6 tok/s`, 112 tok) | `419.8 ms` (`264.4 tok/s`, 111 tok) | — |
| Turn 2 decode | **`12.4 tok/s`** (20 tok) | `7.3 tok/s` (28 tok) | — |
| Turn 1 wall time | **`9.52 s`** | `15.35 s` | `29.48 s` |
| Turn 2 wall time | **`2.03 s`** | `4.36 s` | — |
| Loaded RSS | **`2.02 GB`** (`22.8 MB` + `1,992.7 MB`) | `5.31 GB` | **`1.71 GB`** (`1,752,632 KB`) |

*\*Streaming row measured via `bluekee --streaming --streaming-layers 6 run qwen2.5:3b -v --max-tokens 16 "hi"` (6 of 36 layers cached in RAM). Ollama does not offer bounded layer-by-layer streaming.*

**Output parity check (`qwen2.5:3b`, Turn 1, `temperature: 0`):**
- Ollama: `'CPU caches significantly speed up local Large Language Model (LLM) inference by reducing t...'`
- `bluekee`: `'CPU caches significantly speed up local Large Language Model (LLM) inference by reducing t...'`

---

## `bluekee` `qwen2.5:0.5b` (`Q4_K_M`, 379.4 MB)

Measured via `/usr/bin/time` and `bluekee bench`:

| Scenario | Load | Prefill | Decode | Peak RSS |
| --- | --- | --- | --- | --- |
| Full RAM (`run -v "Write one sentence about Rust."`) | `1,887 ms` | `46.5 tok/s` (35 tok) | **`33.8 tok/s`** (22 tok) | `1.12 GB` (`1,172,592 KB`) |
| Full RAM Turn 1 (`bench --tokens 48`) | `1,706 ms` | `56.0 tok/s` (46 tok) | `28.9 tok/s` (48 tok) | — |
| Full RAM Turn 2 (warm KV-cache) | — | **`307.2 ms`** (93 / 111 tok reused) | `29.6 tok/s` (24 tok) | — |
| Streaming (`--streaming-layers 2`, 2/24 layers) | **`776 ms`** | `44.4 tok/s` (30 tok) | `2.5 tok/s` (10 tok) | **`551.7 MB`** (`564,960 KB`) |

- Turn 2 KV-cache continuation improved prefill **6×** compared to before `ChatKvState` (`1,819.7 ms` → `307.2 ms`).
- Streaming `2/24` layers cut Peak RSS by **2.1×** (`1.12 GB` → `551.7 MB`) and load time by **2.4×** (`1,887 ms` → `776 ms`).

---

## Honest Takeaways

### Where `bluekee` wins today
- **Tiny footprint**: `11 MB` pure-Rust binary vs `2.54 GB` Ollama snap (**~236× smaller**), with zero C++/CMake build dependencies.
- **Low idle memory**: `7.1 MB` RSS vs `21.6–22.8 MB` (**~3× lower**).
- **Matched load & warm KV prefill**: Cold load (`4.72 s` vs `4.63 s`) and Turn 2 warm KV-cache prefill (`419.8 ms` vs `409.4 ms`) are within ~2.5% of Ollama.
- **Layer-by-layer streaming**: Runs `qwen2.5:3b` in **`1.71 GB` Peak RSS** (15% lower than Ollama's `2.02 GB`) and `qwen2.5:0.5b` in **`551.7 MB`** by holding only a few layers in RAM at a time.

### Where Ollama wins today (and why)
- **Raw CPU decode & cold prefill**: Ollama (`llama.cpp`) is **~1.65× faster** at decode (`12.1` vs `7.4 tok/s`) and **~4.5× faster** at cold prefill (`51.9` vs `11.5 tok/s`) on `qwen2.5:3b` due to `llama.cpp`'s mature hand-tuned AVX2/C++ `Q4_K_M` kernels.
- **Full-RAM loaded RSS**: `bluekee` used `5.31 GB` vs Ollama's `2.02 GB` on `qwen2.5:3b` because Candle's `quantized_qwen2` dequantizes `token_embd.weight` to `f32` in RAM (~1.2 GB for Qwen2.5-3B's 151,936-token vocab) and `bluekee` allocated the model's default `ctx=32768` rather than clamping to the request's `num_ctx=2048`.

### Planned Improvements to Close the Gap
1. **Default/clamp `LoadedModel` context** to `2048`–`4096` (or request `num_ctx`) instead of eagerly allocating `32768` KV/RoPE tables.
2. **Quantized embeddings in `FullRam` mode** (already done in `StreamingModel`) to avoid ~1.2 GB `f32` embedding expansion on Qwen2.5-3B+.
3. **Optional `llama.cpp` backend feature flag** alongside pure-Rust Candle for users who want maximum CPU tok/s while keeping `bluekee`'s lightweight daemon, `doctor`, and streaming engine.

## Reproducing

```bash
# bluekee built-in benchmark (cold T1 + warm T2 KV-cache reuse)
./target/release/bluekee bench qwen2.5:3b --tokens 48 --threads 6

# Streaming Peak RSS measurement
/usr/bin/time -f "MAX_RSS_KB=%M WALL=%es" \
  ./target/release/bluekee --streaming --streaming-layers 6 run qwen2.5:3b -v --max-tokens 16 "hi"
```
