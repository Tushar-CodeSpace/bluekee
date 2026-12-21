# Benchmarks: `bluekee` vs Ollama

All numbers below were measured directly on the same laptop with **no GPU** and **exact matching prompts and sampling settings**.

## Test Machine & Software

- **CPU**: AMD Ryzen 5 5500U (6 physical cores / 12 threads, Zen 2, AVX2 + FMA + F16C, 8 MiB L3 cache)
- **RAM**: 10.5 GB total, 9.3 GB swap
- **OS**: Linux (Ubuntu)
- **`bluekee`**: `0.1.0` release build (`-C target-cpu=native`, fat LTO, `codegen-units = 1`, `threads = 6`, `MALLOC_ARENA_MAX=2`)
- **Ollama**: `0.40.21` (snap, `llama-server` CPU backend)

---

## Install Footprint & Idle Memory

| Metric | `bluekee 0.1.0` | Ollama `0.40.21` (snap) | Comparison |
| --- | --- | --- | --- |
| Main binary | **`11 MB`** | `44 MB` | **4× smaller** |
| Supporting runtime libs | **`0 MB`** | `2.5 GB` (`/snap/ollama/current/lib`) | — |
| Total install footprint | **`11 MB`** | `2.54 GB` | **~236× smaller** |
| Compressed `.deb` package | **`3.2 MB`** | — | — |
| Idle server RSS (`serve`) | **`7.1 MB`** | `21.6–22.8 MB` | **~3× lower** |

---

## Head-to-Head: `qwen2.5:3b` (`Q4_K_M`, CPU)

Same prompt: *"Write a short, clear paragraph explaining how CPU caches speed up local LLM inference."*
Same options: `temperature: 0`, `repeat_penalty: 1.0`, `num_ctx: 2048`.

| Metric | Ollama `0.40.21` | `bluekee` (old `quantized_qwen2`, `ctx=32768`) | `bluekee` (new `quant-embd` 36/36)* | `bluekee` (Streaming 6/36)* |
| --- | --- | --- | --- | --- |
| Cold model load | `4,630 ms` | `4,717 ms` | **`783 ms`** *(5.9× faster)* | **`793 ms`** *(5.8× faster)* |
| Turn 1 prefill | **`51.9 tok/s`** | `11.5 tok/s` | `10.3 tok/s` | `8.9 tok/s` |
| Turn 1 decode | **`12.1 tok/s`** | `7.4 tok/s` | **`8.5 tok/s`** | `0.6 tok/s` |
| Turn 2 warm KV prefill | **`409.4 ms`** | `419.8 ms` *(~tied)* | **`412.4 ms`** *(~tied, `bench`)* | — |
| Loaded / Peak RSS | `2.02 GB` | `5.31 GB` | `3.74 GB` *(`run`)* / `4.07 GB` *(`bench`, env `MALLOC_ARENA_MAX=2`)* | **`1.24 GB`** *(38% lower than Ollama)* |

*\*`quant-embd` shares a single `Arc<QTensor>` for tied `token_embd.weight` / `output.weight` and keeps embeddings quantized. On `qwen2.5:3b`, Candle 0.11.1's `QTensor::repacked_qs` lazily caches a second quantized copy on first `forward()` for SIMD GEMV acceleration — accounting for ~1.8 GB above raw file size. During two-turn `bluekee bench` (reusing 93/111 tokens in `412.4 ms`), Peak RSS was `4.07 GB` with `MALLOC_ARENA_MAX=2` in the process environment (`4.37 GB` without it in env).*

---

## `bluekee` Small & Medium Models (`qwen2.5:0.5b` & `llama3.2:1b`)

| Model | Mode | Load | Prefill | Decode | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| `qwen2.5:0.5b` | Old `quantized_qwen2` | `1,783 ms` | `52.6 tok/s` | `33.4 tok/s` | `1.10 GB` (`1,148 MB`) |
| `qwen2.5:0.5b` | **New `quant-embd` 24/24** | **`575 ms`** *(3.1× faster)* | `46.4 tok/s` | **`35.7 tok/s`** | **`566.8 MB`** *(2.0× lower)* |
| `qwen2.5:0.5b` | Streaming 2/24 | `776 ms` | `44.4 tok/s` | `2.5 tok/s` | **`551.7 MB`** |
| `llama3.2:1b` | Full RAM (`ctx=2048`) | `3,563 ms` | `30.2 tok/s` | **`17.5 tok/s`** | `2.36 GB` |
| `llama3.2:1b` | Streaming 4/16 | **`971 ms`** | `6.3 tok/s` | `0.7 tok/s` | **`1.04 GB`** *(2.3× lower)* |

- Turn 2 KV-cache continuation on `qwen2.5:0.5b` dropped prefill **6×** (`1,819.7 ms` → **`307.2 ms`**, reusing **93 / 111** prompt tokens).

---

## Honest Takeaways

### Where `bluekee` wins today
- **Tiny footprint**: `11 MB` pure-Rust binary (`3.2 MB` `.deb`) vs `2.54 GB` Ollama snap (**~236× smaller**).
- **Fast cold load**: **`575 ms`** (`0.5b`) and **`783 ms`** (`3b`) with `quant-embd` resident mode (**~6× faster** than Ollama's `4.63 s` on `3b`).
- **Low idle & streaming RSS**: **`7.1 MB`** idle RSS; **`566.8 MB`** on `0.5b` full-RAM; **`1.24 GB`** on `3b` streaming 6/36 (38% lower than Ollama's `2.02 GB`).
- **Matched warm Turn-2 KV prefill**: `412.4 ms` (`quant-embd` `bench`, reusing **93 / 111** tokens) vs Ollama's `409.4 ms` on `qwen2.5:3b`.
- **Zero C++/CMake build dependencies**.

### Where Ollama wins today (and why)
- **Raw CPU decode & cold prefill on 3B+**: Ollama (`llama.cpp`) is **~1.42× faster** at decode (`12.1` vs `8.5 tok/s`) and **~5× faster** at cold prefill (`51.9` vs `10.3 tok/s`) thanks to `llama.cpp`'s mature AVX2/C++ `Q4_K_M` kernels.
- **Full-RAM RSS on 3B+**: Candle `0.11.1` lazily caches a repacked weight copy inside `QTensor::repacked_qs` on first `forward()`, bringing `qwen2.5:3b` resident RSS to `3.74 GB` (vs Ollama's `2.02 GB`). Use `--streaming --streaming-layers N` when RAM is tight.

## HTTP API Head-to-Head (`POST /api/chat`, `bluekee` vs Ollama `0.40.21`)

Measured over live HTTP (`bluekee serve` on `127.0.0.1:11435` vs Ollama on `127.0.0.1:11434`, no `MALLOC_ARENA_MAX` or `OLLAMA_MODELS` env overrides) with `temperature: 0`, `repeat_penalty: 1.0`, `num_ctx: 2048`, `num_predict: 48`.

### `qwen2.5-coder:1.5b` (`Q4_K_M`, auto-reused from `/var/snap/ollama/common/models`)

| Metric | Ollama `0.40.21` | `bluekee 0.2.0` (`quant-embd` 28/28) |
| --- | --- | --- |
| Idle server RSS | `21.9 MB` | **`17.8 MB`** *(~tied / lower)* |
| Cold load time | `2,311.9 ms` | **`703.3 ms`** *(3.3× faster)* |
| Turn 1 prefill (46 tok) | **`80.5 tok/s`** (`571.8 ms`) | `20.6 tok/s` (`2,238.4 ms`) |
| Turn 1 decode (48 tok) | **`22.2 tok/s`** | `13.3 tok/s` |
| Turn 1 total server ms | **`5,052.4 ms`** | `5,843.3 ms` |
| Turn 2 warm KV prefill | **`214.6 ms`** (`526.6 tok/s`) | **`232.9 ms`** (`480.8 tok/s`, *~tied*) |
| Warm streaming TTFB | **`226.4 ms`** | `542.3 ms` |
| Loaded RSS | **`1.07 GB`** (`1,098.7 MB`) | `2.03 GB` (`2,083.3 MB`) |

> Note: After unloading `qwen2.5-coder:1.5b` (`keep_alive: 0`), `libc::malloc_trim(0)` dropped `bluekee`'s RSS from **`1,467.7 MB` → `43.6 MB`** (returning ~1.42 GB to the OS immediately). On `qwen2.5:3b` over API with only `3.6 GiB` `MemAvailable`, `bluekee` automatically switched to `streaming (22/36)` (`795.1 ms` cold load vs Ollama's `5,033.0 ms`, `2.82 GB` RSS, `0.4 tok/s` decode vs Ollama's `10.2 tok/s` at `1.97 GB` RSS).

---

## Newly Verified Model Families (`qwen3` & `gemma3`)

| Model | Mode | Load | Prefill | Decode | Turn 2 KV Reuse | Peak RSS |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3:0.6b` | `quant-embd` 28/28 | **`715 ms`** | `31.1 tok/s` | **`25.5 tok/s`** | **`148.9 ms`** (72/90 reused) | **`~1.00 GB`** |
| `qwen3:0.6b` | Streaming 4/28 | **`733 ms`** | `14.0 tok/s` | `2.0 tok/s` | — | **`440 MB`** |
| `gemma3:1b` | `FullRam` | `12,221 ms` | `11.5 tok/s` | **`16.2 tok/s`** | Clean reset (`15.2 tok/s`)* | `~4.6 GB` |

*\*Candle `0.11.1`'s `quantized_gemma3` hits an `F32`/`U32` mask dtype mismatch on multi-token prefill when `index_pos > 0`; `bluekee` automatically resets and re-prefills from `0` for `gemma3`.*

- Live streaming `<think>` verified on `qwen3:0.6b` (`/api/chat` with `think: true`, `stream: true`): `432` chars routed to `thinking` before final content (`\n\n15 +`).
- Live streaming `<tool_call>` verified on `qwen2.5:0.5b` (`/api/chat` with `tools`, `stream: true`): `1` structured tool call emitted cleanly.

---

## Reproducing

```bash
./target/release/bluekee bench qwen2.5:3b --tokens 48 --threads 6
/usr/bin/time -f "MAX_RSS_KB=%M WALL=%es" \
  ./target/release/bluekee --streaming --streaming-layers 6 run qwen2.5:3b -v --max-tokens 16 "hi"
```
