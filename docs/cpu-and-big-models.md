# CPU & Big-Model Tuning Guide

`bluekee` is designed to run smoothly on CPU-only and low-RAM laptops without freezing or OOM-killing your system.

## Built-In CPU Optimizations

1. **Native SIMD & Fat LTO** ([`.cargo/config.toml`](../.cargo/config.toml), [Cargo.toml](../Cargo.toml))
   - Always build with `cargo build --release` (debug builds are 10–30× slower).
   - `-C target-cpu=native` enables AVX2, FMA, F16C, BMI2, and CPU-specific scheduling across all hot loops. (Comment it out in `.cargo/config.toml` if building portable binaries for older CPUs.)
   - Release profile uses `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`.
2. **Physical-Core Thread Auto-Tuning**
   - Defaults `RAYON_NUM_THREADS` and `CANDLE_NUM_THREADS` to physical core count (read from `/sys/devices/system/cpu/*/topology/core_id`) instead of hyperthreads to avoid L1/L2 cache thrashing.
   - Override with `--threads <N>` or `BLUEKEE_THREADS=<N>`.
3. **Multi-Turn KV-Cache Continuation**
   - Tracks the exact prior chat turn and appends only the new suffix tokens on follow-up turns, avoiding full-history re-prefill.
4. **Chunked Prefill**
   - Splits long prompts into cache-friendly chunks (default `128` tokens; override with `--prefill-chunk` or `BLUEKEE_PREFILL_CHUNK`) to cap peak attention memory.
5. **Resident `quant-embd` Mode & Allocator Tuning**
   - Default for `qwen2` and `llama` models that fit in RAM: keeps `token_embd.weight` quantized, shares a single `Arc<QTensor>` when embeddings are tied, skips LRU bookkeeping when all layers are pinned, and clamps default `ctx` to `2048` on ≤12 GB RAM (`4096` otherwise).
   - Sets `MALLOC_ARENA_MAX=2` by default (in code and `packaging/systemd/bluekee.service`) to cut glibc multi-thread arena RSS overhead.
6. **Single Resident Model by Default**
   - `BLUEKEE_MAX_LOADED=1` evicts the least-recently-used model before loading a new one so switching models doesn't push your laptop into swap.

## Diagnosing Your Machine: `bluekee doctor`

```bash
./target/release/bluekee doctor
```

Example output on an AMD Ryzen 5 5500U (6 physical cores / 12 threads, ~10.5 GB RAM):

```text
bluekee system doctor
  physical cores:  6 (logical: 12)
  RAM total/avail: 10.5 GB / 4.5 GB
  safe model cap:  3.8 GB (reserves 768 MB for OS)
  swap total/free: 9.3 GB / 6.6 GB
  max comfortable Q4_K_M model (full RAM): ~6.1B params
  larger models:   auto-switch to layer-by-layer streaming (llama/qwen2) or MoE (qwen3moe)

MODEL                      SIZE      ARCH     AUTO CTX  EST RAM   MODE / PLAN
qwen2.5:0.5b               379.4 MB  qwen2    8192      827.4 MB  full-ram (fits comfortably in RAM)
```

`EST RAM` includes model weights + `f32` KV-cache bytes calculated from GGUF header metadata (`block_count`, `attention.head_count_kv`, `head_dim`, `ctx`) + compute scratch headroom.

## Running Big Models Larger Than RAM

When a model doesn't fit inside `MemAvailable` (minus a 768 MB OS reserve), `bluekee` applies these fallbacks automatically:

1. **Auto-tune `num_ctx` & `prefill_chunk`**: Shrinks KV cache first (e.g., `32768` → `2048` / `1024`) since `f32` KV cache alone can exceed 8 GB on 8B models at long context lengths.
2. **Automatic layer-by-layer disk streaming** (`llama`, `mistral`, `smollm`/`smollm2`, `tinyllama`, `qwen2`):
   - Pins only the quantized embedding table (`token_embd.weight`), final `RMSNorm`, and output head.
   - Keeps at most `N` transformer blocks in an LRU cache (as low as `1` layer).
   - Overlaps reading layer `i + 1` on a background thread (`std::thread::scope`) with CPU compute on layer `i`.
   - Keeps per-layer KV caches separate so evicting layer weights never drops chat context.
   - Force or test manually:
     ```bash
     ./target/release/bluekee --streaming --streaming-layers 2 run qwen2.5:0.5b -v "hi"
     ```
3. **MoE (Mixture-of-Experts) support (`qwen3moe`)**:
   - Sparse models like `Qwen3-30B-A3B` only activate a small subset of experts per token, making CPU inference much faster than dense models of the same parameter count.
4. **Pick smaller quantizations**:
   - Prefer `Q4_K_M` or `Q4_0` for models that fit in RAM.
   - For tight RAM budgets, `IQ3_XS`, `Q3_K_S`, `IQ2_XS`, or `Q2_K` can cut memory 2–4× compared to `F16`.

## Choosing Model Sizes (10 GB RAM Laptop Guide)

| Model Size (`Q4_K_M`) | Approx. Disk / RAM | Experience on 6-core CPU |
| --- | --- | --- |
| `0.5B` (e.g., `qwen2.5:0.5b`) | ~0.4 GB / ~0.57 GB RSS | Very fast (`35.7 tok/s`, `575 ms` load) |
| `1B – 1.5B` (e.g., `llama3.2:1b`, `qwen2.5:1.5b`) | ~0.8–1.0 GB / ~1.0–2.4 GB RSS | Snappy daily driver (`17.5 tok/s` full RAM, `1.04 GB` streaming 4/16) |
| `3B` (e.g., `qwen2.5:3b`, `llama3.2:3b`) | ~2.0 GB / ~3.74 GB RSS* | Usable (`8.5 tok/s` full RAM, `1.24 GB` streaming 6/36) |
| `7B – 8B` | ~4.5–4.9 GB / ~5.5+ GB | Tight; use low `--ctx` or streaming |
| `14B+` dense | ~8.5–40+ GB | Auto-switches to streaming (SSD-bandwidth bound) |

*\*On `qwen2.5:3b`, Candle `0.11.1`'s `QTensor::repacked_qs` lazily caches a second quantized copy on first `forward()` for SIMD GEMV acceleration (~1.8 GB above raw weights).*

## Measured Benchmarks (AMD Ryzen 5 5500U)

| Scenario | Load | Prefill | Decode | Peak RSS |
| --- | --- | --- | --- | --- |
| `qwen2.5:0.5b` (`quant-embd` 24/24) | **`575 ms`** | `46.4 tok/s` | **`35.7 tok/s`** | **`566.8 MB`** |
| `qwen2.5:0.5b` (streaming 2/24) | `776 ms` | `44.4 tok/s` | `2.5 tok/s` | **`551.7 MB`** |
| `llama3.2:1b` (full RAM, `ctx=2048`) | `3,563 ms` | `30.2 tok/s` | **`17.5 tok/s`** | `2.36 GB` |
| `llama3.2:1b` (streaming 4/16) | **`971 ms`** | `6.3 tok/s` | `0.7 tok/s` | **`1.04 GB`** |
| `qwen2.5:3b` (`quant-embd` 36/36) | **`783 ms`** | `10.3 tok/s` | **`8.5 tok/s`** | `3.74 GB` |
| `qwen2.5:3b` (streaming 6/36) | **`793 ms`** | `8.9 tok/s` | `0.6 tok/s` | **`1.24 GB`** |

- Multi-turn KV-cache continuation on `qwen2.5:0.5b` dropped Turn 2 prefill **6×** (`1,819.7 ms` → **`307.2 ms`**, reusing **93 / 111** prompt tokens).

> See [docs/benchmarks.md](benchmarks.md) for the full head-to-head comparison against Ollama `0.40.21`.

> On tiny models (~13 MB layers) sitting in hot OS page cache, per-layer thread-scope spawning adds minor decode overhead. On large 7B–70B models (150–500 MB layers read from NVMe), overlapping I/O with compute hides SSD latency.

Run your own benchmark anytime:

```bash
./target/release/bluekee bench qwen2.5:0.5b --tokens 48 --threads 6
```
