# HTTP API Reference

Default base URL: `http://127.0.0.1:11434` (override with `BLUEKEE_HOST`, `OLLAMA_HOST`, `--host`, or `--bind`).

All error responses return JSON:

```json
{ "error": "model 'foo:latest' not found" }
```

---

## Ollama-Compatible Endpoints

### Health & Version

- `GET /` / `HEAD /` — Returns `"Bluekee is running"` (`200 OK`).
- `GET /api/version` / `HEAD /api/version` — Returns `{"version": "0.1.0"}`.

### Model Management

- `GET /api/tags` — Lists all models in Bluekee's store and discovered external Ollama stores.
- `GET /api/ps` — Lists currently loaded models, including `context_length`, `expires_at`, and runtime `mode` (`full-ram`, `full-ram (N layers, quant-embd)`, `full-ram (MoE)`, or `streaming (k/N layers cached)`).
- `POST /api/show` — Returns `license`, `modelfile`, `parameters`, `template`, `system`, `details`, `model_info`, `capabilities`, `modified_at`.
  ```json
  { "model": "qwen2.5:0.5b", "verbose": false }
  ```
- `POST /api/copy` — Creates a zero-duplication alias of an existing model.
  ```json
  { "source": "qwen2.5:0.5b", "destination": "qwen-fast" }
  ```
- `POST /api/create` — Creates a model from either raw `modelfile` text or structured fields (`from`, `system`, `template`, `license`, `parameters`, `messages`, `stream`).
  ```json
  {
    "model": "rust-helper",
    "from": "qwen2.5:0.5b",
    "system": "Be concise.",
    "parameters": { "temperature": 0.3 },
    "stream": false
  }
  ```
- `DELETE /api/delete` — Deletes a model owned by Bluekee and garbage-collects unreferenced blobs (`403` for read-only external Ollama stores).
  ```json
  { "model": "qwen-fast" }
  ```
- `POST /api/stop` — Unloads a model from memory immediately.
  ```json
  { "model": "qwen2.5:0.5b" }
  ```
- `POST /api/pull` — Pulls from `registry.ollama.ai` with NDJSON progress streaming (`stream: true` default) or final JSON (`stream: false`). Supports `Range` resume, SHA-256 verification, and hardlink reuse from external Ollama stores.
- `HEAD /api/blobs/{digest}` — Checks if `sha256:<hex>` exists (`200` or `404`).
- `POST /api/blobs/{digest}` — Uploads a blob and verifies its SHA-256 digest (`201 Created`).
- `POST /api/push` — Returns `501 Not Implemented` (requires remote Ollama registry auth).

### Inference

#### `POST /api/generate`

Generates a completion (NDJSON streaming by default; set `"stream": false` for a single JSON response).

Supported fields:
- `model` (required), `prompt`, `suffix` (FIM `<|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>`), `system`, `raw`
- `POST` requests work with or without `-H "Content-Type: application/json"` (middleware injects `application/json` for headerless `curl -d` compatibility, matching Ollama).
- `format`: `"json"` or a JSON Schema object (non-streaming responses run `sanitize_json_output()` to strip markdown fences and extract valid `{...}`/`[...]`)
- `think`: `true` separates `<think>...</think>` blocks into `thinking` (both streaming and non-streaming)
- `context`: token ID array returned from prior call for exact continuation
- `keep_alive`: seconds (number), duration string (`"5m"`, `"1h"`), `0` (unload), or `-1` (keep forever)
- `options`: `temperature`, `top_p`, `top_k`, `seed`, `num_predict`, `num_ctx`, `repeat_penalty`, `repeat_last_n`, `stop`
- `images`: returns `501 Not Implemented` (vision encoders not loaded in CPU text-only mode)

```bash
curl http://127.0.0.1:11434/api/generate -d '{
  "model": "qwen2.5:0.5b",
  "prompt": "Write a haiku about Rust.",
  "stream": false
}'
```

Empty `prompt` preloads the model (`done_reason: "load"`). `keep_alive: 0` unloads (`done_reason: "unload"`).

#### `POST /api/chat`

Generates the next assistant message (NDJSON streaming by default; set `"stream": false` for a single JSON response).

Supported fields:
- `model` (required), `messages` (`[{ role, content }]`), `tools`, `format`, `think`, `stream`, `keep_alive`, `options`
- When `tools` are provided (streaming and non-streaming), tool definitions are injected into the system prompt and `<tool_call>{...}</tool_call>` blocks are returned in `message.tool_calls`.
- When `think: true` (streaming and non-streaming), `<think>...</think>` reasoning is separated into `message.thinking`.

```bash
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "qwen2.5:0.5b",
  "stream": false,
  "messages": [{"role": "user", "content": "Hello!"}]
}'
```

### Embeddings & Tokenization

- `POST /api/embed` — Accepts `input` as a string or array of strings; returns `model`, `embeddings`, `total_duration`, `prompt_eval_count`.
- `POST /api/embeddings` — Legacy single-prompt endpoint (`{ model, prompt }` → `{ embedding }`).
  > Note: Embeddings are currently computed via lazy quantized `token_embd.weight` mean-pooling with L2 normalization (fast, minimal RAM). Full contextual encoder models (BERT/Nomic/BGE) are not yet implemented.
- `POST /api/tokenize` — `{ model, text }` → `{ tokens: [...] }`.
- `POST /api/detokenize` — `{ model, tokens: [...] }` → `{ text: "..." }`.

---

## OpenAI-Compatible Endpoints

- `GET /v1/models` — Lists installed models in OpenAI list schema.
- `GET /v1/models/{id}` — Fetches single model metadata (supports slashes like `user/model:tag`).
- `POST /v1/chat/completions`:
  - Supports `stream` (SSE ending with `data: [DONE]`), `stream_options.include_usage`
  - Supports `temperature`, `top_p`, `max_tokens` / `max_completion_tokens`, `seed`, `stop` (string or array), `frequency_penalty` / `presence_penalty`
  - Supports `response_format` (`json_object` / `json_schema`)
  - Supports `tools` (streaming and non-streaming `tool_calls` extraction) and `reasoning_content` (streaming and non-streaming from `<think>...</think>`)
- `POST /v1/completions` — Legacy text completion endpoint (JSON & SSE streaming).
- `POST /v1/embeddings` — Returns OpenAI embedding list format using the same lazy quantized embedding lookup as `/api/embed`.

```bash
curl http://127.0.0.1:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5:0.5b",
    "messages": [{"role": "user", "content": "Say hi in one sentence."}]
  }'
```
