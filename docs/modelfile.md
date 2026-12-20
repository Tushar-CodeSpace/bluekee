# Modelfile Reference

`bluekee` supports Ollama-compatible `Modelfile`s via `bluekee create <name> -f Modelfile` and `POST /api/create`.

## Supported Directives

| Directive | Required | Description |
| --- | --- | --- |
| `FROM <model \| path.gguf>` | Yes | Base model name (in Bluekee or external Ollama store) or path to a `.gguf` file (relative paths resolve against the Modelfile's directory). |
| `SYSTEM <text>` | No | Default system prompt. Supports plain text, `"quoted"`, `'single-quoted'`, or multi-line `"""..."""`. |
| `TEMPLATE <text>` | No | Stored prompt template metadata. |
| `PARAMETER <key> <value>` | No | Default runtime parameter (e.g., `temperature`, `top_p`, `top_k`, `seed`, `num_predict`, `num_ctx`, `repeat_penalty`, `repeat_last_n`, `stop`). `stop` may be repeated. |
| `MESSAGE <role> <content>` | No | Few-shot seed message prepended to chat sessions (`user`, `assistant`, `system`). |
| `LICENSE <text>` | No | License metadata displayed by `bluekee show --license`. |
| `ADAPTER <path>` | No | Accepted with a warning (LoRA adapters are not yet applied by Candle). |

Lines starting with `#` and blank lines are ignored.

## Example Modelfile

```dockerfile
# Custom terse Rust coding assistant built on qwen2.5:0.5b
FROM qwen2.5:0.5b

PARAMETER temperature 0.2
PARAMETER num_ctx 2048
PARAMETER stop "<|end|>"

SYSTEM """
You are a terse Rust systems programming assistant.
Answer concisely and show idiomatic Rust code when helpful.
"""

MESSAGE user "How do I clone a Vec?"
MESSAGE assistant "Call `v.clone()` (requires `T: Clone`)."

LICENSE "MIT"
```

## CLI Workflow

```bash
# Build the custom model from ./Modelfile
./target/release/bluekee create rust-helper -f Modelfile

# Inspect it
./target/release/bluekee show rust-helper
./target/release/bluekee show rust-helper --system
./target/release/bluekee show rust-helper --parameters

# Run it (Modelfile SYSTEM, PARAMETER, and MESSAGE defaults apply automatically)
./target/release/bluekee run rust-helper "Explain Pin in two sentences."

# Copy / alias without duplicating weights
./target/release/bluekee cp rust-helper rust-helper:v1

# Remove it (only removes the manifest; shared weights stay intact)
./target/release/bluekee rm rust-helper:v1
```

For quick registration of a raw `.gguf` file without writing a Modelfile:

```bash
./target/release/bluekee import my-model:q4 /path/to/model-Q4_K_M.gguf
# pass --copy to copy the GGUF into ~/.bluekee/models/blobs/
```
