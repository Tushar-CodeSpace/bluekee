# Installation Guide

`bluekee` compiles to a single **11 MB** pure-Rust binary with **zero C++, CMake, or OpenSSL build dependencies**.

## Prerequisites

- **Rust toolchain** (1.85+ recommended; tested with 1.100.1) via [rustup](https://rustup.rs/)
- **C linker** (`gcc` or `clang`) for linking Rust crates
- **OS**: Linux (primary target with live `/proc/meminfo` + physical-core topology detection), macOS, or Windows (fallback heuristics apply)

No CUDA toolkit, CMake, or `libssl-dev` is required.

---

## Option 1: Debian / Ubuntu (`apt install` & `apt update`)

> **Note:** The signed APT repository is published automatically by `.github/workflows/release.yml` when a `v*` release tag is pushed with `APT_GPG_PRIVATE_KEY` configured in GitHub Secrets. Until the first signed release is live, use **Option 2 (Build from Source)**.

Quick setup (one line):

```bash
curl -fsSL https://tushar-codespace.github.io/bluekee/install-apt.sh | sudo bash
```

Or add the signed APT repository manually:

```bash
sudo mkdir -p /etc/apt/keyrings
curl -fsSL https://tushar-codespace.github.io/bluekee/KEY.gpg | sudo gpg --dearmor -o /etc/apt/keyrings/bluekee.gpg
echo "deb [signed-by=/etc/apt/keyrings/bluekee.gpg] https://tushar-codespace.github.io/bluekee stable main" | sudo tee /etc/apt/sources.list.d/bluekee.list
sudo apt update
sudo apt install bluekee
```

The package installs:
- `/usr/bin/bluekee`
- `/lib/systemd/system/bluekee.service` (includes `MALLOC_ARENA_MAX=2` and `BLUEKEE_MAX_LOADED=1`)
- `/usr/share/doc/bluekee/` (`README.md`, `copyright`)

Future releases upgrade seamlessly:

```bash
sudo apt update && sudo apt upgrade
```

---

## Option 2: Build from Source (Recommended for Best CPU Speed)

By default, `.cargo/config.toml` enables `-C target-cpu=native`, optimizing AVX2/FMA/F16C/BMI2 instructions for your exact CPU:

```bash
git clone https://github.com/Tushar-CodeSpace/bluekee.git
cd bluekee
cargo build --release
```

The binary is built at `./target/release/bluekee`.

Install it globally into `~/.cargo/bin`:

```bash
cargo install --path .
bluekee --version
```

> **Tip for low-RAM machines:** Limit parallel compilation if RAM is tight:
> ```bash
> cargo build --release -j 2
> ```

---

## Option 3: Install Directly via Cargo

```bash
cargo install --git https://github.com/Tushar-CodeSpace/bluekee.git
```

---

## Option 4: Portable Binary (For Older CPUs)

If you plan to copy the compiled binary to a different machine with an older CPU, comment out the `rustflags` line in `.cargo/config.toml` before building:

```toml
# rustflags = ["-C", "target-cpu=native"]
```

---

## Running `bluekee` as a Background Service (`systemd --user`)

Create `~/.config/systemd/user/bluekee.service`:

```ini
[Unit]
Description=bluekee Local LLM Server
After=network-online.target

[Service]
ExecStart=%h/.cargo/bin/bluekee serve --bind 127.0.0.1:11434
Restart=on-failure
RestartSec=3
Environment=BLUEKEE_MAX_LOADED=1
Environment=RUST_LOG=bluekee=info,warn

[Install]
WantedBy=default.target
```

Enable and start it:

```bash
systemctl --user daemon-reload
systemctl --user enable --now bluekee
systemctl --user status bluekee
```

> If `ollama` (snap or systemd) is already bound to `127.0.0.1:11434`, either stop Ollama first or bind `bluekee` to another port (e.g. `127.0.0.1:11435`).

---

## Running Side-by-Side with Ollama

`bluekee` automatically discovers and reuses existing Ollama model stores **read-only** with zero disk duplication:

- `$OLLAMA_MODELS`
- `~/.ollama/models`
- `~/snap/ollama/common/.ollama/models`
- `/usr/share/ollama/.ollama/models`

Run `bluekee list` to see models from both Bluekee and Ollama. Models marked `ollama` cannot be deleted by `bluekee rm` (protected read-only).

---

## Verifying Your Installation

```bash
bluekee doctor
bluekee pull qwen2.5:0.5b
bluekee run qwen2.5:0.5b -v "Hello!"
bluekee bench qwen2.5:0.5b --tokens 48
```

---

## Uninstalling

```bash
sudo apt remove --purge bluekee 2>/dev/null || true
sudo rm -f /etc/apt/sources.list.d/bluekee.list /etc/apt/keyrings/bluekee.gpg
systemctl --user disable --now bluekee 2>/dev/null || true
rm -f ~/.config/systemd/user/bluekee.service
cargo uninstall bluekee 2>/dev/null || true
rm -rf ~/.bluekee   # removes Bluekee-downloaded models and manifests
```
