# Contributing to `bluekee`

Thanks for contributing! `bluekee` aims to stay lean, modular, and fast on CPU-only and low-RAM machines.

## Development Setup

```bash
git clone https://github.com/Tushar-CodeSpace/bluekee.git
cd bluekee
cargo test
cargo build --release
```

## Guidelines

- Keep modules focused and cohesive under `src/` (avoid growing monolithic files).
- Verify all changes compile with zero warnings (`cargo test` and `cargo build --release`).
- Add unit tests for new parsers, planners, or API endpoints.
- Keep CPU and low-RAM constraints in mind — prefer lazy loading and bounded buffers over eager allocations.
- Update relevant documentation under `docs/` when changing CLI flags, APIs, or tuning behavior.

## Submitting Changes

1. Fork the repository and create a branch from `main`.
2. Make focused commits with clear messages.
3. Run `cargo test` before opening a Pull Request.
