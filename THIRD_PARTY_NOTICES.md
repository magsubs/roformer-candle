# Third-party notices

The root crate (`roformer-candle`, `src/`, `examples/`, `scripts/`) is
licensed under `MIT OR Apache-2.0` (see `LICENSE-MIT`, `LICENSE-APACHE`).

This repository also contains third-party code, listed below with its license.
Original license and notice files are kept in place.

## Vendored source

### candle-roformer 1.0.2 (modified) — `crates/candle-roformer/`

- Upstream: <https://github.com/AlexeyShirshov/candle-roformer> (crates.io
  `candle-roformer` 1.0.2)
- License: MIT, Copyright (c) 2026 Alexey — `crates/candle-roformer/LICENSE`
- Upstream attributions (reproduced in `crates/candle-roformer/NOTICE`):
  - Music-Source-Separation-Training (ZFTurbo), MIT, Copyright 2024 Roman
    Solovyev — RoFormer model code lineage
  - lucidrains/rotary-embedding-torch, MIT — rotary embeddings
  - Ultimate Vocal Remover GUI (Anjok07), MIT — inference conventions
  - BS-RoFormer HyperACE v2 architecture (Unwa / pcunwa) — independent
    reimplementation; no code or weights redistributed
  - OpenAI Whisper, MIT, Copyright 2022 OpenAI — transcription layer and mel
    filter banks (`crates/candle-roformer/assets/whisper/*.bytes`)
  - Hugging Face candle examples, MIT OR Apache-2.0, Copyright 2023-2024
    Hugging Face
- Modifications by magsubs contributors: see `crates/candle-roformer/FORK.md`
  and `crates/candle-roformer/UPSTREAM.diff`.

### Model hyperparameter configs — `crates/candle-roformer/configs/*.yaml`

Shipped unchanged from the upstream crate. Each file names its source model
repository in its header comment. They contain architecture hyperparameters
only (no weights). Some source model repositories declare no license.

## Cargo dependencies

Rust dependencies are fetched from crates.io at build time and are not
vendored (pinned in `Cargo.lock`). Main ones: `candle-core`, `candle-nn`,
`candle-transformers`, `candle-metal-kernels` (MIT OR Apache-2.0), `rustfft`
(MIT OR Apache-2.0), `symphonia` (MPL-2.0), `tract-onnx` (MIT OR Apache-2.0),
`tokenizers` (Apache-2.0), `serde`, `serde_yaml`, `serde_json`, `anyhow`,
`thiserror` (MIT OR Apache-2.0), `claxon` (Apache-2.0), `flate2`, `sha2`
(MIT OR Apache-2.0). Run `cargo license` or `cargo deny check licenses` for the
full transitive list.

## Model weights

No model weights are included. See README, "Model weights".
