# roformer-candle

BS-RoFormer vocal / instrumental separation in pure Rust, built on
[candle](https://github.com/huggingface/candle). It runs on Apple GPUs through
Metal on macOS and falls back to the CPU everywhere else. No Python and no
ONNX runtime are needed at inference time.

This project builds on the existing
[`candle-roformer`](https://github.com/AlexeyShirshov/candle-roformer) crate
by Alexey Shirshov, which already provides the Rust/candle BS-RoFormer and
MelBand-RoFormer implementation. Our contribution is Metal performance work
and fixes on top of it, plus a small CLI:

- `crates/candle-roformer`: a fork of `candle-roformer` 1.0.2 (MIT) with fused
  Metal kernels, candle SDPA attention (optional FP16), a RoPE cache,
  header-only checkpoint validation, Hamming-weighted overlap-add,
  attenuate-only normalization, and a CPU attention path that works when the
  fused SDPA kernel is unavailable. See
  [`crates/candle-roformer/FORK.md`](crates/candle-roformer/FORK.md) and
  [`UPSTREAM.diff`](crates/candle-roformer/UPSTREAM.diff).
- `roformer-candle` (root crate): a CLI that loads a checkpoint + YAML config
  and writes `vocals.wav` / `instrumental.wav`.

## Build

```bash
# macOS, Apple GPU
cargo build --release --features metal

# Linux / Windows / macOS CPU only
cargo build --release
```

Rust 1.85 or newer (edition 2024). The `cuda` feature is wired through but not
tested by this project.

## Usage

```bash
roformer-candle \
  --input song.wav \
  --config models/config_bs_roformer_vocals_resurrection_unwa.yaml \
  --weights models/bs_roformer_vocals_resurrection_unwa.safetensors \
  --out-dir out/ \
  [--device auto|cpu|metal|cuda] [--vocals-only] [--repeat N]
```

- Input: wav, flac, mp3, m4a/aac or ogg (decoded with symphonia). Output stems
  are 32-bit float WAV at the input's sample rate, channel count and length.
- `--device auto` (default) picks Metal when built with `--features metal`,
  CUDA with `--features cuda`, and the CPU otherwise.
- `--vocals-only` skips writing the instrumental stem.
- stdout gets one JSON line (`load_s`, `elapsed_s`, `input_s`, ...); progress
  goes to stderr.

The library can also be used directly; see the fork's
[README](crates/candle-roformer/README.md) for the `Separator` API.

## Environment knobs

Read by the fork at runtime. All are optional.

| Variable | Default | Effect |
|---|---|---|
| `ROFORMER_SDPA_F16` | off | `1` runs the fused SDPA attention in FP16 on Metal (inputs/outputs stay F32). |
| `ROFORMER_OVERLAP` | YAML `inference.num_overlap` | Chunk overlap factor (integer >= 1). Lower is faster; `2` halves the work of `4`. |
| `ROFORMER_BATCH_SIZE` | YAML `inference.batch_size` | Chunks per forward pass. |
| `ROFORMER_FLASH`, `ROFORMER_FLASH_SG` | off | Experimental custom flash-attention Metal kernels, kept for reference (a source comment records them as much slower than candle's SDPA; not re-measured here). |
| `CANDLE_ROFORMER_CHUNK_HOPS` | upstream: 800 | Override the number of STFT hops per chunk. |
| `ROFORMER_TIMING`, `ROFORMER_*_TIMING` | off | Per-stage timing on stderr (debugging). |

## Model weights

**No weights are included in this repository, and the repository license does
not cover them.**

The configuration used during development is unwa's **BS-Roformer-Resurrection**
(vocals): <https://huggingface.co/pcunwa/BS-Roformer-Resurrection>.

License status (checked 2026-12-04): the Hugging Face repository has **no
model card and declares no license** (`cardData` is empty and there is no
`license:` tag in the Hub API response for `pcunwa/BS-Roformer-Resurrection`
at revision `8fc1a62f765e3e738db8394d7e87e379acc4c675`). None of the other
`pcunwa` models on the Hub declares a license either. Without a license, no
reuse rights are granted by default. Contact the author or check the
community channels where the model was announced before using it, especially
commercially. This project does not grant or imply any right to the weights.

Download and convert (needs `curl` and [`uv`](https://github.com/astral-sh/uv)):

```bash
scripts/fetch-resurrection.sh models/
```

This fetches `BS-Roformer-Resurrection-Config.yaml` and
`BS-Roformer-Resurrection.ckpt`, then converts the PyTorch checkpoint to
`.safetensors` with `scripts/convert_ckpt.py`. The converter unpickles the
checkpoint (`torch.load(weights_only=False)`), so only run it on files you
trust.

### Config format

The YAML is the ZFTurbo *Music-Source-Separation-Training* /
`python-audio-separator` format: an `audio:` section (`sample_rate`,
`chunk_size`, `n_fft`, `hop_length`, ...), a `model:` section with the
BS-RoFormer hyperparameters (`dim`, `depth`, `stereo`, `num_stems`,
`freqs_per_bands`, `dim_head`, `heads`, ...), an optional `training:` section
(`target_instrument` decides whether the model output is vocals or
instrumental), and an optional `inference:` section (`num_overlap`,
`batch_size`, `dim_t`). `!!python/tuple` tags are accepted. Other example
profiles (MelBand-RoFormer, HyperACE) are in
[`crates/candle-roformer/configs/`](crates/candle-roformer/configs/).

Loading is strict: every tensor name and shape in the safetensors header must
match what the config implies, otherwise `Separator::load` fails before any
weights are uploaded.

## Measured numbers

One measurement, on one machine, so treat it as an example rather than a
benchmark: Apple M1 Max, release build, Resurrection weights, a 10 s
synthetic 44.1 kHz stereo clip (220 Hz sine + noise), default YAML overlap.

| Device | First run | Second run (warm) |
|---|---|---|
| Metal (`--features metal`) | 12.33 s | 3.20 s |
| CPU | 99.48 s | 84.26 s |

The first Metal run includes kernel compilation. Metal and CPU vocals for this
clip differed by at most 4e-10 (absolute, per sample). The clip contains no
voice, so this checks plumbing and determinism, not separation quality.

## Limitations

- Developed on macOS (Metal + CPU). CI runs on Linux (CPU) and macOS (CPU tests; Metal build and lint).
- CPU inference is slow (minutes per minute of audio on the machine above).
- The streaming/chunked-file path (`Separator::separate_file`) has not been
  updated to the fork's Hamming OLA and normalization, so it does not
  reproduce the in-memory `separate` output bit-for-bit. Five upstream parity
  tests are `#[ignore]`d for this reason (listed in `FORK.md`). The CLI uses
  the in-memory path.
- Normalization is attenuate-only: quiet inputs are not boosted.
- Separation quality depends on the weights; this project ships none.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
# macOS only:
cargo clippy --workspace --all-targets --features metal -- -D warnings
```

The fork keeps upstream formatting (`rustfmt` is disabled there) and relaxes
lints at the crate level so it stays diffable against upstream
(`crates/candle-roformer/UPSTREAM.diff`).

## License

This repository contains code under different terms. Read all three points.

1. **`crates/candle-roformer/` — MIT (upstream license).** This directory is a
   fork of `candle-roformer` 1.0.2 by Alexey Shirshov and remains under its
   original MIT license. The upstream copyright notice is retained in
   [`crates/candle-roformer/LICENSE`](crates/candle-roformer/LICENSE) and
   [`NOTICE`](crates/candle-roformer/NOTICE). Our modifications to that
   directory are also offered under the MIT license, so the fork as a whole
   stays under MIT.
2. **magsubs' own code — `MIT OR Apache-2.0`.** The root CLI (`src/`),
   `examples/`, `scripts/` and the CI configuration are licensed under either
   the [Apache License, Version 2.0](LICENSE-APACHE) or the
   [MIT license](LICENSE-MIT), at your option. Unless you explicitly state
   otherwise, any contribution intentionally submitted for inclusion in these
   parts, as defined in the Apache-2.0 license, shall be dual licensed as
   above, without any additional terms or conditions.
3. **Model weights and model configs are not covered.** No weights are
   distributed here. `crates/candle-roformer/configs/*.yaml` are model
   hyperparameter files taken from their respective model repositories and
   are not licensed by this project. The BS-Roformer-Resurrection weights
   (and their config) have **no declared license** on Hugging Face (see
   "Model weights" above). You must obtain the rights to use any model
   weights yourself.

Third-party attributions: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## 中文说明

`roformer-candle` 是基于 candle 的纯 Rust BS-RoFormer 人声/伴奏分离工具：macOS
上用 Metal（`cargo build --release --features metal`），其他平台用 CPU。

- 用法：`roformer-candle --input 音频 --config 配置.yaml --weights 权重.safetensors --out-dir 输出目录`，
  输出 `vocals.wav` / `instrumental.wav`。
- 环境变量：`ROFORMER_SDPA_F16=1`（Metal 上 FP16 注意力）、`ROFORMER_OVERLAP`
  （覆盖重叠数，越小越快）、`ROFORMER_BATCH_SIZE`。
- 权重**不随仓库分发**。开发中使用的是 unwa 的 BS-Roformer-Resurrection
  （<https://huggingface.co/pcunwa/BS-Roformer-Resurrection>），该 Hugging Face
  仓库**没有模型卡、未声明任何许可证**，使用前请自行确认授权。
  `scripts/fetch-resurrection.sh` 负责下载并转换为 safetensors。
- 本项目基于 Alexey Shirshov 的 `candle-roformer` crate，我们的贡献是 Metal
  性能优化与修复以及 CLI。`crates/candle-roformer` 是 candle-roformer 1.0.2 的
  fork，沿用原 MIT 许可（保留上游版权，我们的修改同样以 MIT 提供）；本项目自有
  代码（CLI、scripts、examples）为 MIT OR Apache-2.0；模型权重与
  `configs/*.yaml` 不在许可范围内，使用者需自行取得权利。
