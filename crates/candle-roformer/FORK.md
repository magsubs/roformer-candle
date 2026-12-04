# Fork of `candle-roformer` 1.0.2

This directory is a modified copy of the `candle-roformer` crate, version
1.0.2 as published on crates.io (upstream repository
<https://github.com/AlexeyShirshov/candle-roformer>, git sha
`4f1ace6a0baf248b10bc2b244fb7e4242a97d744` per `.cargo_vcs_info.json`).

Upstream is licensed under the MIT License (see `LICENSE` and `NOTICE` in this
directory, both kept unchanged). The modifications are also offered under MIT.

`UPSTREAM.diff` is the complete diff from the published 1.0.2 sources to this
fork (`a/` = upstream, `b/` = fork). Files that are not in the diff are
byte-identical to upstream, except for removal of the upstream `tools/`
directory (Python conversion helpers), the upstream `.github/` workflows and
the per-crate `Cargo.lock`.

## Summary of changes

- **Metal kernels** (`src/fused_metal.rs`, `src/rotary_metal.rs`, macOS +
  `metal` feature only): fused RMSNorm, bias-add, gate+permute, strided copy
  and rotary embedding, dispatched on candle's own Metal command queue.
  Experimental flash-attention kernels sit behind `ROFORMER_FLASH=1` /
  `ROFORMER_FLASH_SG=1` (off by default).
- **Attention**: candle's fused `sdpa` on Metal (optional FP16 via
  `ROFORMER_SDPA_F16=1`); CPU/CUDA fall back to the upstream query-blocked
  softmax attention.
- **RoPE cache**: rotary `(cos, sin)` tables are cached per sequence length.
- **Chunking / OLA**: Hamming-weighted overlap-add in the in-memory path and
  YAML `inference.num_overlap` / `batch_size` honoured, overridable by
  `ROFORMER_OVERLAP` / `ROFORMER_BATCH_SIZE`.
- **Normalization**: peak normalization is attenuate-only (matches
  `audio-separator`'s `spec_utils.normalize`).
- **Loading**: `strict_check` validates tensor names/shapes from the
  safetensors header without uploading weights first.
- **Resampling**: `libsamplerate` removed; the pure-Rust sinc resampler is used
  everywhere (no CMake needed). The libsamplerate parity test is ignored.
- **STFT/iSTFT** scratch-buffer reuse.
- Lints are relaxed for this crate in `Cargo.toml` and `rustfmt` is disabled
  (`rustfmt.toml`) so the sources stay close to upstream.

## Tests ignored because of intentional divergence

Five upstream tests encode upstream behaviour the fork deliberately changed
(attenuate-only normalization; Hamming OLA in the in-memory path, not yet
mirrored in the streaming `separate_file` path). They are marked
`#[ignore = "fork divergence: ..."]`:

- `tests/library_api.rs`: `level_normalized_output_peaks`,
  `separator_loads_and_separates_in_memory_normalized`
- `tests/streaming_chunked.rs`: `chunked_boundary_parity`,
  `chunked_normalized_parity`, `chunked_multiblock_stereo_residual`
