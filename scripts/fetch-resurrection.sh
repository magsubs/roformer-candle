#!/usr/bin/env bash
# Download unwa's BS-Roformer-Resurrection (vocals) checkpoint + config from
# Hugging Face and convert the checkpoint to safetensors.
#
# The weights are NOT part of this repository and are not covered by its
# license. The upstream model repository declares no license; check the
# README "Model weights" section and decide whether your use is permitted.
#
# Usage: scripts/fetch-resurrection.sh [dest-dir]   (default: ./models)
# Needs: curl, uv (for the one-off torch environment used by the converter).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dest="${1:-models}"
mkdir -p "$dest"
repo="https://huggingface.co/pcunwa/BS-Roformer-Resurrection/resolve/main"
yaml="$dest/config_bs_roformer_vocals_resurrection_unwa.yaml"
weights="$dest/bs_roformer_vocals_resurrection_unwa.safetensors"
ckpt="$dest/BS-Roformer-Resurrection.ckpt"

[[ -f "$yaml" ]] || curl -fL --max-time 120 -o "$yaml" "$repo/BS-Roformer-Resurrection-Config.yaml"
if [[ ! -f "$weights" ]]; then
    [[ -f "$ckpt" ]] || curl -fL --max-time 1800 -o "$ckpt" "$repo/BS-Roformer-Resurrection.ckpt"
    uv run --quiet "$here/convert_ckpt.py" "$ckpt" "$weights"
fi
echo "config:  $yaml"
echo "weights: $weights"
