# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "safetensors"]
# ///
"""Convert a PyTorch BS-RoFormer / MelBand-RoFormer `.ckpt` to `.safetensors`.

Usage: uv run scripts/convert_ckpt.py <model.ckpt> <model.safetensors>

Note: `torch.load(weights_only=False)` unpickles arbitrary Python objects.
Only convert checkpoints from sources you trust.
"""
import sys

import torch
from safetensors.torch import save_file

src, dst = sys.argv[1], sys.argv[2]
obj = torch.load(src, map_location="cpu", weights_only=False)
state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
clean = {}
for key, value in state.items():
    if not isinstance(value, torch.Tensor):
        continue
    # Rotary frequency tensors are shared across layers; safetensors rejects
    # shared storage, so clone each tensor into its own buffer.
    clean[key] = value.detach().clone().contiguous()
print(f"tensors: {len(clean)}")
save_file(clean, dst)
