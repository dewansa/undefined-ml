"""Strip a training checkpoint to fp16 model weights + config (for the live demo)."""

import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
ckpt = torch.load(src, map_location="cpu", weights_only=False)
slim = {
    "model": {k: v.half() if v.is_floating_point() else v for k, v in ckpt["model"].items()},
    "model_config": ckpt["model_config"],
    "run_config": ckpt["run_config"],
    "step": ckpt["step"],
    "tokens_seen": ckpt["tokens_seen"],
}
torch.save(slim, dst)
print(f"wrote {dst}")
