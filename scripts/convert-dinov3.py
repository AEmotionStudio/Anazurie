"""Turn the ungated single-file DINOv3 ViT-H/16+ weights into a local
transformers model folder that the official Direct3D-V3 code can load.

    stages/geometry/.venv/bin/python scripts/convert-dinov3.py

Source: the ComfyUI repackage `dino_v3_vit_h.safetensors` (same tensors as
facebook/dinov3-vith16plus-pretrain-lvd1689m, which is gated). The weights
remain under Meta's DINOv3 License whichever copy is used.

The architecture settings below come from ComfyUI's own configuration for this
file; every tensor is checked by name and shape when it is loaded (strict).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import DINOv3ViTConfig, DINOv3ViTModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import get  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "models" / "comfy" / "clip_vision" / "dino_v3_vit_h.safetensors"
SOURCE_REPO, SOURCE_FILE = "VAST-AI/TripoSplat", "clip_vision/dino_v3_vit_h.safetensors"
TARGET = ROOT / "models" / "dinov3-vith16plus"


def main() -> None:
    if (TARGET / "model.safetensors").is_file() and (TARGET / "config.json").is_file():
        print(f"already converted: {TARGET}")
        return
    if not SOURCE.is_file():
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        print(f"{SOURCE_REPO}: {SOURCE.name}", flush=True)
        SOURCE.unlink(missing_ok=True)  # only a dead link can be here
        SOURCE.symlink_to(get(SOURCE_REPO, SOURCE_FILE))

    config = DINOv3ViTConfig(
        hidden_size=1280, num_hidden_layers=32, num_attention_heads=20, intermediate_size=5120,
        num_register_tokens=4, patch_size=16, num_channels=3, image_size=224,
        use_gated_mlp=True, hidden_act="silu", layer_norm_eps=1e-5, rope_theta=100.0,
        query_bias=True, key_bias=False, value_bias=True, proj_bias=True, mlp_bias=True,
    )
    model = DINOv3ViTModel(config)
    expected = set(model.state_dict())

    weights = load_file(str(SOURCE))
    # This transformers version nests the blocks under "model."; the file does not.
    renamed = {}
    for key, tensor in weights.items():
        if key not in expected and f"model.{key}" in expected:
            key = f"model.{key}"
        renamed[key] = tensor
    if set(renamed) != expected:
        missing, extra = sorted(expected - set(renamed)), sorted(set(renamed) - expected)
        sys.exit(f"weights do not match the model: missing {missing[:5]} extra {extra[:5]}")

    model.load_state_dict(renamed, strict=True)
    model = model.to(torch.bfloat16).eval()
    with torch.inference_mode():
        out = model(pixel_values=torch.zeros(1, 3, 224, 224, dtype=torch.bfloat16)).last_hidden_state
    if not torch.isfinite(out.float()).all():
        sys.exit("converted model produced non-finite values")

    TARGET.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(TARGET)
    reloaded = DINOv3ViTModel.from_pretrained(TARGET, dtype=torch.bfloat16)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), reloaded.state_dict().values()))
    print(f"wrote {TARGET} ({sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters)")


if __name__ == "__main__":
    main()
