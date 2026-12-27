"""Cut-out stage: photo -> object on a transparent background (BEN3, BiRefNet-V2 or BiRefNet).

VecShape, Direct3D-V3 and UltraTex can each remove the background themselves,
with BiRefNet. Doing it once, first, lets the user see the cut-out before
minutes of work are spent on it, and lets a photo that already has a
transparent background be used as it is.

Runs in the geometry stage's environment (`.venv` is a link to it). BiRefNet is
started through the vendored Direct3D-V3 code, the other two through their own,
which scripts/setup-ben3.sh and scripts/setup-birefnet-v2.sh fetch.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent
ROOT = STAGE_DIR.parent.parent
VENDOR = ROOT / "stages" / "geometry" / "vendor" / "Direct3D-V3"
BEN3_CODE = STAGE_DIR / "vendor" / "ben3" / "src"
BEN3_WEIGHTS = STAGE_DIR / "vendor" / "ben3_model" / "ben3.safetensors"
BIREFNET_V2 = STAGE_DIR / "vendor" / "birefnet_v2"
# Free graphics memory each model needs, in MiB.
NEEDS = {"ben3": 2500, "birefnet-v2": 3200, "birefnet": 4500}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
# A picture counts as already cut out when at least this share of it is see-through.
# A few soft pixels are not enough: Qwen-Image writes a noisy, nearly solid alpha channel.
OWN_TRANSPARENCY_SHARE = 0.01
# Alpha this low cannot be seen, but later stages would still count it when they frame the object. BEN3 leaves single
# pixels of 1 or 2 (of 255) far from it: two characters came out 16 and 24 % smaller in the picture the shape is built from.
CUT_SHARE = 0.05  # of an edge's length; an ear tip or a blade just touching it does no harm
FAINT = 8

os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "models" / "hf" / "hub"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # nothing is downloaded during a job

sys.path.insert(0, str(STAGE_DIR.parent))
import glasslib  # noqa: E402
from glass import on_ground, taken_out  # noqa: E402
from stagelib import Stage  # noqa: E402


def find_image(stage: Stage) -> Path:
    if stage.params.get("image"):
        path = stage.job_path(stage.params["image"])
        if not path.is_file():
            raise SystemExit(f"cutout: image not found: {path}")
        return path
    found = sorted(p for p in (stage.job_dir / "input").glob("image.*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not found:
        raise SystemExit(f"cutout: no photo in {stage.job_dir / 'input'}")
    return found[0]


def load_ben3(device: str):
    from transformers import DINOv3ViTModel

    # BEN3's code uses the name that transformers 4 gave this part; version 5 calls it rotary_emb.
    if not hasattr(DINOv3ViTModel, "rope_embeddings"):

        def rope_embeddings(self):
            try:
                return self._modules["rope_embeddings"]
            except KeyError:
                return self.rotary_emb

        DINOv3ViTModel.rope_embeddings = property(rope_embeddings)
    sys.path.insert(0, str(BEN3_CODE))
    from ben3 import BEN3

    return BEN3(str(BEN3_WEIGHTS), device=device)


def load_birefnet_v2(device: str):
    """A function from a picture to the same picture with its background see-through."""
    import torch
    from torchvision.transforms import functional as tf

    sys.path.insert(0, str(BIREFNET_V2.parent))
    from birefnet_v2.modeling_birefnet_v2 import BiRefNetV2

    model = BiRefNetV2.from_pretrained(str(BIREFNET_V2), local_files_only=True).eval()
    if device != "cpu":
        model = model.bfloat16().to(device)  # as its makers advise; a CPU is slower that way

    def remover(photo):
        rgb = photo.convert("RGB")
        batch = tf.normalize(tf.to_tensor(tf.resize(rgb, [1024, 1024])), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        with torch.inference_mode():
            alpha = model(batch[None].to(device))[-1].float().sigmoid()[0]
        rgb.putalpha(tf.to_pil_image((alpha * 255).round().byte().cpu()).resize(rgb.size))
        return rgb

    return remover


def cut_off(alpha) -> list[str]:
    """The edges of the picture that the object runs into over at least CUT_SHARE of their length."""
    edges = {"top": alpha[:2], "bottom": alpha[-2:], "left": alpha[:, :2], "right": alpha[:, -2:]}
    return [name for name, edge in edges.items() if float((edge > 0.5).mean()) > CUT_SHARE]


def main() -> None:
    stage = Stage(STAGE_DIR)
    if not stage.params["enabled"]:
        stage.log("not enabled; each stage removes the background itself")
        stage.finish({}, {"skipped": True})
        return
    import numpy as np
    from PIL import Image, ImageOps

    source = find_image(stage)
    with Image.open(source) as opened:
        photo = ImageOps.exif_transpose(opened)
        has_alpha = photo.mode in ("RGBA", "LA") or "transparency" in photo.info
        photo = photo.convert("RGBA")
    model = None
    own = has_alpha and float((np.asarray(photo)[:, :, 3] < 128).mean()) >= OWN_TRANSPARENCY_SHARE
    if own:
        stage.progress("cutout", 0.5, "The photo already has a transparent background; using it")
        cutout = photo
    else:
        model = stage.model_choice("model")
        stage.require_free_gpu("cutout", needed_mib=NEEDS[model])
        stage.progress("cutout", 0.1, "Loading the background remover")
        if model == "ben3":
            ben3 = load_ben3("cuda")
            stage.progress("cutout", 0.6, "Cutting the object out")
            cutout, _ = ben3.inference(photo.convert("RGB"))
        elif model == "birefnet-v2":
            remover = load_birefnet_v2("cuda")
            stage.progress("cutout", 0.6, "Cutting the object out")
            cutout = remover(photo)
        else:
            sys.path.insert(0, str(VENDOR))
            import torch
            from direct3d.utils.image import BackgroundRemover

            remover = BackgroundRemover()
            stage.progress("cutout", 0.6, "Cutting the object out")
            with torch.inference_mode():
                cutout = remover(photo.convert("RGB"), torch.device("cuda"))

    rgba = np.array(cutout)
    rgba[rgba[:, :, 3] <= FAINT, 3] = 0
    cutout = Image.fromarray(rgba)
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    coverage = float((alpha > 0.5).mean())
    warning = None
    if coverage < 0.01:
        warning = "Almost nothing was kept. The object may be too small in the photo or blend into the background."
    elif coverage > 0.9:
        warning = "Almost the whole photo was kept. The background may not have been removed."
    elif sides := cut_off(alpha):
        warning = (f"The object touches the {' and '.join(sides)} edge of the picture, so a part of it may be missing, such as the feet. "
                   "The model ends where the picture ends; a picture that shows it whole works better.")
    glass_file = stage.out_dir / "glass.png"
    glass_file.unlink(missing_ok=True)
    white, glass = on_ground(rgba)
    left, alone, share = taken_out(rgba) if glass and stage.params["glass"] == "clear" else (None, None, 0.0)
    if alone is not None and not glasslib.round_enough(alone, int((alpha > 0.1).sum())):
        stage.log("the glass is not round, so it cannot be made into a shell; it is tinted instead")
        alone = None
    if alone is not None:
        # The model is built of what is inside the glass; the glass comes back as a clear shell of its own.
        rgba, glass = left, share
        Image.fromarray(alone, "RGBA").save(glass_file)
        cutout = Image.fromarray(rgba)
        alpha = rgba[:, :, 3].astype(np.float32) / 255.0
        white = (rgba[:, :, :3] * alpha[:, :, None] + 255.0 * (1.0 - alpha[:, :, None])).round().astype(np.uint8)
        if not warning:
            warning = "Part of the object is glass. It is left out of the cut-out, so that what is inside it is built; it comes back as a clear shell."
    elif glass and not warning:
        warning = "Part of the object is glass. The model is solid, so the glass gets a tint and cannot be seen through."
    if warning:
        stage.log(warning)
    cutout.save(stage.out_dir / "cutout.png")
    Image.fromarray(white, "RGB").save(stage.out_dir / "flat.png")
    stage.finish(
        {"cutout": stage.relative(stage.out_dir / "cutout.png"), "flat": stage.relative(stage.out_dir / "flat.png"),
         **({"glass": stage.relative(glass_file)} if glass_file.is_file() else {})},
        {"coverage": round(coverage, 4), "own_transparency": own, "model": model, "warning": warning, "glass_share": round(glass, 4), "size": list(cutout.size)},
    )


if __name__ == "__main__":
    main()
