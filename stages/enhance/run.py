"""Enhance stage: photo -> normal map or clay render (Qwen-Image 2.1 or FLUX.2 klein 4B).

Direct3D-V3 gives finer detail when its detail pass is guided by a normal map
of the subject instead of the photo. The official code makes one with the
full-precision Qwen-Image 2.1 Turbo (a 32 GB download). This stage does the
same job with the 8-bit files of Comfy-Org, using the official prompts
(copied into prompts/ from the Direct3D-V3 repository).

FLUX.2 klein 4B always draws clay, with a shorter prompt of its own
(prompts/clay-klein.txt): its normal maps colour whole parts at random, and the
official prompts make it add ornaments and cracks the picture does not have.

Uses the texture stage's Python environment (.venv is a link to it).
"""

from __future__ import annotations

import sys
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

sys.path.insert(0, str(STAGE_DIR.parent))
import drawlib  # noqa: E402
from stagelib import Stage  # noqa: E402


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    if not p["enabled"]:
        stage.log("not enabled; nothing to do")
        stage.finish({}, {"skipped": True})
        return

    if p.get("image"):
        image_path = stage.job_path(p["image"])
    else:
        found = sorted(q for q in (stage.job_dir / "input").glob("*") if q.is_file() and q.suffix.lower() in IMAGE_SUFFIXES)
        if not found:
            raise SystemExit(f"enhance: no image in {stage.job_dir / 'input'}")
        image_path = found[0]
    if not image_path.is_file():
        raise SystemExit(f"enhance: image not found: {image_path}")

    choice = stage.model_choice("model")
    style = p["style"]
    if choice == "flux-klein-4b":
        if style != "clay":
            stage.log("FLUX.2 klein 4B draws clay, whatever the style setting says")
        style = "clay"
        # It keeps closer to the object when the background is already gone.
        flat = stage.job_dir / "cutout" / "flat.png"
        if flat.is_file():
            image_path = flat
    prompt_file = "clay-klein" if choice == "flux-klein-4b" else style
    prompt = (STAGE_DIR / "prompts" / f"{prompt_file}.txt").read_text(encoding="utf-8").strip()
    from PIL import Image, ImageOps

    with Image.open(image_path) as opened:
        photo = ImageOps.exif_transpose(opened).convert("RGB")
    stage.progress("start", 0.0, "Starting")
    tell = drawlib.Teller(stage, "Reading the photo", "Drawing the reference", "Decoding the reference")
    picture, models = drawlib.drawn(stage, choice, prompt, int(p["resolution"]), tell, [photo])
    stage.progress("save", 0.96, "Saving the reference")
    out_path = stage.out_dir / "reference.png"
    picture.save(out_path)
    stage.finish({"reference": stage.relative(out_path)}, {"style": style, "model": choice, "models": models})


if __name__ == "__main__":
    main()
