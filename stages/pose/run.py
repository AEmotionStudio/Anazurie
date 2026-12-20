"""Neutral pose stage: the picture -> the same character standing upright, arms clear of the body.

A skeleton can only be fitted to limbs that stand clear of the body, and the pose of
the picture is the pose of the model. This stage has a drawing model redraw the
character (FLUX.2 klein 4B or Qwen-Image 2.1 on the project's ComfyUI). Every later
stage then reads this picture where it would have read the photo; stagelib.py does that.

Uses the texture stage's ComfyUI and Python environment (.venv is a link to it).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

sys.path.insert(0, str(STAGE_DIR.parent))
import drawlib  # noqa: E402
from comfylib import Comfy, newest  # noqa: E402
from stagelib import Stage  # noqa: E402

PROMPT = ("Redraw the character in the image in a neutral pose for 3D rigging: standing upright on both feet, seen exactly from the front, "
          "legs straight and slightly apart, feet flat on the ground, both arms held straight out to the sides and a little down, well away "
          "from the body, hands open. It is the same character: keep its face, body shape, proportions, clothes, colours, materials and art "
          "style identical. The whole character in frame, centred, on a plain white background, in soft even light, no shadow, no text.")
SIZE = 1024
MARGIN = 1.15  # room around the picture's character, for the arms
LABELS = {"unet": "Loading the drawing model", "clip": "Loading the text encoder", "encode": "Reading the picture",
          "sample": "Drawing the neutral pose", "decode": "Decoding the picture"}
WEIGHTS = {"UNETLoader": 4.0, "CLIPLoader": 4.0, "TextEncodeQwenImage21": 4.0, "VAEDecode": 1.0}


def source_image(stage: Stage) -> Path:
    if stage.params["image"]:
        path = stage.job_path(stage.params["image"])
        if not path.is_file():
            raise SystemExit(f"pose: picture not found: {path}")
        return path
    drawn = stage.job_dir / "concept" / "image.png"
    if drawn.is_file():
        return drawn
    found = sorted(q for q in (stage.job_dir / "input").glob("image.*") if q.suffix.lower() in IMAGE_SUFFIXES)
    if not found:
        raise SystemExit(f"pose: no picture in {stage.job_dir / 'input'}")
    return found[0]


def squared(path: Path):
    """The picture on a white square, with some room around it. A transparent picture is cut to what it shows first."""
    from PIL import Image, ImageOps

    with Image.open(path) as opened:
        photo = ImageOps.exif_transpose(opened).convert("RGBA")
    box = photo.getchannel("A").getbbox()
    if box is None:
        raise SystemExit("pose: the picture is empty")
    photo = photo.crop(box)
    side = round(max(photo.size) * MARGIN)
    square = Image.new("RGB", (side, side), (255, 255, 255))
    square.paste(photo, ((side - photo.width) // 2, (side - photo.height) // 2), photo)
    return square.resize((SIZE, SIZE), Image.LANCZOS)


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    if not p["enabled"]:
        stage.finish({}, {"skipped": True})
        return
    job = stage.job_dir / "job.json"
    others = json.loads(job.read_text()).get("params", {}) if job.is_file() else {}
    if others.get("geometry", {}).get("coarse_mesh"):
        stage.finish({}, {"skipped": True, "reason": "the job has a shape of its own, which a new pose would not fit"})
        return
    source = source_image(stage)
    drawn = stage.job_dir / "concept" / "result.json"
    if source.parent.name == "concept" and drawn.is_file():
        made = json.loads(drawn.read_text()).get("metrics", {})
        if made.get("neutral_pose"):
            stage.finish({}, {"skipped": True, "reason": "the picture was drawn in a neutral pose already"})
            return
        if drawlib.names_animal(str(others.get("concept", {}).get("prompt") or "")):
            stage.finish({}, {"skipped": True, "reason": "the description names an animal, which would be drawn with human arms"})
            return
    from PIL import Image

    prompt = " ".join([PROMPT, " ".join(str(p["note"] or "").split())]).strip()
    choice = stage.model_choice("model")
    if choice == "flux-klein-4b":
        models = drawlib.klein_models("pose")
        workflow = drawlib.klein_workflow(models, prompt, int(p["seed"]), SIZE, "pose", "picture.png")
    else:
        models = drawlib.qwen_models("pose")
        workflow = drawlib.qwen_workflow(models, prompt, int(p["seed"]), SIZE, "pose", ["picture.png"])
    stage.log(f"redrawing {stage.relative(source)} with {models}")
    stage.require_free_gpu("start")

    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    out = stage.out_dir / "image.png"
    out.unlink(missing_ok=True)
    stage.progress("start", 0.0, "Starting ComfyUI")
    comfy = Comfy(stage, work, stage.out_dir / "comfy.log")
    try:
        squared(source).save(comfy.dirs["input"] / "picture.png")
        comfy.wait_ready()
        comfy.run(workflow, LABELS, WEIGHTS, int(p["timeout_minutes"]), expected_seconds=20.0)
        made = newest(comfy.dirs["output"], "pose", ".png")
        if made is None:
            raise SystemExit("pose: ComfyUI finished but wrote no picture")
        with Image.open(made) as opened:
            opened.convert("RGB").save(out)  # the decoder can add an alpha channel of noise
    finally:
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)
    sides = [key for key, value in others.get("texture", {}).items() if key.startswith("view_") and value and not key.endswith("resolution")]
    stage.finish({"image": stage.relative(out)}, {
        "source": stage.relative(source), "seed": int(p["seed"]), "model": choice,
        "warnings": ["Your photos of the other sides show the old pose, so the texture may not line up there."] if sides else []})


if __name__ == "__main__":
    main()
