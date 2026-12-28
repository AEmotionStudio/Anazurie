"""Concept stage: a description -> a picture (Qwen-Image 2.1, MOSS-Image or FLUX.2 klein 4B).

TRELLIS.2, the rough-shape model, takes only an image. A job started from words
gets its image here, and every later stage treats it like a photo.

Uses the texture stage's Python environment (.venv is a link to it).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(STAGE_DIR.parent))
import drawlib  # noqa: E402
from stagelib import Stage  # noqa: E402

# What the later stages build best from: the page's own advice for photos.
FRAMING = ("Shown as one whole object, centred and fully in frame, seen from the front, on a plain white "
           "background, in soft even light with no cast shadows. No text, no other objects.")
# A skeleton can only be fitted to limbs that stand clear of the body. The same beaver got none with arms or legs in any
# try when it was drawn with its paws on its belly, and a good one in every try with its arms held out.
POSE = ("The character stands upright in a neutral pose for 3D rigging, legs straight and slightly apart, feet flat on the "
        "ground, both arms held out to the sides, well away from the body. Anything it carries is in its hand, clear of the body.")
# A snake drawn coiled up becomes a mesh that has grown together where the coils touch, and no skeleton can undo that.
STRETCHED = ("The animal crawls along flat on the ground, its whole body stretched out to its full length in a shallow wave, the head at "
             "one end and the tip of the tail at the other, like a piece of rope pulled almost straight. It is not coiled and has no "
             "loops, and no part of the body touches or crosses another.")
# From the front such a body would be nearly hidden behind its own head.
FRAMING_SIDE = FRAMING.replace("seen from the front", "seen from the side and a little from above")


def wanted_pose(stage: Stage) -> str:
    """What to say about the pose, if anything: a neutral one when told to, or on "auto" when the job goes on to make a
    skeleton; for a body without limbs, stretched out."""
    if stage.params["pose"] != "auto":
        return POSE if stage.params["pose"] == "neutral" else ""
    job = stage.job_dir / "job.json"
    if not stage.params["framing"] or not job.is_file():
        return ""
    rig = json.loads(job.read_text()).get("params", {}).get("rig", {})
    text = str(stage.params["prompt"] or "")
    if rig.get("enabled") is not True:
        return ""
    if rig.get("body") == "limbless" or (rig.get("body") != "limbs" and drawlib.names_limbless(text)):
        return STRETCHED
    return "" if drawlib.names_animal(text) else POSE


def full_prompt(p: dict, pose: str = "") -> str:
    text = " ".join(str(p.get("prompt") or "").split())
    if not text:
        raise SystemExit("concept: the description is empty")
    added = [pose] * bool(pose) + [FRAMING_SIDE if pose == STRETCHED else FRAMING] * bool(p["framing"])
    return f"{text.rstrip('.')}. {' '.join(added)}" if added else text


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    if not p["enabled"]:
        stage.log("not enabled; the job has a photo")
        stage.finish({}, {"skipped": True})
        return

    pose = wanted_pose(stage)
    prompt = full_prompt(p, pose)
    choice = stage.model_choice("model")
    stage.progress("start", 0.0, "Starting")
    tell = drawlib.Teller(stage, "Reading the description", "Drawing the picture", "Decoding the picture")
    picture, models = drawlib.drawn(stage, choice, prompt, int(p["resolution"]), tell)
    stage.progress("save", 0.96, "Saving the picture")
    out_path = stage.out_dir / "image.png"
    picture.save(out_path)
    stage.finish({"image": stage.relative(out_path)}, {"prompt": prompt, "neutral_pose": pose == POSE, "seed": int(p["seed"]),
                                                          "model": choice, "models": models})


if __name__ == "__main__":
    main()
