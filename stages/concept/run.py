"""Concept stage: a description -> a picture (Qwen-Image 2.1, MOSS-Image or FLUX.2 klein 4B on the project's ComfyUI).

TRELLIS.2, the rough-shape model, takes only an image. A job started from words
gets its image here, and every later stage treats it like a photo. Qwen-Image's
graph is the enhance stage's Qwen-Image 2.1 Turbo graph with no reference image: the
text encoder then hands back an empty latent of the size asked for.

Uses the texture stage's ComfyUI and Python environment (.venv is a link to it).
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(STAGE_DIR.parent))
import drawlib  # noqa: E402
from comfylib import Comfy, find_model, need_model, newest  # noqa: E402
from stagelib import Stage  # noqa: E402

TURBO_UNET = "qwen_image_2.1_turbo_int8_convrot.safetensors"
BASE_UNET = "qwen_image_2.1_int8_convrot.safetensors"
TURBO_LORA = "qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors"
TEXT_ENCODER = "qwen3vl_8b_int8_convrot.safetensors"
VAE = "qwen_image_2.1_vae_bf16.safetensors"
SOURCE = "Comfy-Org/Qwen-Image-2.1"
# The eight-step Turbo schedule, as in the enhance stage.
TURBO_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"
# What the later stages build best from: the page's own advice for photos.
FRAMING = ("Shown as one whole object, centred and fully in frame, seen from the front, on a plain white "
           "background, in soft even light with no cast shadows. No text, no other objects.")
# A skeleton can only be fitted to limbs that stand clear of the body. The same beaver got none with arms or legs in any
# try when it was drawn with its paws on its belly, and a good one in every try with its arms held out.
POSE = ("The character stands upright in a neutral pose for 3D rigging, legs straight and slightly apart, feet flat on the "
        "ground, both arms held out to the sides, well away from the body. Anything it carries is in its hand, clear of the body.")
# The drawing model gives an animal human arms when the text speaks of arms at all, even to say that it has none
# (seen on a horse and a wolf). So "auto" leaves a description alone that names one, unless it is said to stand upright.
ANIMALS = re.compile(r"\b(horse|pony|foal|donkey|zebra|unicorn|dog|puppy|cat|kitten|wolf|fox|lion|tiger|leopard|panther|cheetah|bear|"
                     r"cow|bull|ox|buffalo|bison|goat|sheep|lamb|pig|boar|deer|stag|elk|moose|camel|llama|giraffe|elephant|rhino\w*|"
                     r"hippo\w*|crocodile|alligator|lizard|turtle|tortoise|dinosaur|dragon|griffin|snake|python|cobra|worm|slug|snail|"
                     r"spider|scorpion|crab|insect|beetle|bird|eagle|owl|crow|raven|parrot|duck|chicken|fish|shark|dolphin|whale|"
                     r"quadruped|four-legged)(s|es)?\b|\bwolves\b", re.IGNORECASE)
UPRIGHT = re.compile(r"\b(upright|two legs|two-legged|bipedal|humanoid|anthropomorphic|[ta][- ]?pose)\b", re.IGNORECASE)

LABELS = {
    "unet": "Loading the drawing model",
    "clip": "Loading the text encoder",
    "encode": "Reading the description",
    "sample": "Drawing the picture",
    "decode": "Decoding the picture",
    "save": "Saving the picture",
}
WEIGHTS = {"UNETLoader": 4.0, "CLIPLoader": 4.0, "TextEncodeQwenImage21": 3.0, "CLIPTextEncode": 2.0, "VAEDecode": 1.0}


def wants_pose(stage: Stage) -> bool:
    """Whether to ask for a neutral pose: when told to, or on "auto" when the job goes on to make a skeleton with limbs."""
    if stage.params["pose"] != "auto":
        return stage.params["pose"] == "neutral"
    job = stage.job_dir / "job.json"
    if not stage.params["framing"] or not job.is_file():
        return False
    rig = json.loads(job.read_text()).get("params", {}).get("rig", {})
    text = str(stage.params["prompt"] or "")
    return rig.get("enabled") is True and rig.get("body") != "limbless" and (not ANIMALS.search(text) or bool(UPRIGHT.search(text)))


def full_prompt(p: dict, pose: bool = False) -> str:
    text = " ".join(str(p.get("prompt") or "").split())
    if not text:
        raise SystemExit("concept: the description is empty")
    added = [POSE] * pose + [FRAMING] * bool(p["framing"])
    return f"{text.rstrip('.')}. {' '.join(added)}" if added else text


def build_workflow(p: dict, prompt: str, models: dict[str, str]) -> dict:
    g: dict[str, dict] = {}

    def node(node_id: str, class_type: str, **inputs) -> list:
        g[node_id] = {"class_type": class_type, "inputs": inputs}
        return [node_id, 0]

    model = node("unet", "UNETLoader", unet_name=models["unet"], weight_dtype="default")
    if models.get("lora"):
        # The base model wearing the Turbo LoRA stands in for the Turbo checkpoint.
        model = node("lora", "LoraLoaderModelOnly", model=model, lora_name=models["lora"], strength_model=1.0)
    model = node("cache", "QwenImage21Cache", model=model, device="auto", dtype="default")
    clip = node("clip", "CLIPLoader", clip_name=models["clip"], type="qwen_image", device="default")
    vae = node("vae", "VAELoader", vae_name=models["vae"])
    # No reference image: the latent comes back empty, resolution x resolution.
    node("encode", "TextEncodeQwenImage21", clip=clip, prompt=prompt, negative_prompt="", vae=vae,
         resolution=int(p["resolution"]))
    guider = node("guider", "CFGGuider", model=model, positive=["encode", 0], negative=["encode", 1], cfg=1.0)
    sigmas = node("sigmas", "ManualSigmas", sigmas=TURBO_SIGMAS)
    sampler = node("sampler", "KSamplerSelect", sampler_name="euler")
    noise = node("noise", "RandomNoise", noise_seed=int(p["seed"]))
    sampled = node("sample", "SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler, sigmas=sigmas,
                   latent_image=["encode", 2])
    decoded = node("decode", "VAEDecode", samples=sampled, vae=vae)
    node("save", "SaveImageAdvanced", images=decoded, filename_prefix="concept",
         **{"format": "png", "format.bit_depth": "8-bit", "format.input_color_space": "sRGB", "format.channels": "auto"})
    return g


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    if not p["enabled"]:
        stage.log("not enabled; the job has a photo")
        stage.finish({}, {"skipped": True})
        return

    from PIL import Image

    posed = wants_pose(stage)
    prompt = full_prompt(p, posed)
    choice = stage.model_choice("model")
    if choice == "moss-image":
        models = drawlib.moss_models("concept")
        workflow = drawlib.moss_workflow(models, prompt, int(p["seed"]), int(p["resolution"]), "concept")
    elif choice == "flux-klein-4b":
        models = drawlib.klein_models("concept")
        workflow = drawlib.klein_workflow(models, prompt, int(p["seed"]), int(p["resolution"]), "concept")
    else:
        models = {"clip": need_model("concept", "text_encoders", TEXT_ENCODER, SOURCE),
                  "vae": need_model("concept", "vae", VAE, SOURCE)}
        turbo = find_model("diffusion_models", TURBO_UNET)
        if turbo:
            models["unet"] = turbo
        else:
            models["unet"] = need_model("concept", "diffusion_models", BASE_UNET, SOURCE)
            models["lora"] = need_model("concept", "loras", TURBO_LORA, SOURCE)
        workflow = build_workflow(p, prompt, models)
    stage.log(f"models: {models}")
    stage.log(f"prompt: {prompt}")
    stage.require_free_gpu("start")

    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    stage.progress("start", 0.0, "Starting ComfyUI")
    comfy = Comfy(stage, work, stage.out_dir / "comfy.log")
    try:
        comfy.wait_ready()
        (stage.out_dir / "workflow.json").write_text(json.dumps(workflow, indent=2))
        stage.progress("queue", 0.03, "Submitting workflow")
        comfy.run(workflow, LABELS, WEIGHTS, int(p["timeout_minutes"]), expected_seconds=60.0)

        stage.progress("collect", 0.96, "Collecting the picture")
        source = newest(comfy.dirs["output"], "concept", ".png")
        if source is None:
            raise SystemExit("concept: ComfyUI finished but wrote no picture")
        out_path = stage.out_dir / "image.png"
        # Qwen-Image's decoder adds an alpha channel of noise around solid; later stages would
        # take it for a background that is already transparent.
        with Image.open(source) as opened:
            opened.convert("RGB").save(out_path)
    finally:
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)
    stage.finish({"image": stage.relative(out_path)}, {"prompt": prompt, "neutral_pose": posed, "seed": int(p["seed"]),
                                                          "model": choice, "models": models})


if __name__ == "__main__":
    main()
