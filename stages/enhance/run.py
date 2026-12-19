"""Enhance stage: photo -> normal map or clay render (Qwen-Image 2.1 or FLUX.2 klein 4B on the project's ComfyUI).

Direct3D-V3 gives finer detail when its detail pass is guided by a normal map
of the subject instead of the photo. The official code makes one with the
full-precision Qwen-Image 2.1 Turbo (a 32 GB download). This stage does the
same job with the 8-bit files ComfyUI uses, using the official prompts
(copied into prompts/ from the Direct3D-V3 repository).

FLUX.2 klein 4B always draws clay, with a shorter prompt of its own
(prompts/clay-klein.txt): its normal maps colour whole parts at random, and the
official prompts make it add ornaments and cracks the picture does not have.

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
from comfylib import Comfy, find_model, newest  # noqa: E402
from comfylib import need_model as _need_model  # noqa: E402
from stagelib import Stage  # noqa: E402

TURBO_UNET = "qwen_image_2.1_turbo_int8_convrot.safetensors"
BASE_UNET = "qwen_image_2.1_int8_convrot.safetensors"
TURBO_LORA = "qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors"
TEXT_ENCODER = "qwen3vl_8b_int8_convrot.safetensors"
VAE = "qwen_image_2.1_vae_bf16.safetensors"
# The eight-step schedule from ComfyUI's Qwen-Image 2.1 Turbo image-edit template.
TURBO_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"

LABELS = {
    "unet": "Loading the drawing model",
    "clip": "Loading the text encoder",
    "encode": "Reading the photo",
    "sample": "Drawing the reference",
    "decode": "Decoding the reference",
    "save": "Saving the reference",
}
WEIGHTS = {"UNETLoader": 4.0, "CLIPLoader": 4.0, "TextEncodeQwenImage21": 4.0, "VAEDecode": 1.0}


def need_model(stage: Stage, folder: str, name: str) -> str:
    return _need_model("enhance", folder, name, "Comfy-Org/Qwen-Image-2.1")


def build_workflow(p: dict, image_name: str, prompt: str, models: dict[str, str]) -> dict:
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
    photo = node("photo", "LoadImage", image=image_name)
    node("encode", "TextEncodeQwenImage21", clip=clip, prompt=prompt, negative_prompt="", vae=vae,
         resolution=int(p["resolution"]), **{"images.image_1": photo})
    guider = node("guider", "CFGGuider", model=model, positive=["encode", 0], negative=["encode", 1], cfg=1.0)
    sigmas = node("sigmas", "ManualSigmas", sigmas=TURBO_SIGMAS)
    sampler = node("sampler", "KSamplerSelect", sampler_name="euler")
    noise = node("noise", "RandomNoise", noise_seed=int(p["seed"]))
    sampled = node("sample", "SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler, sigmas=sigmas,
                   latent_image=["encode", 2])
    decoded = node("decode", "VAEDecode", samples=sampled, vae=vae)
    node("save", "SaveImageAdvanced", images=decoded, filename_prefix="reference",
         **{"format": "png", "format.bit_depth": "8-bit", "format.input_color_space": "sRGB", "format.channels": "auto"})
    return g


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
    image_name = f"photo{image_path.suffix.lower()}"
    prompt_file = "clay-klein" if choice == "flux-klein-4b" else style
    prompt = (STAGE_DIR / "prompts" / f"{prompt_file}.txt").read_text(encoding="utf-8").strip()
    if choice == "flux-klein-4b":
        models = drawlib.klein_models("enhance")
        workflow = drawlib.klein_workflow(models, prompt, int(p["seed"]), int(p["resolution"]), "reference", image_name)
    else:
        models = {"clip": need_model(stage, "text_encoders", TEXT_ENCODER), "vae": need_model(stage, "vae", VAE)}
        turbo = find_model("diffusion_models", TURBO_UNET)
        if turbo:
            models["unet"] = turbo
        else:
            models["unet"] = need_model(stage, "diffusion_models", BASE_UNET)
            models["lora"] = need_model(stage, "loras", TURBO_LORA)
        workflow = build_workflow(p, image_name, prompt, models)
    stage.log(f"models: {models}")
    stage.require_free_gpu("start")

    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    stage.progress("start", 0.0, "Starting ComfyUI")
    comfy = Comfy(stage, work, stage.out_dir / "comfy.log")
    try:
        shutil.copyfile(image_path, comfy.dirs["input"] / image_name)
        comfy.wait_ready()
        (stage.out_dir / "workflow.json").write_text(json.dumps(workflow, indent=2))
        stage.progress("queue", 0.03, "Submitting workflow")
        comfy.run(workflow, LABELS, WEIGHTS, int(p["timeout_minutes"]), expected_seconds=90.0)

        stage.progress("collect", 0.96, "Collecting files")
        source = newest(comfy.dirs["output"], "reference", ".png")
        if source is None:
            raise SystemExit("enhance: ComfyUI finished but wrote no reference image")
        out_path = stage.out_dir / "reference.png"
        shutil.copyfile(source, out_path)
    finally:
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)
    stage.finish({"reference": stage.relative(out_path)}, {"style": style, "model": choice, "models": models})


if __name__ == "__main__":
    main()
