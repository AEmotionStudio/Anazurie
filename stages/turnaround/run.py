"""Turnaround stage: the cut-out -> front, left, back and right views (Qwen-Image 2.1 on the project's ComfyUI).

Pixal3D's multi-view model builds the rough shape from up to four views 90
degrees apart, which fixes the backs and sides a single photo leaves to guess.
This stage draws them.

How: Qwen-Image 2.1 is asked for a four-view turnaround sheet of the object in
the cut-out. Asking it to "turn the camera" one view at a time mostly gives the
photo back unchanged; a sheet gives real turns. The edit node sizes its output
from its first image, so a blank sheet four times as wide as it is high goes
first and the cut-out second. The sheet is split at its empty columns into four
figures, each is cut out with BiRefNet, and all four are framed at one scale,
as Pixal3D expects: the object spans 1/1.1 of the frame at its widest, in any
view, on a common ground line.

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
from comfylib import Comfy, find_model, need_model, newest  # noqa: E402
from stagelib import Stage  # noqa: E402

TURBO_UNET = "qwen_image_2.1_turbo_int8_convrot.safetensors"
BASE_UNET = "qwen_image_2.1_int8_convrot.safetensors"
TURBO_LORA = "qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors"
TEXT_ENCODER = "qwen3vl_8b_int8_convrot.safetensors"
VAE = "qwen_image_2.1_vae_bf16.safetensors"
BIREFNET = "birefnet.safetensors"
SOURCE = "Comfy-Org/Qwen-Image-2.1"
TURBO_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"
VIEWS = ("front", "left", "back", "right")  # left to right on the sheet; Pixal3D's order too
# Worded after trying three prompts on the frog and the axe (docs/build-plan.md): spelling out
# what a true side view looks like is what got edge-on views of thin objects at all.
PROMPT = ("Image 1 is a blank sheet. On it, draw an orthographic turnaround reference sheet of the object in image 2, "
          "as a 3D artist would use for modelling: four views in a row, evenly spaced, left to right: front, left side, "
          "back, right side. Imagine the object on a turntable turned exactly 90 degrees between views. In the side views "
          "the camera looks exactly side-on, so a flat or thin object is seen edge-on and looks narrow, and the parts "
          "that face the camera in the front view now point left or right. The back view shows the reverse side. The same "
          "object in every view, identical in shape, proportions, colours and details, at the same scale and height, on "
          "the same ground line. Plain white background, soft even light, no shadows, no text, no borders.")
FRAME = 1024
PAD = 1.1  # Pixal3D's rig: the object spans 1/1.1 of the frame at its widest
INK = 240  # a sheet pixel darker than this (in grey) is part of a figure
GAP = 6  # empty columns that separate two figures

LABELS = {"unet": "Loading Qwen-Image", "clip": "Loading the text encoder", "encode": "Reading the cut-out",
          "sample": "Drawing the turnaround", "decode": "Decoding the sheet"}
WEIGHTS = {"UNETLoader": 4.0, "CLIPLoader": 4.0, "TextEncodeQwenImage21": 4.0, "VAEDecode": 1.0}


def source_image(stage: Stage) -> Path:
    """The cut-out when the cut-out stage ran, else the job's picture."""
    result = stage.job_dir / "cutout" / "result.json"
    if result.is_file():
        made = json.loads(result.read_text()).get("outputs", {}).get("cutout")
        if made and stage.job_path(made).is_file():
            return stage.job_path(made)
    concept = stage.job_dir / "concept" / "image.png"
    if concept.is_file():
        return concept
    found = sorted(q for q in (stage.job_dir / "input").glob("image.*") if q.suffix.lower() in IMAGE_SUFFIXES)
    if not found:
        raise SystemExit(f"turnaround: no picture in {stage.job_dir / 'input'}")
    return found[0]


def sheet_workflow(models: dict[str, str], seed: int, resolution: int) -> dict:
    g: dict[str, dict] = {}

    def node(node_id: str, class_type: str, **inputs) -> list:
        g[node_id] = {"class_type": class_type, "inputs": inputs}
        return [node_id, 0]

    model = node("unet", "UNETLoader", unet_name=models["unet"], weight_dtype="default")
    if models.get("lora"):
        model = node("lora", "LoraLoaderModelOnly", model=model, lora_name=models["lora"], strength_model=1.0)
    model = node("cache", "QwenImage21Cache", model=model, device="auto", dtype="default")
    clip = node("clip", "CLIPLoader", clip_name=models["clip"], type="qwen_image", device="default")
    vae = node("vae", "VAELoader", vae_name=models["vae"])
    # The first image sets the size of what is drawn; the second is the object.
    node("encode", "TextEncodeQwenImage21", clip=clip, prompt=PROMPT, negative_prompt="", vae=vae, resolution=resolution,
         **{"images.image_1": node("blank", "LoadImage", image="blank.png"),
            "images.image_2": node("object", "LoadImage", image="object.png")})
    guider = node("guider", "CFGGuider", model=model, positive=["encode", 0], negative=["encode", 1], cfg=1.0)
    sampled = node("sample", "SamplerCustomAdvanced", noise=node("noise", "RandomNoise", noise_seed=seed), guider=guider,
                   sampler=node("sampler", "KSamplerSelect", sampler_name="euler"),
                   sigmas=node("sigmas", "ManualSigmas", sigmas=TURBO_SIGMAS), latent_image=["encode", 2])
    node("save", "SaveImage", images=node("decode", "VAEDecode", samples=sampled, vae=vae), filename_prefix="sheet")
    return g


def mask_workflow(birefnet: str) -> dict:
    g: dict[str, dict] = {"bg": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": birefnet}}}
    for view in VIEWS:
        g[f"load_{view}"] = {"class_type": "LoadImage", "inputs": {"image": f"figure_{view}.png"}}
        g[f"mask_{view}"] = {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["bg", 0], "image": [f"load_{view}", 0]}}
        g[f"img_{view}"] = {"class_type": "MaskToImage", "inputs": {"mask": [f"mask_{view}", 0]}}
        g[f"save_{view}"] = {"class_type": "SaveImage", "inputs": {"images": [f"img_{view}", 0], "filename_prefix": f"mask_{view}"}}
    return g


def figure_columns(sheet) -> list[tuple[int, int]]:
    """Column ranges of the figures on a white sheet, the closest ones joined until at most four are left."""
    import numpy as np

    ink = (np.asarray(sheet.convert("L")) < INK).sum(axis=0) > 2
    runs: list[list[int]] = []
    start, blank = None, 0
    for x, inked in enumerate(ink):
        if inked:
            start = x if start is None else start
            blank = 0
        elif start is not None:
            blank += 1
            if blank >= GAP:
                runs.append([start, x - blank + 1])
                start = None
    if start is not None:
        runs.append([start, len(ink)])
    runs = [r for r in runs if r[1] - r[0] > 8]
    # A loose part (a sword tip clear of the hand) makes an extra run: join it to its nearest neighbour.
    while len(runs) > len(VIEWS):
        i = min(range(len(runs) - 1), key=lambda k: runs[k + 1][0] - runs[k][1])
        runs[i:i + 2] = [[runs[i][0], runs[i + 1][1]]]
    return [(a, b) for a, b in runs]


def frame_views(cut: dict[str, object], ground: dict[str, tuple[int, int, int, int]]):
    """Frames every view at one scale: the widest extent of any view spans 1/PAD of the frame."""
    from PIL import Image

    top = min(box[1] for box in ground.values())
    bottom = max(box[3] for box in ground.values())
    extent = max(max(box[2] - box[0] for box in ground.values()), bottom - top)
    side = extent * PAD
    framed = {}
    for view, image in cut.items():
        x0, _, x1, _ = ground[view]
        cx, cy = (x0 + x1) / 2, (top + bottom) / 2
        box = (round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2))
        framed[view] = image.crop(box).resize((FRAME, FRAME), Image.LANCZOS)  # outside the image stays transparent
    return framed


def photo_front(photo, drawn_box: tuple[int, int, int, int]):
    """The cut-out scaled and placed to stand where the drawn front view stands, on a sheet-sized canvas."""
    from PIL import Image

    x0, y0, x1, y1 = photo.getchannel("A").getbbox()
    scale = (drawn_box[3] - drawn_box[1]) / (y1 - y0)
    piece = photo.crop((x0, y0, x1, y1))
    piece = piece.resize((max(1, round(piece.width * scale)), max(1, round(piece.height * scale))), Image.LANCZOS)
    left = round((drawn_box[0] + drawn_box[2]) / 2 - piece.width / 2)
    return piece, (left, drawn_box[3] - piece.height)


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    if not p["enabled"]:
        stage.log("not enabled; the rough shape is built from the photo alone")
        stage.finish({}, {"skipped": True})
        return
    from PIL import Image, ImageOps

    source = source_image(stage)
    stage.log(f"drawing a turnaround of {stage.relative(source)}")
    with Image.open(source) as opened:
        photo = ImageOps.exif_transpose(opened).convert("RGBA")
    if photo.getchannel("A").getextrema()[0] == 255:
        raise SystemExit("turnaround: the picture has no transparent background. Leave the cut-out stage on.")
    on_white = Image.new("RGB", photo.size, (255, 255, 255))
    on_white.paste(photo, (0, 0), photo)

    models = {"clip": need_model("turnaround", "text_encoders", TEXT_ENCODER, SOURCE),
              "vae": need_model("turnaround", "vae", VAE, SOURCE),
              "birefnet": need_model("turnaround", "background_removal", BIREFNET, "Comfy-Org/BiRefNet")}
    turbo = find_model("diffusion_models", TURBO_UNET)
    if turbo:
        models["unet"] = turbo
    else:
        models["unet"] = need_model("turnaround", "diffusion_models", BASE_UNET, SOURCE)
        models["lora"] = need_model("turnaround", "loras", TURBO_LORA, SOURCE)
    stage.log(f"models: {models}")
    stage.require_free_gpu("start")

    resolution = int(p["resolution"])
    tries = int(p["tries"])
    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    for old in stage.out_dir.glob("*.png"):
        old.unlink()
    stage.progress("start", 0.0, "Starting ComfyUI")
    comfy = Comfy(stage, work, stage.out_dir / "comfy.log")
    try:
        on_white.save(comfy.dirs["input"] / "object.png")
        Image.new("RGB", (4 * resolution, resolution), (255, 255, 255)).save(comfy.dirs["input"] / "blank.png")
        comfy.wait_ready()
        seed = int(p["seed"])
        columns: list[tuple[int, int]] = []
        for attempt in range(tries):
            stage.progress("queue", 0.03 + 0.7 * attempt / tries,
                           "Drawing the turnaround" if attempt == 0 else f"Drawing it again (try {attempt + 1} of {tries})")
            comfy.run(sheet_workflow(models, seed, resolution), LABELS, WEIGHTS, int(p["timeout_minutes"]), expected_seconds=60.0)
            made = newest(comfy.dirs["output"], "sheet", ".png")
            if made is None:
                raise SystemExit("turnaround: ComfyUI finished but wrote no sheet")
            with Image.open(made) as opened:
                sheet = opened.convert("RGB")
            made.unlink()
            columns = figure_columns(sheet)
            stage.log(f"seed {seed}: {len(columns)} figures at columns {columns}")
            if len(columns) == len(VIEWS):
                break
            seed += 1
        else:
            sheet.save(stage.out_dir / "sheet.png")
            raise SystemExit(f"turnaround: {tries} sheets in a row did not come out as four separate views "
                             "(the last is in turnaround/sheet.png). Try another seed, or more tries.")
        sheet.save(stage.out_dir / "sheet.png")

        # Each figure on its own square of white, for the background remover.
        stage.progress("cut", 0.8, "Cutting the views out")
        pieces = {}
        for view, (a, b) in zip(VIEWS, columns):
            a, b = max(0, a - GAP), min(sheet.width, b + GAP)
            side = max(b - a, sheet.height)
            square = Image.new("RGB", (side, side), (255, 255, 255))
            offset = ((side - (b - a)) // 2, (side - sheet.height) // 2)
            square.paste(sheet.crop((a, 0, b, sheet.height)), offset)
            square.save(comfy.dirs["input"] / f"figure_{view}.png")
            pieces[view] = (square, a - offset[0], -offset[1])  # square and where its corner sits on the sheet
        comfy.run(mask_workflow(models["birefnet"]), {f"mask_{v}": f"Cutting out the {v} view" for v in VIEWS},
                  {"RemoveBackground": 2.0}, int(p["timeout_minutes"]), expected_seconds=20.0)
        cut, ground = {}, {}
        for view, (square, left, top) in pieces.items():
            made = newest(comfy.dirs["output"], f"mask_{view}", ".png")
            if made is None:
                raise SystemExit(f"turnaround: no cut-out was made for the {view} view")
            with Image.open(made) as opened:
                mask = opened.convert("L").resize(square.size, Image.LANCZOS)
            figure = square.convert("RGBA")
            figure.putalpha(mask)
            canvas = Image.new("RGBA", sheet.size, (0, 0, 0, 0))
            canvas.paste(figure, (left, top))
            box = canvas.getchannel("A").point(lambda v: 255 if v > 127 else 0).getbbox()
            if box is None:
                raise SystemExit(f"turnaround: the {view} view came out empty")
            cut[view], ground[view] = canvas, box
    finally:
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)

    if p["front"] == "photo":
        piece, at = photo_front(photo, ground["front"])
        canvas = Image.new("RGBA", sheet.size, (0, 0, 0, 0))
        canvas.paste(piece, at)
        cut["front"] = canvas
        ground["front"] = canvas.getchannel("A").point(lambda v: 255 if v > 127 else 0).getbbox()
    stage.progress("frame", 0.95, "Framing the views")
    outputs = {"sheet": stage.relative(stage.out_dir / "sheet.png")}
    for view, image in frame_views(cut, ground).items():
        path = stage.out_dir / f"view_{view}.png"
        image.save(path)
        outputs[f"view_{view}"] = stage.relative(path)
    stage.finish(outputs, {"seed": seed, "tries_used": seed - int(p["seed"]) + 1, "front": p["front"],
                           "columns": columns, "boxes": ground, "models": models})


if __name__ == "__main__":
    main()
