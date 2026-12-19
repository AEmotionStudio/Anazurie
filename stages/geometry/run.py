"""Geometry stage: photo -> rough mesh (TRELLIS.2, Pixal3D or VecShape) -> detailed mesh (Direct3D-V3 or Hi3D).

Upstream's infer.py loads VecShape, Qwen-Image and all Direct3D-V3 stages onto
the GPU together. That does not suit a 12 GB card, so this entry point runs
each step in its own process (coarse, enhance, refine), which hands all GPU
and system memory back between steps. It also makes "check the rough mesh
before refining" a matter of running the steps separately.

The parent process only orchestrates; a child is the same script started with
STUDIO_GEOMETRY_STEP set.

Hi3D, the optional second detail model, runs as INT8 weights on the project's
private ComfyUI (the one the texture stage uses), through a vendored node pack
(scripts/setup-hi3d.sh). TRELLIS.2, the default rough-mesh model, runs
on the same ComfyUI with its built-in nodes (scripts/setup-trellis.sh). So does Pixal3D,
its multi-view fine-tune, from the turnaround stage's views (scripts/setup-pixal3d.sh).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent
ROOT = STAGE_DIR.parent.parent
VENDOR = STAGE_DIR / "vendor" / "Direct3D-V3"
COMFY_PYTHON = STAGE_DIR.parent / "texture" / ".venv" / "bin" / "python"
COMFY_MODEL_PATHS = STAGE_DIR.parent / "texture" / "extra_model_paths.yaml"
COMFY_MODELS = ROOT / "models" / "comfy"
HI3D_NODES = STAGE_DIR / "vendor" / "comfy_nodes"
HI3D_CHECKPOINT = "hi3d_v1_int8.safetensors"
HI3D_ENCODERS = {"dino": "dinov2-large.safetensors", "clip": "clip-vit-large-patch14.safetensors"}
# Detail resolution of each pass, with its measured seconds of sampling and of
# mesh building on a 12 GB card; only their proportions are used, for progress.
HI3D_PASSES = {512: (13.0, 4.0), 1024: (55.0, 11.0), 1536: (155.0, 20.0)}
TRELLIS_FILES = {
    "the TRELLIS.2 INT8 weights": ("diffusion_models", "trellis_2_int8_convrot.safetensors"),
    "the TRELLIS.2 shape decoder": ("vae", "trellis_2_shape_vae_bf16.safetensors"),
    "the DINOv3 image encoder": ("clip_vision", "dino_v3_vit_l.safetensors"),
}
PIXAL3D_FILES = {
    "the Pixal3D multi-view INT8 weights": ("diffusion_models", "pixal3d_multiview_int8_convrot.safetensors"),
    "the DINOv3 encoder with NAF": ("clip_vision", "dino_v3_L_naf_fp32.safetensors"),
    "the TRELLIS.2 shape decoder": ("vae", "trellis_2_shape_vae_bf16.safetensors"),
}
PIXAL3D_VIEWS = ("front", "left", "back", "right")
PIXAL3D_FOV = 20.0  # the turnaround stage frames its views like ComfyUI's rig renders
TRELLIS_FACES = 1_000_000  # the rough mesh is reduced to this; VecShape's are about this size
STEP_ENV = "STUDIO_GEOMETRY_STEP"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

# Weights go in the project's shared model folder. HF_HOME is left alone so
# the user's existing Hugging Face login is still found.
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "models" / "hf" / "hub"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(STAGE_DIR.parent))
from stagelib import Stage  # noqa: E402


def find_image(stage: Stage) -> Path:
    if stage.params.get("image"):
        path = stage.job_path(stage.params["image"])
        if not path.is_file():
            raise SystemExit(f"geometry: image not found: {path}")
        return path
    candidates = sorted(
        p for p in (stage.job_dir / "input").glob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not candidates:
        raise SystemExit(f"geometry: no image in {stage.job_dir / 'input'}")
    return candidates[0]


def cutout_image(stage: Stage) -> Path | None:
    """The cut-out stage's result for this job, when it ran."""
    result = stage.job_dir / "cutout" / "result.json"
    if not result.is_file():
        return None
    made = json.loads(result.read_text()).get("outputs", {}).get("cutout")
    path = stage.job_path(made) if made else None
    return path if path is not None and path.is_file() else None


def coarse_file(stage: Stage, number: int) -> Path:
    """Rough shape number 1 is coarse.glb; further tries are coarse_2.glb and so on."""
    return stage.out_dir / ("coarse.glb" if number <= 1 else f"coarse_{number}.glb")


def optional_path(stage: Stage, key: str) -> Path | None:
    value = stage.params.get(key)
    if not value:
        return None
    path = stage.job_path(value)
    if not path.is_file():
        raise SystemExit(f"geometry: {key} not found: {path}")
    return path


def gpu_peak_mib() -> int:
    import torch

    return int(torch.cuda.max_memory_allocated() / 2**20)


def write_step_report(stage: Stage, step: str, started: float, **fields) -> None:
    report = {"seconds": round(time.monotonic() - started, 1), "gpu_peak_mib": gpu_peak_mib(), **fields}
    (stage.out_dir / f"{step}.json").write_text(json.dumps(report, indent=2))


def pick_coarse(stage: Stage) -> Path:
    """The rough mesh the detail pass builds on: the user's own, or the chosen generated one."""
    coarse = optional_path(stage, "coarse_mesh") or coarse_file(stage, int(stage.params["pick"]))
    if not coarse.is_file():
        raise SystemExit(f"geometry: rough shape {coarse.name} does not exist; run the rough-shape step first")
    stage.log(f"rough shape: {stage.relative(coarse)}")
    return coarse


def pick_reference(stage: Stage) -> tuple[Path, Path | None]:
    """The image the detail pass follows, and the photo's cut-out when that image is the photo.

    Best first: the user's own clay image, the enhance stage's normal map,
    this stage's own Qwen output, the photo.
    """
    reference = optional_path(stage, "clay_image")
    if reference is None:
        enhanced = stage.job_dir / "enhance" / "result.json"
        if enhanced.is_file():
            made = json.loads(enhanced.read_text()).get("outputs", {}).get("reference")
            if made and stage.job_path(made).is_file():
                reference = stage.job_path(made)
    if reference is None:
        generated = stage.out_dir / "reference.png"
        reference = generated if (stage.params["enhance"] and generated.is_file()) else find_image(stage)
    stage.log(f"detail reference: {stage.relative(reference)}")
    # The photo itself is the reference: use its cut-out instead of removing the background again.
    foreground = cutout_image(stage) if reference == find_image(stage) else None
    if foreground is not None:
        stage.log(f"using the cut-out: {stage.relative(foreground)}")
    return reference, foreground


def reference_label(stage: Stage, reference: Path) -> str:
    return stage.relative(reference) if reference.is_relative_to(stage.job_dir) else str(reference)


# -- steps (each runs in its own process) ------------------------------------


def step_coarse(stage: Stage) -> None:
    """VecShape: photo -> rough mesh."""
    started = time.monotonic()
    sys.path.insert(0, str(VENDOR))
    from direct3d.utils.inputs import DEFAULT_VECSHAPE_MODEL_ID, generate_coarse_mesh, load_vecshape

    image: object = find_image(stage)
    cutout = cutout_image(stage)
    if cutout is not None:
        from PIL import Image

        # VecShape's own background removal hands on red and blue swapped, and
        # that is what the published results were made with. An image that
        # arrives with transparency is not swapped, so swap it here to get the
        # same result as the photo would have given.
        with Image.open(cutout) as opened:
            r, g, b, a = opened.convert("RGBA").split()
        image = Image.merge("RGBA", (b, g, r, a))
        stage.log(f"using the cut-out: {stage.relative(cutout)}")
    for old in stage.out_dir.glob("coarse*.glb"):
        old.unlink()
    count = max(1, int(stage.params["candidates"]))
    seed = int(stage.params["seed"])
    stage.progress("coarse", 0.02, "Loading VecShape")
    vecshape = load_vecshape(DEFAULT_VECSHAPE_MODEL_ID, "cuda")
    faces = []
    for number in range(1, count + 1):
        label = "Generating rough mesh" if count == 1 else f"Generating rough shape {number} of {count}"
        stage.progress("coarse", round(0.10 + 0.28 * (number - 1) / count, 3), label)
        mesh = generate_coarse_mesh(vecshape, image, seed + number - 1)
        mesh.export(coarse_file(stage, number))
        faces.append(int(len(mesh.faces)))
    write_step_report(stage, "coarse", started, faces=faces[0], candidates=count, seeds=[seed + i for i in range(count)])


def trellis_missing(files: dict = TRELLIS_FILES) -> str | None:
    """What is not there yet for TRELLIS.2 (or Pixal3D, given its files), or None when everything is."""
    needed = {
        "the private ComfyUI (scripts/setup-texture.sh)": COMFY_PYTHON,
        "its model paths file (scripts/setup-texture.sh)": COMFY_MODEL_PATHS,
        **{what: COMFY_MODELS / folder / name for what, (folder, name) in files.items()},
    }
    missing = [what for what, path in needed.items() if not path.is_file()]
    return ", ".join(missing) if missing else None


def trellis_frame(path: Path, size: int = 1024):
    """The cut-out framed the way TRELLIS.2 was trained: a tight square on the subject, on black."""
    from PIL import Image, ImageOps

    with Image.open(path) as opened:
        rgba = ImageOps.exif_transpose(opened).convert("RGBA")
    alpha = rgba.getchannel("A")
    if alpha.getextrema()[0] == 255:
        raise SystemExit("geometry: TRELLIS.2 needs the object cut out. Leave the cut-out stage on, use a photo "
                         "with a transparent background, or set the rough-shape model to VecShape.")
    left, upper, right, lower = alpha.getbbox()
    side = max(right - left, lower - upper)
    left -= (side - (right - left)) // 2
    upper -= (side - (lower - upper)) // 2
    rgba = rgba.crop((left, upper, left + side, upper + side))
    black = Image.new("RGB", rgba.size, (0, 0, 0))
    black.paste(rgba, (0, 0), rgba)
    return black.resize((size, size), Image.LANCZOS)


def turnaround_views(stage: Stage) -> dict[str, Path]:
    """The turnaround stage's framed views, front first; stops with a plain message when there are none."""
    result = stage.job_dir / "turnaround" / "result.json"
    made = json.loads(result.read_text()).get("outputs", {}) if result.is_file() else {}
    views = {view: stage.job_path(made[f"view_{view}"]) for view in PIXAL3D_VIEWS if made.get(f"view_{view}")}
    if "front" not in views or len(views) < 2 or not all(path.is_file() for path in views.values()):
        raise SystemExit("geometry: Pixal3D builds the rough shape from a turnaround, and this job has none. "
                         "Switch the Turnaround stage on, or set the rough-shape model to TRELLIS.2.")
    return views


def on_black(path: Path, size: int = 1024):
    """A framed view with transparency, laid on black as Pixal3D was trained."""
    from PIL import Image

    with Image.open(path) as opened:
        rgba = opened.convert("RGBA")
    black = Image.new("RGB", rgba.size, (0, 0, 0))
    black.paste(rgba, (0, 0), rgba)
    return black.resize((size, size), Image.LANCZOS) if black.size != (size, size) else black


def trellis_workflow(seed: int, views: tuple[str, ...] = ()) -> tuple[dict, dict, dict]:
    """The shape half of ComfyUI's own TRELLIS.2 template, with its remesh step: one closed mesh.

    With ``views``, the same graph as ComfyUI's "Pixal3D: Multi Views to 3D" template instead: the
    Pixal3D multi-view model, conditioned on view_<name>.png for each view, at the same steps."""
    graph: dict[str, dict] = {}

    def node(key: str, kind: str, **inputs) -> list:
        graph[key] = {"class_type": kind, "inputs": inputs}
        return [key, 0]

    def sample(key: str, model: list, source: str, latent: list, steps: int, scheduler: str) -> list:
        return node(key, "KSampler", model=model, seed=seed, steps=steps, cfg=7.5, sampler_name="euler", scheduler=scheduler,
                    positive=[source, 0], negative=[source, 1], latent_image=latent, denoise=1.0)

    vae = node("vae", "VAELoader", vae_name=TRELLIS_FILES["the TRELLIS.2 shape decoder"][1])
    if views:
        unet = node("unet", "UNETLoader", unet_name=PIXAL3D_FILES["the Pixal3D multi-view INT8 weights"][1], weight_dtype="default")
        dino = node("dino", "CLIPVisionLoader", clip_name=PIXAL3D_FILES["the DINOv3 encoder with NAF"][1])
        node("cond", "Pixal3DMultiViewConditioning", clip_vision_model=dino, fov=PIXAL3D_FOV,
             **{view: node(f"image_{view}", "LoadImage", image=f"view_{view}.png") for view in views})
    else:
        unet = node("unet", "UNETLoader", unet_name=TRELLIS_FILES["the TRELLIS.2 INT8 weights"][1], weight_dtype="default")
        dino = node("dino", "CLIPVisionLoader", clip_name=TRELLIS_FILES["the DINOv3 image encoder"][1])
        node("cond", "Trellis2Conditioning", clip_vision_model=dino, image=node("image", "LoadImage", image="reference.png"))
    # Guidance is switched off for the last part of each run and rescaled, as the original pipeline does.
    first = node("first_cfg", "CFGOverride", model=unet, cfg=1.0, start_percent=0.667, end_percent=1.0)
    first = node("first_rescale", "RescaleCFG", model=first, multiplier=0.7)
    first = node("first_shift", "ModelSamplingSD3", model=first, shift=5.0)
    later = node("later_cfg", "CFGOverride", model=unet, cfg=1.0, start_percent=0.769, end_percent=1.0)
    later = node("later_rescale", "RescaleCFG", model=later, multiplier=0.5)
    structure = sample("structure", first, "cond", node("empty", "EmptyTrellis2LatentStructure", batch_size=1), 12, "normal")
    voxel = node("voxel", "VaeDecodeStructureTrellis2", samples=structure, vae=vae, resolution="32")
    node("shape_stage", "Trellis2ShapeStage", positive=["cond", 0], negative=["cond", 1], voxel=voxel)
    shape = sample("shape", later, "shape_stage", ["shape_stage", 2], 20, "normal")
    node("up_stage", "Trellis2UpsampleStage", positive=["shape_stage", 0], negative=["shape_stage", 1],
         shape_latent=shape, vae=vae, target_resolution=1024)
    fine = sample("fine", later, "up_stage", ["up_stage", 2], 12, "simple")
    mesh = node("mesh", "VaeDecodeShapeTrellis", samples=fine, vae=vae)
    # TRELLIS.2 hands back a thin double-walled shell; this makes one watertight surface of it.
    closed = node("remesh", "RemeshMesh", **{
        "mesh": mesh, "resolution": 768, "sign_mode": "solid", "sign_mode.fill": 20.0, "sign_mode.qef": False,
        "band": 1.0, "project_back": 0.0, "fix_poles": False, "smooth_iters": 20, "drop_small_components": 0.01,
        "precluster_max_verts": 20_000_000})
    node("save", "SaveGLB", mesh=closed, filename_prefix="trellis")
    labels = {"structure": "Laying out the shape", "shape": "Shaping", "fine": "Refining the shape",
              "mesh": "Building the mesh", "remesh": "Closing the mesh"}
    weights = {"structure": 6.0, "shape": 8.0, "fine": 12.0, "mesh": 6.0, "remesh": 8.0}
    return graph, labels, weights


def step_coarse_trellis(stage: Stage) -> None:
    """TRELLIS.2 (INT8, on the private ComfyUI): cut-out -> rough mesh. Or Pixal3D: turnaround views -> rough mesh."""
    started = time.monotonic()
    import shutil

    import numpy as np
    import pyfqmr
    import trimesh
    from comfylib import Comfy, newest

    pixal3d = stage.params["rough_model"] == "pixal3d"
    if pixal3d:
        views = turnaround_views(stage)
        stage.log("Pixal3D from " + ", ".join(stage.relative(path) for path in views.values()))
        inputs = {f"view_{view}.png": on_black(path) for view, path in views.items()}
    else:
        source = cutout_image(stage) or find_image(stage)
        stage.log(f"TRELLIS.2 from {stage.relative(source)}")
        inputs = {"reference.png": trellis_frame(source)}
    model_name = "Pixal3D" if pixal3d else "TRELLIS.2"
    for old in stage.out_dir.glob("coarse*.glb"):
        old.unlink()
    count = max(1, int(stage.params["candidates"]))
    seed = int(stage.params["seed"])

    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    model_paths = work / "model_paths.yaml"
    model_paths.write_text(COMFY_MODEL_PATHS.read_text() + f"trellis:\n  base_path: {COMFY_MODELS}\n  clip_vision: clip_vision\n")

    faces, extracted = [], []
    stage.progress("coarse", 0.02, f"Starting {model_name}")
    progress = ComfyProgress(stage, "coarse", 0.04, 0.34 / count)
    comfy = Comfy(progress, work, stage.out_dir / "comfy.log", python=str(COMFY_PYTHON), model_paths=model_paths)
    try:
        for name, image in inputs.items():
            image.save(comfy.dirs["input"] / name)
        comfy.wait_ready()
        for number in range(1, count + 1):
            progress.low = 0.04 + 0.34 * (number - 1) / count
            progress.prefix = "" if count == 1 else f"Rough shape {number} of {count}: "
            graph, labels, weights = trellis_workflow(seed + number - 1, tuple(views) if pixal3d else ())
            comfy.run(graph, labels, weights, timeout_minutes=20, expected_seconds=60.0)
            made = newest(comfy.dirs["output"], "trellis", ".glb")
            if made is None:
                raise SystemExit(f"geometry: {model_name} finished without writing a mesh; see geometry/comfy.log")
            mesh = trimesh.load(made, force="mesh", process=False)
            made.unlink()
            extracted.append(int(len(mesh.faces)))
            if len(mesh.faces) > TRELLIS_FACES:
                simplifier = pyfqmr.Simplify()
                simplifier.setMesh(np.asarray(mesh.vertices), np.asarray(mesh.faces))
                simplifier.simplify_mesh(target_count=TRELLIS_FACES, aggressiveness=5, preserve_border=True, verbose=False)
                vertices, triangles, _ = simplifier.getMesh()
                mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
            else:
                mesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)
            mesh.export(coarse_file(stage, number))
            faces.append(int(len(mesh.faces)))
    finally:
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)
    report = {"seconds": round(time.monotonic() - started, 1), "faces": faces[0], "faces_extracted": extracted[0],
              "candidates": count, "seeds": [seed + i for i in range(count)],
              "model": "pixal3d-multiview-int8" if pixal3d else "trellis2-int8"}
    if pixal3d:
        report["views"] = list(views)
    (stage.out_dir / "coarse.json").write_text(json.dumps(report, indent=2))


def step_enhance(stage: Stage) -> None:
    """Qwen-Image-2.1-Turbo: photo -> surface normal map used as the detail reference."""
    started = time.monotonic()
    sys.path.insert(0, str(VENDOR))
    from infer import generate_reference_image, load_qwen_editor  # upstream helpers
    from PIL import Image

    image = find_image(stage)
    stage.progress("enhance", 0.30, "Loading Qwen-Image")
    editor = load_qwen_editor("cuda")
    stage.progress("enhance", 0.34, "Generating normal map")
    with Image.open(image) as original:
        reference = generate_reference_image(editor, original, int(stage.params["seed"]), "cuda")
    reference.save(stage.out_dir / "reference.png")
    write_step_report(stage, "enhance", started)


def step_refine(stage: Stage) -> None:
    """Direct3D-V3: rough mesh + reference image -> detailed mesh."""
    started = time.monotonic()
    sys.path.insert(0, str(VENDOR))
    import torch
    from direct3d import Direct3DV3Pipeline
    from direct3d.pipeline import DEFAULT_MODEL_ID, RESOLUTIONS

    p = stage.params
    coarse = pick_coarse(stage)
    reference, foreground = pick_reference(stage)

    resolution = int(p["resolution"])
    stages = tuple(r for r in RESOLUTIONS if r <= resolution)
    stage.progress("refine", 0.40, f"Loading Direct3D-V3 stages {stages}")
    # The constructor is used directly so that only the stages that will run
    # are downloaded and loaded (from_pretrained always loads all three).
    # A local DINOv3 copy (scripts/convert-dinov3.py) avoids the gated download;
    # without it the encoder named in the model index is fetched from the Hub.
    local_encoder = ROOT / "models" / "dinov3-vith16plus"
    encoder = str(local_encoder) if (local_encoder / "config.json").is_file() else None
    pipe = Direct3DV3Pipeline(
        DEFAULT_MODEL_ID, image_encoder=encoder, torch_dtype=None, revision=None, local_files_only=False, stages=stages
    )
    # Newer transformers renamed the DINOv3 position module; the pinned
    # Direct3D-V3 code still asks for the old name.
    backbone = pipe._encoder.backbone
    if not hasattr(backbone, "rope_embeddings"):
        backbone.rope_embeddings = backbone.rotary_emb

    if p["one_stage_on_gpu"]:
        # Relies on pipeline internals of the pinned commit: mark the pipeline
        # as on the GPU without moving the denoisers, then move each denoiser
        # across only for the duration of its own stage.
        pipe.device = torch.device("cuda", torch.cuda.current_device())
        run_stage = pipe._generate_stage

        def run_stage_alone(vertices, faces, pixels, res, *args, **kwargs):
            _, denoiser = pipe._denoisers[res]
            denoiser.to(pipe.device)
            try:
                return run_stage(vertices, faces, pixels, res, *args, **kwargs)
            finally:
                denoiser.cpu()
                torch.cuda.empty_cache()

        pipe._generate_stage = run_stage_alone
    else:
        pipe.to("cuda")

    def on_step(res: int, completed: int, total: int) -> None:
        index = stages.index(res)
        fraction = 0.45 + 0.5 * (index + completed / max(total, 1)) / len(stages)
        stage.progress("refine", round(fraction, 3), f"Stage {res}: step {completed}/{total}")

    target_faces = int(p["target_faces"]) or None
    image: object = str(reference)
    if foreground is not None:
        from PIL import Image

        with Image.open(foreground) as opened:
            image = opened.convert("RGBA")
    mesh = pipe(
        image,
        str(coarse),
        resolution=resolution,
        num_inference_steps=p.get("steps"),
        guidance_scale=p.get("cfg"),
        seed=int(p["seed"]),
        max_tokens=int(p["max_tokens"]),
        target_faces=target_faces,
        background_removed=foreground is not None,
        on_sampling_step=on_step,
    )
    stage.progress("refine", 0.97, "Writing detailed mesh")
    out = stage.out_dir / "mesh.glb"
    mesh.export(out)
    uv = getattr(mesh.visual, "uv", None)
    write_step_report(
        stage,
        "refine",
        started,
        faces=int(len(mesh.faces)),
        vertices=int(len(mesh.vertices)),
        has_uvs=bool(uv is not None and len(uv) == len(mesh.vertices)),
        bounds=[[round(float(x), 5) for x in row] for row in mesh.bounds],
        reference=reference_label(stage, reference),
        stages=list(stages),
        model="direct3d-v3",
    )


def hi3d_missing() -> str | None:
    """What is not there yet for Hi3D, or None when everything is."""
    needed = {
        "the private ComfyUI (scripts/setup-texture.sh)": COMFY_PYTHON,
        "its model paths file (scripts/setup-texture.sh)": COMFY_MODEL_PATHS,
        "the Hi3D node pack": HI3D_NODES / "ComfyUI-Hi3D" / "nodes_hi3d.py",
        "the Hi3D INT8 weights": COMFY_MODELS / "checkpoints" / HI3D_CHECKPOINT,
        **{f"the image encoder {name}": COMFY_MODELS / "clip_vision" / name for name in HI3D_ENCODERS.values()},
    }
    missing = [what for what, path in needed.items() if not path.is_file()]
    return ", ".join(missing) if missing else None


def hi3d_frame(path: Path):
    """The photo framed the way Hi3D was trained: a square on the subject, on white, with a 1.2x margin."""
    from PIL import Image, ImageOps

    with Image.open(path) as opened:
        rgba = ImageOps.exif_transpose(opened).convert("RGBA")
    box = rgba.getchannel("A").getbbox()
    if box is not None:
        left, upper, right, lower = box
        side = max(right - left, lower - upper)
        left -= (side - (right - left)) // 2
        upper -= (side - (lower - upper)) // 2
        rgba = rgba.crop((left, upper, left + side, upper + side))
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, (0, 0), rgba)
    side = int(max(white.size) * 1.2)
    framed = Image.new("RGB", (side, side), (255, 255, 255))
    framed.paste(white, ((side - white.width) // 2, (side - white.height) // 2))
    return framed


def hi3d_workflow(passes: list[int], steps: int, seed: int) -> tuple[dict, dict, dict]:
    """The ComfyUI graph for the passes, with a label and a progress weight per node."""
    graph: dict[str, dict] = {}
    labels = {"model": "Loading Hi3D", "condition": "Reading the photo", "save": "Saving the mesh"}
    weights = {"model": 4.0, "condition": 3.0, "save": 3.0}

    def node(node_id: str, class_type: str, **inputs) -> list:
        graph[node_id] = {"class_type": class_type, "inputs": inputs}
        return [node_id, 0]

    node("model", "Hi3DCheckpointLoader", ckpt_name=HI3D_CHECKPOINT)
    dino = node("dino", "CLIPVisionLoader", clip_name=HI3D_ENCODERS["dino"])
    clip = node("clip", "CLIPVisionLoader", clip_name=HI3D_ENCODERS["clip"])
    image = node("image", "LoadImage", image="reference.png")
    node("condition", "Hi3DConditioning", dino_vision=dino, clip_vision=clip, image=image)
    file_3d = node("file", "Load3DAdvanced", model_file="rough.glb", viewport_state={}, width=512, height=512)
    mesh = node("rough", "Get3DComponents", model_3d=file_3d)
    for res in passes:
        # Each pass builds on the mesh of the one before it.
        node(f"voxels{res}", "Hi3DRefineStage", positive=["condition", 0], negative=["condition", 1], mesh=mesh, resolution=str(res))
        latent = node(f"sample{res}", "Hi3DSampler", model=["model", 0], positive=[f"voxels{res}", 0],
                      negative=[f"voxels{res}", 1], latent=[f"voxels{res}", 2], seed=seed, steps=steps)
        mesh = node(f"decode{res}", "VAEDecodeHi3D", samples=latent, vae=["model", 1])
        labels.update({f"voxels{res}": f"Pass {res}", f"sample{res}": f"Pass {res}", f"decode{res}": f"Building the {res} mesh"})
        weights[f"sample{res}"], weights[f"decode{res}"] = (w * steps / 25.0 if i == 0 else w for i, w in enumerate(HI3D_PASSES[res]))
    node("save", "SaveGLB", mesh=mesh, filename_prefix="hi3d")
    return graph, labels, weights


class ComfyProgress:
    """Passes ComfyUI's progress on as one part of this stage's own."""

    def __init__(self, stage: Stage, step: str, low: float, span: float) -> None:
        self.stage, self.name, self.log = stage, stage.name, stage.log
        self.step, self.low, self.span, self.prefix = step, low, span, ""

    def progress(self, step: str, fraction: float | None = None, message: str | None = None) -> None:
        self.stage.progress(self.step, round(self.low + self.span * (fraction or 0.0), 3),
                            f"{self.prefix}{message}" if message and self.prefix else message)


def step_refine_hi3d(stage: Stage) -> None:
    """Hi3D (INT8, on the private ComfyUI): rough mesh + reference image -> detailed mesh."""
    started = time.monotonic()
    import shutil
    import threading

    import numpy as np
    import trimesh
    from comfylib import Comfy, newest

    p = stage.params
    coarse = pick_coarse(stage)
    reference, foreground = pick_reference(stage)
    resolution = int(p["resolution"])
    passes = [res for res in HI3D_PASSES if res <= resolution]

    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    # The project's model folders, plus the two Hi3D reads and the folder its node pack is in.
    model_paths = work / "model_paths.yaml"
    model_paths.write_text(
        COMFY_MODEL_PATHS.read_text()
        + f"hi3d:\n  base_path: {COMFY_MODELS}\n  checkpoints: checkpoints\n  clip_vision: clip_vision\n"
        + f"hi3d_nodes:\n  base_path: {HI3D_NODES.parent}\n  custom_nodes: {HI3D_NODES.name}\n"
    )

    def gpu_used() -> int | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20, check=True).stdout
            return int(out.split()[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None

    gpu_before, gpu_peak, watching = gpu_used(), [0], threading.Event()

    def watch_gpu() -> None:
        while not watching.wait(1.0):
            gpu_peak[0] = max(gpu_peak[0], gpu_used() or 0)

    stage.progress("refine", 0.40, f"Starting Hi3D for passes {tuple(passes)}")
    comfy = Comfy(ComfyProgress(stage, "refine", 0.42, 0.48), work, stage.out_dir / "comfy.log", python=str(COMFY_PYTHON), model_paths=model_paths)
    threading.Thread(target=watch_gpu, daemon=True).start()
    try:
        hi3d_frame(foreground or reference).save(comfy.dirs["input"] / "reference.png")
        # Any mesh format in, plain GLB out: scene transforms applied, materials left behind.
        rough = trimesh.load(coarse, force="mesh", process=False)
        trimesh.Trimesh(vertices=rough.vertices, faces=rough.faces, process=False).export(comfy.dirs["input"] / "rough.glb")
        comfy.wait_ready()
        graph, labels, weights = hi3d_workflow(passes, int(p.get("steps") or 25), int(p["seed"]))
        comfy.run(graph, labels, weights, timeout_minutes=30, expected_seconds=sum(sum(HI3D_PASSES[res]) for res in passes) + 20)
        made = newest(comfy.dirs["output"], "hi3d", ".glb")
        if made is None:
            raise SystemExit("geometry: Hi3D finished without writing a mesh; see geometry/comfy.log")
        mesh = trimesh.load(made, force="mesh", process=False)
    finally:
        watching.set()
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)

    # The node pack hands back every triangle it extracted, already placed on the rough shape.
    extracted = int(len(mesh.faces))
    target_faces = int(p["target_faces"])
    if target_faces and extracted > target_faces:
        import pyfqmr

        stage.progress("refine", 0.92, f"Reducing {extracted} triangles to {target_faces}")
        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(np.asarray(mesh.vertices), np.asarray(mesh.faces))
        simplifier.simplify_mesh(target_count=target_faces, aggressiveness=5, preserve_border=True, verbose=False)
        vertices, faces, _ = simplifier.getMesh()
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    else:
        mesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)

    stage.progress("refine", 0.97, "Writing detailed mesh")
    mesh.export(stage.out_dir / "mesh.glb")
    report = {
        "seconds": round(time.monotonic() - started, 1),
        "gpu_added_mib": max(0, gpu_peak[0] - gpu_before) if gpu_before is not None else None,
        "faces": int(len(mesh.faces)),
        "faces_extracted": extracted,
        "vertices": int(len(mesh.vertices)),
        "has_uvs": False,
        "bounds": [[round(float(x), 5) for x in row] for row in mesh.bounds],
        "reference": reference_label(stage, reference),
        "stages": passes,
        "model": "hi3d-int8",
    }
    (stage.out_dir / "refine.json").write_text(json.dumps(report, indent=2))


STEPS = {"coarse": step_coarse, "coarse_trellis": step_coarse_trellis, "enhance": step_enhance, "refine": step_refine, "refine_hi3d": step_refine_hi3d}


# -- orchestration -------------------------------------------------------------


def plan_steps(stage: Stage) -> list[str]:
    p = stage.params
    want = p["steps_to_run"]
    own_coarse = bool(p.get("coarse_mesh"))
    steps: list[str] = []
    if want in ("all", "coarse") and not own_coarse:
        steps.append("coarse_trellis" if p["rough_model"] in ("trellis2", "pixal3d") else "coarse")
    if want in ("all", "refine"):
        if p["enhance"] and not p.get("clay_image"):
            steps.append("enhance")
        steps.append("refine_hi3d" if p["detail_model"] == "hi3d" else "refine")
    return steps


def orchestrate(stage: Stage) -> None:
    resolved = stage.out_dir / "params.resolved.json"
    resolved.write_text(json.dumps(stage.params, indent=2))
    steps = plan_steps(stage)
    stage.log(f"steps: {', '.join(steps) or 'none'}")

    # Checked before anything runs, so a missing set-up is reported at once.
    if "refine_hi3d" in steps and (missing := hi3d_missing()):
        raise SystemExit(f"geometry: Hi3D is not set up ({missing} not found). Run scripts/setup-hi3d.sh, "
                         "or set the detail model back to Direct3D-V3.")
    if "coarse_trellis" in steps and stage.params["rough_model"] == "pixal3d":
        if missing := trellis_missing(PIXAL3D_FILES):
            raise SystemExit(f"geometry: Pixal3D is not set up ({missing} not found). Run scripts/setup-trellis.sh "
                             "and scripts/setup-pixal3d.sh, or set the rough-shape model to TRELLIS.2.")
        turnaround_views(stage)
    elif "coarse_trellis" in steps and (missing := trellis_missing()):
        raise SystemExit(f"geometry: TRELLIS.2 is not set up ({missing} not found). Run scripts/setup-trellis.sh, "
                         "or set the rough-shape model to VecShape.")
    for step in steps:
        stage.require_free_gpu(step)
        env = {**os.environ, STEP_ENV: step}
        code = subprocess.call(
            [sys.executable, str(Path(__file__).resolve()), "--job", str(stage.job_dir), "--params", str(resolved)],
            env=env,
        )
        if code != 0:
            stage.emit("error", step=step, exit_code=code)
            raise SystemExit(code if code > 0 else 1)

    outputs: dict[str, str] = {}
    metrics: dict[str, object] = {}
    own_coarse = optional_path(stage, "coarse_mesh")
    coarse = own_coarse or coarse_file(stage, 1)
    if coarse.is_file():
        outputs["coarse_mesh"] = stage.relative(coarse)
    if own_coarse is None:
        for number in range(2, 9):
            if coarse_file(stage, number).is_file():
                outputs[f"coarse_mesh_{number}"] = stage.relative(coarse_file(stage, number))
    refined = "refine" in steps or "refine_hi3d" in steps
    if (stage.out_dir / "mesh.glb").is_file() and refined:
        outputs["mesh"] = stage.relative(stage.out_dir / "mesh.glb")
    if (stage.out_dir / "reference.png").is_file() and "enhance" in steps:
        outputs["reference"] = stage.relative(stage.out_dir / "reference.png")
    for step in ({"refine_hi3d": "refine", "coarse_trellis": "coarse"}.get(step, step) for step in steps):
        report = stage.out_dir / f"{step}.json"
        if report.is_file():
            metrics[step] = json.loads(report.read_text())
    stage.finish(outputs, metrics)


def main() -> None:
    stage = Stage(STAGE_DIR)
    step = os.environ.get(STEP_ENV)
    if step is None:
        orchestrate(stage)
    elif step in STEPS:
        STEPS[step](stage)
    else:
        raise SystemExit(f"geometry: unknown step {step!r}")


if __name__ == "__main__":
    main()
