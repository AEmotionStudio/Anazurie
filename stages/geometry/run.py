"""Geometry stage: photo -> rough mesh (VecShape) -> detailed mesh (Direct3D-V3).

Upstream's infer.py loads VecShape, Qwen-Image and all Direct3D-V3 stages onto
the GPU together. That does not suit a 12 GB card, so this entry point runs
each step in its own process (coarse, enhance, refine), which hands all GPU
and system memory back between steps. It also makes "check the rough mesh
before refining" a matter of running the steps separately.

The parent process only orchestrates; a child is the same script started with
STUDIO_GEOMETRY_STEP set.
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
    coarse = optional_path(stage, "coarse_mesh") or coarse_file(stage, int(p["pick"]))
    if not coarse.is_file():
        raise SystemExit(f"geometry: rough shape {coarse.name} does not exist; run the rough-shape step first")
    stage.log(f"rough shape: {stage.relative(coarse)}")
    # Reference for the detail pass, best first: the user's own clay image, the
    # enhance stage's normal map, this stage's own Qwen output, the photo.
    reference = optional_path(stage, "clay_image")
    if reference is None:
        enhanced = stage.job_dir / "enhance" / "result.json"
        if enhanced.is_file():
            made = json.loads(enhanced.read_text()).get("outputs", {}).get("reference")
            if made and stage.job_path(made).is_file():
                reference = stage.job_path(made)
    if reference is None:
        generated = stage.out_dir / "reference.png"
        reference = generated if (p["enhance"] and generated.is_file()) else find_image(stage)
    stage.log(f"detail reference: {stage.relative(reference)}")
    # The photo itself is the reference: use its cut-out instead of removing the background again.
    foreground = cutout_image(stage) if reference == find_image(stage) else None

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
        stage.log(f"using the cut-out: {stage.relative(foreground)}")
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
        reference=stage.relative(reference) if reference.is_relative_to(stage.job_dir) else str(reference),
        stages=list(stages),
    )


STEPS = {"coarse": step_coarse, "enhance": step_enhance, "refine": step_refine}


# -- orchestration -------------------------------------------------------------


def plan_steps(stage: Stage) -> list[str]:
    p = stage.params
    want = p["steps_to_run"]
    own_coarse = bool(p.get("coarse_mesh"))
    steps: list[str] = []
    if want in ("all", "coarse") and not own_coarse:
        steps.append("coarse")
    if want in ("all", "refine"):
        if p["enhance"] and not p.get("clay_image"):
            steps.append("enhance")
        steps.append("refine")
    return steps


def orchestrate(stage: Stage) -> None:
    resolved = stage.out_dir / "params.resolved.json"
    resolved.write_text(json.dumps(stage.params, indent=2))
    steps = plan_steps(stage)
    stage.log(f"steps: {', '.join(steps) or 'none'}")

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
    if (stage.out_dir / "mesh.glb").is_file() and "refine" in steps:
        outputs["mesh"] = stage.relative(stage.out_dir / "mesh.glb")
    if (stage.out_dir / "reference.png").is_file() and "enhance" in steps:
        outputs["reference"] = stage.relative(stage.out_dir / "reference.png")
    for step in steps:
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
