"""Geometry stage: photo -> rough mesh (TRELLIS.2, Pixal3D or VecShape) -> detailed mesh (Direct3D-V3 or Hi3D).

Upstream's infer.py loads VecShape, Qwen-Image and all Direct3D-V3 stages onto
the GPU together. That does not suit a 12 GB card, so this entry point runs
each step in its own process (coarse, refine), which hands all GPU
and system memory back between steps. It also makes "check the rough mesh
before refining" a matter of running the steps separately.

The parent process only orchestrates; a child is the same script started with
STUDIO_GEOMETRY_STEP set.

TRELLIS.2, the default rough-mesh model, and Pixal3D, its multi-view fine-tune that works
from the turnaround stage's views, run through stages/trellislib.py. Hi3D, the optional second
detail model, runs through stages/hi3dlib.py. Both use INT8 weights.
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
TRELLIS_FACES = 1_000_000  # the rough mesh is reduced to this; VecShape's are about this size
STEP_ENV = "STUDIO_GEOMETRY_STEP"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

# Weights go in the project's shared model folder. HF_HOME is left alone so
# the user's existing Hugging Face login is still found.
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "models" / "hf" / "hub"))
# Nothing is downloaded during a job: models come from `studio models`, after their licences were accepted.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(STAGE_DIR.parent))
import hi3dlib  # noqa: E402
import trellislib  # noqa: E402
from modelfiles import find_model_path  # noqa: E402
from stagelib import Stage, crashed  # noqa: E402
from trellislib import PIXAL3D_FILES, TRELLIS_FILES, on_black, trellis_frame, turnaround_views  # noqa: E402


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
    the photo.
    """
    reference = optional_path(stage, "clay_image")
    if reference is None:
        enhanced = stage.job_dir / "enhance" / "result.json"
        if enhanced.is_file():
            made = json.loads(enhanced.read_text()).get("outputs", {}).get("reference")
            if made and stage.job_path(made).is_file():
                reference = stage.job_path(made)
    if reference is None:
        reference = find_image(stage)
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


def reduced(vertices, faces, target: int):
    """A plain mesh with at most ``target`` triangles; 0 keeps them all."""
    import numpy as np
    import trimesh

    vertices, faces = np.asarray(vertices, np.float64), np.asarray(faces)
    if target and len(faces) > target:
        import pyfqmr

        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(vertices, faces)
        simplifier.simplify_mesh(target_count=target, aggressiveness=5, preserve_border=True, verbose=False)
        vertices, faces, _ = simplifier.getMesh()
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def trellis_missing(files: dict = TRELLIS_FILES) -> str | None:
    """What is not there yet for TRELLIS.2 (or Pixal3D, given its files), or None when everything is."""
    return ", ".join(what for what, (kind, name) in files.items() if find_model_path(kind, name) is None) or None


def step_coarse_trellis(stage: Stage) -> None:
    """TRELLIS.2 (INT8): cut-out -> rough mesh. Or Pixal3D: turnaround views -> rough mesh."""
    started = time.monotonic()
    import gc

    import torch
    from native.mesh import Mesh, remesh
    from picturelib import plainly

    pixal3d = stage.params["rough_model"] == "pixal3d"
    if pixal3d:
        views = turnaround_views(stage)
        stage.log("Pixal3D from " + ", ".join(stage.relative(path) for path in views.values()))
        pictures = {view: on_black(path) for view, path in views.items()}
    else:
        source = cutout_image(stage) or find_image(stage)
        stage.log(f"TRELLIS.2 from {stage.relative(source)}")
        pictures = trellis_frame(source, stage.name)
    for old in stage.out_dir.glob("coarse*.glb"):
        old.unlink()
    count = max(1, int(stage.params["candidates"]))
    seed = int(stage.params["seed"])

    stage.progress("coarse", 0.02, f"Starting {'Pixal3D' if pixal3d else 'TRELLIS.2'}")
    model = trellislib.Trellis(stage.name, pictures, trellislib.files(stage.name, pixal3d))
    faces, extracted = [], []
    for number in range(1, count + 1):
        prefix = "" if count == 1 else f"Rough shape {number} of {count}: "

        def report(message: str, done: float) -> None:
            stage.progress("coarse", round(0.04 + 0.34 * (number - 1 + done) / count, 3), prefix + message)

        shape = model.shape(seed + number - 1, lambda message, done: report(message, 0.6 * done))
        # TRELLIS.2 hands back a thin double-walled shell; this makes one watertight surface of it.
        with plainly(stage.name):
            report("Closing the mesh", 0.6)
            closed = remesh(Mesh(shape.points, shape.faces), report=lambda done: report("Closing the mesh", 0.6 + 0.3 * done))
        del shape
        gc.collect()
        torch.cuda.empty_cache()
        extracted.append(len(closed.faces))
        mesh = reduced(closed.vertices, closed.faces, TRELLIS_FACES)
        mesh.export(coarse_file(stage, number))
        faces.append(int(len(mesh.faces)))
    model.close()
    made = {"seconds": round(time.monotonic() - started, 1), "faces": faces[0], "faces_extracted": extracted[0],
              "candidates": count, "seeds": [seed + i for i in range(count)],
              "model": "pixal3d-multiview-int8" if pixal3d else "trellis2-int8"}
    if pixal3d:
        made["views"] = list(views)
    (stage.out_dir / "coarse.json").write_text(json.dumps(made, indent=2))


def tokens_that_fit(free_mib: float, resolution: int, released: bool = False) -> int:
    """How many tokens Direct3D-V3 1.1 can work on in this much graphics memory, with one of its passes on the card at a time.
    Through lean_forward.py the most is needed for making the mesh, or at 1536 for the sampling: at most 0.07 MiB a token in
    seven passes with 44,000 to 107,000 tokens. The sampling needs up to 5 GB however few they are; the stage does not start
    with less free. As released, fitted to 31 jobs at 1024 and one at 1536: a fixed part, and the same for each token."""
    if not released:
        return max(20000, int((free_mib - 350.0) / 0.07))
    fixed = 3400.0 if resolution > 1024 else 3100.0
    return max(20000, int((free_mib - 350.0 - fixed) / 0.0948))


def let_go(denoiser) -> None:
    """Free a denoiser's weights, on the card and in memory. Each is used for one stage only, holds about 6 GB, and the
    reduction of the finished mesh needs that memory: at 1536 it all took 17 GB together."""
    denoiser.to("meta")


class FastStages:
    """Stands in for the pipeline's `_generate_stage`: each denoiser runs through lean_forward.py, in INT8 when asked and
    where the card can. When the INT8 kernels fail, the pass is done again without them, from the same random numbers, and
    the job says so."""

    def __init__(self, stage: Stage, pipe, run_stage, int8: bool) -> None:
        self.stage, self.pipe, self.run_stage = stage, pipe, run_stage
        self.warning: str | None = None
        self.used: dict[str, str] = {}
        self.tokens: dict[str, int] = {}
        self.int8 = int8
        if int8:
            import int8_kernels
            import torch

            stage.log("checking the INT8 kernels (the first time, they are compiled)")
            reason = int8_kernels.ready(pipe.device)
            torch.cuda.empty_cache()  # the token budget goes by what is free
            if reason:
                self.without_int8(reason)

    def without_int8(self, reason: str) -> None:
        self.int8 = False
        self.warning = f"The detail pass ran at full precision instead of INT8, so it was slower. Reason: {reason}"
        self.stage.log(self.warning)

    def __call__(self, vertices, faces, pixels, res, sampling, generator, threshold, max_tokens, on_sampling_step):
        import gc

        import torch
        from lean_forward import FastDenoiser

        def on_step(of: int, completed: int, total: int) -> None:
            if completed == total:
                running.leave_card()
            on_sampling_step(of, completed, total)

        _, denoiser = self.pipe._denoisers[res]
        random = generator.get_state()
        while True:
            try:
                with FastDenoiser(denoiser, self.pipe.device, sampling, self.int8) as running:
                    made = self.run_stage(vertices, faces, pixels, res, sampling, generator, threshold, max_tokens, on_step)
                self.used[str(res)] = self.arithmetic
                self.tokens[str(res)] = running.tokens
                let_go(denoiser)
                return made
            except torch.OutOfMemoryError:  # without INT8 it needs more, not less
                raise
            except Exception as error:  # noqa: BLE001 - whatever Triton or the card says, the pass can be done without it
                if not self.int8:
                    raise
                self.without_int8(f"{type(error).__name__}: {' '.join(str(error).split())[:200]}")
            # Outside the handler, where the error no longer holds on to the failed pass's tensors.
            gc.collect()
            torch.cuda.empty_cache()
            generator.set_state(random)

    @property
    def arithmetic(self) -> str:
        return "int8" if self.int8 else "bf16"

    def report(self) -> dict:
        return {"arithmetic": self.used, "tokens": self.tokens, **({"warning": self.warning} if self.warning else {})}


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

    fast = p["detail_speed"] != "released" and p["one_stage_on_gpu"]
    ignored = {}
    if p["detail_speed"] == "int8" and not fast:
        ignored = {"warning": 'Detail speed "int8" was not used: it needs "Keep one stage on the GPU at a time".'}
        stage.log(ignored["warning"])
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
                let_go(denoiser)
                torch.cuda.empty_cache()

        pipe._generate_stage = FastStages(stage, pipe, run_stage, p["detail_speed"] == "int8") if fast else run_stage_alone
    else:
        pipe.to("cuda")

    def on_step(res: int, completed: int, total: int) -> None:
        index = stages.index(res)
        fraction = 0.45 + 0.5 * (index + completed / max(total, 1)) / len(stages)
        stage.progress("refine", round(fraction, 3), f"Stage {res}: step {completed}/{total}")

    budget = int(p["max_tokens"])
    if p["one_stage_on_gpu"]:
        room = tokens_that_fit(torch.cuda.mem_get_info()[0] / 2**20, resolution, released=not fast)
        if room < budget:
            stage.log(f"token budget lowered from {budget:,} to {room:,}, which is what the free graphics memory holds")
            budget = room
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
        max_tokens=budget,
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
        **{"token_budget": budget, "arithmetic": "as released", **ignored, **(pipe._generate_stage.report() if fast else {})},
    )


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


def step_refine_hi3d(stage: Stage) -> None:
    """Hi3D (INT8): rough mesh + reference image -> detailed mesh."""
    started = time.monotonic()
    import torch
    import trimesh

    p = stage.params
    coarse = pick_coarse(stage)
    reference, foreground = pick_reference(stage)
    resolution = int(p["resolution"])
    passes = [res for res in hi3dlib.PASSES if res <= resolution]

    stage.progress("refine", 0.40, f"Starting Hi3D for passes {tuple(passes)}")
    # Any mesh format in: scene transforms applied, materials left behind.
    rough = trimesh.load(coarse, force="mesh", process=False)
    vertices, faces = hi3dlib.refined(
        stage.name, hi3dlib.files(stage.name), hi3d_frame(foreground or reference), torch.tensor(rough.vertices, dtype=torch.float32),
        torch.tensor(rough.faces, dtype=torch.int32), passes, int(p["seed"]), int(p.get("steps") or hi3dlib.STEPS),
        lambda message, done: stage.progress("refine", round(0.42 + 0.48 * done, 3), message))

    # Hi3D hands back every triangle it extracted, already placed on the rough shape.
    extracted, target_faces = len(faces), int(p["target_faces"])
    if target_faces and extracted > target_faces:
        stage.progress("refine", 0.92, f"Reducing {extracted} triangles to {target_faces}")
    mesh = reduced(vertices, faces, target_faces)

    stage.progress("refine", 0.97, "Writing detailed mesh")
    mesh.export(stage.out_dir / "mesh.glb")
    report = {
        "seconds": round(time.monotonic() - started, 1),
        "gpu_added_mib": int(torch.cuda.max_memory_reserved() / 2**20),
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


STEPS = {"coarse": step_coarse, "coarse_trellis": step_coarse_trellis, "refine": step_refine, "refine_hi3d": step_refine_hi3d}


# -- orchestration -------------------------------------------------------------


FEWEST_FACES = 10000  # Direct3D-V3 refuses fewer


def plan_steps(stage: Stage) -> list[str]:
    p = stage.params
    want = p["steps_to_run"]
    own_coarse = bool(p.get("coarse_mesh"))
    steps: list[str] = []
    if want in ("all", "coarse") and not own_coarse:
        steps.append("coarse_trellis" if p["rough_model"] in ("trellis2", "pixal3d") else "coarse")
    if want in ("all", "refine"):
        steps.append("refine_hi3d" if p["detail_model"] == "hi3d" else "refine")
    return steps


def orchestrate(stage: Stage) -> None:
    resolved = stage.out_dir / "params.resolved.json"
    resolved.write_text(json.dumps(stage.params, indent=2))
    steps = plan_steps(stage)
    if 0 < int(stage.params["target_faces"]) < FEWEST_FACES:
        raise SystemExit(f"geometry: Output triangles must be 0 (keep all) or at least {FEWEST_FACES}. For a light model, set Triangles under "
                         "Clean-up, or make a low-poly mesh.")
    stage.log(f"steps: {', '.join(steps) or 'none'}")

    # Checked before anything runs, so a missing set-up is reported at once.
    if "refine_hi3d" in steps and (missing := hi3dlib.missing()):
        raise SystemExit(f"geometry: Hi3D is not set up ({', '.join(missing)} not found). Run `scripts/studio.sh models`, "
                         "or set the detail model back to Direct3D-V3.")
    if "coarse_trellis" in steps and stage.params["rough_model"] == "pixal3d":
        if missing := trellis_missing(PIXAL3D_FILES):
            raise SystemExit(f"geometry: Pixal3D is not set up ({missing} not found). Run "
                             "`scripts/studio.sh models`, or set the rough-shape model to TRELLIS.2.")
        turnaround_views(stage)
    elif "coarse_trellis" in steps and (missing := trellis_missing()):
        raise SystemExit(f"geometry: TRELLIS.2 is not set up ({missing} not found). Run `scripts/studio.sh models`, "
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
            if code < 0 or code > 128:  # ended by a signal, so it could not say so itself
                raise crashed(f"geometry: the {step} step stopped unexpectedly (code {code})")
            raise SystemExit(code)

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
    ran = [{"refine_hi3d": "refine", "coarse_trellis": "coarse"}.get(step, step) for step in steps]
    for step in ran:
        report = stage.out_dir / f"{step}.json"
        if report.is_file():
            metrics[step] = json.loads(report.read_text())
            if metrics[step].get("warning"):
                metrics["warnings"] = [metrics[step]["warning"]]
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
