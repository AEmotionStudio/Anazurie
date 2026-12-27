"""Texture stage: prepared mesh + reference photo -> textured PBR GLB (UltraTex or TRELLIS.2).

Starts this stage's own ComfyUI (core nodes only) on a free local port for the
length of the job, submits one workflow, collects the files and stops the
server again, so GPU and system memory are fully released afterwards.

The workflow is ComfyUI's built-in UltraTex template rebuilt for headless use:
the template's browser-driven "Load 3D" camera is replaced by a Create Camera
Info node, everything else follows the template.

TRELLIS.2, the openly licensed choice, is in trellis_paint.py.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

STAGE_DIR = Path(__file__).resolve().parent
SIDE_MASK = "all.png"
OUTSIDE = "#0000FF"  # around the model in the picture of how well the sides see it, which is grey itself
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
EXTRA_VIEWS = ("right", "back", "left", "top", "bottom")  # the object's own sides, as the four views are named
# UltraTex's node names its sides the other way round: it calls the orbit's second camera "right", and that camera
# stands at +X, on the own left of an object that faces +Z.
ULTRATEX_SLOTS = {"right": "left", "left": "right"}
ULTRATEX_VIEWS = ("front", "right", "back", "left", "top", "bottom")  # its painted views, by its names

MODELS = {
    "unet": "flux-2-klein-base-9b_int8_convrot.safetensors",
    "lora_distill": "flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors",
    "lora_albedo": "ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors",
    "lora_mr": "ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors",
    "empty_prompt": "flux-2-klein-9b_empty_prompt.safetensors",
    "vae": "ultratex_flux2_vae_fp32.safetensors",
    "birefnet": "birefnet.safetensors",
}

sys.path.insert(0, str(STAGE_DIR.parent))
from comfylib import MODEL_PATHS, Comfy, need_model, newest  # noqa: E402
from invented import LIMIT, TRIES, better, invented  # noqa: E402
from poles import compare  # noqa: E402
from stagelib import Stage  # noqa: E402
from unseen import refill  # noqa: E402


def build_workflow(p: dict, mesh_name: str, image_name: str, extra_views: dict[str, str], unwrap: bool = False,
                   pole_masks: list[str] | None = None) -> dict:
    """The UltraTex graph in ComfyUI API format. Values are literals or [node id, output index]. Without `pole_masks` it
    stops at the painted colours and what the four sides alone make of the model; with them, pictures of where the views
    from above and below count, it paints the rest and writes the model. The
    pictures of the first part carry the seed in their names, so that several can be tried."""
    r = int(p["view_resolution"])
    t = int(p["texture_size"])
    seed = int(p["seed"])
    png = {"format": "png", "format.bit_depth": "8-bit", "format.input_color_space": "sRGB"}

    g: dict[str, dict] = {}

    def node(node_id: str, class_type: str, **inputs) -> list:
        g[node_id] = {"class_type": class_type, "inputs": inputs}
        return [node_id, 0]

    # Model: FLUX.2 Klein 9B with block-sparse attention, wearing the UltraTex LoRAs.
    unet = node("unet", "UNETLoader", unet_name=MODELS["unet"], weight_dtype="default")
    sparse = node(
        "sparse", "BlockSparseAttention", model=unet, selection="sla", **{"selection.keep_percent": 20.0},
        start_percent=0.0, end_percent=1.0, dense_blocks="", min_tokens=12288, extra_tokens=256,
        sink_conditioning="exact_kv_and_rows", verbose=False,
    )
    distill = node("lora_distill", "LoraLoaderModelOnly", model=sparse, lora_name=MODELS["lora_distill"], strength_model=0.5)
    model_albedo = node("lora_albedo", "LoraLoaderModelOnly", model=distill, lora_name=MODELS["lora_albedo"], strength_model=1.0)
    empty_prompt = node("empty_prompt", "ConditioningLoader", conditioning_name=MODELS["empty_prompt"])
    vae = node("vae", "VAELoader", vae_name=MODELS["vae"])

    # Reference photo: padded to a square on white, with a foreground mask.
    def reference(node_id: str, filename: str) -> list:
        image = node(f"{node_id}_load", "LoadImage", image=filename)
        return node(node_id, "ResizeAndPadImage", image=image, target_width=r, target_height=r,
                    padding_color="white", interpolation="area")

    front = reference("reference", image_name)
    bg_model = node("bg_model", "LoadBackgroundRemovalModel", bg_removal_name=MODELS["birefnet"])
    front_mask = node("reference_mask", "RemoveBackground", bg_removal_model=bg_model, image=front)

    # Mesh and the six-camera rig (four sides, top, bottom) starting at the front.
    file_3d = node("load_mesh", "Load3DAdvanced", model_file=mesh_name, viewport_state={}, width=r, height=r)
    mesh = node("mesh", "Get3DComponents", model_3d=file_3d)
    if unwrap:
        # ComfyUI's GPU unwrap: seconds where a CPU unwrap takes minutes.
        mesh = node("unwrap", "UnwrapMesh", mesh=mesh, segmenter="pec", resolution=t,
                    padding=max(1, t // 512), weld_distance=0.0)
    camera = node(
        "camera", "CreateCameraInfo", mode="orbit",
        **{"mode.yaw": float(p["front_yaw"]), "mode.pitch": 0.0, "mode.distance": float(p["camera_distance"])},
        target_x=0.0, target_y=0.0, target_z=0.0, roll=0.0, fov=float(p["camera_fov"]), zoom=1.0,
        camera_type="perspective", mesh=mesh,
    )
    rig = node("rig", "CreateCameraOrbit", camera_info=camera, count=4, yaw=360.0, pitch=0.0, poles="top and bottom")
    node("normals", "RenderMesh", mesh=mesh, mode="world normal", width=r, height=r, background="#ffffff", camera_info=rig)

    views = {"extra_views": "off"}
    if extra_views:
        views = {"extra_views": "on"}
        for name, filename in extra_views.items():
            views[f"extra_views.{ULTRATEX_SLOTS.get(name, name)}"] = reference(f"reference_{name}", filename)
    conditioning = node(
        "conditioning", "UltraTexConditioning", conditioning=empty_prompt, vae=vae, normals=["normals", 0],
        masks=["normals", 1], reference=front, reference_mask=front_mask, **views,
    )
    latent = node("latent", "EmptyFlux2LatentImage", width=r, height=r, batch_size=6)

    if pole_masks:
        shown = node("sides_count", "RepeatImageBatch", image=node("side_mask", "LoadImage", image=SIDE_MASK), amount=4)
        for i, name in enumerate(pole_masks):
            shown = node(f"with_pole_{i}", "ImageBatch", image1=shown, image2=node(f"pole_mask_{i}", "LoadImage", image=name))
        shown = node("masks", "ImageToMask", image=shown, channel="red")

    def painted(name: str, model: list, pass_seed: int, steps: int) -> list:
        sampled = node(f"sample_{name}", "KSampler", model=model, seed=pass_seed, steps=steps, cfg=1.0,
                       sampler_name="euler", scheduler="simple", positive=conditioning, negative=conditioning,
                       latent_image=latent, denoise=1.0)
        return node(f"decode_{name}", "VAEDecode", samples=sampled, vae=vae)

    def paint(name: str, model: list, pass_seed: int, steps: int) -> list:
        return node(f"bake_{name}", "BakeTextureFromViews", mesh=mesh, images=painted(name, model, pass_seed, steps), resolution=t,
                    blend_exponent=4.0, fill_unseen=bool(p["fill_unseen"]), camera_info=rig, mask=shown)

    if not pole_masks:
        views = painted("albedo", model_albedo, seed, int(p["steps_albedo"]))
        around = node("around", "CreateCameraOrbit", camera_info=camera, count=4, yaw=360.0, pitch=0.0, poles="none")
        sides = node("bake_sides", "BakeTextureFromViews", mesh=mesh, images=node("sides", "ImageFromBatch", image=views, batch_index=0, length=4),
                     resolution=min(t, 2048), blend_exponent=4.0, fill_unseen=True, camera_info=around)
        for name, texture in (("colour", sides), ("seen", node("sides_seen", "MaskToImage", mask=["bake_sides", 1]))):
            render = node(f"render_{name}", "RenderMesh", mesh=mesh, mode="texture", width=r, height=r, background=OUTSIDE, camera_info=rig, texture=texture)
            node(f"save_{name}", "SaveImageAdvanced", images=node(f"poles_{name}", "ImageFromBatch", image=render, batch_index=4, length=2),
                 filename_prefix=f"pole_{name}_{seed}", **png, **{"format.channels": "auto"})
        node("save_painted", "SaveImageAdvanced", images=views, filename_prefix=f"painted_{seed}", **png, **{"format.channels": "auto"})
        node("save_outline", "SaveImageAdvanced", images=node("outline", "MaskToImage", mask=["normals", 1]), filename_prefix=f"outline_{seed}",
             **png, **{"format.channels": "auto"})
        return g

    albedo = paint("albedo", model_albedo, seed, int(p["steps_albedo"]))
    albedo_saved = node("save_albedo", "SaveImageAdvanced", images=albedo, filename_prefix="albedo",
                        **png, **{"format.channels": "auto"})
    maps = {"base_color": albedo_saved}
    if p["fill_unseen"]:
        seen = node("confidence", "MaskToImage", mask=["bake_albedo", 1])
        node("save_confidence", "SaveImageAdvanced", images=seen, filename_prefix="confidence", **png, **{"format.channels": "auto"})

    if p["metallic_roughness"]:
        model_mr = node("lora_mr", "LoraLoaderModelOnly", model=sparse, lora_name=MODELS["lora_mr"], strength_model=1.0)
        packed = paint("mr", model_mr, seed + 3, int(p["steps_metallic_roughness"]))
        node("split_mr", "SplitImageChannels", image=packed)
        grey = {**png, "format.channels": "grayscale (1 channel)"}
        maps["roughness"] = node("save_roughness", "SaveImageAdvanced", images=["split_mr", 1], filename_prefix="roughness", **grey)
        maps["metallic"] = node("save_metallic", "SaveImageAdvanced", images=["split_mr", 2], filename_prefix="metallic", **grey)

    textured = node("apply", "ApplyTextureToMesh", mesh=mesh, **maps)
    node("save_glb", "SaveGLB", mesh=textured, filename_prefix="textured")
    return g


# -- TRELLIS.2 ----------------------------------------------------------------------


def uv_workflow(mesh_name: str, unwrap: bool, texture_size: int) -> dict:
    """The mesh, unwrapped if need be, as one plain GLB with UVs."""
    graph = {"load": {"class_type": "Load3DAdvanced", "inputs": {"model_file": mesh_name, "viewport_state": {}, "width": 512, "height": 512}},
             "mesh": {"class_type": "Get3DComponents", "inputs": {"model_3d": ["load", 0]}}}
    if unwrap:
        graph["unwrap"] = {"class_type": "UnwrapMesh", "inputs": {"mesh": ["mesh", 0], "segmenter": "pec", "resolution": texture_size,
                                                                  "padding": max(1, texture_size // 512), "weld_distance": 0.0}}
    graph["save"] = {"class_type": "SaveGLB", "inputs": {"mesh": ["unwrap" if unwrap else "mesh", 0], "filename_prefix": "uv"}}
    return graph


def rough_shape(stage: Stage) -> tuple[Path, int, tuple[str, ...], dict]:
    """The job's rough shape, the seed it was made with, and the pictures it was made from, by file name."""
    from trellislib import on_black, trellis_frame, turnaround_views

    result = stage.previous_result("geometry")
    report = stage.job_dir / "geometry" / "coarse.json"
    made = json.loads(report.read_text()) if report.is_file() else {}
    own = bool(result.get("params", {}).get("coarse_mesh"))
    if own or made.get("model") not in ("trellis2-int8", "pixal3d-multiview-int8"):
        raise SystemExit("texture: TRELLIS.2 can only colour a model whose rough shape came from TRELLIS.2 or Pixal3D. "
                         "Use UltraTex for this one, or choose another rough-shape model.")
    pick = max(1, int(result["params"].get("pick") or 1)) if int(made.get("candidates", 1)) > 1 else 1
    path = stage.job_dir / "geometry" / ("coarse.glb" if pick == 1 else f"coarse_{pick}.glb")
    if not path.is_file():
        raise SystemExit(f"texture: {stage.relative(path)} is gone; run the Shape step again")
    if made["model"] == "pixal3d-multiview-int8":
        views = turnaround_views(stage)
        return path, made["seeds"][pick - 1], tuple(views), {f"view_{v}.png": on_black(p) for v, p in views.items()}
    cutout = stage.job_dir / "cutout" / "cutout.png"
    source = cutout if cutout.is_file() else pick_image(stage, "image")
    return path, made["seeds"][pick - 1], (), {"reference.png": trellis_frame(source, stage.name)}


def paint_with_trellis(stage: Stage, comfy: Comfy, mesh_name: str, unwrap: bool) -> dict:
    """Runs the TRELLIS.2 graphs; the files end up in ComfyUI's output folder under the same names as UltraTex's."""
    from trellis_paint import WORST_FIT, Glb, fit
    from trellislib import TRELLIS_TEXTURE_VAE, trellis_workflow

    p = stage.params
    rough, seed, views, pictures = rough_shape(stage)
    for name, picture in pictures.items():
        picture.save(comfy.dirs["input"] / name)
    vae = need_model("texture", "vae", TRELLIS_TEXTURE_VAE, "the TRELLIS.2 texture")
    comfy.wait_ready()
    stage.progress("unwrap", 0.02, "Unwrapping UVs")
    comfy.run(uv_workflow(mesh_name, unwrap, int(p["texture_size"])), {}, {}, int(p["timeout_minutes"]), expected_seconds=200.0)
    made = newest(comfy.dirs["output"], "uv", ".glb")
    if made is None:
        raise SystemExit("texture: ComfyUI finished but wrote no unwrapped mesh")
    shutil.copyfile(made, comfy.dirs["input"] / "uv.glb")
    ours = Glb(made)
    scale, shift, left = fit(ours, Glb(rough))
    stage.log(f"fitted over {stage.relative(rough)}: scale {scale.round(4).tolist()}, shift {shift.round(4).tolist()}, distance {left:.4f}")
    if left > WORST_FIT:
        raise SystemExit("texture: the mesh does not match the rough shape of this job, so TRELLIS.2's colours would land in the "
                         "wrong places. Use UltraTex for this one.")
    ours.save_moved(ours.vertices * scale + shift, comfy.dirs["input"] / "aligned.glb")
    graph, labels, weights = trellis_workflow(seed, views, {
        "mesh": "uv.glb", "aligned": "aligned.glb", "vae": vae, "size": int(p["texture_size"]),
        "metallic_roughness": bool(p["metallic_roughness"])})
    (stage.out_dir / "workflow.json").write_text(json.dumps(graph, indent=2))
    comfy.run(graph, labels, weights, int(p["timeout_minutes"]), expected_seconds=90.0)
    return {"fit": round(left, 5), "seed": seed}


# -- live progress labels ---------------------------------------------------------

STEP_LABELS = {
    "unet": "Loading the texture model",
    "reference_mask": "Cutting the subject out of the photo",
    "unwrap": "Unwrapping UVs",
    "normals": "Rendering the six views",
    "sample_albedo": "Painting colour",
    "decode_albedo": "Decoding colour views",
    "bake_sides": "Comparing the views",
    "bake_albedo": "Baking colour onto the mesh",
    "sample_mr": "Painting metal and roughness",
    "decode_mr": "Decoding metal and roughness views",
    "bake_mr": "Baking metal and roughness onto the mesh",
    "save_glb": "Writing the model",
}
STEP_WEIGHTS = {"UNETLoader": 4.0, "UnwrapMesh": 4.0, "BakeTextureFromViews": 3.0, "RemoveBackground": 2.0,
                "VAEDecode": 2.0, "SaveGLB": 2.0, "RenderMesh": 1.0}


# -- stage ------------------------------------------------------------------------


def pick_image(stage: Stage, key: str) -> Path | None:
    value = stage.params.get(key)
    if value:
        path = stage.job_path(value)
        if not path.is_file():
            raise SystemExit(f"texture: {key} not found: {path}")
        return path
    if key != "image":
        return None
    found = sorted(p for p in (stage.job_dir / "input").glob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not found:
        raise SystemExit(f"texture: no image in {stage.job_dir / 'input'}")
    return found[0]


def pictures(comfy: Comfy, name: str, seed: int) -> list[np.ndarray]:
    """What the first part of the graph saved under this name, in order."""
    return [np.asarray(Image.open(path).convert("RGB")) for path in sorted(comfy.dirs["output"].rglob(f"{name}_{seed}_*.png"))]


def paint_views(stage: Stage, comfy: Comfy, p: dict, names: tuple, extra: dict[str, str]) -> tuple[int, dict[int, float]]:
    """The first part of the graph, and again with the next seed while a side shows colours that the front does not have.
    Returns the seed to keep and the largest share of such colours for each one tried."""
    known = {0} | {ULTRATEX_VIEWS.index(ULTRATEX_SLOTS.get(view, view)) for view in extra} & {1, 2, 3}
    shares: dict[int, float] = {}
    for i in range(TRIES):
        seed = int(p["seed"]) + i
        since, until = (0.05, 0.4) if i == 0 else (0.4 + 0.02 * (i - 1), 0.4 + 0.02 * i)
        comfy.run(build_workflow({**p, "seed": seed}, *names), STEP_LABELS, STEP_WEIGHTS, int(p["timeout_minutes"]), until=until, since=since)
        sides, outlines = pictures(comfy, "painted", seed)[:4], pictures(comfy, "outline", seed)[:4]
        shares[seed] = round(max(invented(sides, [outline[..., 0] > 127 for outline in outlines], known)), 4)
        if shares[seed] <= LIMIT:
            break
        stage.log(f"seed {seed}: {shares[seed]:.1%} of a side is in colours that the front does not have")
    return better(shares), shares


def pole_masks(comfy: Comfy, extra: dict[str, str], seed: int) -> tuple[list[str], dict[str, float]]:
    """Write where the views from above and below count, as pictures for the graph. Returns their names and the share of
    each view that does not. A view with a photo of its own is not doubted."""
    found = {"painted": pictures(comfy, "painted", seed)[4:], "colour": pictures(comfy, "pole_colour", seed), "seen": pictures(comfy, "pole_seen", seed)}
    names, shares = [], {}
    for i, side in enumerate(("top", "bottom")):
        painted, colour, seen = (found[key][i] for key in ("painted", "colour", "seen"))
        model = seen[..., 2] < seen[..., 0].astype(int) + 128
        counts = np.ones(painted.shape[:2]) if side in extra else compare(painted, colour, seen[..., 0] / 255.0, model)
        names.append(f"counts_{side}.png")
        Image.fromarray(np.round(counts * 255).astype(np.uint8)).convert("RGB").save(comfy.dirs["input"] / names[-1])
        shares[side] = round(float((counts < 0.5).sum() / max(1, model.sum())), 4)
    Image.new("RGB", painted.shape[1::-1], "white").save(comfy.dirs["input"] / SIDE_MASK)
    return names, shares


def drawn_views(stage: Stage) -> dict[str, Path]:
    """The sides and the back as Four views drew them, if it ran."""
    result = stage.job_dir / "turnaround" / "result.json"
    made = json.loads(result.read_text()).get("outputs", {}) if result.is_file() else {}
    paths = {view: stage.job_path(made[f"view_{view}"]) for view in EXTRA_VIEWS if made.get(f"view_{view}")}
    return {view: path for view, path in paths.items() if path.is_file()}


def glb_has_uvs(path: Path) -> bool:
    """True when a GLB carries texture coordinates. Other formats count as having none."""
    import struct

    try:
        with open(path, "rb") as fh:
            magic, _version, _length = struct.unpack("<4sII", fh.read(12))
            chunk_length, chunk_type = struct.unpack("<I4s", fh.read(8))
            if magic != b"glTF" or chunk_type != b"JSON":
                return False
            document = json.loads(fh.read(chunk_length))
    except (OSError, ValueError, struct.error):
        return False
    return any(
        "TEXCOORD_0" in primitive.get("attributes", {})
        for mesh in document.get("meshes", [])
        for primitive in mesh.get("primitives", [])
    )


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    painter = stage.model_choice("painter")

    if p.get("input_mesh"):
        mesh_path = stage.job_path(p["input_mesh"])
    else:
        mesh_path = stage.job_path(stage.previous_result("bridge")["outputs"]["mesh"])
    if not mesh_path.is_file():
        raise SystemExit(f"texture: mesh not found: {mesh_path}")
    image_path = pick_image(stage, "image")
    # The cut-out stage's object-on-white picture, when there is one: the
    # background remover below then finds the same outline the user checked.
    flat = stage.job_dir / "cutout" / "flat.png"
    if (stage.job_dir / "cutout" / "result.json").is_file() and flat.is_file():
        made = json.loads((stage.job_dir / "cutout" / "result.json").read_text()).get("outputs", {}).get("flat")
        if made and stage.job_path(made) == flat:
            image_path = flat
            stage.log("reference: the cut-out on white")
    stage.require_free_gpu("start")

    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    stage.progress("start", 0.0, "Starting ComfyUI")
    model_paths = None
    if painter == "trellis2":
        work.mkdir(parents=True)
        model_paths = work / "model_paths.yaml"
        models = STAGE_DIR.parent.parent / "models" / "comfy"
        model_paths.write_text(MODEL_PATHS.read_text() + f"trellis:\n  base_path: {models}\n  clip_vision: clip_vision\n")
    comfy = Comfy(stage, work, stage.out_dir / "comfy.log", model_paths=model_paths)
    try:
        mesh_name = f"mesh{mesh_path.suffix.lower()}"
        image_name = f"reference{image_path.suffix.lower()}"
        shutil.copyfile(mesh_path, comfy.dirs["input"] / mesh_name)
        shutil.copyfile(image_path, comfy.dirs["input"] / image_name)
        extra: dict[str, str] = {}
        given = {view: pick_image(stage, f"view_{view}") for view in EXTRA_VIEWS}
        if p["drawn_views"] and not any(given.values()):
            given = drawn_views(stage)
        for view in EXTRA_VIEWS:
            path = given.get(view)
            if path is not None:
                extra[view] = f"reference_{view}{path.suffix.lower()}"
                shutil.copyfile(path, comfy.dirs["input"] / extra[view])

        unwrap = p["unwrap"] == "always" or (p["unwrap"] == "auto" and not glb_has_uvs(mesh_path))
        stage.log(f"unwrap in this stage: {unwrap}")
        if not unwrap and mesh_path.suffix.lower() == ".glb" and not glb_has_uvs(mesh_path):
            raise SystemExit("texture: the model has no UVs to paint on. Set Make UVs to auto.")
        metrics: dict[str, object] = {"model": painter}
        if painter == "trellis2":
            metrics |= paint_with_trellis(stage, comfy, mesh_name, unwrap)
        else:
            comfy.wait_ready()
            stage.progress("queue", 0.03, "Submitting workflow")
            seed, metrics["invented"] = paint_views(stage, comfy, p, (mesh_name, image_name, extra, unwrap), extra)
            metrics["seed"] = seed
            names, metrics["poles_overruled"] = pole_masks(comfy, extra, seed)
            # The same server still has the model, the UVs and the painted colours, and only goes on from there.
            workflow = build_workflow({**p, "seed": seed}, mesh_name, image_name, extra, unwrap, names)
            (stage.out_dir / "workflow.json").write_text(json.dumps(workflow, indent=2))
            comfy.run(workflow, STEP_LABELS, STEP_WEIGHTS, int(p["timeout_minutes"]))

        stage.progress("collect", 0.96, "Collecting files")
        outputs: dict[str, str] = {}
        wanted = {"mesh": ("textured", ".glb", "textured.glb"), "albedo": ("albedo", ".png", "albedo.png"),
                  "roughness": ("roughness", ".png", "roughness.png"), "metallic": ("metallic", ".png", "metallic.png")}
        for key, (prefix, suffix, final_name) in wanted.items():
            source = newest(comfy.dirs["output"], prefix, suffix)
            if source is None:
                if key in ("mesh", "albedo"):
                    raise SystemExit(f"texture: ComfyUI finished but wrote no {final_name}")
                continue
            shutil.copyfile(source, stage.out_dir / final_name)
            outputs[key] = stage.relative(stage.out_dir / final_name)
        confidence = newest(comfy.dirs["output"], "confidence", ".png")
        seen = None
        if confidence:
            with Image.open(confidence) as picture:
                seen = np.asarray(picture.convert("L"), dtype=np.float32) / 255.0
    finally:
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)

    if seen is not None:
        stage.progress("unseen", 0.97, "Colouring the places no view shows")
        pictures, share = refill(stage.out_dir / "textured.glb", seen)
        metrics["poorly_seen_share"] = round(share, 4)
        for key, picture in (("albedo", pictures["albedo"]), ("roughness", pictures["surface"][..., 1] if "surface" in pictures else None),
                             ("metallic", pictures["surface"][..., 2] if "surface" in pictures else None)):
            if key in outputs and picture is not None:
                Image.fromarray(picture).save(stage.out_dir / f"{key}.png", compress_level=6)

    stage.finish(outputs, {"bytes": (stage.out_dir / "textured.glb").stat().st_size, "extra_views": sorted(extra) if painter == "ultratex" else [], **metrics})


if __name__ == "__main__":
    main()
