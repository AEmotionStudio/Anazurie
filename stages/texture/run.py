"""Texture stage: prepared mesh + reference photo -> textured PBR GLB (UltraTex).

Starts this stage's own ComfyUI (core nodes only) on a free local port for the
length of the job, submits one workflow, collects the files and stops the
server again, so GPU and system memory are fully released afterwards.

The workflow is ComfyUI's built-in UltraTex template rebuilt for headless use:
the template's browser-driven "Load 3D" camera is replaced by a Create Camera
Info node, everything else follows the template.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
EXTRA_VIEWS = ("right", "back", "left", "top", "bottom")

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
from comfylib import Comfy, newest  # noqa: E402
from stagelib import Stage  # noqa: E402


def build_workflow(p: dict, mesh_name: str, image_name: str, extra_views: dict[str, str], unwrap: bool = False) -> dict:
    """The UltraTex graph in ComfyUI API format. Values are literals or [node id, output index]."""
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
            views[f"extra_views.{name}"] = reference(f"reference_{name}", filename)
    conditioning = node(
        "conditioning", "UltraTexConditioning", conditioning=empty_prompt, vae=vae, normals=["normals", 0],
        masks=["normals", 1], reference=front, reference_mask=front_mask, **views,
    )
    latent = node("latent", "EmptyFlux2LatentImage", width=r, height=r, batch_size=6)

    def paint(name: str, model: list, pass_seed: int, steps: int) -> list:
        sampled = node(f"sample_{name}", "KSampler", model=model, seed=pass_seed, steps=steps, cfg=1.0,
                       sampler_name="euler", scheduler="simple", positive=conditioning, negative=conditioning,
                       latent_image=latent, denoise=1.0)
        decoded = node(f"decode_{name}", "VAEDecode", samples=sampled, vae=vae)
        return node(f"bake_{name}", "BakeTextureFromViews", mesh=mesh, images=decoded, resolution=t,
                    blend_exponent=4.0, fill_unseen=bool(p["fill_unseen"]), camera_info=rig)

    albedo = paint("albedo", model_albedo, seed, int(p["steps_albedo"]))
    albedo_saved = node("save_albedo", "SaveImageAdvanced", images=albedo, filename_prefix="albedo",
                        **png, **{"format.channels": "auto"})
    maps = {"base_color": albedo_saved}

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


# -- live progress labels ---------------------------------------------------------

STEP_LABELS = {
    "unet": "Loading the texture model",
    "reference_mask": "Cutting the subject out of the photo",
    "unwrap": "Unwrapping UVs",
    "normals": "Rendering the six views",
    "sample_albedo": "Painting colour",
    "decode_albedo": "Decoding colour views",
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
    comfy = Comfy(stage, work, stage.out_dir / "comfy.log")
    try:
        mesh_name = f"mesh{mesh_path.suffix.lower()}"
        image_name = f"reference{image_path.suffix.lower()}"
        shutil.copyfile(mesh_path, comfy.dirs["input"] / mesh_name)
        shutil.copyfile(image_path, comfy.dirs["input"] / image_name)
        extra: dict[str, str] = {}
        for view in EXTRA_VIEWS:
            path = pick_image(stage, f"view_{view}")
            if path is not None:
                extra[view] = f"reference_{view}{path.suffix.lower()}"
                shutil.copyfile(path, comfy.dirs["input"] / extra[view])

        comfy.wait_ready()
        unwrap = p["unwrap"] == "always" or (p["unwrap"] == "auto" and not glb_has_uvs(mesh_path))
        stage.log(f"unwrap in this stage: {unwrap}")
        workflow = build_workflow(p, mesh_name, image_name, extra, unwrap)
        (stage.out_dir / "workflow.json").write_text(json.dumps(workflow, indent=2))

        stage.progress("queue", 0.03, "Submitting workflow")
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
    finally:
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)

    stage.finish(outputs, {"bytes": (stage.out_dir / "textured.glb").stat().st_size, "extra_views": sorted(extra)})


if __name__ == "__main__":
    main()
