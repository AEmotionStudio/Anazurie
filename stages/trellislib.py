"""TRELLIS.2 and Pixal3D on the project's ComfyUI: files, picture framing and graphs.

Shared by the geometry stage, which takes the rough shape from them, and the
texture stage, which can take TRELLIS.2's colours. The same picture and seed
give the same shape, so the colours fit the rough shape made earlier.
"""

from __future__ import annotations

import json
from pathlib import Path

from stagelib import Stage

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
TRELLIS_TEXTURE_VAE = "trellis_2_texture_vae_bf16.safetensors"


def trellis_frame(path: Path, stage_name: str = "geometry", size: int = 1024):
    """The cut-out framed the way TRELLIS.2 was trained: a tight square on the subject, on black."""
    from PIL import Image, ImageOps

    with Image.open(path) as opened:
        rgba = ImageOps.exif_transpose(opened).convert("RGBA")
    alpha = rgba.getchannel("A")
    if alpha.getextrema()[0] == 255:
        raise SystemExit(f"{stage_name}: TRELLIS.2 needs the object cut out. Leave the cut-out stage on, use a photo "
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
        raise SystemExit(f"{stage.name}: Pixal3D builds the rough shape from a turnaround, and this job has none. "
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


def trellis_workflow(seed: int, views: tuple[str, ...] = (), texture: dict | None = None) -> tuple[dict, dict, dict]:
    """The shape half of ComfyUI's own TRELLIS.2 template, with its remesh step: one closed mesh.

    With ``views``, the same graph as ComfyUI's "Pixal3D: Multi Views to 3D" template instead: the
    Pixal3D multi-view model, conditioned on view_<name>.png for each view, at the same steps.

    With ``texture``, the graph goes on to TRELLIS.2's own colours instead of closing the mesh, and
    bakes them onto the mesh files named in it: ``aligned`` (laid over the shape TRELLIS.2 builds)
    is what reads the colours, ``mesh`` (the same triangles and UVs, where they belong) gets them.
    ``size`` is the texture's width, ``vae`` the colour decoder's name."""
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
    if texture:
        node("paint_stage", "Trellis2TextureStage", positive=["up_stage", 0], negative=["up_stage", 1], shape_latent=fine)
        painted = node("paint", "KSampler", model=unet, seed=seed + 1, steps=12, cfg=1.0, sampler_name="euler", scheduler="normal",
                       positive=["paint_stage", 0], negative=["paint_stage", 1], latent_image=["paint_stage", 2], denoise=1.0)
        colours = node("colours", "VaeDecodeTextureTrellis", samples=painted, shape_subdivides=["mesh", 1],
                       vae=node("paint_vae", "VAELoader", vae_name=texture["vae"]))
        ours = {}
        for key in ("mesh", "aligned"):
            file_3d = node(f"load_{key}", "Load3DAdvanced", model_file=texture[key], viewport_state={}, width=512, height=512)
            ours[key] = node(f"ours_{key}", "Get3DComponents", model_3d=file_3d)
        node("bake", "BakeTextureFromVoxel", mesh=ours["aligned"], voxel_colors=colours, texture_size=texture["size"], reference_mesh=mesh)
        png = {"format": "png", "format.bit_depth": "8-bit", "format.input_color_space": "sRGB"}
        maps = {"base_color": node("save_albedo", "SaveImageAdvanced", images=["bake", 0], filename_prefix="albedo",
                                   **png, **{"format.channels": "auto"})}
        for output, key in ((1, "metallic"), (2, "roughness")):
            if texture["metallic_roughness"]:
                maps[key] = node(f"save_{key}", "SaveImageAdvanced", images=["bake", output], filename_prefix=key,
                                 **png, **{"format.channels": "grayscale (1 channel)"})
        node("save", "SaveGLB", mesh=node("apply", "ApplyTextureToMesh", mesh=ours["mesh"], **maps), filename_prefix="textured")
        labels = {"structure": "Laying out the shape", "shape": "Shaping", "fine": "Refining the shape", "mesh": "Building the mesh",
                  "paint": "Painting colour", "colours": "Decoding colour", "bake": "Baking colour onto the mesh", "save": "Writing the model"}
        weights = {"structure": 6.0, "shape": 8.0, "fine": 12.0, "mesh": 6.0, "paint": 10.0, "colours": 4.0, "bake": 8.0, "save": 3.0}
        return graph, labels, weights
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
