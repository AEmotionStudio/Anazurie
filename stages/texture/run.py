"""Texture stage: prepared mesh + reference photo -> textured PBR GLB (UltraTex or TRELLIS.2).

UltraTex, on FLUX.2 klein 9B, paints the mesh from six sides (stages/ultratexlib.py),
the way ComfyUI's built-in template for it does. The paintings are then laid
back onto the mesh. The views from above and below are held against the four
sides first (poles.py), and a painting with made-up colours is done again with
another seed (invented.py).

TRELLIS.2, the openly licensed choice, is in trellis_paint.py.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

STAGE_DIR = Path(__file__).resolve().parent
OUTSIDE = "#0000FF"  # around the model in the pictures of what the sides make of it
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
EXTRA_VIEWS = ("right", "back", "left", "top", "bottom")  # the object's own sides, as the four views are named
# UltraTex names its sides the other way round: it calls the orbit's second camera "right", and that camera
# stands at +X, on the own left of an object that faces +Z.
ULTRATEX_SLOTS = {"right": "left", "left": "right"}

sys.path.insert(0, str(STAGE_DIR.parent))
import birefnetlib  # noqa: E402
import trellislib  # noqa: E402
import ultratexlib  # noqa: E402
from drawlib import Teller  # noqa: E402
from invented import LIMIT, TRIES, better, invented  # noqa: E402
from picturelib import plainly  # noqa: E402
from poles import compare  # noqa: E402
from stagelib import Stage  # noqa: E402
from trellis_paint import WORST_FIT, fit  # noqa: E402
from unseen import refill  # noqa: E402


# -- UltraTex -----------------------------------------------------------------------


def squared(path: Path, size: int):
    """A picture in the middle of a white square, as numbers from 0 to 1: size x size x 3."""
    import torch

    with Image.open(path) as opened:
        shades = np.asarray(ImageOps.exif_transpose(opened).convert("RGB")).astype(np.float32) / 255.0
    height, width = shades.shape[:2]
    scale = min(size / width, size / height)
    inner = int(height * scale), int(width * scale)
    down, right = (size - inner[0]) // 2, (size - inner[1]) // 2
    out = torch.ones(size, size, 3)
    out[down:down + inner[0], right:right + inner[1]] = torch.nn.functional.interpolate(
        torch.from_numpy(shades).movedim(-1, 0)[None], size=inner, mode="area")[0].movedim(0, -1)
    return out


def shades(picture) -> np.ndarray:
    """Numbers from 0 to 1 as the 8 bits of a picture file."""
    return (picture * 255).clamp(0, 255).byte().numpy()


def paint_views(stage: Stage, painter: ultratexlib.UltraTex, masks, shown: dict) -> tuple[int, object, dict[int, float]]:
    """Paints the colours, and again with the next seed while a side shows colours that the front does not have. Returns the
    seed to keep, its six views, and the largest share of such colours for each seed tried."""
    p = stage.params
    known = {i for i, view in enumerate(ultratexlib.VIEWS[:4]) if view in shown}
    models = [mask.numpy() > 0.5 for mask in masks[:4]]
    views, shares = {}, {}
    for i in range(TRIES):
        seed = int(p["seed"]) + i
        since, until = (0.25, 0.5) if i == 0 else (0.5 + 0.03 * (i - 1), 0.5 + 0.03 * i)
        tell = Teller(stage, "", "Painting colour", "Decoding colour views")
        views[seed] = painter.paint("albedo", seed, int(p["steps_albedo"]), tell.between(since, until))
        shares[seed] = round(max(invented([shades(view) for view in views[seed][:4]], models, known)), 4)
        if shares[seed] <= LIMIT:
            break
        stage.log(f"seed {seed}: {shares[seed]:.1%} of a side is in colours that the front does not have")
    seed = better(shares)
    return seed, views[seed], shares


def pole_masks(mesh, cameras: list, views, shown: dict, size: int) -> tuple[object, dict[str, float]]:
    """Where each of the six views counts, 6 x height x width from 0 to 1, and the share of those from above and below that
    does not. They are compared with what the four sides alone make of the model. A view with a photo of its own is not doubted."""
    import torch
    from native.mesh import bake_from_views, render

    colours, seen = bake_from_views(mesh, views[:4], cameras[:4], size)
    side = views.shape[1]
    colour, model = render(mesh, cameras[4:], side, side, "texture", OUTSIDE, colours)
    seen = render(mesh, cameras[4:], side, side, "texture", OUTSIDE, seen[..., None].expand(-1, -1, 3))[0]
    counts, shares = torch.ones(views.shape[:3]), {}
    for i, name in enumerate(ultratexlib.VIEWS[4:]):
        there = model[i].numpy() > 0
        if name not in shown:
            counts[4 + i] = torch.from_numpy(compare(shades(views[4 + i]), shades(colour[i]), shades(seen[i])[..., 0] / 255.0, there))
        shares[name] = round(float((counts[4 + i] < 0.5).sum() / max(1, there.sum())), 4)
    return counts, shares


def paint_with_ultratex(stage: Stage, mesh, image: Path, given: dict[str, Path]) -> tuple[dict, dict]:
    """The pictures for the mesh by name, with "seen", how well each place of them was seen; and what to note in the result."""
    from native import packed
    from native.mesh import bake_from_views, orbit_camera, render, rig

    p = stage.params
    size, texture_size = int(p["view_resolution"]), int(p["texture_size"])
    where, remover = ultratexlib.files(stage.name), birefnetlib.file(stage.name)
    stage.progress("work", 0.14, "Rendering the six views")
    cameras = rig(orbit_camera(mesh, float(p["front_yaw"]), float(p["camera_distance"]), float(p["camera_fov"])), poles=True)
    normals, masks = render(mesh, cameras, size, size, "world normal", "#ffffff")
    shown = {"front": squared(image, size), **{ULTRATEX_SLOTS.get(view, view): squared(path, size) for view, path in given.items()}}
    stage.progress("work", 0.15, "Cutting the subject out of the photo")
    remove = birefnetlib.BiRefNet(stage.name, remover)
    front_mask = remove.solid(shown["front"])
    del remove
    packed.free()

    painter = ultratexlib.UltraTex(stage.name, where, normals, masks, shown, front_mask, Teller(stage, "", "", "").between(0.18, 0.25))
    seed, views, shares = paint_views(stage, painter, masks, shown)
    stage.progress("work", 0.56, "Comparing the views")
    counts, overruled = pole_masks(mesh, cameras, views, shown, min(texture_size, 2048))
    surface = None
    if p["metallic_roughness"]:
        tell = Teller(stage, "", "Painting metal and roughness", "Decoding metal and roughness views")
        surface = painter.paint("surface", seed + 3, int(p["steps_metallic_roughness"]), tell.between(0.58, 0.88))
    painter.close()

    def baked(views, since: float, label: str):
        return bake_from_views(mesh, views, cameras, texture_size, fill_unseen=bool(p["fill_unseen"]), masks=counts,
                               report=lambda done: stage.progress("work", round(since + 0.03 * done, 3), label))

    made = {}
    made["albedo"], seen = baked(views, 0.88, "Baking colour onto the mesh")
    if p["fill_unseen"]:
        made["seen"] = seen
    if surface is not None:
        packed_maps, _ = baked(surface, 0.91, "Baking metal and roughness onto the mesh")
        made["roughness"], made["metallic"] = packed_maps[..., 1], packed_maps[..., 2]
    return made, {"extra_views": sorted(given), "invented": shares, "seed": seed, "poles_overruled": overruled}


# -- TRELLIS.2 ----------------------------------------------------------------------


def rough_shape(stage: Stage) -> tuple[Path, int, object]:
    """The job's rough shape, the seed it was made with, and what it was made from: one picture, or views by name."""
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
        return path, made["seeds"][pick - 1], {view: trellislib.on_black(drawn) for view, drawn in trellislib.turnaround_views(stage).items()}
    cutout = stage.job_dir / "cutout" / "cutout.png"
    source = cutout if cutout.is_file() else pick_image(stage, "image")
    return path, made["seeds"][pick - 1], trellislib.trellis_frame(source, stage.name)


def paint_with_trellis(stage: Stage, mesh) -> tuple[dict, dict]:
    """The pictures for the mesh by name, and what to note in the result."""
    import torch
    from native.mesh import Mesh, bake_from_voxels, load_mesh

    p = stage.params
    rough, seed, pictures = rough_shape(stage)
    where = trellislib.files(stage.name, isinstance(pictures, dict), colours=True)
    scale, shift, left = fit(mesh, load_mesh(rough))
    stage.log(f"fitted over {stage.relative(rough)}: scale {scale.round(4).tolist()}, shift {shift.round(4).tolist()}, distance {left:.4f}")
    if left > WORST_FIT:
        raise SystemExit("texture: the mesh does not match the rough shape of this job, so TRELLIS.2's colours would land in the "
                         "wrong places. Use UltraTex for this one.")
    aligned = dataclasses.replace(mesh, vertices=(mesh.vertices.double() * torch.from_numpy(scale) + torch.from_numpy(shift)).float())
    tell = Teller(stage, "", "", "")
    model = trellislib.Trellis(stage.name, pictures, where, tell.between(0.14, 0.18))
    shape = model.shape(seed, tell.between(0.18, 0.68))
    colours = model.colours(shape, seed, tell.between(0.68, 0.86))
    model.close()
    made = dict(zip(("albedo", "metallic", "roughness"), bake_from_voxels(
        aligned, colours.coords, colours.numbers, colours.side, int(p["texture_size"]), Mesh(shape.points, shape.faces),
        report=lambda done: stage.progress("work", round(0.86 + 0.08 * done, 3), "Baking colour onto the mesh"))))
    return made if p["metallic_roughness"] else {"albedo": made["albedo"]}, {"extra_views": [], "fit": round(left, 5), "seed": seed}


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
    given = {view: path for view in EXTRA_VIEWS if (path := pick_image(stage, f"view_{view}"))}
    if p["drawn_views"] and not given:
        given = drawn_views(stage)
    unwrap_it = p["unwrap"] == "always" or (p["unwrap"] == "auto" and not glb_has_uvs(mesh_path))
    stage.log(f"unwrap in this stage: {unwrap_it}")
    stage.require_free_gpu("start")

    from native.mesh import apply_textures, load_mesh, save_glb, unwrap

    stage.progress("start", 0.0, "Reading the model")
    texture_size = int(p["texture_size"])
    with plainly(stage.name):
        try:
            mesh = load_mesh(mesh_path)
            if unwrap_it:
                mesh = unwrap(mesh, texture_size, max(1, texture_size // 512),
                              report=lambda done: stage.progress("unwrap", round(0.02 + 0.12 * done, 3), "Unwrapping UVs"))
        except ValueError as error:  # the mesh tools say in plain words what is wrong with a mesh
            raise SystemExit(f"texture: {error}") from None
        if mesh.uvs is None:
            raise SystemExit("texture: the model has no UVs to paint on. Set Make UVs to auto.")
        made, metrics = paint_with_trellis(stage, mesh) if painter == "trellis2" else paint_with_ultratex(stage, mesh, image_path, given)
        stage.progress("work", 0.94, "Writing the model")
        model = stage.out_dir / "textured.glb"
        save_glb(apply_textures(mesh, made["albedo"], made.get("metallic"), made.get("roughness")), model)

    seen = made.pop("seen", None)
    pictures = {name: shades(picture) for name, picture in made.items()}
    if seen is not None:
        stage.progress("unseen", 0.97, "Colouring the places no view shows")
        redone, share = refill(model, shades(seen) / np.float32(255))
        metrics["poorly_seen_share"] = round(share, 4)
        pictures["albedo"] = redone["albedo"]
        if "surface" in redone:
            pictures["roughness"], pictures["metallic"] = redone["surface"][..., 1], redone["surface"][..., 2]
    for name, picture in pictures.items():
        Image.fromarray(picture).save(stage.out_dir / f"{name}.png", compress_level=6)
    outputs = {"mesh": stage.relative(model), **{name: stage.relative(stage.out_dir / f"{name}.png") for name in ("albedo", "roughness", "metallic") if name in pictures}}
    stage.finish(outputs, {"bytes": model.stat().st_size, "model": painter, **metrics})


if __name__ == "__main__":
    main()
