"""A mesh, read from and written to files.

Written after ComfyUI v0.48.2 (comfy_extras/nodes_mesh_io.py and nodes_save_3d.py, GPL-3.0). `load_mesh` stands for the
nodes Load3DAdvanced and Get3DComponents, `glb_bytes` and `save_glb` for SaveGLB. The files are the same to the byte, but
for the name of the program and the workflow, which ComfyUI writes into them.
"""

from __future__ import annotations

import json
import logging
import struct
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import gltf, objstl

FLOAT, UINT, VERTEX_BUFFER, INDEX_BUFFER = 5126, 5125, 34962, 34963
WIDTHS = {2: "VEC2", 3: "VEC3", 4: "VEC4"}


@dataclass
class Mesh:
    """One mesh. Everything but the first two may be missing; pictures are floats from 0 to 1."""

    vertices: torch.Tensor  # (N, 3)
    faces: torch.Tensor  # (M, 3)
    uvs: torch.Tensor | None = None  # (N, 2), v counted from the top of the picture as in glTF
    colors: torch.Tensor | None = None  # (N, 3 or 4), linear
    normals: torch.Tensor | None = None  # (N, 3)
    tangents: torch.Tensor | None = None  # (N, 4), w being the handedness
    texture: torch.Tensor | None = None  # (H, W, 3), the base colour
    metallic_roughness: torch.Tensor | None = None  # (H, W, 3): green is roughness, blue is metal
    normal_map: torch.Tensor | None = None  # (H, W, 3)
    emissive: torch.Tensor | None = None  # (H, W, 3)
    unlit: bool = False
    occlusion_in_mr: bool = False  # red of metallic_roughness holds occlusion
    material: dict | None = None  # factors, as gltf.extract_material names them


def _merged(parts: list[dict]) -> dict:
    """All parts as one. Missing UVs become 0 and missing colours white; normals and tangents stay only if all have them."""
    counts = [len(p["positions"]) for p in parts]
    starts = np.cumsum([0, *counts[:-1]])
    out = {"vertices": np.concatenate([p["positions"] for p in parts]),
           "faces": np.concatenate([p["faces"] + start for p, start in zip(parts, starts)]),
           "uvs": None, "colors": None, "normals": None, "tangents": None}
    if any(p["uvs"] is not None for p in parts):
        out["uvs"] = np.concatenate([p["uvs"] if p["uvs"] is not None else np.zeros((n, 2), np.float32) for p, n in zip(parts, counts)])
    width = max((p["colors"].shape[1] for p in parts if p["colors"] is not None), default=0)
    if width:
        colors = [p["colors"] if p["colors"] is not None else np.ones((n, width), np.float32) for p, n in zip(parts, counts)]
        out["colors"] = np.concatenate([np.concatenate([c, np.ones((len(c), width - c.shape[1]), np.float32)], axis=1) for c in colors])
    if all(p["normals"] is not None for p in parts):
        out["normals"] = np.concatenate([p["normals"] for p in parts])
        if all(p["tangents"] is not None for p in parts):
            out["tangents"] = np.concatenate([p["tangents"] for p in parts])
    return out


def _kind(path: Path, data: bytes) -> str:
    if data[:4] == b"glTF":
        return "glb"
    return path.suffix.lower().lstrip(".")


def load_mesh(path: Path) -> Mesh:
    """A GLB, glTF, OBJ or STL file as one mesh: every part of the scene, placed as the scene places it, with the pictures and
    factors of the first material. Raises ValueError with a plain reason for a file that cannot be read."""
    path = Path(path)
    data = path.read_bytes()
    kind = _kind(path, data)
    told: set[str] = set()

    def warn(key: str, message: str) -> None:
        if key not in told:
            told.add(key)
            logging.warning("%s: %s", path.name, message)

    look: dict = {}
    if kind in ("glb", "gltf"):
        folder = str(path.parent)
        document, buffers, parts = gltf.load_gltf(data, folder, warn)
        if not parts:
            raise ValueError(f"{path.name} has no triangles")
        used = [p["material"] for p in parts if p["material"] is not None]
        if len(set(used)) > 1:
            warn("materials", f"{len(set(used))} materials; only the first is kept")
        look = gltf.extract_material(document, buffers, folder, used[0] if used else None, warn)
    elif kind == "obj":
        parts = [objstl.load_obj(data)]
    elif kind == "stl":
        parts = [objstl.load_stl(data)]
    else:
        raise ValueError(f"{path.name} is not a GLB, glTF, OBJ or STL file")
    merged = _merged(parts)
    if merged["faces"].max() >= len(merged["vertices"]):
        raise ValueError(f"{path.name} is damaged: a triangle uses a point that is not there")
    pictures = ("texture", "metallic_roughness", "normal_map", "emissive")
    arrays = {**merged, **{key: look.get(key) for key in pictures}}
    return Mesh(**{key: None if value is None else torch.from_numpy(value) for key, value in arrays.items()},
                unlit=bool(look.get("unlit")), occlusion_in_mr=bool(look.get("occlusion_in_mr")), material=look.get("material") or None)


def _png(picture: torch.Tensor) -> bytes:
    out = BytesIO()
    pixels = (picture.clamp(0.0, 1.0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(pixels).save(out, format="PNG", compress_level=4)
    return out.getvalue()


def glb_bytes(mesh: Mesh) -> bytes:
    """The mesh as a GLB file. Pictures are written only for a mesh with UVs."""
    count = len(mesh.vertices)
    if count == 0:
        raise ValueError("the mesh is empty")
    vertices = mesh.vertices.cpu().numpy().astype(np.float32)
    faces = mesh.faces.cpu().numpy().astype(np.int64)
    if faces.size and (faces.min() < 0 or faces.max() >= count):
        raise ValueError("a triangle of the mesh uses a point that is not there")
    attributes = {}
    for name, values in (("TEXCOORD_0", mesh.uvs), ("COLOR_0", mesh.colors), ("NORMAL", mesh.normals), ("TANGENT", mesh.tangents)):
        if values is not None:
            if len(values) != count:
                raise ValueError(f"the mesh has {count} points, but {len(values)} values of {name}")
            attributes[name] = values.cpu().numpy().astype(np.float32)
    if "COLOR_0" in attributes:
        attributes["COLOR_0"] = np.clip(attributes["COLOR_0"], 0.0, 1.0)

    parts: list[bytes] = []
    views: list[dict] = []
    accessors: list[dict] = []
    size = 0

    def view(data: bytes, target: int | None = None) -> int:
        nonlocal size
        views.append({"buffer": 0, "byteOffset": size, "byteLength": len(data), **({"target": target} if target else {})})
        parts.append(data + b"\0" * (-len(data) % 4))
        size += len(parts[-1])
        return len(views) - 1

    def attribute(values: np.ndarray, **more) -> int:
        accessors.append({"bufferView": view(values.tobytes(), VERTEX_BUFFER), "byteOffset": 0, "componentType": FLOAT,
                          "count": count, "type": WIDTHS[values.shape[1]], **more})
        return len(accessors) - 1

    primitive = {"attributes": {"POSITION": attribute(vertices, max=vertices.max(axis=0).tolist(), min=vertices.min(axis=0).tolist())},
                 "indices": 1, "mode": 4}
    accessors.append({"bufferView": view(faces.astype(np.uint32).tobytes(), INDEX_BUFFER), "byteOffset": 0, "componentType": UINT,
                      "count": faces.size, "type": "SCALAR"})
    for name, values in attributes.items():
        primitive["attributes"][name] = attribute(values)
    primitive["material"] = 0

    images: list[dict] = []

    def picture(values: torch.Tensor, **more) -> dict:
        images.append({"bufferView": view(_png(values)), "mimeType": "image/png"})
        return {"index": len(images) - 1, "texCoord": 0, **more}

    has_uv = mesh.uvs is not None
    more: list[str] = []
    if mesh.unlit and mesh.texture is None:
        material: dict = {"pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0},
                          "extensions": {"KHR_materials_unlit": {}}, "doubleSided": True}
        more.append("KHR_materials_unlit")
    else:
        given = mesh.material or {}
        look = {"metallicFactor": 0.0, "roughnessFactor": 0.5, "baseColorFactor": [0.22, 0.22, 0.22, 1.0]}  # grey for a bare mesh
        if mesh.texture is not None and has_uv:
            look["baseColorTexture"] = picture(mesh.texture)
        if (mesh.texture is not None and has_uv) or mesh.colors is not None:
            look.update(baseColorFactor=[1.0, 1.0, 1.0, 1.0], roughnessFactor=1.0)
        if mesh.metallic_roughness is not None and has_uv:
            look["metallicRoughnessTexture"] = picture(mesh.metallic_roughness)
            look.update(metallicFactor=1.0, roughnessFactor=1.0)
        if given.get("base_color_factor") is not None:
            look["baseColorFactor"] = [float(x) for x in given["base_color_factor"]]
        for key, name in (("metallic_factor", "metallicFactor"), ("roughness_factor", "roughnessFactor")):
            if given.get(key, -1.0) >= 0.0:
                look[name] = float(given[key])
        material = {"pbrMetallicRoughness": look, "doubleSided": bool(given.get("double_sided", True))}
        if mesh.occlusion_in_mr and "metallicRoughnessTexture" in look:
            material["occlusionTexture"] = {**look["metallicRoughnessTexture"], "strength": float(given.get("occlusion_strength", 1.0))}
        if mesh.normal_map is not None and has_uv:
            material["normalTexture"] = picture(mesh.normal_map, scale=float(given.get("normal_scale", 1.0)))
        glow = [float(x) for x in given.get("emissive_factor", (0.0, 0.0, 0.0))]
        shines = mesh.emissive is not None and has_uv
        if any(c > 0.0 for c in glow) or shines:
            material["emissiveFactor"] = [min(1.0, c) for c in glow] if any(c > 0.0 for c in glow) else [1.0, 1.0, 1.0]
            if shines:
                material["emissiveTexture"] = picture(mesh.emissive)
            strength = float(given.get("emissive_strength", 1.0))
            if strength != 1.0:
                material["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": strength}}
                more.append("KHR_materials_emissive_strength")

    document = {"asset": {"version": "2.0", "generator": "Anazurie"}, "buffers": [{"byteLength": size}], "bufferViews": views,
                "accessors": accessors, "meshes": [{"primitives": [primitive]}], "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0}
    if images:
        document.update(images=images, samplers=[{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}],
                        textures=[{"source": i, "sampler": 0} for i in range(len(images))])
    document["materials"] = [material]
    if more:
        document["extensionsUsed"] = more
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    return b"".join([struct.pack("<4sII", b"glTF", 2, 28 + len(text) + size), struct.pack("<I4s", len(text), b"JSON"), text,
                     struct.pack("<I4s", size, b"BIN\0"), *parts])


def save_glb(mesh: Mesh, path: Path) -> None:
    Path(path).write_bytes(glb_bytes(mesh))
