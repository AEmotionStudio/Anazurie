"""Levels of detail: lighter copies of the model for an engine to show from further away.

Each level has about half the triangles of the one before. They are made by meshoptimizer's simplifier (MIT,
https://github.com/zeux/meshoptimizer), built from source by scripts/setup-bridge.sh into vendor/meshoptimizer. It
only takes triangles away and keeps the rest of the original vertices, so a level's UVs, normals, tangents and skin
weights are the model's own, copied and not guessed, and the texture seams stay where they were. (Hullyeah's `lod`
was tried first: it moves the vertices and leaves every UV at zero, so the textures cannot be used on it.)
"""

from __future__ import annotations

import copy
import ctypes
from pathlib import Path

import numpy as np

LIBRARY = Path(__file__).resolve().parent / "vendor" / "meshoptimizer" / "libmeshoptimizer.so"
MOST = 3
# How much the shading (normals) and the texture places (UVs) count against the shape when choosing what to take away.
NORMAL_WEIGHT, UV_WEIGHT = 0.5, 0.5

_library = None


def available() -> bool:
    return LIBRARY.is_file()


def _simplifier():
    global _library
    if _library is None:
        if not available():
            raise SystemExit("export: levels of detail need meshoptimizer; run scripts/setup-bridge.sh")
        _library = ctypes.CDLL(str(LIBRARY))
        f = _library.meshopt_simplifyWithAttributes
        size, floats = ctypes.c_size_t, ctypes.POINTER(ctypes.c_float)
        f.restype = size
        f.argtypes = [ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint), size, floats, size, size, floats, size, floats, size,
                      ctypes.c_void_p, size, ctypes.c_float, ctypes.c_uint, floats]
    return _library.meshopt_simplifyWithAttributes


def simplify(positions: np.ndarray, faces: np.ndarray, normals: np.ndarray | None, uv: np.ndarray | None,
             target_faces: int) -> tuple[np.ndarray, float]:
    """The faces that are left, as triangles of the original vertices, and how far the shape moved (a share of its size).
    It may stop above ``target_faces`` where taking more away would tear the surface."""
    points = np.ascontiguousarray(positions, np.float32)
    indices = np.ascontiguousarray(faces.reshape(-1), np.uint32)
    columns, weights = [], []
    if normals is not None:
        columns.append(np.asarray(normals, np.float32))
        weights += [NORMAL_WEIGHT] * 3
    if uv is not None:
        columns.append(np.asarray(uv, np.float32))
        weights += [UV_WEIGHT] * 2
    attributes = np.ascontiguousarray(np.concatenate(columns, axis=1) if columns else np.zeros((len(points), 1), np.float32))
    weight = np.ascontiguousarray(weights or [0.0], np.float32)
    out = np.zeros(len(indices), np.uint32)
    error = np.zeros(1, np.float32)
    count = _simplifier()(
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint)), indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint)), len(indices),
        points.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(points), 12,
        attributes.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), attributes.shape[1] * 4,
        weight.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(weight), None,
        int(target_faces) * 3, 1.0, 0, error.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out[:count].reshape(-1, 3).astype(np.int64), float(error[0])


def kept(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The vertices a set of faces uses, in their old order, and the faces counted among them."""
    used = np.unique(faces)
    renumber = np.full(int(faces.max()) + 1 if len(faces) else 1, -1, np.int64)
    renumber[used] = np.arange(len(used))
    return used, renumber[faces]


def plan(character, count: int) -> list[tuple[np.ndarray, np.ndarray, dict]]:
    """``count`` lighter versions of a character's mesh (export/character.py), from half the triangles down: for each,
    the vertices kept (in their old order), its faces counted among them, and what it came to."""
    made = []
    faces = character.faces
    for level in range(1, count + 1):
        target = max(len(character.faces) >> level, 4)
        faces, error = simplify(character.positions, faces, character.normals, character.uv, target)
        used, renumbered = kept(faces)
        made.append((used, renumbered, {"faces": int(len(renumbered)), "vertices": int(len(used)), "error": round(error, 5)}))
    return made


def copies(character, planned: list) -> list:
    """Lighter copies of a character, as ``plan`` chose them, named <name>_LOD1 and on. Everything but the mesh
    (skeleton, clips, pictures, glass) is shared with the original, so make them after any change to it."""
    out = []
    for level, (used, faces, _) in enumerate(planned, 1):
        lighter = copy.copy(character)
        lighter.name = f"{character.name}_LOD{level}"
        lighter.faces = faces
        for key in ("positions", "normals", "tangents", "uv", "weights"):
            value = getattr(character, key)
            setattr(lighter, key, value[used] if value is not None and len(value) == len(character.positions) else value)
        lighter.morphs = {name: delta[used] for name, delta in character.morphs.items()}
        lighter.morph_normals = {name: delta[used] for name, delta in character.morph_normals.items()}
        out.append(lighter)
    return out
