"""Colours from TRELLIS.2 for a mesh of ours.

ComfyUI can make TRELLIS.2 colour the shape TRELLIS.2 itself builds, but not a
mesh from elsewhere. So the shape is built again here, from the same picture
and seed as the rough shape of this job. The detailed mesh was made from that
rough shape and is nearly the same form, only moved and scaled a little: it is
fitted over the rough shape, and every point of its texture then takes the
colour of the nearest point on TRELLIS.2's surface.

Runs in the texture stage's environment, which has no mesh library; the two
GLB files read here are plain ones written by this project and by ComfyUI.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

# The middle distance between the fitted mesh and the rough shape, as a share of the rough shape's size. It is about
# 0.004 for a job's own mesh; above this the mesh shows something else and the colours would land in the wrong places.
WORST_FIT = 0.02
COMPONENTS = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


class Glb:
    """A GLB with one mesh primitive: its positions and triangles, and the same file with the positions changed."""

    def __init__(self, path: Path) -> None:
        self.data = bytearray(path.read_bytes())
        magic, _, _ = struct.unpack_from("<4sII", self.data)
        length, kind = struct.unpack_from("<I4s", self.data, 12)
        if magic != b"glTF" or kind != b"JSON":
            raise SystemExit(f"texture: {path.name} is not a GLB file")
        self.document = json.loads(self.data[20:20 + length])
        self.binary = 20 + length + 8
        primitives = [p for mesh in self.document["meshes"] for p in mesh["primitives"]]
        if len(primitives) != 1:
            raise SystemExit(f"texture: {path.name} has {len(primitives)} parts; TRELLIS.2 colours need one mesh")
        self.primitive = primitives[0]

    def _where(self, index: int) -> tuple[np.dtype, int, int, int]:
        accessor = self.document["accessors"][index]
        view = self.document["bufferViews"][accessor["bufferView"]]
        kind, width = np.dtype(COMPONENTS[accessor["componentType"]]), WIDTHS[accessor["type"]]
        if view.get("byteStride", kind.itemsize * width) != kind.itemsize * width:
            raise SystemExit("texture: interleaved GLB files are not supported here")
        return kind, width, accessor["count"], self.binary + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)

    def read(self, index: int) -> np.ndarray:
        kind, width, count, start = self._where(index)
        return np.frombuffer(bytes(self.data[start:start + count * width * kind.itemsize]), kind).reshape(count, width)

    @property
    def vertices(self) -> np.ndarray:
        return self.read(self.primitive["attributes"]["POSITION"]).astype(np.float64)

    @property
    def faces(self) -> np.ndarray:
        return self.read(self.primitive["indices"]).reshape(-1, 3).astype(np.int64)

    def save_moved(self, vertices: np.ndarray, path: Path) -> None:
        index = self.primitive["attributes"]["POSITION"]
        _, _, _, start = self._where(index)
        raw = vertices.astype("<f4")
        self.data[start:start + raw.nbytes] = raw.tobytes()
        accessor = self.document["accessors"][index]
        accessor["min"], accessor["max"] = raw.min(axis=0).tolist(), raw.max(axis=0).tolist()
        text = json.dumps(self.document, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        rest = bytes(self.data[self.binary - 8:])
        path.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(text) + len(rest)) + struct.pack("<I4s", len(text), b"JSON") + text + rest)


def surface_points(vertices: np.ndarray, faces: np.ndarray, count: int) -> np.ndarray:
    """Points spread evenly over the surface."""
    random = np.random.default_rng(1)
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    picked = random.choice(len(faces), count, p=areas / areas.sum())
    u, v = random.random((2, count, 1))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    return a[picked] + u * (b[picked] - a[picked]) + v * (c[picked] - a[picked])


def fit(mesh: Glb, rough: Glb, rounds: int = 60) -> tuple[np.ndarray, np.ndarray, float]:
    """Scale and shift, per axis, that lay ``mesh`` over ``rough``, and the middle distance left, as a share of its size.

    Starts from equal bounding boxes, then repeatedly matches nearest points, leaving out the worst tenth: the detail
    pass may have added or dropped small parts."""
    from scipy.spatial import cKDTree

    ours, theirs = (surface_points(g.vertices, g.faces, 60_000) for g in (mesh, rough))
    tree = cKDTree(theirs)
    size = np.maximum(np.ptp(ours, axis=0), 1e-6)
    scale = np.ptp(theirs, axis=0) / size
    shift = (theirs.min(axis=0) + theirs.max(axis=0)) / 2 - scale * (ours.min(axis=0) + ours.max(axis=0)) / 2
    for _ in range(rounds):
        distance, nearest = tree.query(ours * scale + shift, workers=-1)
        keep = distance <= np.quantile(distance, 0.9)
        p, q = ours[keep], theirs[nearest[keep]]
        p0, q0 = p.mean(axis=0), q.mean(axis=0)
        scale = ((p - p0) * (q - q0)).sum(axis=0) / np.maximum(((p - p0) ** 2).sum(axis=0), 1e-12)
        shift = q0 - scale * p0
    distance, _ = tree.query(ours * scale + shift, workers=-1)
    return scale, shift, float(np.median(distance) / np.ptp(theirs, axis=0).max())
