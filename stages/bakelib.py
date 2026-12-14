"""Shared by the stages that bake textures: tangent frames, mapping a mesh onto its texture, and writing GLB files.

numpy only.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

FLOAT = 5126


def write_glb(path: Path, doc: dict, blob: bytes) -> None:
    doc["buffers"] = [{"byteLength": len(blob)}]
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(text), b"JSON"))
        fh.write(text)
        fh.write(struct.pack("<I4s", len(blob), b"BIN\0"))
        fh.write(blob)


class Appender:
    """Adds buffer views to the end of a GLB's binary part."""

    def __init__(self, doc: dict, blob: bytes) -> None:
        self.doc, self.parts, self.size = doc, [blob], len(blob)

    def view(self, payload: bytes, target: int | None = None) -> int:
        pad = -self.size % 4
        self.parts.append(b"\0" * pad)
        self.size += pad
        view = {"buffer": 0, "byteOffset": self.size, "byteLength": len(payload)}
        if target:
            view["target"] = target
        self.parts.append(payload)
        self.size += len(payload)
        self.doc["bufferViews"].append(view)
        return len(self.doc["bufferViews"]) - 1

    def attribute(self, values: np.ndarray, kind: str) -> int:
        values = np.ascontiguousarray(values, dtype=np.float32)
        acc = {"bufferView": self.view(values.tobytes(), 34962), "componentType": FLOAT, "count": len(values), "type": kind}
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def blob(self) -> bytes:
        return b"".join(self.parts)


# -- geometry ---------------------------------------------------------------


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)


def smooth_normals(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals. Vertices that share a position (split
    along UV seams) get the same normal, so seams do not show in shading."""
    _, weld = np.unique(positions, axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    p = positions.astype(np.float64)
    face_n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
    total = np.zeros((int(weld.max()) + 1, 3))
    for corner in range(3):
        np.add.at(total, weld[faces[:, corner]], face_n)
    return unit(total)[weld].astype(np.float32)


def tangents(positions: np.ndarray, uv: np.ndarray, faces: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Per-vertex tangents (xyz + handedness) for glTF: computed with V flipped,
    bitangent = cross(normal, tangent) * w."""
    p = positions.astype(np.float64)
    st = uv.astype(np.float64) * [1.0, -1.0]
    e1, e2 = p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]]
    d1, d2 = st[faces[:, 1]] - st[faces[:, 0]], st[faces[:, 2]] - st[faces[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    ok = np.abs(det) > 1e-20
    r = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)[:, None]
    # Direction only, weighted by the triangle's size, so slivers in the UV
    # layout do not swing the result.
    area = np.linalg.norm(np.cross(e1, e2), axis=1, keepdims=True)
    face_t = unit((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r) * area
    face_b = unit((e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r) * area
    t, b = np.zeros_like(p), np.zeros_like(p)
    for corner in range(3):
        np.add.at(t, faces[:, corner], face_t)
        np.add.at(b, faces[:, corner], face_b)
    n = normals.astype(np.float64)
    t = t - n * np.sum(n * t, axis=1, keepdims=True)
    lost = np.linalg.norm(t, axis=1) < 1e-12
    if lost.any():  # no usable UV direction here: any direction across the normal will do
        helper = np.where(np.abs(n[lost, 0:1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
        t[lost] = np.cross(n[lost], helper)
    t = unit(t)
    w = np.where(np.sum(np.cross(n, t) * b, axis=1) < 0.0, -1.0, 1.0)
    return np.concatenate([t, w[:, None]], axis=1).astype(np.float32)


def rasterise(uv: np.ndarray, faces: np.ndarray, size: int) -> np.ndarray:
    """Face index for every texel whose centre lies inside a triangle in UV
    space (-1 elsewhere). Triangles are handled in batches of similar size."""
    tri = uv[faces].astype(np.float64) * size - 0.5  # texel centres sit at whole numbers
    lo = np.ceil(tri.min(axis=1) - 1e-6).astype(np.int64)
    hi = np.floor(tri.max(axis=1) + 1e-6).astype(np.int64)
    span = (hi - lo + 1).max(axis=1)
    owner = np.full((size, size), -1, dtype=np.int32)
    flat = owner.reshape(-1)
    cap = 4
    remaining = np.nonzero(span > 0)[0]
    while len(remaining):
        fits = span[remaining] <= cap
        batch, remaining = remaining[fits], remaining[~fits]
        grid = np.stack(np.meshgrid(np.arange(cap), np.arange(cap), indexing="xy"), axis=-1).reshape(-1, 2)
        step = max(1, 4_000_000 // (cap * cap))
        for start in range(0, len(batch), step):
            ids = batch[start : start + step]
            px = lo[ids][:, None, :] + grid[None, :, :]  # (n, cap², 2)
            a, b, c = (tri[ids, k][:, None, :] for k in range(3))
            area = (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
            with np.errstate(divide="ignore", invalid="ignore"):
                w0 = ((b[..., 0] - px[..., 0]) * (c[..., 1] - px[..., 1]) - (b[..., 1] - px[..., 1]) * (c[..., 0] - px[..., 0])) / area
                w1 = ((c[..., 0] - px[..., 0]) * (a[..., 1] - px[..., 1]) - (c[..., 1] - px[..., 1]) * (a[..., 0] - px[..., 0])) / area
            w2 = 1.0 - w0 - w1
            eps = -1e-4
            inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
            inside &= (px[..., 0] >= 0) & (px[..., 0] < size) & (px[..., 1] >= 0) & (px[..., 1] < size)
            rows, cols = np.nonzero(inside)
            flat[px[rows, cols, 1] * size + px[rows, cols, 0]] = ids[rows]
        cap *= 2
    return owner


def texel_weights(uv: np.ndarray, corners: np.ndarray, x: np.ndarray, y: np.ndarray, size: int) -> np.ndarray:
    """Where each texel (x, y) lies inside its triangle: one weight per corner, summing to 1.
    corners holds the triangle's three vertex numbers for every texel."""
    a, b, c = (uv[corners[:, k]].astype(np.float64) * size - 0.5 for k in range(3))
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    area = np.where(np.abs(area) < 1e-20, 1.0, area)
    w0 = ((b[:, 0] - x) * (c[:, 1] - y) - (b[:, 1] - y) * (c[:, 0] - x)) / area
    w1 = ((c[:, 0] - x) * (a[:, 1] - y) - (c[:, 1] - y) * (a[:, 0] - x)) / area
    weights = np.clip(np.stack([w0, w1, 1.0 - w0 - w1], axis=1), 0.0, 1.0).astype(np.float32)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights
