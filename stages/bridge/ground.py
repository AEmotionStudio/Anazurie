"""Find and remove a ground plate: a flat slab that the shape model sometimes puts under a character's feet.

On three of nine test characters TRELLIS.2 made one: a thin square as wide as the model, up to 63 % of its surface.
It is found as a large upward-facing layer in the lowest few hundredths of the height (Y is up, as in glTF), and
removed by cutting the mesh just above it. The cut leaves openings where the feet stood on it; they are filled flat,
facing down, with the parts stage's ear clipping, so the feet keep closed soles.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "parts"))
from partslib import clip_ears, split_walk  # noqa: E402

BAND = 0.03  # of the height: where a plate lies
SHARE = 0.3  # upward-facing area there, as a share of the model's footprint, that makes a plate (measured: 0.9-1.95
# with one, 0.000 on six characters without)
MARGIN = 0.004  # of the height: how far above the plate's top the cut goes


def find_plate(vertices: np.ndarray, faces: np.ndarray) -> dict | None:
    """Where to cut, if there is a plate: {"height", "share"}; None if there is none."""
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    height = float(hi[1] - lo[1])
    footprint = float((hi[0] - lo[0]) * (hi[2] - lo[2]))
    if height <= 0 or footprint <= 0:
        return None
    corners = vertices[faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2.0
    up = cross[:, 1] > 0.9 * np.maximum(np.linalg.norm(cross, axis=1), 1e-30)
    middle = corners[:, :, 1].mean(axis=1)
    flat = up & (middle < lo[1] + BAND * height)
    share = float(area[flat].sum() / footprint)
    if share < SHARE:
        return None
    # The plate's top: the height below which 95 % of that layer lies.
    order = np.argsort(middle[flat])
    levels, weights = middle[flat][order], np.cumsum(area[flat][order]) / area[flat].sum()
    top = float(levels[min(int(np.searchsorted(weights, 0.95)), len(levels) - 1)])
    return {"height": top + MARGIN * height, "share": round(share, 3)}


def cut_below(vertices: np.ndarray, faces: np.ndarray, height: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Everything below ``height`` taken away, the openings on the cut filled. Returns vertices, faces and how many
    openings were filled."""
    above = vertices[:, 1] >= height
    count = above[faces].sum(axis=1)
    kept = [faces[count == 3]]
    new_vertices: list[np.ndarray] = []
    made: dict[tuple[int, int], int] = {}

    def crossing(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in made:
            p, q = vertices[key[0]], vertices[key[1]]
            t = (height - p[1]) / (q[1] - p[1])
            point = p + t * (q - p)
            point[1] = height
            made[key] = len(vertices) + len(new_vertices)
            new_vertices.append(point)
        return made[key]

    clipped = []
    for face in faces[(count == 1) | (count == 2)]:
        # The part of the triangle above the cut, its corners in the triangle's own order (so it faces the same way).
        polygon = []
        for k in range(3):
            a, b = int(face[k]), int(face[(k + 1) % 3])
            if above[a]:
                polygon.append(a)
            if above[a] != above[b]:
                polygon.append(crossing(a, b))
        clipped += [(polygon[0], polygon[i], polygon[i + 1]) for i in range(1, len(polygon) - 1)]
    if clipped:
        kept.append(np.asarray(clipped, dtype=np.int64))
    faces = np.concatenate(kept)
    vertices = np.vstack([vertices, np.asarray(new_vertices).reshape(-1, 3)])
    faces, filled = fill_cut(vertices, faces, height)
    used, faces = np.unique(faces, return_inverse=True)
    return vertices[used], faces.reshape(-1, 3), filled


def fill_cut(vertices: np.ndarray, faces: np.ndarray, height: float) -> tuple[np.ndarray, int]:
    """Fill the openings whose edges lie on the cut."""
    on = np.abs(vertices[:, 1] - height) <= 1e-9 * max(1.0, abs(height))
    a, b = faces.reshape(-1), faces[:, [1, 2, 0]].reshape(-1)
    size = len(vertices)
    edge = np.minimum(a, b) * size + np.maximum(a, b)
    unique, counts = np.unique(edge, return_counts=True)
    single = np.isin(edge, unique[counts == 1]) & on[a] & on[b]
    # A fill runs along each open edge the other way from the face that has it.
    following: dict[int, list[int]] = {}
    for start, end in zip(b[single].tolist(), a[single].tolist()):
        following.setdefault(start, []).append(end)
    taken = set(zip(np.minimum(a, b).tolist(), np.maximum(a, b).tolist()))
    fills = []
    filled = 0
    while following:
        start = next(iter(following))
        walk, at = [start], start
        while True:
            nexts = following.get(at)
            if not nexts:
                break
            nxt = nexts.pop()
            if not nexts:
                del following[at]
            walk.append(nxt)
            if nxt == start:
                break
            at = nxt
        loops, _ = split_walk(walk)
        for loop in loops:
            ids = list(loop)
            triangles = clip_ears(vertices[ids], ids, taken)
            fills.append(np.asarray(ids, dtype=np.int64)[triangles])
            filled += 1
    if fills:
        faces = np.concatenate([faces] + fills)
    return faces, filled
