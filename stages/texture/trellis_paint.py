"""Colours from TRELLIS.2 for a mesh of ours.

TRELLIS.2 colours the shape it builds itself, but not a mesh from elsewhere. So
the shape is built again, from the same picture and seed as the rough shape of
this job. The detailed mesh was made from that rough shape and is nearly the
same form, only moved and scaled a little: it is fitted over the rough shape,
and every point of its texture then takes the colour of the nearest point on
TRELLIS.2's surface.
"""

from __future__ import annotations

import numpy as np

# The middle distance between the fitted mesh and the rough shape, as a share of the rough shape's size. It is about
# 0.004 for a job's own mesh; above this the mesh shows something else and the colours would land in the wrong places.
WORST_FIT = 0.02


def surface_points(vertices: np.ndarray, faces: np.ndarray, count: int) -> np.ndarray:
    """Points spread evenly over the surface."""
    random = np.random.default_rng(1)
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    picked = random.choice(len(faces), count, p=areas / areas.sum())
    u, v = random.random((2, count, 1))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    return a[picked] + u * (b[picked] - a[picked]) + v * (c[picked] - a[picked])


def fit(mesh, rough, rounds: int = 60) -> tuple[np.ndarray, np.ndarray, float]:
    """Scale and shift, per axis, that lay ``mesh`` over ``rough``, and the middle distance left, as a share of its size.

    Starts from equal bounding boxes, then repeatedly matches nearest points, leaving out the worst tenth: the detail
    pass may have added or dropped small parts."""
    from scipy.spatial import cKDTree

    ours, theirs = (surface_points(np.asarray(m.vertices, np.float64), np.asarray(m.faces), 60_000) for m in (mesh, rough))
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
