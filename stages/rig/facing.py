"""Which way a model faces. A body is the same on both sides, so it faces along its mirror plane."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bakelib import write_glb
from glblib import accessor, read_glb

SAMPLES = 6000
STEP = 5  # degrees between the planes that are tried first
CLEARER = 0.6  # another plane is believed when the two halves differ by less than this share of what they do now
LEAST = 20.0  # degrees; a smaller turn is left alone: a raised arm or a turned head tips the plane as much
SIDEWAYS = 60.0  # from here on, the head or the toes have to tell the front from the back


def surface_points(positions: np.ndarray, faces: np.ndarray, count: int = SAMPLES) -> np.ndarray:
    corners = positions[faces].astype(np.float64)
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    chosen = corners[rng.choice(len(faces), count, p=area / area.sum())]
    u, v = rng.random((2, count, 1))
    over = u + v > 1
    u, v = np.where(over, 1 - u, u), np.where(over, 1 - v, v)
    return chosen[:, 0] + u * (chosen[:, 1] - chosen[:, 0]) + v * (chosen[:, 2] - chosen[:, 0])


def unlike(points: np.ndarray, tree, degrees: float) -> float:
    """How far the two halves are from being mirror images when the model faces this way (0: the viewer, 90: the right
    of the picture), as a share of its size. The plane may lie a little off the middle."""
    a = np.radians(degrees)
    across = np.array([np.cos(a), 0.0, -np.sin(a)])
    size = float(np.ptp(points, axis=0).max())
    along = points @ across
    best = np.inf
    for middle in (along.min() + along.max()) / 2 + size * np.linspace(-0.06, 0.06, 7):
        mirrored = points - 2 * (along - middle)[:, None] * across
        best = min(best, float(np.minimum(tree.query(mirrored, workers=-1)[0], 0.1 * size).mean()) / size)
    return best


def facing(positions: np.ndarray, faces: np.ndarray) -> tuple[float, dict]:
    """The direction the model faces in degrees, 0 when it faces the viewer or there is no telling, and what was measured."""
    from scipy.spatial import cKDTree

    points = surface_points(positions, faces)
    tree = cKDTree(points)
    tried = {float(d): unlike(points, tree, d) for d in range(-90, 90, STEP)}
    rough = min(tried, key=tried.get)
    for d in (rough - 2.5, rough + 2.5):
        tried[d] = unlike(points, tree, d)
    best = min(tried, key=tried.get)
    found = {"halves_differ": round(tried[0.0], 4), "least": round(tried[best], 4), "at": best}
    if abs(best) < LEAST or tried[best] > CLEARER * tried[0.0]:
        return 0.0, found
    if abs(best) >= SIDEWAYS:
        a = np.radians(best)
        along = points @ np.array([np.sin(a), 0.0, np.cos(a)])
        height = (points[:, 1] - points[:, 1].min()) / np.ptp(points[:, 1])
        if np.ptp(along) > np.ptp(points[:, 1]):  # a long body on all fours
            ahead = along[height > 0.8].mean() - (along.min() + along.max()) / 2
        else:  # an upright one: the toes reach further than the heels
            ahead = along[height < 0.05].mean() - along[(height > 0.08) & (height < 0.2)].mean()
        if ahead < 0:
            best += 180.0 if best < 0 else -180.0
    return best, found


def turned(points: np.ndarray, degrees: float) -> np.ndarray:
    """Vectors or places after turning a model that faces this way so that it faces the viewer."""
    a = np.radians(-degrees)
    turn = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
    return points @ turn.T


def turn_model(source: Path, out: Path, degrees: float) -> None:
    """Write a model without a skeleton, that faces this way, so that it faces the viewer."""
    doc, blob = read_glb(source)
    data = bytearray(blob)
    attributes = doc["meshes"][0]["primitives"][0]["attributes"]
    for name in ("POSITION", "NORMAL", "TANGENT"):
        if name not in attributes:
            continue
        acc = doc["accessors"][attributes[name]]
        view = doc["bufferViews"][acc["bufferView"]]
        values = np.array(accessor(doc, blob, attributes[name]), dtype=np.float32)
        if view.get("byteStride", values.shape[1] * 4) != values.shape[1] * 4:
            raise SystemExit("rig: unexpected layout of the model's vertices")
        values[:, :3] = turned(values[:, :3].astype(np.float64), degrees)
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        data[start:start + values.nbytes] = values.tobytes()
        if name == "POSITION":
            acc["min"], acc["max"] = values.min(axis=0).tolist(), values.max(axis=0).tolist()
    write_glb(out, doc, bytes(data))


def read_shape(path: Path) -> tuple[np.ndarray, np.ndarray]:
    doc, blob = read_glb(path)
    prim = doc["meshes"][0]["primitives"][0]
    return accessor(doc, blob, prim["attributes"]["POSITION"]), accessor(doc, blob, prim["indices"]).reshape(-1, 3).astype(np.int64)
