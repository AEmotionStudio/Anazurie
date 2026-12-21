"""A clear shell for the glass of a model: a dome over a robot's head, a bubble, a jar.

The cut-out leaves the glass out, so that the model is built of what is inside it (see cutout/glass.py). Here the
glass comes back: its outline in the picture is turned about its upright middle into a round shell, set over the
model where the picture shows it, and given a material of its own that can be seen through. It is the second
primitive of the model's one mesh. The Rig step takes it off while it works and puts it back on the bone that
carries the skin beneath it, so that it moves with the model in every clip and every export.

Only round glass comes out right this way. Flat glass, such as a visor or spectacles, would need its depth from
somewhere else; it is not made into a shell when its outline is not round enough."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bakelib import Appender, write_glb
from glblib import accessor, read_glb

NAME = "glass"
AROUND = 40
RINGS = 20  # at most this many rings from the top to the foot, spaced evenly along the outline
LEAST = 0.004  # of the picture's object: less glass than this is no shell
SOLID = 0.3  # how much a pixel must be glass to count
THIN = 0.35  # how much light the glass holds back; the rest goes through
TINT = (0.86, 0.92, 0.96)  # a cool tint, in linear colour, when the glass has no colour of its own


class Shell:
    def __init__(self, positions: np.ndarray, normals: np.ndarray, uv: np.ndarray, faces: np.ndarray, colour: tuple) -> None:
        self.positions, self.normals, self.uv, self.faces, self.colour = positions, normals, uv, faces, colour


def frame(alpha: np.ndarray, positions: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """How the picture lies over the model, seen from the front: the model's size per pixel, the model point of
    pixel (0, 0), and the picture's axes in the model. The model's width and height match the object's in the picture."""
    rows, columns = np.nonzero(alpha > 0.5)
    low, high = positions.min(axis=0), positions.max(axis=0)
    scale = (high[1] - low[1]) / max(1, rows.max() - rows.min())
    # Column to x, row to -y; the bottom of the object is the floor of the model.
    origin = np.array([(low[0] + high[0]) / 2 - scale * (columns.min() + columns.max()) / 2, high[1] + scale * rows.min(), 0.0])
    return scale, origin, np.array([[1.0, 0, 0], [0, -1.0, 0]])


def outline(glass: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """For each row of the glass, top to bottom: the row, its middle and its half width, in pixels; None when the
    glass is not round enough to be turned into a shell: a dome is about as wide as its outline is tall or taller."""
    from scipy import ndimage

    rows = np.flatnonzero(glass.any(axis=1))
    if len(rows) < 8:
        return None
    left = np.array([np.flatnonzero(glass[r]).min() for r in rows], np.float64)
    right = np.array([np.flatnonzero(glass[r]).max() for r in rows], np.float64) + 1
    half = ndimage.uniform_filter1d((right - left) / 2, 5, mode="nearest")
    middle = ndimage.uniform_filter1d((right + left) / 2, 9, mode="nearest")
    if half.max() < 0.15 * (rows[-1] - rows[0]):
        return None  # tall and thin: no dome
    return rows.astype(np.float64), middle, half


def round_enough(glass_rgba: np.ndarray, object_pixels: int) -> bool:
    """Whether this glass can be made into a shell; if not, the cut-out keeps it, tinted."""
    return outline(solid(glass_rgba[:, :, 3].astype(np.float32) / 255.0)) is not None and \
        solid(glass_rgba[:, :, 3].astype(np.float32) / 255.0).sum() >= LEAST * max(1, object_pixels)


def solid(share: np.ndarray) -> np.ndarray:
    """Where it is glass. Thin bands of it, such as a pale outline the remover left half transparent, are no part of the shell."""
    from scipy import ndimage

    return ndimage.binary_opening(share > SOLID, iterations=max(3, round(0.004 * max(share.shape))))


def shell(glass_rgba: np.ndarray, alpha: np.ndarray, positions: np.ndarray) -> Shell | None:
    """The shell for the glass in ``glass_rgba`` (cutout/glass.png), over the model whose cut-out had ``alpha``
    (without the glass); None when there is too little glass or it is not round."""
    share = glass_rgba[:, :, 3].astype(np.float32) / 255.0
    glass = solid(share)
    if glass.sum() < LEAST * max(1, (alpha > 0.5).sum()):
        return None
    found = outline(glass)
    if found is None:
        return None
    rows, middle, half = found
    # Rings spaced evenly along the outline, closer where it bends, than one for every row of pixels.
    along = np.r_[0.0, np.cumsum(np.hypot(np.diff(rows), np.diff(half)))]
    keep = np.unique(np.searchsorted(along, np.linspace(0.0, along[-1], RINGS + 1)).clip(0, len(rows) - 1))
    rows, middle, half = rows[keep], middle[keep], half[keep]
    scale, origin, axes = frame(alpha, positions)  # the model was built without the glass
    axis_column = float(np.median(middle))
    # The shell is round about an upright line; its depth is that of the model just below it, or the model's middle.
    at = origin + axis_column * scale * axes[0]
    base_y = origin[1] - rows[-1] * scale
    # Glass stands on something, a collar or a lid: its depth is the middle of what lies in a thin slab at its foot.
    near = np.abs(positions[:, 0] - at[0]) < half[-1] * scale
    slab = near & (np.abs(positions[:, 1] - base_y) < 0.1 * (rows[-1] - rows[0]) * scale)
    seat = positions[slab] if slab.sum() > 20 else positions
    depth = float((seat[:, 2].min() + seat[:, 2].max()) / 2)

    turn = np.linspace(0.0, 2 * np.pi, AROUND, endpoint=False)
    ring = np.stack([np.sin(turn), np.zeros(AROUND), np.cos(turn)], axis=1)
    centre = np.array([at[0], 0.0, depth])
    top_y = origin[1] - rows[0] * scale
    points = [centre + [0.0, top_y, 0.0]]  # the top, where the rings close
    for r, h in zip(rows[1:], half[1:]):
        points.extend(centre + [0.0, origin[1] - r * scale, 0.0] + h * scale * ring)
    points = np.array(points)
    count = len(rows) - 1
    faces = [(0, 1 + (k + 1) % AROUND, 1 + k) for k in range(AROUND)]
    for i in range(count - 1):
        a, b = 1 + i * AROUND, 1 + (i + 1) * AROUND
        for k in range(AROUND):
            n = (k + 1) % AROUND
            faces += [(a + k, a + n, b + k), (a + n, b + n, b + k)]
    faces = np.array(faces, np.int64)

    # Normals point away from the upright line, and up at the top.
    out = points - centre
    out[:, 1] = 0.0
    lengths = np.linalg.norm(out, axis=1, keepdims=True)
    normals = np.where(lengths > 1e-9, out / np.maximum(lengths, 1e-12), [0.0, 1.0, 0.0])
    height = max(top_y - (origin[1] - rows[-1] * scale), 1e-9)
    normals[:, 1] += np.clip((points[:, 1] - (top_y - 0.35 * height)) / (0.35 * height), 0.0, 1.0)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    uv = np.stack([np.r_[0.5, np.tile(np.arange(AROUND) / AROUND, count)], (top_y - points[:, 1]) / height], axis=1)

    # Its colour, where the picture has it, without what is seen through it.
    pale = glass_rgba[glass, :3].astype(np.float64) / 255.0
    colour = np.clip(np.median(pale, axis=0) ** 2.2, 0.0, 1.0) if len(pale) else np.array(TINT)
    colour = 0.5 * colour / max(float(colour.max()), 1e-6) + 0.5 * np.array(TINT)
    return Shell(points, normals, uv, faces, (*[float(c) for c in colour], THIN))


def material() -> dict:
    return {"name": NAME, "pbrMetallicRoughness": {"baseColorFactor": [*TINT, THIN], "metallicFactor": 0.0, "roughnessFactor": 0.05},
            "alphaMode": "BLEND", "doubleSided": True}


def add(doc: dict, out: Appender, glass: Shell, joint: int | None = None, mesh: int = 0) -> None:
    """Put the shell into ``doc`` as another primitive of ``mesh``; on the bone ``joint`` of its skin, if it has one."""
    attributes = {
        "POSITION": out.attribute(glass.positions.astype(np.float32), "VEC3"),
        "NORMAL": out.attribute(glass.normals.astype(np.float32), "VEC3"),
        "TEXCOORD_0": out.attribute(glass.uv.astype(np.float32), "VEC2"),
    }
    doc["accessors"][attributes["POSITION"]].update(min=glass.positions.min(axis=0).tolist(), max=glass.positions.max(axis=0).tolist())
    if joint is not None:
        joints = np.zeros((len(glass.positions), 4), np.uint16 if joint > 255 else np.uint8)
        joints[:, 0] = joint
        weights = np.zeros((len(glass.positions), 4), np.float32)
        weights[:, 0] = 1.0
        doc["accessors"].append({"bufferView": out.view(joints.tobytes(), 34962), "componentType": 5123 if joint > 255 else 5121,
                                 "count": len(joints), "type": "VEC4"})
        attributes["JOINTS_0"] = len(doc["accessors"]) - 1
        attributes["WEIGHTS_0"] = out.attribute(weights, "VEC4")
    indices = glass.faces.astype(np.uint32).reshape(-1)
    doc["accessors"].append({"bufferView": out.view(indices.tobytes(), 34963), "componentType": 5125, "count": len(indices), "type": "SCALAR"})
    look = material()
    look["pbrMetallicRoughness"]["baseColorFactor"] = list(glass.colour)
    doc.setdefault("materials", []).append(look)
    doc["meshes"][mesh]["primitives"].append({"attributes": attributes, "indices": len(doc["accessors"]) - 1,
                                               "material": len(doc["materials"]) - 1, "mode": 4})


def is_glass(doc: dict, prim: dict) -> bool:
    return "material" in prim and doc.get("materials", [{}])[prim["material"]].get("name") == NAME


def taken_off(source: Path, out: Path) -> Shell | None:
    """Write the model without its glass to ``out`` and return the glass; None, and nothing written, when it has none."""
    doc, blob = read_glb(source)
    kept, found = [], None
    for mesh in doc["meshes"]:
        for prim in list(mesh["primitives"]):
            if is_glass(doc, prim):
                a = prim["attributes"]
                found = Shell(accessor(doc, blob, a["POSITION"]).astype(np.float64), accessor(doc, blob, a["NORMAL"]).astype(np.float64),
                              accessor(doc, blob, a["TEXCOORD_0"]).astype(np.float64),
                              accessor(doc, blob, prim["indices"]).reshape(-1, 3).astype(np.int64),
                              tuple(doc["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorFactor"]))
                mesh["primitives"].remove(prim)
        kept.append(mesh)
    if found is None:
        return None
    write_glb(out, doc, bytes(blob))  # the glass's data stays in the file, unused; it is small
    return found


def put_back(path: Path, glass: Shell) -> str | None:
    """Put the shell back into a rigged model, on the bone that carries most of the skin just below and inside it.
    Returns that bone's name, or None when the model has no skin (the shell is then put in as it is)."""
    from scipy.spatial import cKDTree

    from riglib import Rig

    doc, blob = read_glb(path)
    holder = next(i for i, node in enumerate(doc["nodes"]) if "mesh" in node)
    joint, name = None, None
    if "skin" in doc["nodes"][holder]:
        rig = Rig(path)
        _, near = cKDTree(rig.positions).query(glass.positions, k=8)
        joint = int(np.argmax(rig.weights[near.reshape(-1)].sum(axis=0)))
        name = rig.names[joint]
    out = Appender(doc, bytes(blob))
    add(doc, out, glass, joint, doc["nodes"][holder]["mesh"])
    write_glb(path, doc, out.blob())
    return name
