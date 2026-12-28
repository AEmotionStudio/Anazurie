"""SkinTokens for the rig stage: from a model file to the same model with bones. The networks are in stages/native/skintokens.

They stay loaded from one try to the next. That takes about 1 GB of the card, and 2 to 3 GB while they work."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Callable

import numpy as np

import picturelib
from bakelib import Appender, write_glb
from glblib import accessor, read_glb
from stagelib import child_failed


@contextlib.contextmanager
def plainly(stage_name: str):
    """Work on the card. When its memory was not enough, the server may try the stage once more."""
    try:
        with picturelib.plainly(stage_name):
            yield
    except SystemExit as failure:
        raise child_failed(str(failure), 1, str(failure)) from None


def load(stage_name: str, path: Path):
    from native.skintokens.rigging import SkinTokens

    picturelib.start(stage_name, "cuda")
    with plainly(stage_name):
        return SkinTokens(stage_name, path)


def rigged(network, stage_name: str, source: Path, out: Path, seed: int, style: str, convention: str, report: Callable[[float], None]) -> None:
    """Write a model without a skeleton with one. Raises RuntimeError or ValueError when the seed gives none."""
    doc, blob = read_glb(source)
    prim = doc["meshes"][0]["primitives"][0]
    positions = accessor(doc, blob, prim["attributes"]["POSITION"]).astype(np.float64)
    faces = accessor(doc, blob, prim["indices"]).reshape(-1, 3).astype(np.int64)
    with plainly(stage_name):
        made = network.rig(positions, faces, seed, style, convention, report)
    write(doc, blob, made, out)


def skinned(network, stage_name: str, rig, bones: list[int], seed: int, style: str, report: Callable[[float], None]) -> np.ndarray:
    """New weights for a rigged model (riglib.Rig), its bones as they stand. Only ``bones`` get any."""
    # Joints of SkinTokens lie halfway between two of its steps, where a billionth decides which one is written. So the model is taken
    # where its bones put it, with the rounding of the file.
    skin = next(rig.doc["skins"][node["skin"]] for node in rig.doc["nodes"] if "skin" in node and "mesh" in node)
    bind = accessor(rig.doc, bytes(rig.blob), skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    stands = rig.rest_world[bones[0]] @ bind[bones[0]]
    positions = rig.positions @ stands[:3, :3].T + stands[:3, 3]
    with plainly(stage_name):
        return network.skin(positions, rig.faces, rig.heads, rig.parents, bones, seed, style, report)


def quaternion(m: np.ndarray) -> list[float]:
    """A turn as x, y, z, w, found from the largest of the four so that it holds near half a turn."""
    squares = np.array([1 + m[0, 0] - m[1, 1] - m[2, 2], 1 - m[0, 0] + m[1, 1] - m[2, 2], 1 - m[0, 0] - m[1, 1] + m[2, 2], 1 + np.trace(m)])
    k = 3 if np.trace(m) > 0 else int(np.argmax(squares[:3]))
    r = np.sqrt(squares[k]) * 2
    if k == 3:
        q = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], r * r / 4]) / r
    else:
        i, j = (k + 1) % 3, (k + 2) % 3
        q = np.empty(4)
        q[k], q[i], q[j], q[3] = r / 4, (m[i, k] + m[k, i]) / r, (m[j, k] + m[k, j]) / r, (m[j, i] - m[i, j]) / r
    return (q / np.linalg.norm(q)).tolist()


def write(doc: dict, blob: bytes, made, out: Path) -> None:
    """Hang the model's one mesh on the bones: the four strongest for each vertex."""
    more, nodes, count = Appender(doc, blob), doc["nodes"], len(made.names)

    def add(array: np.ndarray, component: int, kind: str, target: int | None = None) -> int:
        doc["accessors"].append({"bufferView": more.view(np.ascontiguousarray(array).tobytes(), target), "componentType": component,
                                 "count": len(array), "type": kind})
        return len(doc["accessors"]) - 1

    first = len(nodes)
    for name, above, world in zip(made.names, made.parents, made.world):
        local = world if above < 0 else np.linalg.inv(made.world[above]) @ world
        nodes.append({"name": name, "translation": local[:3, 3].tolist(), "rotation": quaternion(local[:3, :3])})
    for k, above in enumerate(made.parents):
        if above >= 0:
            nodes[first + above].setdefault("children", []).append(first + k)
    nodes.append({"name": "Armature", "children": [first + k for k, above in enumerate(made.parents) if above < 0]})
    doc["scenes"][doc.get("scene", 0)]["nodes"].append(len(nodes) - 1)

    weights = np.pad(made.weights, ((0, 0), (0, max(0, 4 - count))))
    top = np.argsort(-weights, axis=1)[:, :4]
    value = np.take_along_axis(weights, top, axis=1)
    top[top >= count] = 0
    attributes = doc["meshes"][0]["primitives"][0]["attributes"]
    small = count <= 256
    attributes["JOINTS_0"] = add(top.astype(np.uint8 if small else np.uint16), 5121 if small else 5123, "VEC4", 34962)
    attributes["WEIGHTS_0"] = add((value / np.maximum(value.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32), 5126, "VEC4", 34962)
    binds = add(np.linalg.inv(made.world).transpose(0, 2, 1).reshape(-1, 16).astype(np.float32), 5126, "MAT4")
    doc["skins"] = [{"joints": list(range(first, first + count)), "inverseBindMatrices": binds}]
    next(node for node in nodes if "mesh" in node)["skin"] = 0
    write_glb(out, doc, more.blob())
