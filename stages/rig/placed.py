"""Bones placed by hand: joints the user dragged in the page, and a standard person's skeleton to start from.

The page sends where the dragged joints belong, as the setting ``joints``: {"skeleton": mark, "at": {bone number: [x, y, z]}}.
The mark says which skeleton the numbers count in, so that places meant for an older shape are not used on a new one.
SkinTokens then works out anew which bone moves what, around the skeleton as it stands."""

from __future__ import annotations

import json
from pathlib import Path

import limbless
import numpy as np
from bakelib import shape_of, write_glb
from glblib import accessor, read_glb
from riglib import BONES, Rig

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
# The middle value over 13 benchmark characters, for the middle and the left side; a share of the height, from the middle of the floor.
PERSON = {0: (0, .510, -.006), 1: (.072, .479, -.006), 3: (0, .564, -.006), 4: (.086, .248, -.010), 6: (0, .625, -.014), 7: (.098, .064, -.033),
          9: (0, .709, -.021), 10: (.120, .008, .049), 12: (0, .791, -.027), 13: (.035, .775, -.025), 15: (0, .838, -.018),
          16: (.102, .732, -.025), 18: (.170, .630, -.021), 20: (.255, .531, .014)}
WRIST = 0.8  # where the wrists are, from the middle out to the widest point
ARM = (16, 18, 20)


def read(text: str) -> dict | None:
    """The ``joints`` setting: None when empty."""
    if not text.strip():
        return None
    try:
        given = json.loads(text)
        at = {int(k): np.array([float(x) for x in v]) for k, v in given["at"].items()}
        mark = str(given["skeleton"])
    except (ValueError, KeyError, TypeError, AttributeError):
        raise SystemExit("rig: the placed joints cannot be read; run it with rig.joints empty") from None
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in at.values()):
        raise SystemExit("rig: every placed joint needs three numbers")
    return {"skeleton": mark, "at": at}


def mark_of(path: Path) -> str:
    """Which skeleton this is, on which shape."""
    return shape_of(path)[:16]


def person(source: Path, out: Path, convention: str) -> bool:
    """Write the model with a standard person's skeleton, sized to it. Its weights say only which bones count."""
    doc, blob = read_glb(source)
    prim = doc["meshes"][0]["primitives"][0]
    positions = accessor(doc, blob, prim["attributes"]["POSITION"]).astype(np.float64)
    low, high = positions.min(axis=0), positions.max(axis=0)
    height, half = high[1] - low[1], (high[0] - low[0]) / 2
    heads = np.zeros((22, 3))
    reach = WRIST * half / (PERSON[20][0] * height)
    for k, place in PERSON.items():
        place = np.array(place, np.float64)
        if k in ARM:  # from the shoulder on, the arms go as far out as the model does
            share = (place[0] - PERSON[16][0]) / (PERSON[20][0] - PERSON[16][0])
            place[0] *= min(1.0, reach) + share * (reach - min(1.0, reach))
        heads[k] = place
        if place[0]:
            heads[k + 1] = place * (-1, 1, 1)
    heads = heads * height + [(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2]
    names = BONES.get(convention, BONES["mixamo"])
    weights = np.zeros((len(positions), 22))
    weights[np.arange(len(positions)), np.arange(len(positions)) % 22] = 1.0
    return limbless.write_skinned(doc, blob, names, PARENTS, heads, weights, out)


def move(rig: Rig, at: dict[int, np.ndarray]) -> None:
    """Put joints in other places, in the model file that ``rig`` holds. The joints below a moved one stay where they are."""
    strange = [k for k in at if not 0 <= k < len(rig.names)]
    if strange:
        raise SystemExit(f"rig: there is no bone {strange[0]}; the skeleton has {len(rig.names)}")
    old = rig.rest_world.copy()
    for k, place in at.items():
        rig.rest_world[k, :3, 3] = rig.heads[k] = place
    nodes = rig.doc["nodes"]
    for k, node in enumerate(rig.joint_nodes):
        p = rig.parents[k]
        if p >= 0:
            # What stands between a bone and the one above it in the file, if anything, moves along.
            rig.above_world[k] = rig.rest_world[p] @ np.linalg.inv(old[p]) @ rig.above_world[k]
        local = np.linalg.inv(rig.above_world[k]) @ rig.rest_world[k]
        if "matrix" in nodes[node]:
            nodes[node]["matrix"] = local.T.reshape(-1).tolist()
        else:
            nodes[node]["translation"] = local[:3, 3].tolist()
    skin = next(rig.doc["skins"][n["skin"]] for n in nodes if "skin" in n and "mesh" in n)
    if "inverseBindMatrices" in skin:
        acc = rig.doc["accessors"][skin["inverseBindMatrices"]]
        start = rig.doc["bufferViews"][acc["bufferView"]].get("byteOffset", 0) + acc.get("byteOffset", 0)
        bind = np.frombuffer(bytes(rig.blob[start:start + 64 * len(old)]), np.float32).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
        bind = np.linalg.inv(rig.rest_world) @ old @ bind
        rig.blob[start:start + 64 * len(old)] = bind.transpose(0, 2, 1).astype(np.float32).tobytes()


def counted(rig: Rig, convention: str) -> list[int]:
    """The bones the new weights may go to: those that move something now, and a person's body bones.
    Others, such as finger bones the model has no fingers for, carry nothing."""
    body = set(BONES.get(convention, []))
    used = rig.weights.sum(axis=0) > 1e-6
    return [k for k, name in enumerate(rig.names) if used[k] or name in body]


def for_the_model(rig: Rig, bones: list[int], out: Path) -> None:
    """Write the model so that SkinTokens takes exactly these bones: it goes by which of them have weights."""
    weights = np.zeros_like(rig.weights)
    weights[np.arange(len(weights)), np.array(bones)[np.arange(len(weights)) % len(bones)]] = 1.0
    rig.save(out, weights)


def weights_from(skinned: Path, rig: Rig) -> np.ndarray:
    """The weights SkinTokens wrote, in the order of this skeleton's bones and this model's vertices."""
    from scipy.spatial import cKDTree

    made = Rig(skinned)
    size = float(np.ptp(rig.positions, axis=0).max())
    gap, bone = cKDTree(rig.heads).query(made.heads, k=min(4, len(rig.heads)))
    weights = np.zeros((len(made.positions), len(rig.names)))
    for j, name in enumerate(made.names):
        # By name; two bones of one name are told apart by their place.
        same = [int(k) for k, d in zip(np.atleast_1d(bone[j]), np.atleast_1d(gap[j])) if rig.names[int(k)] == name and d < 1e-3 * size]
        k = same[0] if same else rig.names.index(name) if name in rig.names else -1
        if k < 0:
            raise SystemExit(f"rig: SkinTokens returned a bone that is not in the skeleton: {name}")
        weights[:, k] += made.weights[:, j]
    if len(made.positions) == len(rig.positions) and np.allclose(made.positions, rig.positions, atol=1e-4 * size):
        return weights
    return weights[cKDTree(made.positions).query(rig.positions)[1]]


def save_marked(path: Path, mark: str, by_hand: bool) -> None:
    """Note in the model which skeleton it has, for the page to send back with the joints it moves."""
    doc, blob = read_glb(path)
    doc.setdefault("asset", {"version": "2.0"}).setdefault("extras", {})["skeleton"] = {"mark": mark, "placed": by_hand}
    write_glb(path, doc, bytes(blob))


def read_painted(text: str) -> dict | None:
    """The ``painted`` setting, written by the weight brush in the page: {"skeleton": mark, "at": {vertex number:
    [[bone number, weight], ...]}}, the whole weights of each vertex the user painted. None when empty."""
    if not text.strip():
        return None
    try:
        given = json.loads(text)
        at = {int(v): [(int(b), float(w)) for b, w in row] for v, row in given["at"].items()}
        mark = str(given["skeleton"])
    except (ValueError, KeyError, TypeError, AttributeError):
        raise SystemExit("rig: the painted weights cannot be read; run it with rig.painted empty") from None
    if any(not row or any(not np.isfinite(w) or w < 0 for _, w in row) for row in at.values()):
        raise SystemExit("rig: every painted vertex needs weights of 0 or more")
    return {"skeleton": mark, "at": at}


def paint(path: Path, painted: dict) -> int:
    """Give the painted vertices of the rigged model the weights the user gave them. Returns how many."""
    rig = Rig(path)
    weights = rig.weights.copy()
    count, bones = weights.shape
    if any(v >= count or v < 0 or any(b >= bones or b < 0 for b, _ in row) for v, row in painted["at"].items()):
        raise SystemExit("rig: the painted weights are for another model")
    for v, row in painted["at"].items():
        weights[v] = 0.0
        for b, w in row:
            weights[v, b] += w
        total = weights[v].sum()
        if total <= 0:
            raise SystemExit("rig: a painted vertex lost all its weight")
        weights[v] /= total
    rig.save(path, weights)
    return len(painted["at"])
