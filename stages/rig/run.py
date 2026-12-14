"""Rig: give the game model a skeleton and skin weights.

SkinTokens (one model that writes a skeleton and then each bone's weights)
runs on the project's private ComfyUI. Its result depends on the seed, so
several are tried and each try is measured:

* are the joints inside the body,
* does every part of the surface have a bone near it,
* when each joint is bent in turn, how much of the surface around it tears,
* how far its joints are from those of the other tries.

The best try is kept and its weights are tidied: vertices that share a
position (split along UV seams) get the same weights, so seams do not open
when the model bends; the weights are smoothed a little; small loose parts
follow one bone; weak influences are dropped. Two pictures are written: the skeleton over the model, and the model
in a test pose with any torn faces marked.

The model run is on the graphics card (about 1 GB). Everything else is numpy,
scipy and pillow.
"""

from __future__ import annotations

import colorsys
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bakelib import write_glb  # noqa: E402
from glblib import COMPONENTS, DTYPES, accessor, read_glb  # noqa: E402
from stagelib import Stage  # noqa: E402

STAGE_DIR = Path(__file__).resolve().parent
ROOT = STAGE_DIR.parent.parent
NODES = STAGE_DIR / "vendor" / "comfy_nodes"
COMFY_MODELS = ROOT / "models" / "comfy"
CHECKPOINTS = {"full": "skintokens_bf16.safetensors", "int8": "skintokens_int8_convrot.safetensors"}

BEND = np.radians(45.0)  # each joint is bent this far in the bend test
TORN = (0.4, 2.0)  # an edge is torn when a bend makes it shorter or longer than these shares of its length
WEAK = 0.02  # influences below this are dropped
SMALL_PART = 0.08  # a loose part with fewer than this share of the vertices follows one bone
VIEW = 560
VIEWS = (0.0, 90.0, 180.0)
BACKGROUND = (24, 24, 28)

# The bones a two-legged character must have, by naming convention: hips, spine, head, then one side's arm and leg.
HUMANOID = {
    "mixamo": ("Hips", "Spine", "Head", ("{S}Arm", "{S}ForeArm", "{S}Hand", "{S}UpLeg", "{S}Leg", "{S}Foot"), ("Left", "Right")),
    "ue5": ("pelvis", "spine_01", "head", ("upperarm_{S}", "lowerarm_{S}", "hand_{S}", "thigh_{S}", "calf_{S}", "foot_{S}"), ("l", "r")),
    "vroid": ("J_Bip_C_Hips", "J_Bip_C_Spine", "J_Bip_C_Head",
              ("J_Bip_{S}_UpperArm", "J_Bip_{S}_LowerArm", "J_Bip_{S}_Hand", "J_Bip_{S}_UpperLeg", "J_Bip_{S}_LowerLeg", "J_Bip_{S}_Foot"),
              ("L", "R")),
}
# The test pose of a two-legged character: degrees about the x, y and z axes, for the left side (mirrored for the right).
POSE = {0: (0, 0, 0), 1: (10, 15, 0), 2: (15, 30, 0), 3: (0, 0, -40), 4: (0, -60, 0), 5: (0, 0, 20), 6: (-50, 0, 8), 7: (70, 0, 0), 8: (-20, 0, 0)}


def outputs_of(stage: Stage, name: str) -> dict:
    path = stage.job_dir / name / "result.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text()).get("outputs", {})


def existing(stage: Stage, relative: str | None) -> Path | None:
    if not relative:
        return None
    path = stage.job_path(relative)
    return path if path.is_file() else None


# -- reading and writing a rigged GLB -----------------------------------------


def node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], np.float64).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    m = np.eye(4)
    m[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]) * np.array(node.get("scale", (1.0, 1.0, 1.0)))
    m[:3, 3] = node.get("translation", (0.0, 0.0, 0.0))
    return m


class Rig:
    """One skinned mesh of a GLB: its bones in the order of the skin, and a full weight table [vertices, bones]."""

    def __init__(self, path: Path) -> None:
        self.doc, blob = read_glb(path)
        self.blob = bytearray(blob)
        nodes = self.doc["nodes"]
        parent = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
        world: dict[int, np.ndarray] = {}

        def placed(i: int) -> np.ndarray:
            if i not in world:
                world[i] = (placed(parent[i]) if i in parent else np.eye(4)) @ node_matrix(nodes[i])
            return world[i]

        skinned = [i for i, node in enumerate(nodes) if "skin" in node and "mesh" in node]
        primitives = [p for i in skinned for p in self.doc["meshes"][nodes[i]["mesh"]]["primitives"]]
        if len(skinned) != 1 or len(primitives) != 1:
            raise SystemExit("rig: expected the rigged model to have one skinned mesh")
        self.prim = primitives[0]
        joints = self.doc["skins"][nodes[skinned[0]]["skin"]]["joints"]
        column = {node: k for k, node in enumerate(joints)}
        self.names = [nodes[j].get("name", f"bone_{k}") for k, j in enumerate(joints)]
        self.parents = [column.get(parent.get(j), -1) for j in joints]
        self.heads = np.array([placed(j)[:3, 3] for j in joints])
        attributes = self.prim["attributes"]
        self.positions = accessor(self.doc, blob, attributes["POSITION"]).astype(np.float64)
        self.faces = accessor(self.doc, blob, self.prim["indices"]).reshape(-1, 3).astype(np.int64)
        index = accessor(self.doc, blob, attributes["JOINTS_0"]).astype(np.int64)
        weight = accessor(self.doc, blob, attributes["WEIGHTS_0"]).astype(np.float64)
        self.weights = np.zeros((len(self.positions), len(joints)))
        np.add.at(self.weights, (np.arange(len(index))[:, None], index), weight)

        self.children: list[list[int]] = [[] for _ in joints]
        for k, p in enumerate(self.parents):
            if p >= 0:
                self.children[p].append(k)
        self.depth = [0] * len(joints)
        for k in self.order():
            if self.parents[k] >= 0:
                self.depth[k] = self.depth[self.parents[k]] + 1

    def order(self) -> list[int]:
        """Bones with every parent ahead of its children."""
        out, stack = [], [k for k, p in enumerate(self.parents) if p < 0][::-1]
        while stack:
            k = stack.pop()
            out.append(k)
            stack.extend(reversed(self.children[k]))
        return out

    def subtree(self, bone: int) -> list[int]:
        out, stack = [], [bone]
        while stack:
            k = stack.pop()
            out.append(k)
            stack.extend(self.children[k])
        return out

    def save(self, path: Path, weights: np.ndarray) -> None:
        """Write the model with these weights: the four strongest bones of each vertex."""
        top = np.argsort(-weights, axis=1)[:, :4]
        value = np.take_along_axis(weights, top, axis=1)
        top[value <= 0] = 0
        value = value / np.maximum(value.sum(axis=1, keepdims=True), 1e-12)
        for name, data in (("JOINTS_0", top), ("WEIGHTS_0", value)):
            acc = self.doc["accessors"][self.prim["attributes"][name]]
            view = self.doc["bufferViews"][acc["bufferView"]]
            dtype = np.dtype(DTYPES[acc["componentType"]])
            payload = np.ascontiguousarray(data, dtype=dtype).tobytes()
            if COMPONENTS[acc["type"]] != 4 or view.get("byteStride", dtype.itemsize * 4) != dtype.itemsize * 4:
                raise SystemExit("rig: unexpected layout of the skin weights in the rigged model")
            start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            self.blob[start:start + len(payload)] = payload
        write_glb(path, self.doc, bytes(self.blob))


# -- geometry -------------------------------------------------------------------


def welded(positions: np.ndarray) -> np.ndarray:
    """For each vertex, the number of the place it is at: vertices split along UV seams share one."""
    _, place = np.unique(positions.astype(np.float32), axis=0, return_inverse=True)
    return place.reshape(-1)


def edges_of(faces: np.ndarray) -> np.ndarray:
    pairs = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)


def parts_of(place: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """For each vertex, which connected part of the surface it belongs to."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    count = int(place.max()) + 1
    e = edges_of(place[faces])
    _, label = connected_components(csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(count, count)), directed=False)
    return label[place]


def bone_distance(points: np.ndarray, rig: Rig) -> np.ndarray:
    """Distance [points, bones] from each point to each bone: the lines from its joint to its children's joints."""
    out = np.empty((len(points), len(rig.names)))
    for k, head in enumerate(rig.heads):
        best = np.linalg.norm(points - head, axis=1)
        for child in rig.children[k]:
            along = rig.heads[child] - head
            t = np.clip(((points - head) @ along) / max(along @ along, 1e-12), 0.0, 1.0)
            best = np.minimum(best, np.linalg.norm(points - head - t[:, None] * along, axis=1))
        out[:, k] = best
    return out


def inside(points: np.ndarray, positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Which points are inside the surface. A line from the point along each axis, both ways, is counted against
    the triangles it crosses; the point is inside when most of the six cross an odd number. Voting keeps the answer
    steady on a surface with holes or parts pushed through each other."""
    votes = np.zeros(len(points), dtype=np.int64)
    triangles = positions[faces]
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        for k, point in enumerate(points):
            d = (b[:, v] - c[:, v]) * (a[:, u] - c[:, u]) + (c[:, u] - b[:, u]) * (a[:, v] - c[:, v])
            ok = np.abs(d) > 1e-18
            safe = np.where(ok, d, 1.0)
            w0 = ((b[:, v] - c[:, v]) * (point[u] - c[:, u]) + (c[:, u] - b[:, u]) * (point[v] - c[:, v])) / safe
            w1 = ((c[:, v] - a[:, v]) * (point[u] - c[:, u]) + (a[:, u] - c[:, u]) * (point[v] - c[:, v])) / safe
            w2 = 1.0 - w0 - w1
            hit = ok & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            height = w0[hit] * a[hit, axis] + w1[hit] * b[hit, axis] + w2[hit] * c[hit, axis]
            votes[k] += int((height > point[axis]).sum() % 2) + int((height < point[axis]).sum() % 2)
    return votes >= 4


def rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis / max(np.linalg.norm(axis), 1e-12)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
        [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
        [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ])


def posed(rig: Rig, weights: np.ndarray, turns: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The vertices and joints after turning the given bones about their joints (rotations in the model's own axes),
    with every bone carrying its children, blended by the weights as a game engine does."""
    moves = np.tile(np.eye(4), (len(rig.names), 1, 1))
    for k in rig.order():
        base = moves[rig.parents[k]] if rig.parents[k] >= 0 else np.eye(4)
        if k in turns:
            about = np.eye(4)
            about[:3, :3] = turns[k]
            about[:3, 3] = rig.heads[k] - turns[k] @ rig.heads[k]
            base = base @ about
        moves[k] = base
    total = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    blended = np.einsum("nk,kab->nab", total, moves)
    vertices = np.einsum("nab,nb->na", blended[:, :3, :3], rig.positions) + blended[:, :3, 3]
    joints = np.einsum("kab,kb->ka", moves[:, :3, :3], rig.heads) + moves[:, :3, 3]
    return vertices, joints


def perpendicular(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    length = np.linalg.norm(direction)
    direction = direction / length if length > 1e-9 else np.array([0.0, 1.0, 0.0])
    other = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    first = np.cross(direction, other)
    first /= np.linalg.norm(first)
    return first, np.cross(direction, first)


def torn_edges(before: np.ndarray, after: np.ndarray, edges: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    ratio = np.linalg.norm(after[edges[:, 0]] - after[edges[:, 1]], axis=1) / lengths
    return (ratio < TORN[0]) | (ratio > TORN[1])


def bend_test(rig: Rig, weights: np.ndarray) -> tuple[float, str, float]:
    """Bend every joint in turn, two ways, and measure how much of the surface around it tears: of the edges that
    the bend deforms (their two ends are carried by different amounts), the share by length that ends up under 0.4
    or over 2 times as long. Returns the mean over the joints, and the worst joint with its share."""
    place = welded(rig.positions)
    first = np.zeros(int(place.max()) + 1, dtype=np.int64)
    first[place] = np.arange(len(place))
    edges = first[edges_of(place[rig.faces])]
    lengths = np.maximum(np.linalg.norm(rig.positions[edges[:, 0]] - rig.positions[edges[:, 1]], axis=1), 1e-12)
    shares, worst = [], ("", 0.0)
    for k, p in enumerate(rig.parents):
        carried = weights[:, rig.subtree(k)].sum(axis=1)
        if p < 0 or carried.max() < 0.5:
            continue
        deformed = np.abs(carried[edges[:, 0]] - carried[edges[:, 1]]) > 0.05
        if not deformed.any():
            continue
        share = 0.0
        for axis in perpendicular(rig.heads[k] - rig.heads[p]):
            turn = rotation(axis, BEND)
            moved = rig.positions + carried[:, None] * ((rig.positions - rig.heads[k]) @ turn.T + rig.heads[k] - rig.positions)
            torn = torn_edges(rig.positions, moved, edges, lengths)
            share = max(share, float(lengths[torn].sum() / lengths[deformed].sum()))
        shares.append(share)
        if share > worst[1]:
            worst = (rig.names[k], share)
    return (float(np.mean(shares)) if shares else 1.0), worst[0], worst[1]


def disagreement(joints: np.ndarray, others: list[np.ndarray], extent: float) -> float:
    """Mean distance from each joint to the nearest joint of another try and back, as a share of the model's size."""
    from scipy.spatial import cKDTree

    if not others:
        return 0.0
    tree = cKDTree(joints)
    return float(np.mean([(cKDTree(o).query(joints)[0].mean() + tree.query(o)[0].mean()) / 2 for o in others]) / extent)


# -- judging a try ----------------------------------------------------------------


def humanoid(rig: Rig, convention: str) -> tuple[bool | None, dict[int, tuple[int, int]]]:
    """Whether the skeleton is a two-legged character standing upright, and for the test pose which bone plays which
    part (part number, side sign). None when the bones carry no names to tell by."""
    if convention not in HUMANOID:
        return None, {}
    hips, spine, head, limbs, sides = HUMANOID[convention]
    at = {name: k for k, name in enumerate(rig.names)}
    roles: dict[int, tuple[int, int]] = {}
    wanted = [(hips, 0, 0), (spine, 1, 0), (head, 2, 0)]
    for side, sign in zip(sides, (1, -1)):
        wanted += [(limb.format(S=side), 3 + i, sign) for i, limb in enumerate(limbs)]
    for name, part, sign in wanted:
        if name not in at:
            return False, {}
        roles[at[name]] = (part, sign)
    up = rig.heads[at[head]] - rig.heads[at[hips]]
    upright = up[1] > 0.7 * np.linalg.norm(up)
    feet_below = all(rig.heads[at[limbs[5].format(S=s)]][1] < rig.heads[at[hips]][1] for s in sides)
    return bool(upright and feet_below), roles


def measure(rig: Rig, convention: str) -> dict:
    """What a try is judged by. Lower is better for every number but ``joints_inside``."""
    place = welded(rig.positions)
    weights = same_at_seams(rig.weights, place)
    extent = float(np.linalg.norm(rig.positions.max(axis=0) - rig.positions.min(axis=0)))
    used = weights.sum(axis=0) > 1e-6
    within = inside(rig.heads[used], rig.positions, rig.faces)
    share = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    reach = float((share * bone_distance(rig.positions, rig)).sum(axis=1).mean() / extent)
    tear, worst_joint, worst_share = bend_test(rig, weights)
    upright, _ = humanoid(rig, convention)
    return {
        "bones": len(rig.names),
        "bones_with_weight": int(used.sum()),
        "joints_inside": round(float(within.mean()), 3),
        "bone_distance": round(reach, 4),
        "bend_tear": round(tear, 4),
        "worst_bend": worst_joint,
        "worst_bend_tear": round(worst_share, 3),
        "seam_difference": round(float(np.abs(rig.weights - weights).max()), 3),
        "humanoid": upright,
        "joints": rig.heads[used],
        "extent": extent,
    }


def penalty(m: dict) -> float:
    """One number for a try; the lowest wins. Tearing at bent joints counts most, then standing apart from the
    other tries, then surface far from its bones and joints outside the body. With bone names that tell, a try
    that is not an upright two-legged skeleton loses to one that is."""
    return round(4.0 * m["bend_tear"] + 8.0 * m["disagreement"] + 2.0 * m["bone_distance"] + 0.5 * (1.0 - m["joints_inside"])
                 + (0.5 if m["humanoid"] is False else 0.0), 4)


# -- tidying the weights -------------------------------------------------------------


def same_at_seams(weights: np.ndarray, place: np.ndarray) -> np.ndarray:
    """Give vertices that share a position the mean of their weights."""
    total = np.zeros((int(place.max()) + 1, weights.shape[1]))
    np.add.at(total, place, weights)
    return (total / np.bincount(place)[:, None])[place]


def smoothed(weights: np.ndarray, place: np.ndarray, faces: np.ndarray, passes: int) -> np.ndarray:
    """Replace each vertex's weights by the mean of its neighbours', this many times. A bone's area then fades out
    over a few edges where it ended at one, which is what tears when a joint bends."""
    from scipy.sparse import csr_matrix

    count = int(place.max()) + 1
    e = edges_of(place[faces])
    near = csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(count, count))
    neighbours = np.maximum(np.asarray(near.sum(axis=1)).ravel(), 1.0)[:, None]
    first = np.zeros(count, dtype=np.int64)
    first[place] = np.arange(len(place))
    values = weights[first]
    for _ in range(passes):
        values = (near @ values) / neighbours
    return values[place]


def tidy(rig: Rig, passes: int) -> tuple[np.ndarray, dict]:
    place = welded(rig.positions)
    weights = smoothed(same_at_seams(rig.weights, place), place, rig.faces, passes)
    # Small loose parts (a pouch, a button, an ear ring) follow the bone that holds most of them.
    part = parts_of(place, rig.faces)
    sizes = np.bincount(part)
    rigid = 0
    for p in np.flatnonzero(sizes < SMALL_PART * len(part)):
        members = part == p
        weights[members] = 0.0
        weights[members, int(np.argmax(rig.weights[members].sum(axis=0)))] = 1.0
        rigid += 1
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    strongest = weights.max(axis=1, keepdims=True)
    weights[(weights < WEAK) & (weights < strongest)] = 0.0
    top = np.sort(weights, axis=1)[:, -4][:, None] if weights.shape[1] > 4 else 0.0
    weights[weights < top] = 0.0
    weights = same_at_seams(weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12), place)
    return weights, {"parts": int(len(sizes)), "parts_made_rigid": rigid,
                     "influences_per_vertex": round(float((weights > 0).sum(axis=1).mean()), 2)}


# -- pictures ---------------------------------------------------------------------------


def bone_colours(count: int) -> np.ndarray:
    return np.array([colorsys.hsv_to_rgb((k * 0.618) % 1.0, 0.55, 0.95) for k in range(count)])


def draw(vertices: np.ndarray, faces: np.ndarray, colours: np.ndarray, joints: np.ndarray | None, parents: list[int],
         centre: np.ndarray, size: float, marked: np.ndarray | None = None):
    """Front, side and back views. ``colours`` is one colour per vertex; ``marked`` faces are painted red."""
    from PIL import Image, ImageDraw

    sheet = Image.new("RGB", (VIEW * len(VIEWS), VIEW), BACKGROUND)
    for column, degrees in enumerate(VIEWS):
        t = np.radians(degrees)
        turn = np.array([[np.cos(t), 0.0, -np.sin(t)], [0.0, 1.0, 0.0], [np.sin(t), 0.0, np.cos(t)]])

        def flat(points: np.ndarray) -> np.ndarray:
            p = (points - centre) @ turn.T
            return np.stack([(p[:, 0] / size + 0.5) * VIEW, (0.5 - p[:, 1] / size) * VIEW], axis=1)

        turned = (vertices - centre) @ turn.T
        normal = np.cross(turned[faces[:, 1]] - turned[faces[:, 0]], turned[faces[:, 2]] - turned[faces[:, 0]])
        shade = 0.35 + 0.65 * np.abs(normal[:, 2]) / np.maximum(np.linalg.norm(normal, axis=1), 1e-12)
        face_colour = colours[faces].mean(axis=1) * shade[:, None]
        if marked is not None:
            face_colour[marked] = (0.95, 0.15, 0.15)
        xy = flat(vertices)
        image = Image.new("RGB", (VIEW, VIEW), BACKGROUND)
        pen = ImageDraw.Draw(image)
        for f in np.argsort(turned[faces][:, :, 2].mean(axis=1)):
            pen.polygon([tuple(xy[i]) for i in faces[f]], fill=tuple(int(255 * c) for c in face_colour[f]))
        if joints is not None:
            image = Image.blend(image, Image.new("RGB", image.size, BACKGROUND), 0.35)
            pen = ImageDraw.Draw(image)
            at = flat(joints)
            for k, p in enumerate(parents):
                if p >= 0:
                    pen.line([tuple(at[p]), tuple(at[k])], fill=(255, 255, 255), width=2)
            for x, y in at:
                pen.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 210, 60), outline=(0, 0, 0))
        sheet.paste(image, (column * VIEW, 0))
    return sheet


def test_pose(rig: Rig, roles: dict[int, tuple[int, int]]) -> dict[int, np.ndarray]:
    """A pose that bends most joints at once. A two-legged character turns its head and body, lowers one arm and
    raises the other, bends its elbows and lifts a knee; anything else has every joint bent a little."""
    turns: dict[int, np.ndarray] = {}
    if roles:
        for bone, (part, sign) in roles.items():
            x, y, z = np.radians(POSE[part])
            if part >= 3 and sign < 0:  # the right side mirrors the left, and does a little less so the two differ
                x, y, z = 0.6 * x, -0.6 * y, -0.6 * z
            turns[bone] = rotation(np.array([0.0, 0.0, 1.0]), z) @ rotation(np.array([0.0, 1.0, 0.0]), y) @ rotation(np.array([1.0, 0.0, 0.0]), x)
        return turns
    for k, p in enumerate(rig.parents):
        if p >= 0 and rig.depth[k] >= 2:
            axis = perpendicular(rig.heads[k] - rig.heads[p])[rig.depth[k] % 2]
            turns[k] = rotation(axis, np.radians(25.0) * (1 if k % 2 else -1))
    return turns


# -- running the model ---------------------------------------------------------------------


class Progress:
    """Passes ComfyUI's progress on as one part of this stage's own."""

    def __init__(self, stage: Stage, low: float, span: float) -> None:
        self.stage, self.name, self.log = stage, stage.name, stage.log
        self.low, self.span, self.message = low, span, "Rigging"

    def progress(self, step: str, fraction: float | None = None, message: str | None = None) -> None:
        self.stage.progress("rig", round(self.low + self.span * (fraction or 0.0), 3), self.message)


def workflow(checkpoint: str, seed: int, params: dict) -> dict:
    return {
        "model": {"class_type": "SkinTokensModelLoader", "inputs": {"model_name": checkpoint}},
        "file": {"class_type": "Load3DAdvanced", "inputs": {"model_file": "model.glb", "viewport_state": {}, "width": 512, "height": 512}},
        "rig": {"class_type": "SkinTokensGenerator", "inputs": {
            "model": ["model", 0], "model_3d": ["file", 0], "seed": seed, "num_beams": 10, "top_k": 5, "top_p": 0.95,
            "temperature": 1.0, "repetition_penalty": 2.0, "use_skeleton": False, "bone_names": params["bone_names"],
            "postprocess": False, "skeleton_style": params["skeleton_style"]}},
        "save": {"class_type": "SaveGLB", "inputs": {"mesh": ["rig", 0], "filename_prefix": f"rig_{seed}"}},
    }


def run_model(stage: Stage, source: Path, checkpoint: str, seeds: list[int]) -> dict[int, Path]:
    from comfylib import MODEL_PATHS, Comfy, newest

    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    model_paths = work / "model_paths.yaml"
    model_paths.write_text(
        MODEL_PATHS.read_text()
        + f"rig:\n  base_path: {COMFY_MODELS}\n  checkpoints: checkpoints\n"
        + f"rig_nodes:\n  base_path: {NODES.parent}\n  custom_nodes: {NODES.name}\n"
    )
    progress = Progress(stage, 0.05, 0.0)
    comfy = Comfy(progress, work, stage.out_dir / "comfy.log", model_paths=model_paths)
    made: dict[int, Path] = {}
    try:
        shutil.copy(source, comfy.dirs["input"] / "model.glb")
        comfy.wait_ready()
        for i, seed in enumerate(seeds):
            progress.low, progress.span = 0.15 + 0.45 * i / len(seeds), 0.45 / len(seeds)
            progress.message = f"Rigging, try {i + 1} of {len(seeds)}"
            try:
                comfy.run(workflow(checkpoint, seed, stage.params), {}, {"rig": 10.0}, timeout_minutes=10, expected_seconds=10.0)
            except SystemExit as failure:
                # One seed can fail to finish a skeleton; the others still count.
                stage.log(f"try with seed {seed} failed: {failure}")
                if "out of memory" in str(failure) or comfy.process.poll() is not None:
                    raise
                continue
            written = newest(comfy.dirs["output"], f"rig_{seed}_", ".glb")
            if written:
                made[seed] = stage.out_dir / "_tries" / f"seed_{seed}.glb"
                made[seed].parent.mkdir(exist_ok=True)
                shutil.move(written, made[seed])
    finally:
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)
    return made


def main() -> None:
    stage = Stage(STAGE_DIR)
    params = stage.params
    if not params["enabled"]:
        stage.finish({}, {"skipped": True})
        return
    # Only the game model is rigged. On the detailed model, with a hundred times the vertices, SkinTokens gave
    # skeletons of 42 to 92 bones that differed from seed to seed (measured on one model).
    source = existing(stage, outputs_of(stage, "lowbake").get("mesh"))
    if not source:
        stage.finish({}, {"skipped": True, "reason": "no game model to rig"})
        return
    checkpoint = CHECKPOINTS[params["weights"]]
    if not (NODES / "ComfyUI-SkinTokens" / "nodes_skintokens.py").is_file() or not (COMFY_MODELS / "checkpoints" / checkpoint).exists():
        flag = " --int8" if params["weights"] == "int8" else ""
        raise SystemExit(f"rig: SkinTokens is not set up; run scripts/setup-rig.sh{flag}")
    stage.require_free_gpu("rig", 3000)

    started = time.monotonic()
    timings: dict[str, float] = {}

    def lap(name: str) -> None:
        nonlocal started
        timings[name] = round(time.monotonic() - started, 1)
        started = time.monotonic()

    stage.progress("rig", 0.02, "Starting SkinTokens")
    shutil.rmtree(stage.out_dir / "_tries", ignore_errors=True)
    seeds = [params["seed"] + i for i in range(params["tries"])]
    made = run_model(stage, source, checkpoint, seeds)
    lap("model")
    if not made:
        raise SystemExit("rig: SkinTokens did not finish a skeleton for any seed; see rig/comfy.log. Try another seed.")

    stage.progress("judge", 0.62, "Comparing the tries")
    tries = [{"seed": seed, **measure(Rig(path), params["bone_names"])} for seed, path in made.items()]
    for t in tries:
        t["disagreement"] = round(disagreement(t["joints"], [o["joints"] for o in tries if o is not t], t["extent"]), 4)
        t["penalty"] = penalty(t)
    for t in tries:
        del t["joints"], t["extent"]
        stage.log(f"seed {t['seed']}: {t}")
    best = min(tries, key=lambda t: t["penalty"])
    rig = Rig(made[best["seed"]])
    lap("judge")

    stage.progress("tidy", 0.75, "Tidying the weights")
    weights, tidied = tidy(rig, params["smoothing"])
    out = stage.out_dir / "rigged.glb"
    rig.save(out, weights)
    final = Rig(out)
    tear, worst_joint, worst_share = bend_test(final, final.weights)
    lap("tidy")

    stage.progress("pictures", 0.85, "Drawing the skeleton")
    low, high = rig.positions.min(axis=0), rig.positions.max(axis=0)
    centre, size = (low + high) / 2, float((high - low).max()) * 1.08
    colours = (final.weights / np.maximum(final.weights.sum(axis=1, keepdims=True), 1e-12)) @ bone_colours(len(final.names))
    skeleton = stage.out_dir / "skeleton.png"
    draw(final.positions, final.faces, colours, final.heads, final.parents, centre, size).save(skeleton)

    upright, roles = humanoid(final, params["bone_names"])
    moved, moved_joints = posed(final, final.weights, test_pose(final, roles if upright else {}))
    edges = edges_of(final.faces)
    lengths = np.maximum(np.linalg.norm(final.positions[edges[:, 0]] - final.positions[edges[:, 1]], axis=1), 1e-12)
    torn = np.zeros(len(final.positions), dtype=bool)
    torn[edges[torn_edges(final.positions, moved, edges, lengths)].ravel()] = True
    marked = torn[final.faces].sum(axis=1) >= 2
    reach = np.abs(np.concatenate([moved, final.positions]) - centre).max() * 2.1
    grey = np.full((len(moved), 3), 0.78)
    pose = stage.out_dir / "pose_test.png"
    draw(moved, final.faces, grey, None, final.parents, centre, max(size, float(reach)), marked).save(pose)
    lap("pictures")
    shutil.rmtree(stage.out_dir / "_tries", ignore_errors=True)

    metrics = {
        "weights": params["weights"],
        "seed_used": best["seed"],
        "tries": tries,
        "bones": len(final.names),
        "bone_names": final.names,
        "humanoid": upright,
        "vertices": int(len(final.positions)),
        **tidied,
        "seam_difference_before": best["seam_difference"],
        "bend_tear_before": best["bend_tear"],
        "bend_tear": round(tear, 4),
        "worst_bend": worst_joint,
        "worst_bend_tear": round(worst_share, 3),
        "pose_test_torn_faces": int(marked.sum()),
        "bytes": out.stat().st_size,
        "timings": timings,
    }
    stage.finish({"mesh": stage.relative(out), "skeleton": stage.relative(skeleton), "pose_test": stage.relative(pose)}, metrics)


if __name__ == "__main__":
    main()
