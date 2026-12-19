"""Reading, posing and drawing a rigged GLB. Shared by the stages that work on a skeleton. Numpy and pillow only."""

from __future__ import annotations

import colorsys
from pathlib import Path

import numpy as np

from bakelib import write_glb
from glblib import COMPONENTS, DTYPES, accessor, read_glb


BEND = np.radians(45.0)  # each joint is bent this far in the bend test
TORN = (0.4, 2.0)  # an edge is torn when a bend makes it shorter or longer than these shares of its length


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
        # For animation: each bone's node, where it stands at rest, and where the node above it stands.
        self.joint_nodes = list(joints)
        self.rest_world = np.array([placed(j) for j in joints])
        self.above_world = np.array([placed(parent[j]) if j in parent else np.eye(4) for j in joints])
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


def welded(positions: np.ndarray) -> np.ndarray:
    """For each vertex, the number of the place it is at: vertices split along UV seams share one."""
    _, place = np.unique(positions.astype(np.float32), axis=0, return_inverse=True)
    return place.reshape(-1)


def edges_of(faces: np.ndarray) -> np.ndarray:
    pairs = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)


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


def skinned(rig: Rig, weights: np.ndarray, turn: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The vertices of one frame, given how far each bone has turned since rest and where it is, blended by the weights as a game engine does."""
    shift = at - np.einsum("kab,kb->ka", turn, rig.heads)
    blended = (weights @ turn.reshape(len(turn), 9)).reshape(-1, 3, 3)
    return np.einsum("nab,nb->na", blended, rig.positions) + weights @ shift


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


def bone_colours(count: int) -> np.ndarray:
    return np.array([colorsys.hsv_to_rgb((k * 0.618) % 1.0, 0.55, 0.95) for k in range(count)])


def draw(vertices: np.ndarray, faces: np.ndarray, colours: np.ndarray, joints: np.ndarray | None, parents: list[int],
         centre: np.ndarray, size: float, marked: np.ndarray | None = None, views: tuple = VIEWS, view: int = VIEW):
    """Views from the given angles (front, side and back unless told otherwise), side by side. ``colours`` is one
    colour per vertex; ``marked`` faces are painted red."""
    from PIL import Image, ImageDraw

    VIEW = view
    sheet = Image.new("RGB", (VIEW * len(views), VIEW), BACKGROUND)
    for column, degrees in enumerate(views):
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
