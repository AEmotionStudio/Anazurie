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


# The names of the standard skeleton's 22 body joints in each convention: hips; left and right thigh; spine; knees; spine;
# feet; chest; toes; neck; shoulders; head; upper arms; forearms; hands.
BONES = {
    "mixamo": ["Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1", "LeftFoot", "RightFoot", "Spine2",
               "LeftToeBase", "RightToeBase", "Neck", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
               "LeftForeArm", "RightForeArm", "LeftHand", "RightHand"],
    "ue5": ["pelvis", "thigh_l", "thigh_r", "spine_01", "calf_l", "calf_r", "spine_02", "foot_l", "foot_r", "spine_03",
            "ball_l", "ball_r", "neck_01", "clavicle_l", "clavicle_r", "head", "upperarm_l", "upperarm_r",
            "lowerarm_l", "lowerarm_r", "hand_l", "hand_r"],
    "vroid": ["J_Bip_C_Hips", "J_Bip_L_UpperLeg", "J_Bip_R_UpperLeg", "J_Bip_C_Spine", "J_Bip_L_LowerLeg", "J_Bip_R_LowerLeg",
              "J_Bip_C_Chest", "J_Bip_L_Foot", "J_Bip_R_Foot", "J_Bip_C_UpperChest", "J_Bip_L_ToeBase", "J_Bip_R_ToeBase",
              "J_Bip_C_Neck", "J_Bip_L_Shoulder", "J_Bip_R_Shoulder", "J_Bip_C_Head", "J_Bip_L_UpperArm", "J_Bip_R_UpperArm",
              "J_Bip_L_LowerArm", "J_Bip_R_LowerArm", "J_Bip_L_Hand", "J_Bip_R_Hand"],
}
WINGS = 1.8  # arms longer than this many legs are taken for wings
THIGHS_APART = 0.03  # of the height, at least
ON_THE_GROUND = 0.2  # of the height: hands lower than this are feet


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
        # A clear shell of glass (glasslib.py) rides on one bone beside the skin and is not part of it.
        materials = self.doc.get("materials", [])
        primitives = [p for i in skinned for p in self.doc["meshes"][nodes[i]["mesh"]]["primitives"]
                      if "material" not in p or materials[p["material"]].get("name") != "glass"]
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


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def shortest_turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation that takes direction ``a`` to direction ``b`` (any number of pairs at once)."""
    a, b = unit(np.asarray(a, np.float64)), unit(np.asarray(b, np.float64))
    v, c = np.cross(a, b), (a * b).sum(-1)
    cross = np.zeros(v.shape[:-1] + (3, 3))
    cross[..., 0, 1], cross[..., 0, 2], cross[..., 1, 0] = -v[..., 2], v[..., 1], v[..., 2]
    cross[..., 1, 2], cross[..., 2, 0], cross[..., 2, 1] = -v[..., 0], -v[..., 1], v[..., 0]
    out = np.eye(3) + cross + cross @ cross / np.maximum(1.0 + c, 1e-9)[..., None, None]
    opposite = c < -1.0 + 1e-9  # straight back: half a turn about any axis square to ``a``
    if np.any(opposite):
        other = np.where(np.abs(a[..., :1]) < 0.8, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        axis = unit(np.cross(a, other))
        half = 2.0 * axis[..., :, None] * axis[..., None, :] - np.eye(3)
        out = np.where(opposite[..., None, None], half, out)
    return out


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
    wanted = [(hips, 0, 0), (head, 2, 0)] + ([(spine, 1, 0)] if spine in at else [])  # a stiff body may have no spine
    for side, sign in zip(sides, (1, -1)):
        wanted += [(limb.format(S=side), 3 + i, sign) for i, limb in enumerate(limbs)]
    for name, part, sign in wanted:
        if name not in at:
            return False, {}
        roles[at[name]] = (part, sign)
    up = rig.heads[at[head]] - rig.heads[at[hips]]
    upright = up[1] > 0.7 * np.linalg.norm(up)
    feet_below = all(rig.heads[at[limbs[5].format(S=s)]][1] < rig.heads[at[hips]][1] for s in sides)
    # Some skeletons have one more joint on the way from the hips to each thigh, and the names along the leg are then all
    # one joint off. Both "thighs" lie in the middle.
    thighs = [rig.heads[at[limbs[3].format(S=s)]] for s in sides]
    apart = abs(thighs[0][0] - thighs[1][0]) > THIGHS_APART * float(np.ptp(rig.positions[:, 1]))
    return bool(upright and feet_below and apart), roles


def two_legged(rig: Rig) -> dict[int, int]:
    """Which bone plays which of the 22 joints of BONES, told by where the bones are and how they hang together. Empty
    unless the skeleton clearly is a body with a head above the hips, two arms and two legs: not an animal on four legs, not a bird."""
    heads, children = rig.heads, rig.children
    floor, height = float(rig.positions[:, 1].min()), float(np.ptp(rig.positions[:, 1]))

    def length(way: list[int]) -> float:
        return float(np.linalg.norm(np.diff(heads[way], axis=0), axis=1).sum())

    def ways(bone: int) -> list[list[int]]:
        """Every way from this bone down to a tip."""
        return [[bone, *way] for c in children[bone] for way in ways(c)] or [[bone]]

    def limb(bone: int) -> list[int]:
        """The longest way down from here, as far as the first joint after the third that has a hand's or foot's branches."""
        way = max(ways(bone), key=length)
        for i, k in enumerate(way):
            if i >= 2 and len(children[k]) > 1:
                return way[:i + 1]
        return way

    def pair(bone: int, without: set[int]) -> tuple[list[int], list[int]] | None:
        """The longest left and right limb that hang from this bone, if each has three joints and they match in length."""
        found = [limb(c) for c in children[bone] if c not in without]
        left = [w for w in found if len(w) >= 3 and heads[w[2]][0] > heads[bone][0]]
        right = [w for w in found if len(w) >= 3 and heads[w[2]][0] < heads[bone][0]]
        if not left or not right:
            return None
        left, right = max(left, key=length), max(right, key=length)
        a, b = length(left), length(right)
        return (left, right) if min(a, b) > 0.5 * max(a, b) else None

    def lowest(way: list[int]) -> float:
        return float(heads[way][:, 1].min())

    legs = None
    for hips in rig.order():  # the highest bone in the tree that a pair of legs hangs from
        low = {c for c in children[hips] if min(lowest(w) for w in ways(c)) > floor + ON_THE_GROUND * height}
        legs = pair(hips, low)
        if legs:
            break
    if not legs:
        return {}
    above = [w for c in children[hips] if c not in (legs[0][0], legs[1][0]) for w in ways(c)]
    best: tuple[float, list[int], tuple[list[int], list[int]]] | None = None
    for way in above:  # the way to the head, and the pair of arms that hangs from it
        if abs(heads[way[-1]][0] - heads[hips][0]) > 0.25 * height:
            continue
        trunk = [hips, *way]
        for i, k in enumerate(trunk[:-1]):
            arms = pair(k, {trunk[i + 1], legs[0][0], legs[1][0]})
            if arms:
                value = min(length(arms[0]), length(arms[1])) + float(heads[way[-1]][1] - heads[hips][1])
                if best is None or value > best[0]:
                    best = (value, trunk[:i + 1] + [-1] + trunk[i + 1:], arms)
    if not best:
        return {}
    trunk, arms = best[1], best[2]
    cut = trunk.index(-1)
    spine, neck = trunk[1:cut], trunk[cut + 1:]
    for i, k in enumerate(neck[:-1]):  # ears, eyes and hair hang from the head
        if len(children[k]) > 1 and (i or abs(heads[neck[1]][0] - heads[k][0]) > 0.05 * height):
            neck = neck[:i + 1]
            break
    top = neck[1] if len(neck) > 1 else neck[0]
    up = heads[top] - heads[hips]
    reach, stand = np.mean([length(w) for w in arms]), np.mean([length(w) for w in legs])
    if (up[1] < 0.7 * np.linalg.norm(up) or reach > WINGS * stand or min(lowest(w) for w in arms) < floor + ON_THE_GROUND * height
            or max(lowest(w) for w in legs) > heads[hips][1]):
        return {}

    roles = {0: hips, 15: top}
    if len(neck) > 1:
        roles[12] = neck[0]
    if spine:
        roles[3] = spine[0]
    if len(spine) > 1:
        roles[9] = spine[-1]
    if len(spine) > 2:
        roles[6] = spine[len(spine) // 2]
    for side, (leg, arm) in enumerate(zip(legs, arms)):
        if len(leg) > 3 and abs(heads[leg[0]][0] - heads[hips][0]) < 0.3 * abs(heads[leg[1]][0] - heads[hips][0]):
            leg = leg[1:]  # a joint between the hips and the thigh
        for joint, k in zip((1, 4, 7, 10), leg):
            roles[joint + side] = k
        # With a collarbone the arm has a joint more, and starts well nearer the middle than the shoulder is.
        out = np.abs(heads[arm, 0] - heads[hips][0])
        collar = len(arm) > 3 and out[0] < 0.7 * out[1]
        for joint, k in zip((13, 16, 18, 20) if collar else (16, 18, 20), arm):
            roles[joint + side] = k
    return {k: joint for joint, k in roles.items()}


def name_by_place(rig: Rig, convention: str) -> bool:
    """Give a two-legged character whose bones are named wrongly the names that belong to their places. Returns whether it did."""
    if convention not in BONES or humanoid(rig, convention)[0]:
        return False
    roles = two_legged(rig)
    if not roles:
        return False
    before = list(rig.names)
    rig.names = [BONES[convention][roles[k]] if k in roles else f"bone_{k}" for k in range(len(rig.names))]
    if not humanoid(rig, convention)[0]:
        rig.names = before
        return False
    for k, node in enumerate(rig.joint_nodes):
        rig.doc["nodes"][node]["name"] = rig.names[k]
    return True


def sides_by_place(rig: Rig, convention: str) -> list[str]:
    """Swap left and right in the names of an upright character's arms or legs that lie on the other side. The model faces
    the viewer, so its left is at positive x. Returns what was swapped. On one robot only the arms were the wrong way round."""
    if not humanoid(rig, convention)[0]:
        return []
    _, _, _, limbs, sides = HUMANOID[convention]
    at = {name: k for k, name in enumerate(rig.names)}
    left, right = ({"mixamo": "{S}", "ue5": "_{S}", "vroid": "_{S}_"}[convention].format(S=s) for s in sides)

    def other(name: str) -> str:
        for a, b in ((left, right), (right, left)):
            if convention == "mixamo" and name.startswith(a):
                return b + name[len(a):]
            if convention == "ue5" and name.endswith(a):
                return name[:-len(a)] + b
            if convention == "vroid" and a in name:
                return name.replace(a, b, 1)
        return name

    swapped = []
    for what, limb in (("arms", limbs[0]), ("legs", limbs[3])):
        pair = [at[limb.format(S=s)] for s in sides]
        if rig.heads[pair[0]][0] >= rig.heads[pair[1]][0]:
            continue
        members: set[int] = set()
        for k in pair:
            while rig.parents[k] >= 0 and other(rig.names[rig.parents[k]]) != rig.names[rig.parents[k]]:
                k = rig.parents[k]  # the collarbone
            members |= set(rig.subtree(k))
        for k in members:
            rig.names[k] = other(rig.names[k])
            rig.doc["nodes"][rig.joint_nodes[k]]["name"] = rig.names[k]
        swapped.append(what)
    return swapped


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
