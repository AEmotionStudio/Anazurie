"""A skinned model's one mesh, and new bones for it: what the hair and clothes stages share. They read the rigged
model, add lines of bones (hair, a skirt), bind parts of the mesh to them and write it back."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from bakelib import write_glb
from glblib import DTYPES, accessor, image_bytes, read_glb
from riglib import Rig


class Model:
    """The one skinned mesh of a GLB, everything per vertex, and its pictures."""

    def __init__(self, path: Path) -> None:
        self.rig = Rig(path)
        self.doc, self.blob = read_glb(path)
        prim = self.rig.prim
        self.prim = next(p for m in self.doc["meshes"] for p in m["primitives"]
                         if p.get("indices") == prim.get("indices") and p["attributes"] == prim["attributes"])
        attributes = self.prim["attributes"]
        read = lambda key: accessor(self.doc, self.blob, attributes[key]).astype(np.float64) if key in attributes else None  # noqa: E731
        self.pos, self.faces, self.weights = self.rig.positions.copy(), self.rig.faces.copy(), self.rig.weights.copy()
        self.normals, self.tangents, self.uv = read("NORMAL"), read("TANGENT"), read("TEXCOORD_0")
        material = self.doc["materials"][self.prim["material"]] if "material" in self.prim else {}
        pbr = material.get("pbrMetallicRoughness", {})
        self.slots = {key: entry["index"] for key, entry in (("albedo", pbr.get("baseColorTexture")), ("normal", material.get("normalTexture")),
                                                            ("orm", pbr.get("metallicRoughnessTexture"))) if entry is not None}
        self.pictures = {key: Image.open(io.BytesIO(image_bytes(self.doc, self.blob, index))) for key, index in self.slots.items()}
        self.painted = False

    @property
    def texture(self) -> np.ndarray | None:
        return np.asarray(self.pictures["albedo"].convert("RGB")) if "albedo" in self.pictures else None

    def held_by(self, bones: list[int]) -> np.ndarray:
        return self.weights[:, bones].sum(axis=1) / np.maximum(self.weights.sum(axis=1), 1e-9)


def project(points: np.ndarray, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Points onto a line of joints: distance, segment, the place along that segment (0-1) and the length from the
    first joint."""
    a, ab = joints[:-1], np.diff(joints, axis=0)
    l2 = np.maximum((ab ** 2).sum(axis=1), 1e-18)
    u = np.clip(((points[:, None] - a[None]) * ab[None]).sum(-1) / l2[None], 0, 1)
    dist = np.linalg.norm(points[:, None] - (a[None] + u[..., None] * ab[None]), axis=-1)
    k = dist.argmin(axis=1)
    rows = np.arange(len(points))
    along = np.r_[0, np.cumsum(np.sqrt(l2))]
    return dist[rows, k], k, u[rows, k], along[k] + u[rows, k] * np.sqrt(l2[k])


def chain_weights(points: np.ndarray, joints: np.ndarray, bones: list[int], ramp: float, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Weights [points, count] on a chain's bones, as HairDeck binds cards: a point on segment k follows bone k, blended
    with the next or the one before across a joint, and the whole binding grows from nothing at the chain's root over
    `ramp`. Also the binding's strength per point (0-1); the rest belongs to whatever held the point before."""
    _, k, u, along = project(points, joints)
    segments = len(joints) - 1
    k2, alpha = k.copy(), np.ones(len(points))
    low, high = (u < 0.5) & (k > 0), (u > 0.5) & (k < segments - 1)
    k2[low], alpha[low] = k[low] - 1, 0.5 + u[low]
    k2[high], alpha[high] = k[high] + 1, 1.5 - u[high]
    strength = np.clip(along / max(ramp, 1e-9), 0, 1)
    out = np.zeros((len(points), count))
    rows = np.arange(len(points))
    bone = np.asarray(bones)
    np.add.at(out, (rows, bone[k]), strength * alpha)
    np.add.at(out, (rows, bone[k2]), strength * (1 - alpha))
    return out, strength


def nearest_chain(points: np.ndarray, chains: list[np.ndarray], reach: float) -> np.ndarray:
    """The chain nearest each point, or -1 when none is within reach."""
    if not chains:
        return np.full(len(points), -1)
    dist = np.stack([project(points, j)[0] for j in chains], 1)
    best = dist.argmin(axis=1)
    best[dist[np.arange(len(points)), best] > reach] = -1
    return best


def add_bones(model: Model, head: int, chains: list[np.ndarray], prefix: str = "hair") -> list[list[int]]:
    """A line of bones under bone ``head`` (the head, for hair; the hips, for a skirt) for each chain, one at each
    joint (the last, at the tip, holds no skin), named ``prefix_CC_JJ``. Each bone keeps the turn and size of the bone
    it hangs from, so only its place is new. Returns the new bones' columns per chain."""
    doc, rig = model.doc, model.rig
    nodes = doc["nodes"]
    head_node = rig.joint_nodes[head]
    head_world = rig.rest_world[head]
    turn = head_world[:3, :3]
    inv_turn = np.linalg.inv(turn)
    skin = next(s for s in doc["skins"] if head_node in s["joints"])
    columns, binds = [], []
    for c, joints in enumerate(chains):
        cols, parent, parent_at = [], head_node, head_world[:3, 3]
        for j, at in enumerate(joints):
            node = {"name": f"{prefix}_{c + 1:02d}_{j + 1:02d}", "translation": [float(v) for v in inv_turn @ (at - parent_at)]}
            nodes.append(node)
            index = len(nodes) - 1
            nodes[parent].setdefault("children", []).append(index)
            skin["joints"].append(index)
            world = np.eye(4)
            world[:3, :3], world[:3, 3] = turn, at
            binds.append(np.linalg.inv(world))
            cols.append(len(skin["joints"]) - 1)
            parent, parent_at = index, at
        columns.append(cols)
    old = accessor(doc, model.blob, skin["inverseBindMatrices"]).reshape(-1, 4, 4) if "inverseBindMatrices" in skin else \
        np.tile(np.eye(4).T.reshape(1, 4, 4), (len(skin["joints"]) - len(binds), 1, 1))
    # glTF stores matrices column by column
    model.inverse_binds = np.concatenate([old, np.stack([b.T for b in binds])]) if binds else old
    model.skin = skin
    model.weights = np.concatenate([model.weights, np.zeros((len(model.weights), len(binds)))], 1)
    return columns


def vertex_normals(pos: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n = np.zeros_like(pos)
    face_n = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    for corner in range(3):
        np.add.at(n, faces[:, corner], face_n)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def top_four(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    top = np.argsort(-weights, axis=1)[:, :4]
    value = np.take_along_axis(weights, top, axis=1)
    top[value <= 0] = 0
    value = value / np.maximum(value.sum(axis=1, keepdims=True), 1e-12)
    return top, value


def write(model: Model, out: Path) -> None:
    """The model with its new mesh, bones, binding and (when painted) pictures, in a fresh binary part."""
    doc, blob = model.doc, model.blob
    old_views = doc["bufferViews"]
    datas: list[bytes] = []
    views: list[dict] = []
    keep_view: dict[int, int] = {}

    def new_view(payload: bytes, target: int | None = None) -> int:
        datas.append(payload)
        view = {"buffer": 0, "_data": len(datas) - 1, "byteLength": len(payload)}
        if target:
            view["target"] = target
        views.append(view)
        return len(views) - 1

    def keep(index: int) -> int:
        if index not in keep_view:
            v = old_views[index]
            start = v.get("byteOffset", 0)
            copy = {key: value for key, value in v.items() if key not in ("byteOffset", "buffer")}
            datas.append(blob[start:start + v["byteLength"]])
            copy.update({"buffer": 0, "_data": len(datas) - 1})
            views.append(copy)
            keep_view[index] = len(views) - 1
        return keep_view[index]

    def put(values: np.ndarray, kind: str, component: int = 5126, target: int | None = 34962, limits: bool = False,
            index: int | None = None) -> int:
        values = np.ascontiguousarray(values, DTYPES[component])
        acc = {"bufferView": new_view(values.tobytes(), target), "componentType": component, "count": int(len(values)), "type": kind}
        if limits:
            flat = values.reshape(len(values), -1).astype(np.float64)
            acc["min"], acc["max"] = [float(v) for v in flat.min(axis=0)], [float(v) for v in flat.max(axis=0)]
        if index is None:
            doc["accessors"].append(acc)
            return len(doc["accessors"]) - 1
        doc["accessors"][index] = acc
        return index

    attributes = model.prim["attributes"]
    replaced = set(attributes.values()) | {model.prim["indices"]}
    if "inverseBindMatrices" in model.skin:
        replaced.add(model.skin["inverseBindMatrices"])
    for i, acc in enumerate(doc["accessors"]):
        if i not in replaced and "bufferView" in acc:
            acc["bufferView"] = -1 - keep(acc["bufferView"])
    joints, weights = top_four(model.weights)
    joint_type = doc["accessors"][attributes["JOINTS_0"]]["componentType"]
    if joint_type == 5121 and len(model.skin["joints"]) > 255:
        joint_type = 5123
    put(model.pos, "VEC3", limits=True, index=attributes["POSITION"])
    if model.normals is not None:
        put(model.normals / np.maximum(np.linalg.norm(model.normals, axis=1, keepdims=True), 1e-12), "VEC3", index=attributes["NORMAL"])
    if model.tangents is not None:
        t = model.tangents.copy()
        t[:, :3] /= np.maximum(np.linalg.norm(t[:, :3], axis=1, keepdims=True), 1e-12)
        t[:, 3] = np.where(t[:, 3] < 0, -1.0, 1.0)
        put(t, "VEC4", index=attributes["TANGENT"])
    if model.uv is not None:
        put(model.uv, "VEC2", index=attributes["TEXCOORD_0"])
    put(joints, "VEC4", component=joint_type, index=attributes["JOINTS_0"])
    put(weights, "VEC4", index=attributes["WEIGHTS_0"])
    small = len(model.pos) < 65535
    put(model.faces.reshape(-1), "SCALAR", component=5123 if small else 5125, target=34963, index=model.prim["indices"])
    model.skin["inverseBindMatrices"] = put(model.inverse_binds.reshape(-1, 16), "MAT4", target=None,
                                            index=model.skin.get("inverseBindMatrices"))
    painted = {doc["textures"][index]["source"] for index in model.slots.values()} if model.painted else set()
    for i, image in enumerate(doc.get("images", [])):
        if "bufferView" in image and i not in painted:
            image["bufferView"] = -1 - keep(image["bufferView"])
    if model.painted:
        for key, index in model.slots.items():
            out_png = io.BytesIO()
            model.pictures[key].save(out_png, format="PNG", optimize=False, compress_level=6)
            image = doc["images"][doc["textures"][index]["source"]]
            image["bufferView"], image["mimeType"] = new_view(out_png.getvalue()), "image/png"
    out_blob, at = bytearray(), 0
    for v in views:
        pad = -at % 4
        out_blob += b"\0" * pad
        at += pad
        payload = datas[v.pop("_data")]
        v["byteOffset"] = at
        out_blob += payload
        at += len(payload)
    doc["bufferViews"] = views
    for acc in doc["accessors"]:
        if acc.get("bufferView", 0) < 0:
            acc["bufferView"] = -1 - acc["bufferView"]
    for image in doc.get("images", []):
        if image.get("bufferView", 0) < 0:
            image["bufferView"] = -1 - image["bufferView"]
    write_glb(out, doc, bytes(out_blob))
