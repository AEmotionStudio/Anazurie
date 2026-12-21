"""Hair cards with spring bones for a rigged character, from HairDeck.

Steps: MediaPipe finds the face on the head, which gives the head's size and place; face parsing on pictures of the head
from all round finds the model's hair; HairDeck's point-cloud model draws hair cards for that hair, several times, and
the set that matches it best is kept, cut where cards leave the hair; HairDeck's chain model draws spring chains for the
cards. Each chain becomes a line of bones under the head, the cards and the model's own hair are bound to them, and the
own hair is drawn in a little so that the cards lie over it. The animate stage swings these bones like any other loose
bone. The cards are part of the one mesh and take their colours from a free square of its colour picture, so every
stage after this one and every export treats them as part of the body.
"""

from __future__ import annotations

import io
import re
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_DIR.parent))
sys.path.insert(0, str(STAGE_DIR))
sys.path.append(str(STAGE_DIR.parent / "face"))

from bakelib import write_glb  # noqa: E402
from glblib import DTYPES, accessor, image_bytes, read_glb  # noqa: E402
from meshlib import free_patch  # noqa: E402
from riglib import Rig  # noqa: E402
from stagelib import Stage  # noqa: E402

import cards as carding  # noqa: E402
import hairfind  # noqa: E402

HEAD = re.compile(r"^(head|mixamorig:head|j_bip_c_head)$", re.I)
VENDOR = STAGE_DIR / "vendor"
FACE_MODELS = STAGE_DIR.parent / "face" / "vendor"
ASSIGN = 0.4  # of the face width: a card follows the nearest chain closer than this, else it stays with the head
OWN_REACH = 1.5  # of the face width: the model's own hair follows the nearest chain closer than this
RAMP = 0.05  # of the face width: from a chain's root, the binding grows from none to full over this length
INSET = 0.03  # of the face width: how far the model's own hair is drawn in under the cards
EDGE_RINGS = 3  # the own hair's binding and inset grow over this many rings of vertices from where the hair ends
AWAY = 0.7  # how much of a card's normal points away from the middle of the skull
SKULL = hairfind.O + np.array([0.0, -0.447, -0.2]) * hairfind.W  # the middle of HairDeck's skull, in its head frame
CELL = ((4, 8), (2, 8), (2, 4), (1, 4))  # a card's place in the colour square: pixels across, pixels along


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


# -- binding to chains ------------------------------------------------------------------------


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


# -- the bones --------------------------------------------------------------------------------


def add_bones(model: Model, head: int, chains: list[np.ndarray]) -> list[list[int]]:
    """A line of bones under the head for each chain, one at each joint (the last, at the tip, holds no skin). Each
    bone keeps the head's turn and size, so only its place is new. Returns the new bones' columns per chain."""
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
            node = {"name": f"hair_{c + 1:02d}_{j + 1:02d}", "translation": [float(v) for v in inv_turn @ (at - parent_at)]}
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


# -- the cards in the mesh ------------------------------------------------------------------


def vertex_normals(pos: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n = np.zeros_like(pos)
    face_n = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    for corner in range(3):
        np.add.at(n, faces[:, corner], face_n)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def colour_square(model: Model, count: int) -> tuple[tuple[int, int, int], tuple[int, int]] | None:
    """A free square of the colour picture and the size of each card's place in it, for `count` cards."""
    if model.uv is None or "albedo" not in model.pictures:
        return None
    size = model.pictures["albedo"].size
    for want in (128, 64, 32):
        patch = free_patch(model.uv, model.faces, size, want)
        if patch is None:
            continue
        side = patch[2]
        for cw, ch in CELL:
            if (side // cw) * (side // ch) >= count:
                return patch, (cw, ch)
    return None


def paint_cards(model: Model, patch: tuple[int, int, int], cell: tuple[int, int], samples: list[np.ndarray]) -> None:
    """Each card's colours along its length (samples [8, 3] per card, from the hair under it) into its place in the
    square, darker at the edges; flat in the normal picture; the ORM picture's hair values."""
    x0, y0, side = patch
    cw, ch = cell
    per_row = side // cw
    for key, picture in model.pictures.items():
        pixels = np.array(picture.convert("RGBA" if "A" in picture.mode else "RGB"))
        block = pixels[y0:y0 + side, x0:x0 + side, :3].astype(np.float64)
        if key == "normal":
            block[:] = (128, 128, 255)
        for c, values in enumerate(samples):
            gx, gy = (c % per_row) * cw, (c // per_row) * ch
            column = values[key] if isinstance(values, dict) else values
            along = np.stack([np.interp(np.linspace(0, len(column) - 1, ch), np.arange(len(column)), column[:, i]) for i in range(3)], 1)
            if key == "normal":
                continue
            edge = np.ones(cw) if cw < 3 or key != "albedo" else np.r_[0.8, np.ones(cw - 2), 0.8]
            block[gy:gy + ch, gx:gx + cw] = along[:, None, :] * edge[None, :, None]
        pixels[y0:y0 + side, x0:x0 + side, :3] = np.clip(block, 0, 255).astype(np.uint8)
        model.pictures[key] = Image.fromarray(pixels)
    model.painted = True


def hair_samples(model: Model, hair_tris: np.ndarray, seq_model: np.ndarray, tree) -> dict:
    """Each picture's value at the hair nearest 8 places along a card (centre line in the model's frame)."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seq_model, axis=0), axis=1))]
    t = (np.arange(8) + 0.5) / 8 * d[-1]
    at = np.stack([np.interp(t, d, seq_model[:, k]) for k in range(3)], 1)
    tri = hair_tris[tree.query(at)[1]]
    mid = model.uv[model.faces[tri]].mean(axis=1)
    out = {}
    for key, picture in model.pictures.items():
        pixels = np.asarray(picture.convert("RGB"))
        h, w = pixels.shape[:2]
        out[key] = pixels[np.clip((mid[:, 1] * h).astype(int), 0, h - 1), np.clip((mid[:, 0] * w).astype(int), 0, w - 1)].astype(np.float64)
    return out


# -- the own hair -----------------------------------------------------------------------------


def rings_in(pos: np.ndarray, faces: np.ndarray, hair: np.ndarray) -> np.ndarray:
    """For each vertex of the hair, how many steps along edges it is from a vertex that also touches other triangles
    (0 there); -1 for vertices not on the hair. Corners in the same place count as one."""
    _, weld = np.unique(np.round(pos / (1e-5 * max(np.ptp(pos[:, 1]), 1e-9))).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    corner = weld[faces]
    n = weld.max() + 1
    on_hair, off_hair = np.zeros(n, bool), np.zeros(n, bool)
    on_hair[corner[hair].reshape(-1)] = True
    off_hair[corner[~hair].reshape(-1)] = True
    edges = np.concatenate([corner[hair][:, [0, 1]], corner[hair][:, [1, 2]], corner[hair][:, [2, 0]]])
    nbr: list[list[int]] = [[] for _ in range(n)]
    for a, b in edges:
        nbr[a].append(b)
        nbr[b].append(a)
    ring = np.full(n, -1)
    queue = deque(np.nonzero(on_hair & off_hair)[0])
    ring[on_hair & off_hair] = 0
    while queue:
        a = queue.popleft()
        for b in nbr[a]:
            if ring[b] < 0 and on_hair[b]:
                ring[b] = ring[a] + 1
                queue.append(b)
    ring[on_hair & (ring < 0)] = EDGE_RINGS  # hair that touches nothing else: all hair
    return ring[weld]


# -- writing ----------------------------------------------------------------------------------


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


# -- the picture --------------------------------------------------------------------------------


def sheet(model: Model, head: hairfind.Head, chains: list[np.ndarray], hair_pictures: list[np.ndarray], framed: np.ndarray,
          out: Path) -> None:
    """Top: the head with its cards from the front, the side, the back and three quarters, the chains drawn on.
    Bottom: the hair found on the model. `framed`: the places the pictures must hold (hair, cards, face)."""
    from facefind import Front

    lo, hi = framed.min(axis=0), framed.max(axis=0)
    lo[1] = min(lo[1], head.chin[1] - 0.3 * (head.crown - head.chin[1]))
    near = model.pos[:, 1] > lo[1] - 0.2 * (hi[1] - lo[1])
    keep = np.nonzero(near[model.faces].all(axis=1))[0]
    span = float(max(hi[1] - lo[1], hi[0] - lo[0], hi[2] - lo[2]) * 1.1)
    mid_y = float((lo[1] + hi[1]) / 2)
    tiles = []
    texture = model.texture
    for turn in (0, 90, 180, 45):
        rot = hairfind._turn(turn)
        centre = np.array([head.anchor[0], 0, head.anchor[2]])
        turned = (model.pos - centre) @ rot.T
        view = Front(turned, model.faces, keep, model.uv, texture, frame=(np.array([0.0, mid_y]), span))
        picture = Image.fromarray(view.picture)
        draw = ImageDraw.Draw(picture)
        for joints in chains:
            p = (joints - centre) @ rot.T
            px = view.to_px(p[:, :2])
            draw.line([tuple(map(float, q)) for q in px], fill=(255, 120, 0), width=3)
            for q in px:
                draw.ellipse([q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3], fill=(255, 200, 0))
        tiles.append(picture.resize((320, 320)))
    tiles += [Image.fromarray(p).resize((320, 320)) for p in hair_pictures[:4]]
    rows = (len(tiles) + 3) // 4
    out_img = Image.new("RGB", (4 * 320, rows * 320), (24, 24, 28))
    for k, tile in enumerate(tiles):
        out_img.paste(tile, ((k % 4) * 320, (k // 4) * 320))
    out_img.save(out)


# -- the stage ----------------------------------------------------------------------------------


def source_model(stage: Stage) -> Path | None:
    found = stage.previous_result("rig").get("outputs", {}).get("mesh") if (stage.job_dir / "rig" / "result.json").is_file() else None
    return stage.job_path(found) if found and stage.job_path(found).is_file() else None


def main() -> None:
    stage = Stage(STAGE_DIR)
    params = stage.params
    if not params["enabled"]:
        stage.finish({}, {"skipped": True})
        return
    source = source_model(stage)
    if source is None:
        stage.finish({}, {"skipped": True, "reason": "no rigged model"})
        return
    started = time.time()
    model = Model(source)
    heads = [k for k, name in enumerate(model.rig.names) if HEAD.match(name)]
    if not heads or model.uv is None or model.texture is None:
        stage.finish({}, {"skipped": True, "reason": "no head bone" if not heads else "the model has no colour picture"})
        return
    head_bone = heads[0]
    held = model.held_by(model.rig.subtree(head_bone))

    stage.progress("finding the face", 0.05)
    head, presence = hairfind.find_head(model.pos, model.faces, model.uv, model.texture, held,
                                        hairfind.FaceFinder(FACE_MODELS / "mediapipe"))
    if head is None:
        stage.finish({}, {"skipped": True, "reason": "no face found on the head; the hair is placed by the face", "presence": round(presence, 3)})
        return
    stage.progress("finding the hair", 0.15)
    parser = hairfind.FaceParser(FACE_MODELS / "face-parsing" / "segformer_b2.onnx")
    hair, counts, hair_pictures = hairfind.find_hair(model.pos, model.faces, model.uv, model.texture, head, parser)
    if counts["hair"] < 30:
        stage.finish({}, {"skipped": True, "reason": "no hair found on the model", **counts})
        return
    found_at = time.time()

    stage.progress("drawing hair cards", 0.45)
    stage.require_free_gpu("hair cards", 2500)
    deck = carding.HairDeck(VENDOR)
    rng = np.random.default_rng(params["seed"])
    hair_tris = np.nonzero(hair)[0]
    xyz, normals, _ = carding.surface_points(model.pos, model.faces, hair_tris, carding.POINTS, rng)
    hair_frame = head.to_frame(xyz)
    cond = deck.condition(hair_frame, normals)
    hairstyles = deck.cards(cond, params["samples"], params["seed"])
    # what each card lies on: the nearest place of the mesh around the head, hair or not
    from scipy.spatial import cKDTree

    around = np.nonzero(model.pos[model.faces][:, :, 1].max(axis=1) > head.anchor[1] - 6 * head.width)[0]
    sxyz, _, stri = carding.surface_points(model.pos, model.faces, around, 80_000, rng)
    surface = cKDTree(head.to_frame(sxyz))
    covers_face = hairfind.over_face(head)
    on_hair = lambda p: hair[stri[surface.query(p)[1]]]  # noqa: E731
    scored = []
    for s, hairstyle in enumerate(hairstyles):
        kept, dropped, trimmed = carding.trim(hairstyle, on_hair, covers_face)
        score = carding.closeness(kept, hair_frame, hairfind.W)
        scored.append((score[0], s, kept, dropped, trimmed, score))
    scored.sort(key=lambda r: r[0])
    _, best, chosen, dropped, trimmed, score = scored[0]
    if not chosen:
        stage.finish({}, {"skipped": True, "reason": "HairDeck drew no cards on this hair", **counts})
        return
    # the longest cards first, as many as allowed, each with fewer rows
    length = lambda seq: float(np.linalg.norm(np.diff(seq[:, :3], axis=0), axis=1).sum() * max(seq[:, 3].mean(), 1e-6))  # noqa: E731
    chosen = sorted(chosen, key=lambda c: -length(c[0]))[:params["most_cards"]]
    chosen = [(carding.resample(seq, params["rows"]), shape) for seq, shape in chosen]
    stage.progress("drawing spring chains", 0.6)
    chains_frame = deck.chains(chosen, params["seed"])
    del deck
    drawn_at = time.time()

    stage.progress("binding", 0.7)
    chains = [head.to_model(c["joints"]) for c in chains_frame if len(c["joints"]) >= 2]
    stiffness = [c["stiffness"] for c in chains_frame if len(c["joints"]) >= 2]
    columns = add_bones(model, head_bone, chains)
    for c, cols in enumerate(columns):
        model.doc["nodes"][model.skin["joints"][cols[0]]].setdefault("extras", {})["spring_stiffness"] = round(stiffness[c], 3)
    reach, ramp = ASSIGN * head.width, RAMP * head.width
    bones_total = model.weights.shape[1]
    old_count = len(model.pos)

    # the model's own hair: drawn in a little and bound to the chains, both growing in from where the hair ends
    rings = rings_in(model.pos, model.faces, hair)
    on = np.nonzero(rings >= 0)[0]
    grow = np.clip(rings[on] / EDGE_RINGS, 0, 1)
    vnormals = model.normals if model.normals is not None else vertex_normals(model.pos, model.faces)
    vnormals = vnormals / np.maximum(np.linalg.norm(vnormals, axis=1, keepdims=True), 1e-12)
    model.pos[on] -= vnormals[on] * (INSET * head.width) * grow[:, None]
    which = nearest_chain(model.pos[on], chains, OWN_REACH * head.width)
    own_bound = 0
    for c, cols in enumerate(columns):
        sel = np.nonzero(which == c)[0]
        if not len(sel):
            continue
        w, strength = chain_weights(model.pos[on[sel]], chains[c], cols[:-1], ramp, bones_total)
        strength = strength * grow[sel]
        w *= grow[sel][:, None]
        old = model.weights[on[sel]]
        model.weights[on[sel]] = old / np.maximum(old.sum(axis=1, keepdims=True), 1e-12) * (1 - strength[:, None]) + w
        own_bound += len(sel)

    # the cards: one chain each (the nearest to their lower part), or the head
    patch = colour_square(model, len(chosen))
    tree = cKDTree(model.pos[model.faces[hair_tris]].mean(axis=1))
    new_pos, new_faces, new_uv, new_weights, card_samples = [], [], [], [], []
    count = old_count
    head_col = np.zeros(bones_total)
    head_col[head_bone] = 1.0
    for c, (seq, shape) in enumerate(chosen):
        v, f = carding.card_mesh(seq, shape)
        if len(v) != 4 * len(seq):
            continue
        v = head.to_model(v)
        rows = head.to_model(seq[:, :3])
        lower = v[int(0.4 * len(v)):]
        dists = [project(lower, j)[0].mean() for j in chains]
        best_chain = int(np.argmin(dists)) if dists and min(dists) < reach else -1
        w = np.tile(head_col, (len(v), 1))
        if best_chain >= 0:
            cols = columns[best_chain]
            cw_, strength = chain_weights(v, chains[best_chain], cols[:-1], ramp, bones_total)
            w = w * (1 - strength[:, None]) + cw_
        new_pos.append(v)
        new_faces.append(f + count)
        new_weights.append(w)
        card_samples.append(hair_samples(model, hair_tris, rows, tree))
        count += len(v)
        # texture coordinates: the card's place in the colour square, or the hair nearest each row
        ring = np.repeat(np.arange(len(seq)), 4) / max(len(seq) - 1, 1)
        across = np.tile([0.0, 0.5, 1.0, 0.5], len(seq))
        if patch is not None:
            (x0, y0, side), (cw, ch) = patch
            k = len(new_pos) - 1
            gx, gy = x0 + (k % (side // cw)) * cw, y0 + (k // (side // cw)) * ch
            w_img, h_img = model.pictures["albedo"].size
            new_uv.append(np.stack([(gx + 0.5 + across * (cw - 1)) / w_img, (gy + 0.5 + ring * (ch - 1)) / h_img], 1))
        else:
            near = hair_tris[tree.query(rows)[1]]
            new_uv.append(np.repeat(model.uv[model.faces[near]].mean(axis=1), 4, axis=0))
    if not new_pos:
        stage.finish({}, {"skipped": True, "reason": "no card could be meshed", **counts})
        return
    if patch is not None:
        paint_cards(model, patch[0], patch[1], card_samples)
    card_pos, card_faces = np.concatenate(new_pos), np.concatenate(new_faces)
    # shaded as one mass of hair: normals mostly away from the middle of the skull, as hair cards usually are
    shape_normals = vertex_normals(np.concatenate([model.pos, card_pos]), np.concatenate([model.faces, card_faces]))[old_count:]
    away = card_pos - head.to_model(SKULL)
    away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-12)
    card_normals = AWAY * away + (1 - AWAY) * shape_normals
    card_normals /= np.maximum(np.linalg.norm(card_normals, axis=1, keepdims=True), 1e-12)
    model.pos = np.concatenate([model.pos, card_pos])
    model.faces = np.concatenate([model.faces, card_faces])
    model.uv = np.concatenate([model.uv, np.concatenate(new_uv)])
    model.weights = np.concatenate([model.weights, np.concatenate(new_weights)])
    if model.normals is not None:
        model.normals = np.concatenate([model.normals, card_normals])
    if model.tangents is not None:
        side = np.cross(card_normals, np.array([0.0, 1.0, 0.0]))
        flat = np.linalg.norm(side, axis=1) < 1e-6
        side[flat] = np.cross(card_normals[flat], np.array([1.0, 0.0, 0.0]))
        model.tangents = np.concatenate([model.tangents, np.concatenate([side, np.ones((len(side), 1))], 1)])

    stage.progress("writing", 0.85)
    out = stage.out_dir / "haired.glb"
    write(model, out)
    framed = np.concatenate([card_pos, model.pos[model.faces[hair_tris]].reshape(-1, 3), head.points[head.found]])
    sheet(model, head, chains, hair_pictures, framed, stage.out_dir / "hair.png")
    metrics = {
        "cards": len(new_pos), "card_vertices": int(len(card_pos)), "card_triangles": int(len(card_faces)),
        "chains": len(chains), "bones": int(sum(len(c) for c in columns)),
        "joints_per_chain": [len(c) for c in chains], "stiffness": [round(s, 2) for s in stiffness],
        "own_hair_vertices_bound": own_bound, "hair_triangles": counts["hair"], "hair_found": counts,
        "sample": best, "samples": len(hairstyles), "closeness": [round(v, 4) for v in score],
        "cards_dropped": dropped, "cards_trimmed": int(trimmed), "colour_square": patch[0][2] if patch else None,
        "face_width": round(head.width, 5), "presence": round(presence, 3),
        "seconds": {"finding": round(found_at - started, 1), "drawing": round(drawn_at - found_at, 1),
                    "binding": round(time.time() - drawn_at, 1)},
    }
    stage.log(f"{metrics['cards']} cards ({metrics['card_vertices']} vertices), {metrics['chains']} chains, {metrics['bones']} bones")
    stage.finish({"mesh": stage.relative(out), "sheet": stage.relative(stage.out_dir / "hair.png")}, metrics)


if __name__ == "__main__":
    main()
