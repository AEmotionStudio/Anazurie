"""Face shapes for a rigged character: blinks, a jaw that opens, smiles and the rest of ARKit's 52 expressions
(and one more), stored as morph targets in the GLB, with blinks and some mouth movement added to the clips.

Steps: a front picture of the head; MediaPipe's 478 face points on it (and face parsing for the eyes and lips, when
set up); more vertices around the eyes and mouth; the lips cut apart, with a dark pocket behind them; the
ICT-FaceKit Light template laid onto the face and its expressions copied over; blinks built on the eye openings.
People and other faces MediaPipe recognises; a model it finds no face on is passed over.
"""

from __future__ import annotations

import io
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_DIR.parent))
sys.path.insert(0, str(STAGE_DIR))

from bakelib import write_glb  # noqa: E402
from glblib import COMPONENTS, DTYPES, accessor, image_bytes, read_glb  # noqa: E402
from riglib import Rig  # noqa: E402
from stagelib import Stage  # noqa: E402

import facefind  # noqa: E402
import meshcut  # noqa: E402
import shapes as shaping  # noqa: E402
from facefind import MP68, SIZE, FaceFinder, FaceParser, Front, lip_line  # noqa: E402

FPS = 30
HEAD = re.compile(r"^(head|headtop_end|head_end|mixamorig:head)$", re.I)
MODELS = STAGE_DIR / "vendor"
POCKET_COLOURS = ((96, 34, 38), (24, 8, 10))  # at the lips, deep inside
SHEET = (("rest", {}), ("blink", {"eyeBlink_L": 1, "eyeBlink_R": 1}), ("jaw open", {"jawOpen": 1}),
         ("talk", {"jawOpen": 0.4, "mouthUpperUp_L": 0.5, "mouthUpperUp_R": 0.5, "mouthLowerDown_L": 0.5, "mouthLowerDown_R": 0.5}),
         ("smile", {"mouthSmile_L": 1, "mouthSmile_R": 1}),
         ("brows up", {"browInnerUp_L": 1, "browInnerUp_R": 1, "browOuterUp_L": 1, "browOuterUp_R": 1}))


def result_of(stage: Stage, name: str) -> dict:
    path = stage.job_dir / name / "result.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def source_model(stage: Stage) -> tuple[Path | None, str]:
    """The animated model if there is one, else the rigged one."""
    for name, kind in (("animate", "animated"), ("rig", "rigged")):
        found = result_of(stage, name).get("outputs", {}).get("mesh")
        if found and stage.job_path(found).is_file():
            return stage.job_path(found), kind
    return None, ""


# -- the model's own parts -----------------------------------------------------------


class Model:
    """The one skinned mesh of a GLB, with everything stored per vertex, and its colour picture."""

    def __init__(self, path: Path) -> None:
        self.rig = Rig(path)
        self.doc, self.blob = read_glb(path)
        prim = self.rig.prim
        self.prim = next(p for m in self.doc["meshes"] for p in m["primitives"]
                         if p.get("indices") == prim.get("indices") and p["attributes"] == prim["attributes"])
        self.mesh = next(m for m in self.doc["meshes"] if self.prim in m["primitives"])
        self.node = next(i for i, n in enumerate(self.doc["nodes"]) if n.get("mesh") == self.doc["meshes"].index(self.mesh))
        attributes = self.prim["attributes"]
        read = lambda key: accessor(self.doc, self.blob, attributes[key]).astype(np.float64) if key in attributes else None  # noqa: E731
        self.pos, self.faces, self.weights = self.rig.positions.copy(), self.rig.faces.copy(), self.rig.weights.copy()
        self.normals, self.tangents, self.uv = read("NORMAL"), read("TANGENT"), read("TEXCOORD_0")
        material = self.doc["materials"][self.prim["material"]] if "material" in self.prim else {}
        pbr = material.get("pbrMetallicRoughness", {})
        self.slots = {key: entry["index"] for key, entry in (("albedo", pbr.get("baseColorTexture")), ("normal", material.get("normalTexture")),
                                                            ("orm", pbr.get("metallicRoughnessTexture"))) if entry is not None}
        self.pictures = {key: Image.open(io.BytesIO(image_bytes(self.doc, self.blob, index))) for key, index in self.slots.items()}
        self.texture = np.asarray(self.pictures["albedo"].convert("RGB")) if "albedo" in self.pictures else None

    def attrs(self) -> list[np.ndarray]:
        return [x for x in (self.uv, self.weights, self.normals, self.tangents) if x is not None]

    def set_attrs(self, pos: np.ndarray, faces: np.ndarray, attrs: list[np.ndarray]) -> None:
        self.pos, self.faces = pos, faces
        it = iter(attrs)
        self.uv = next(it) if self.uv is not None else None
        self.weights = next(it)
        self.normals = next(it) if self.normals is not None else None
        self.tangents = next(it) if self.tangents is not None else None

    def held_by_head(self) -> np.ndarray:
        heads = [k for k, n in enumerate(self.rig.names) if HEAD.match(n)]
        if not heads:
            return np.zeros(len(self.pos))
        return self.weights[:, heads].sum(axis=1) / np.maximum(self.weights.sum(axis=1), 1e-9)


# -- the pocket's dark patch in the picture -------------------------------------------------


def free_patch(uv: np.ndarray, faces: np.ndarray, size: tuple[int, int], want: int = 16) -> tuple[int, int, int] | None:
    """A free square of the colour picture that no triangle uses (with a margin): x, y and side in pixels."""
    w, h = size
    used = Image.new("L", (w, h))
    draw = ImageDraw.Draw(used)
    for tri in uv[faces]:
        draw.polygon([(float(u) * w, float(v) * h) for u, v in tri], fill=255, outline=255)
    from scipy import ndimage

    busy = ndimage.binary_dilation(np.asarray(used) > 0, iterations=4)
    total = np.pad(busy.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    for side in (want, want // 2):
        block = total[side:, side:] - total[:-side, side:] - total[side:, :-side] + total[:-side, :-side]
        ys, xs = np.nonzero(block == 0)
        if len(xs):
            # the free square nearest a corner, so as not to sit in a gap between islands
            k = int(np.argmin(np.minimum(xs, w - side - xs) + np.minimum(ys, h - side - ys)))
            return int(xs[k]), int(ys[k]), side
    return None


def paint_patch(model: Model, patch: tuple[int, int, int]) -> None:
    """A dark red patch (darker to the right) for the inside of the mouth; flat in the normal picture, rough and
    shaded in the others."""
    x, y, side = patch
    ramp = np.linspace(0, 1, side)[None, :, None]
    near, deep = (np.array(c, float) for c in POCKET_COLOURS)
    fills = {"albedo": np.broadcast_to(near + (deep - near) * ramp, (side, side, 3)), "normal": np.array([128, 128, 255.0]),
             "orm": np.array([90, 235, 0.0])}
    for key, picture in model.pictures.items():
        mode = picture.mode
        pixels = np.array(picture.convert("RGBA" if "A" in mode else "RGB"))
        pixels[y:y + side, x:x + side, :3] = fills[key]
        model.pictures[key] = Image.fromarray(pixels)


# -- writing --------------------------------------------------------------------------


def top_four(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    top = np.argsort(-weights, axis=1)[:, :4]
    value = np.take_along_axis(weights, top, axis=1)
    top[value <= 0] = 0
    value = value / np.maximum(value.sum(axis=1, keepdims=True), 1e-12)
    return top, value


def fan_normals(pos: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Each vertex's normal from the triangles that use it (not welded: a copy at a seam or along the lips sees only
    its own side)."""
    corners = pos[faces]
    across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    out = np.zeros_like(pos)
    for k in range(3):
        np.add.at(out, faces[:, k], across)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def normal_deltas(pos: np.ndarray, faces: np.ndarray, targets: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """How each shape turns the normals, so the light follows an opened jaw or a closed eye."""
    rest = fan_normals(pos, faces)
    out = {}
    for name, delta in targets.items():
        turned = fan_normals(pos + delta, faces) - rest
        turned[np.linalg.norm(turned, axis=1) < 0.02] = 0.0  # under about a degree: not worth storing
        out[name] = turned.astype(np.float32)
    return out


def write(model: Model, out: Path, targets: dict[str, np.ndarray], clips_weights: dict[int, np.ndarray],
          normals: dict[str, np.ndarray] | None = None) -> None:
    """The model with its new mesh, pictures, morph targets (places, and normals when given) and the targets'
    weights in its clips. Any other primitive of the mesh (glass) gets the same targets, empty, as glTF asks."""
    doc, blob = model.doc, model.blob
    old_views = doc["bufferViews"]
    datas: list[bytes] = []

    def new_view(payload: bytes, target: int | None = None) -> dict:
        datas.append(payload)
        view = {"buffer": 0, "_data": len(datas) - 1, "byteLength": len(payload)}
        if target:
            view["target"] = target
        return view

    views: list[dict] = []
    keep_view: dict[int, int] = {}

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
            index: int | None = None, normalized: bool = False) -> int:
        values = np.ascontiguousarray(values, DTYPES[component])
        views.append(new_view(values.tobytes(), target))
        acc = {"bufferView": len(views) - 1, "componentType": component, "count": int(len(values)), "type": kind}
        if normalized:
            acc["normalized"] = True
        if limits:
            flat = values.reshape(len(values), -1).astype(np.float64)
            acc["min"], acc["max"] = [float(v) for v in flat.min(axis=0)], [float(v) for v in flat.max(axis=0)]
        if index is None:
            doc["accessors"].append(acc)
            return len(doc["accessors"]) - 1
        doc["accessors"][index] = acc
        return index

    def put_moved(delta: np.ndarray, count: int | None = None) -> int:
        """A morph target that stores only the vertices it moves (a sparse accessor); most of the body stays still."""
        delta = np.zeros((count, 3), np.float32) if delta is None else np.asarray(delta, np.float32)
        moved = np.nonzero(np.abs(delta).max(axis=1) > 0)[0]
        acc = {"componentType": 5126, "count": int(len(delta)), "type": "VEC3",
               "min": [float(v) for v in delta.min(axis=0)], "max": [float(v) for v in delta.max(axis=0)]}
        if len(moved):
            index_type = 5123 if len(delta) < 65536 else 5125
            views.append(new_view(np.ascontiguousarray(moved, DTYPES[index_type]).tobytes()))
            indices = len(views) - 1
            views.append(new_view(np.ascontiguousarray(delta[moved]).tobytes()))
            acc["sparse"] = {"count": int(len(moved)), "indices": {"bufferView": indices, "componentType": index_type},
                             "values": {"bufferView": len(views) - 1}}
        doc["accessors"].append(acc)
        return len(doc["accessors"]) - 1

    attributes = model.prim["attributes"]
    replaced = set(attributes.values()) | {model.prim["indices"]}
    # every other accessor and picture keeps its data, in a fresh binary part
    for i, acc in enumerate(doc["accessors"]):
        if i not in replaced and "bufferView" in acc:
            acc["bufferView"] = -1 - keep(acc["bufferView"])
    joints, weights = top_four(model.weights)
    joint_type = doc["accessors"][attributes["JOINTS_0"]]["componentType"]
    put(model.pos, "VEC3", limits=True, index=attributes["POSITION"])
    if model.normals is not None:
        n = model.normals / np.maximum(np.linalg.norm(model.normals, axis=1, keepdims=True), 1e-12)
        put(n, "VEC3", index=attributes["NORMAL"])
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
    names = list(targets)
    model.prim["targets"] = [{"POSITION": put_moved(targets[name]), **({"NORMAL": put_moved(normals[name])} if normals and model.normals is not None else {})}
                             for name in names]
    for other in model.mesh["primitives"]:
        if other is not model.prim:
            count = doc["accessors"][other["attributes"]["POSITION"]]["count"]
            empty = put_moved(None, count)
            other["targets"] = [{"POSITION": empty} for _ in names]
    model.mesh["weights"] = [0.0] * len(names)
    model.mesh.setdefault("extras", {})["targetNames"] = names
    painted = {doc["textures"][index]["source"] for index in model.slots.values()}
    for i, image in enumerate(doc.get("images", [])):
        if "bufferView" in image and i not in painted:
            image["bufferView"] = -1 - keep(image["bufferView"])
    for key, index in model.slots.items():
        out_png = io.BytesIO()
        model.pictures[key].save(out_png, format="PNG", optimize=False, compress_level=6)
        image = doc["images"][doc["textures"][index]["source"]]
        views.append(new_view(out_png.getvalue()))
        image["bufferView"], image["mimeType"] = len(views) - 1, "image/png"
    for k, animation in enumerate(doc.get("animations", [])):
        if k not in clips_weights:
            continue
        values = clips_weights[k]
        frames = len(values)
        times = put(np.arange(frames, dtype=np.float32) / FPS, "SCALAR", target=None, limits=True)
        output = put(values.reshape(-1), "SCALAR", target=None)
        animation["samplers"].append({"input": times, "output": output, "interpolation": "LINEAR"})
        animation["channels"].append({"sampler": len(animation["samplers"]) - 1, "target": {"node": model.node, "path": "weights"}})
    # lay out the binary part: views in order, each on a 4-byte boundary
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


# -- blinks and mouth movement in the clips ---------------------------------------------


def clip_frames(doc: dict, blob: bytes, animation: dict) -> int:
    stop = max(float(doc["accessors"][s["input"]]["max"][0]) for s in animation["samplers"])
    return int(round(stop * FPS)) + 1


def blink_curve(frames: int, seed: int, looped: bool) -> np.ndarray:
    """How closed the eyes are at each frame: a blink every 2.5 to 5 seconds, each a quarter of a second (closing
    fast, opening slower). In a loop no blink runs over the seam, and a loop shorter than 2.5 seconds has none:
    it would blink every time round."""
    t = np.arange(frames) / FPS
    length = (frames - 1) / FPS
    if looped and length < 2.5:
        return np.zeros(frames)
    rng = np.random.default_rng(seed)
    closed = np.zeros(frames)
    start = rng.uniform(0.6, 1.6)
    while start + 0.3 < length:
        rise = np.clip((t - start) / 0.08, 0, 1)
        fall = np.clip(1 - (t - start - 0.12) / 0.14, 0, 1)
        closed = np.maximum(closed, np.where(t < start + 0.08, rise, np.where(t < start + 0.12, 1.0, fall)) * (t >= start))
        start += rng.uniform(2.5, 5.0)
    if not looped and length > 1.5 and closed.max() == 0:
        mid = length / 2
        closed = np.maximum(closed, np.clip(1 - np.abs(t - mid) / 0.12, 0, 1))
    return closed


def idle_mouth(frames: int) -> dict[str, np.ndarray]:
    """A calm mouth: the lips part a little and close again with the breath, a whole number of times per clip."""
    t = np.arange(frames) / FPS
    length = max((frames - 1) / FPS, 1e-6)
    cycles = max(1, round(length / 4.0))
    breath = 0.5 - 0.5 * np.cos(2 * np.pi * cycles * t / length)
    return {"jawOpen": 0.07 * breath, "mouthLowerDown_L": 0.12 * breath, "mouthLowerDown_R": 0.12 * breath,
            "mouthSmile_L": np.full(frames, 0.08), "mouthSmile_R": np.full(frames, 0.08)}


# -- a picture of the shapes ------------------------------------------------------------------


def sheet(model: Model, shapes: dict[str, np.ndarray], keep: np.ndarray, frame: tuple, out: Path) -> None:
    tiles = []
    for label, mix in SHEET:
        moved = model.pos + sum((shapes[k] * w for k, w in mix.items() if k in shapes), np.zeros_like(model.pos))
        texture = np.asarray(model.pictures["albedo"].convert("RGB"))
        tile = Image.fromarray(Front(moved, model.faces, keep, model.uv, texture, frame=frame).picture).crop((128, 96, 896, 864)).resize((320, 320), Image.LANCZOS)
        ImageDraw.Draw(tile).text((6, 4), label, fill=(255, 255, 255))
        tiles.append(tile)
    out_image = Image.new("RGB", (320 * len(tiles), 320), (60, 60, 60))
    for k, tile in enumerate(tiles):
        out_image.paste(tile, (320 * k, 0))
    out_image.save(out)


# -- the stage ----------------------------------------------------------------------------


def main() -> None:
    stage = Stage(STAGE_DIR)
    params = stage.params
    if not params["enabled"]:
        stage.finish({}, {"skipped": True})
        return
    source, kind = source_model(stage)
    if source is None:
        stage.finish({}, {"skipped": True, "reason": "no rigged model"})
        return
    stage.progress("look", 0.05, "drawing the face from the front")
    model = Model(source)
    held = model.held_by_head()
    if held.max() < 0.5 or model.texture is None or model.uv is None:
        stage.finish({}, {"skipped": True, "reason": "no head bone with skin on it" if held.max() < 0.5 else "the model has no colour picture"})
        return
    keep = np.nonzero(held[model.faces].mean(axis=1) > 0.5)[0]
    front = Front(model.pos, model.faces, keep, model.uv, model.texture)
    frame = front.frame
    finder = FaceFinder(MODELS / "mediapipe")
    points, presence = finder.find(front.picture)
    if points is None or presence < 0.5:
        stage.finish({}, {"skipped": True, "reason": "no face found on the head", "presence": round(presence, 3)})
        return
    eyes_by = stage.model_choice("eyes")
    labels = FaceParser(MODELS / "face-parsing" / "segformer_b2.onnx").parse(front.picture) if eyes_by == "parsing" else None

    px = np.asarray(points[MP68])
    seen_at, found = front.at(px, model.pos)
    ours68 = seen_at
    face_size = float(np.linalg.norm(ours68[36] - ours68[45]))
    if not found[[36, 45, 48, 54]].all() or face_size <= 0:
        stage.finish({}, {"skipped": True, "reason": "the face points fall off the model"})
        return
    before = len(model.pos)

    stage.progress("vertices", 0.2, "more vertices around the eyes and mouth")
    for level in range(2):
        inhead = held[model.faces].min(axis=1) > 0.5
        edges = np.linalg.norm(model.pos[model.faces] - model.pos[np.roll(model.faces, -1, axis=1)], axis=2).max(axis=1)
        coarse = edges > 0.04 * face_size
        eyes = meshcut.near_points(model.pos, model.faces, ours68[36:48], 0.12 * face_size)
        mouth = meshcut.near_points(model.pos, model.faces, ours68[48:68], 0.08 * face_size) if level == 0 else False
        pos, faces, attrs = meshcut.refine(model.pos, model.faces, inhead & coarse & (eyes | mouth), model.attrs())
        model.set_attrs(pos, faces, attrs)
        held = model.held_by_head()
    refined = len(model.pos)

    stage.progress("lips", 0.35, "cutting the lips apart")
    keep = np.nonzero(held[model.faces].mean(axis=1) > 0.5)[0]
    front = Front(model.pos, model.faces, keep, model.uv, model.texture, frame=frame)
    xs, ys, line_by = lip_line(points, labels)
    mouth_z = float(ours68[48:68, 2].mean())
    cuttable = (held > 0.3) & (model.pos[:, 2] > mouth_z - 0.4 * face_size)
    pos, faces, attrs, side, pairs, ends = meshcut.cut(model.pos, model.faces, model.attrs(), front.to_px(model.pos[:, :2]), xs, ys, cuttable)
    model.set_attrs(pos, faces, attrs)
    held = model.held_by_head()
    keep = np.nonzero(held[model.faces].mean(axis=1) > 0.5)[0]
    front = Front(model.pos, model.faces, keep, model.uv, model.texture, frame=frame)

    stage.progress("shapes", 0.5, "fitting the face template and copying its expressions")
    template = shaping.Template(MODELS / "ict" / "ict_light.npz")
    fit = shaping.Fitted(template, ours68, found, face_size)
    ours = np.nonzero(held > 0.3)[0]
    made = shaping.transfer(fit, model.pos, model.faces, ours, front,
                            {"xs": xs, "ys": ys, "side": side, "z": mouth_z, "pairs": pairs})
    lids, eye_info = shaping.blinks(front, model.pos, held, points, ours68, face_size, labels)
    made.update(lids)

    stage.progress("pocket", 0.75, "the inside of the mouth")
    inner, tris, chain = meshcut.mouth_pocket(model.pos, pairs, ends, 0.35 * face_size, np.array([0.0, 0.0, -1.0]))
    pocket_faces = 0
    patch = free_patch(model.uv, model.faces, model.pictures["albedo"].size) if len(tris) else None
    if len(tris) and patch is not None:
        paint_patch(model, patch)
        x, y, side_px = patch
        w, h = model.pictures["albedo"].size
        lip_uv = np.array([(x + 1.5) / w, (y + side_px / 2) / h])
        deep_uv = np.array([(x + side_px - 1.5) / w, (y + side_px / 2) / h])
        n0 = len(model.pos)
        used = np.unique(tris[tris < n0])  # lip vertices the pocket touches: copied, with the patch's colour
        copy_of = {int(v): n0 + k for k, v in enumerate(used)}
        pocket_pos = np.concatenate([model.pos[used], inner])
        pocket_w = np.concatenate([model.weights[used], np.array([(model.weights[u] + model.weights[l]) / 2 for u, l in chain])])
        uv = np.concatenate([np.tile(lip_uv, (len(used), 1)), np.tile(deep_uv, (len(inner), 1))])
        renumber = np.vectorize(lambda v: copy_of[int(v)] if v < n0 else n0 + len(used) + (int(v) - n0))
        new_tris = renumber(tris)
        normals = None
        if model.normals is not None:
            p = np.concatenate([model.pos, pocket_pos])
            fn = np.cross(p[new_tris[:, 1]] - p[new_tris[:, 0]], p[new_tris[:, 2]] - p[new_tris[:, 0]])
            normals = np.zeros_like(p)
            for k in range(3):
                np.add.at(normals, new_tris[:, k], fn)
            normals = normals[n0:]
        tangents = None
        if model.tangents is not None:
            tangents = np.tile(np.array([1.0, 0.0, 0.0, 1.0]), (len(pocket_pos), 1))
        model.pos = np.concatenate([model.pos, pocket_pos])
        model.faces = np.concatenate([model.faces, new_tris])
        model.uv = np.concatenate([model.uv, uv])
        model.weights = np.concatenate([model.weights, pocket_w])
        if normals is not None:
            model.normals = np.concatenate([model.normals, normals])
        if tangents is not None:
            model.tangents = np.concatenate([model.tangents, tangents])
        for name in made:
            made[name] = np.concatenate([made[name], made[name][used], np.zeros((len(inner), 3))])
        pocket_faces = len(new_tris)
    elif len(tris):
        stage.log("no free room in the colour picture for the inside of the mouth; the lips open onto the head's inside")
    held = model.held_by_head()

    stage.progress("clips", 0.85, "blinks and mouth movement in the clips")
    targets = {shaping.arkit_name(name): made[name].astype(np.float32) for name in template.names}
    least = 1e-4 * float(np.ptp(model.pos[:, 1]))  # 0.17 mm on a character 1.7 m tall: too little to see, and to store
    for delta in targets.values():
        delta[np.linalg.norm(delta, axis=1) < least] = 0.0
    order = list(targets)
    looped = {name: bool(c.get("looped")) for name, c in result_of(stage, "animate").get("metrics", {}).get("clips", {}).items()}
    clips_weights: dict[int, np.ndarray] = {}
    animated = []
    for k, animation in enumerate(model.doc.get("animations", [])):
        frames = clip_frames(model.doc, model.blob, animation)
        values = np.zeros((frames, len(order)), np.float32)
        name = animation.get("name", f"clip_{k}")
        if params["blink"]:
            closed = blink_curve(frames, zlib.crc32(name.encode()), looped.get(name, False))
            values[:, order.index("eyeBlinkLeft")] = closed
            values[:, order.index("eyeBlinkRight")] = closed
        if params["idle_mouth"] and "idle" in name.lower():
            for key, curve in idle_mouth(frames).items():
                values[:, order.index(shaping.arkit_name(key))] = curve
        if values.any():
            clips_weights[k] = values
            animated.append(name)

    stage.progress("write", 0.92, "writing the model")
    out = stage.out_dir / "faced.glb"
    write(model, out, targets, clips_weights, normal_deltas(model.pos, model.faces, targets))
    keep = np.nonzero(held[model.faces].mean(axis=1) > 0.5)[0]
    picture = stage.out_dir / "faces.png"
    sheet(model, made, keep, frame, picture)
    stage.finish({"mesh": stage.relative(out), "faces": stage.relative(picture)}, {
        "kind": kind,
        "presence": round(presence, 3),
        "template_gap": round(fit.gap, 3),
        "vertices": {"before": before, "after_more": refined, "after": int(len(model.pos))},
        "lips": {"cut_along": len(pairs), "line_from": line_by, "pocket_triangles": int(pocket_faces)},
        "eyes": eye_info,
        "shapes": len(targets),
        "clips_with_face_motion": animated,
    })


if __name__ == "__main__":
    main()
