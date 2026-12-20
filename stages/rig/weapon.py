"""A weapon in the hand: another model joined to the character's skin, wholly on a bone of its own under the hand.

Joined into the one skinned mesh, the weapon goes everywhere the character goes, the clips and every export, with
nothing else to change. Its bone, weapon_r or weapon_l as Unreal names it, is where game engines attach other weapons.
Its pictures take a strip beside the character's: each picture becomes half as wide again, the character's on the
left as it was, the weapon's at half size at the top of the strip.

Where it sits is the grip: {"at": [x, y, z] from the hand's joint, "turn": [x, y, z, w], "size": s}. The weapon is
turned by "turn" and scaled by "size" about its own grip, a little way up its handle, which is put at "at". Without a
grip, the handle goes into the palm with the blade pointing forward, as long as 45 % of the character's height."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from bakelib import write_glb
from glblib import accessor, image_bytes, read_glb
from PIL import Image
from riglib import BONES, Rig, node_matrix

LENGTH = 0.45  # of the character's height, a weapon's length unless the grip says otherwise
HANDLE = 0.12  # of its length from the narrower end: where the hand holds it
ENDS = 0.15  # of its length at each end, compared to tell the handle from the blade
NAMES = {"right": "weapon_r", "left": "weapon_l"}
DEFAULT = {"albedo": (200, 200, 200, 255), "orm": (255, 200, 0, 255), "normal": (128, 128, 255, 255)}


def read_grip(text: str) -> dict | None:
    """The ``weapon_grip`` setting: None when empty."""
    if not text.strip():
        return None
    try:
        given = json.loads(text)
        grip = {"at": np.array(given["at"], float), "turn": np.array(given["turn"], float), "size": float(given["size"])}
    except (ValueError, KeyError, TypeError):
        raise SystemExit("rig: the weapon's grip cannot be read; run it with rig.weapon_grip empty") from None
    if grip["at"].shape != (3,) or grip["turn"].shape != (4,) or not np.isfinite(np.concatenate([grip["at"], grip["turn"]])).all() \
            or not np.isfinite(grip["size"]) or grip["size"] <= 0 or np.linalg.norm(grip["turn"]) < 1e-6:
        raise SystemExit("rig: the weapon's grip needs a place, a turn and a size above 0")
    grip["turn"] = grip["turn"] / np.linalg.norm(grip["turn"])
    return grip


def matrix_of(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quaternion_of(r: np.ndarray) -> np.ndarray:
    w = np.sqrt(max(0.0, 1.0 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) / 2
    y = np.sqrt(max(0.0, 1.0 - r[0, 0] + r[1, 1] - r[2, 2])) / 2
    z = np.sqrt(max(0.0, 1.0 - r[0, 0] - r[1, 1] + r[2, 2])) / 2
    x, y, z = np.copysign(x, r[2, 1] - r[1, 2]), np.copysign(y, r[0, 2] - r[2, 0]), np.copysign(z, r[1, 0] - r[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def picture(doc: dict, blob: bytes, info: dict | None) -> Image.Image | None:
    if not info or "index" not in info:
        return None
    try:
        return Image.open(io.BytesIO(image_bytes(doc, blob, info["index"]))).convert("RGBA")
    except (KeyError, IndexError, OSError):
        return None


def tangents_of(positions: np.ndarray, normals: np.ndarray, uvs: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Tangents for normal maps, from how the pictures lie on each triangle."""
    a, b, c = (positions[faces[:, k]] for k in range(3))
    ta, tb, tc = (uvs[faces[:, k]] for k in range(3))
    e1, e2, d1, d2 = b - a, c - a, tb - ta, tc - ta
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det[:, None]
    out = np.zeros_like(positions)
    for k in range(3):
        np.add.at(out, faces[:, k], t)
    out -= normals * (out * normals).sum(axis=1, keepdims=True)
    length = np.linalg.norm(out, axis=1, keepdims=True)
    fallback = np.cross(normals, np.where(np.abs(normals[:, 1:2]) < 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]]))
    out = np.where(length > 1e-9, out / np.maximum(length, 1e-12), fallback / np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-12))
    return np.concatenate([out, np.ones((len(out), 1))], axis=1)


def read_weapon(path: Path) -> dict:
    """Every triangle of the file in one mesh, as it stands in its scene, with the pictures of its main material."""
    doc, blob = read_glb(path)
    if any("KHR_draco_mesh_compression" in p.get("extensions", {}) for m in doc.get("meshes", []) for p in m["primitives"]) or \
            any("EXT_meshopt_compression" in v.get("extensions", {}) for v in doc.get("bufferViews", [])):
        raise SystemExit("rig: the weapon's file is compressed; save it again without compression")
    nodes = doc.get("nodes", [])
    parent = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}

    def world(i: int) -> np.ndarray:
        return (world(parent[i]) if i in parent else np.eye(4)) @ node_matrix(nodes[i])

    parts, sizes = [], {}
    for i, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        m = world(i)
        normal_m = np.linalg.inv(m[:3, :3]).T
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4 or "POSITION" not in prim["attributes"]:
                continue
            attrs = prim["attributes"]
            p = accessor(doc, blob, attrs["POSITION"]).astype(np.float64)
            faces = accessor(doc, blob, prim["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in prim else np.arange(len(p)).reshape(-1, 3)
            n = accessor(doc, blob, attrs["NORMAL"]).astype(np.float64) if "NORMAL" in attrs else None
            uv = accessor(doc, blob, attrs["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in attrs else np.full((len(p), 2), 0.5)
            tangent = accessor(doc, blob, attrs["TANGENT"]).astype(np.float64) if "TANGENT" in attrs else None
            p = p @ m[:3, :3].T + m[:3, 3]
            if n is not None:
                n = n @ normal_m.T
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            if tangent is not None:
                tangent[:, :3] = tangent[:, :3] @ m[:3, :3].T
                tangent[:, :3] /= np.maximum(np.linalg.norm(tangent[:, :3], axis=1, keepdims=True), 1e-12)
            if np.linalg.det(m[:3, :3]) < 0:
                faces = faces[:, ::-1]
            parts.append({"positions": p, "normals": n, "uvs": uv, "tangents": tangent, "faces": faces, "material": prim.get("material")})
            sizes[prim.get("material")] = sizes.get(prim.get("material"), 0) + len(faces)
    if not parts:
        raise SystemExit("rig: the weapon's file has no mesh")
    main = max(sizes, key=sizes.get)
    positions, faces, start = [], [], 0
    for part in parts:
        positions.append(part["positions"])
        faces.append(part["faces"] + start)
        start += len(part["positions"])
    positions, faces = np.concatenate(positions), np.concatenate(faces)
    normals = np.concatenate([part["normals"] if part["normals"] is not None else np.zeros_like(part["positions"]) for part in parts])
    missing = np.linalg.norm(normals, axis=1) < 0.5
    if missing.any():  # from the faces around each vertex
        face_n = np.cross(positions[faces[:, 1]] - positions[faces[:, 0]], positions[faces[:, 2]] - positions[faces[:, 0]])
        summed = np.zeros_like(positions)
        for k in range(3):
            np.add.at(summed, faces[:, k], face_n)
        normals[missing] = summed[missing] / np.maximum(np.linalg.norm(summed[missing], axis=1, keepdims=True), 1e-12)
    # Parts of another material are drawn with the main one's pictures; their place on it is kept apart, at one spot.
    uvs = np.concatenate([part["uvs"] if part["material"] == main else np.full((len(part["positions"]), 2), 0.01) for part in parts])
    uvs = np.clip(uvs, 0.0, 1.0)  # a picture that repeats across a weapon cannot in a shared picture
    tangents = (np.concatenate([part["tangents"] for part in parts]) if all(part["tangents"] is not None for part in parts)
                else tangents_of(positions, normals, uvs, faces))

    material = doc["materials"][main] if main is not None and doc.get("materials") else {}
    pbr = material.get("pbrMetallicRoughness", {})
    colour = tuple(int(round(255 * min(max(c, 0.0), 1.0))) for c in pbr.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0)))
    albedo = picture(doc, blob, pbr.get("baseColorTexture")) or Image.new("RGBA", (8, 8), colour)
    rough, metal = pbr.get("roughnessFactor", 1.0), pbr.get("metallicFactor", 1.0)
    mr = picture(doc, blob, pbr.get("metallicRoughnessTexture"))
    occlusion = picture(doc, blob, material.get("occlusionTexture"))
    if mr is None:
        mr = Image.new("RGBA", (8, 8), (255, int(255 * rough), int(255 * metal), 255))
    r = occlusion.resize(mr.size).getchannel("R") if occlusion is not None else Image.new("L", mr.size, 255)
    _, g, b, _ = mr.split()
    orm = Image.merge("RGBA", (r, g, b, Image.new("L", mr.size, 255)))
    normal = picture(doc, blob, material.get("normalTexture")) or Image.new("RGBA", (8, 8), DEFAULT["normal"])
    return {"positions": positions, "normals": normals, "uvs": uvs, "tangents": tangents, "faces": faces,
            "pictures": {"albedo": albedo, "orm": orm, "normal": normal}, "materials": len(sizes)}


def grip_of(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Where the hand holds the weapon in its own file, the turn that points its blade forward (+Z) with its width
    upright (+Y), and its length."""
    middle = positions.mean(axis=0)
    _, _, axes = np.linalg.svd(positions - middle, full_matrices=False)
    along = (positions - middle) @ axes[0]
    low, high = along.min(), along.max()
    length = float(high - low)
    spread = lambda rows: float(np.linalg.norm((positions[rows] - middle) - np.outer(along[rows], axes[0]), axis=1).mean()) if rows.any() else np.inf
    near_low, near_high = along < low + ENDS * length, along > high - ENDS * length
    # The handle is the narrower end; the blade points away from it.
    if spread(near_high) < spread(near_low):
        axes[0], along, low, high = -axes[0], -along, -high, -low
    grip = middle + axes[0] * (low + HANDLE * length)
    blade, width = axes[0], axes[1]
    side = np.cross(width, blade)
    theirs = np.stack([side, width, blade], axis=1)  # columns: what becomes x, y and z
    return grip, theirs.T, length  # theirs.T takes the weapon's axes to x, y, z


def hand_of(rig: Rig, convention: str, hand: str) -> int:
    names = BONES.get(convention)
    if not names:
        raise SystemExit("rig: a weapon can be held only by a two-legged character with known bone names")
    name = names[20 if hand == "left" else 21]
    if name not in rig.names:
        raise SystemExit(f"rig: the skeleton has no {hand} hand ({name})")
    return rig.names.index(name)


def attach(path: Path, weapon_file: Path, convention: str, hand: str, grip: dict | None) -> dict:
    """Join the weapon to the rigged model at `path`. Returns what was done, with the grip used."""
    rig = Rig(path)
    doc, blob = rig.doc, bytes(rig.blob)
    if doc.get("animations"):
        raise SystemExit("rig: a weapon is joined before the model has clips")
    k = hand_of(rig, convention, hand)
    weapon = read_weapon(weapon_file)
    height = float(np.ptp(rig.positions[:, 1]))
    own_grip, turn_to, length = grip_of(weapon["positions"])
    if grip is None:
        # The palm: the middle of the skin the hand and its fingers move most.
        below = {k}
        for j in rig.order():
            if rig.parents[j] in below:
                below.add(j)
        held = rig.weights[:, sorted(below)].sum(axis=1) > 0.5
        palm = rig.positions[held].mean(axis=0) if held.sum() >= 3 else rig.heads[k]
        grip = {"at": palm - rig.heads[k], "turn": quaternion_of(turn_to), "size": LENGTH * height / max(length, 1e-9)}
    place = rig.heads[k] + grip["at"]
    r = matrix_of(grip["turn"]) * grip["size"]
    positions = (weapon["positions"] - own_grip) @ r.T + place
    turn = matrix_of(grip["turn"])
    normals = weapon["normals"] @ turn.T
    tangents = weapon["tangents"].copy()
    tangents[:, :3] = tangents[:, :3] @ turn.T

    # The model's own arrays, and the weapon's after them.
    prim = rig.prim
    attrs = prim["attributes"]
    mine = {key: accessor(doc, blob, attrs[key]) for key in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0") if key in attrs}
    faces = accessor(doc, blob, prim["indices"]).reshape(-1, 3).astype(np.int64)
    count = len(mine["POSITION"])
    bone = len(rig.names)
    joined = {
        "POSITION": np.concatenate([mine["POSITION"], positions]),
        "NORMAL": np.concatenate([mine.get("NORMAL", np.zeros((count, 3))), normals]),
        "TANGENT": np.concatenate([mine.get("TANGENT", np.tile([1.0, 0.0, 0.0, 1.0], (count, 1))), tangents]),
        "TEXCOORD_0": np.concatenate([mine["TEXCOORD_0"] * [2 / 3, 1.0], (weapon["uvs"] + [2.0, 0.0]) * [1 / 3, 0.5]]),
        "JOINTS_0": np.concatenate([mine["JOINTS_0"], np.tile([bone, 0, 0, 0], (len(positions), 1))]),
        "WEIGHTS_0": np.concatenate([mine["WEIGHTS_0"], np.tile([1.0, 0.0, 0.0, 0.0], (len(positions), 1))]),
    }
    faces = np.concatenate([faces, weapon["faces"] + count])

    # The bone, under the hand, at the grip.
    nodes = doc["nodes"]
    skin = doc["skins"][0]
    hand_node = skin["joints"][k]
    nodes.append({"name": NAMES[hand], "translation": [float(v) for v in grip["at"]]})
    nodes[hand_node].setdefault("children", []).append(len(nodes) - 1)
    skin["joints"].append(len(nodes) - 1)
    binds = accessor(doc, blob, skin["inverseBindMatrices"]).reshape(-1, 4, 4)
    unplaced = np.eye(4)
    unplaced[3, :3] = -place  # stored column by column, as glTF keeps matrices
    binds = np.concatenate([binds, unplaced[None]])

    # The pictures, side by side.
    material = doc["materials"][prim.get("material", 0)]
    slots = {"albedo": material.get("pbrMetallicRoughness", {}).get("baseColorTexture"), "normal": material.get("normalTexture"),
             "orm": material.get("pbrMetallicRoughness", {}).get("metallicRoughnessTexture") or material.get("occlusionTexture")}
    pictures = {}
    for kind, slot in slots.items():
        if not slot:
            continue
        source = doc["textures"][slot["index"]]["source"]
        if source in pictures:
            continue
        theirs = Image.open(io.BytesIO(image_bytes(doc, blob, slot["index"]))).convert("RGBA")
        w, h = theirs.size
        sheet = Image.new("RGBA", (w + w // 2, h), DEFAULT[kind])
        sheet.paste(theirs, (0, 0))
        sheet.paste(weapon["pictures"][kind].resize((w // 2, h // 2), Image.LANCZOS), (w, 0))
        buffer = io.BytesIO()
        sheet.convert("RGB" if kind != "albedo" or theirs.getextrema()[3][0] == 255 else "RGBA").save(buffer, "PNG")
        pictures[source] = buffer.getvalue()
    write(path, doc, blob, joined, faces, binds, pictures)
    return {"weapon_hand": hand, "weapon_vertices": len(positions), "weapon_materials": weapon["materials"],
            "weapon_grip": {"at": [round(float(v), 5) for v in grip["at"]], "turn": [round(float(v), 6) for v in grip["turn"]],
                            "size": round(float(grip["size"]), 6)}}


def write(path: Path, doc: dict, blob: bytes, attributes: dict, faces: np.ndarray, binds: np.ndarray, pictures: dict[int, bytes]) -> None:
    """The model anew: its mesh, the inverse binds and the pictures, each image either new or as it was."""
    images = doc.get("images", [])
    old = [bytes(blob[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]) for v in (doc["bufferViews"][i["bufferView"]] for i in images)]
    doc["bufferViews"], doc["accessors"], parts, size = [], [], [], 0

    def view(payload: bytes, target: int | None = None) -> int:
        nonlocal size
        pad = -size % 4
        parts.append(b"\0" * pad)
        size += pad
        doc["bufferViews"].append({"buffer": 0, "byteOffset": size, "byteLength": len(payload), **({"target": target} if target else {})})
        parts.append(payload)
        size += len(payload)
        return len(doc["bufferViews"]) - 1

    def add(array: np.ndarray, component: int, kind: str, target: int | None = 34962, bounds: bool = False) -> int:
        dtype = {5126: np.float32, 5121: np.uint8, 5123: np.uint16, 5125: np.uint32}[component]
        array = np.ascontiguousarray(array, dtype=dtype)
        acc = {"bufferView": view(array.tobytes(), target), "componentType": component, "count": len(array), "type": kind}
        if bounds:
            acc["min"], acc["max"] = array.min(axis=0).tolist(), array.max(axis=0).tolist()
        doc["accessors"].append(acc)
        return len(doc["accessors"]) - 1

    prim = doc["meshes"][0]["primitives"][0]
    kinds = {"POSITION": "VEC3", "NORMAL": "VEC3", "TANGENT": "VEC4", "TEXCOORD_0": "VEC2", "WEIGHTS_0": "VEC4"}
    prim["attributes"] = {key: add(values, 5126, kinds[key], bounds=key == "POSITION") for key, values in attributes.items() if key != "JOINTS_0"}
    prim["attributes"]["JOINTS_0"] = add(attributes["JOINTS_0"], 5121 if attributes["JOINTS_0"].max() < 256 else 5123, "VEC4")
    prim["indices"] = add(faces.reshape(-1), 5123 if len(attributes["POSITION"]) < 65536 else 5125, "SCALAR", 34963)
    doc["skins"][0]["inverseBindMatrices"] = add(binds.reshape(-1, 16), 5126, "MAT4", None)
    for i, image in enumerate(images):
        image["bufferView"] = view(pictures.get(i, old[i]))
        image["mimeType"] = "image/png" if i in pictures else image.get("mimeType", "image/png")
    doc["buffers"] = [{"byteLength": size}]
    write_glb(path, doc, b"".join(parts))
