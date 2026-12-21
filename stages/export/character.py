"""A finished model read from one of the pipeline's GLB files, ready to be written in another format: the mesh,
its pictures and, when it has them, its skeleton, skin weights, face shapes (morph targets) and animation clips."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fbxlib import matrices  # noqa: E402
from glblib import accessor, image_bytes, read_glb  # noqa: E402
from riglib import node_matrix  # noqa: E402

FPS = 30

# Mixamo's bone names (the rig stage's default) and Unreal Engine's names for the same bones.
UNREAL_NAMES = {
    "Hips": "pelvis", "Spine": "spine_01", "Spine1": "spine_02", "Spine2": "spine_03", "Neck": "neck_01", "Head": "head",
    **{f"{side}{ours}": f"{theirs}_{s}" for side, s in (("Left", "l"), ("Right", "r")) for ours, theirs in (
        ("Shoulder", "clavicle"), ("Arm", "upperarm"), ("ForeArm", "lowerarm"), ("Hand", "hand"),
        ("UpLeg", "thigh"), ("Leg", "calf"), ("Foot", "foot"), ("ToeBase", "ball"),
        *[(f"Hand{finger}{n}", f"{finger.lower()}_0{n}") for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky") for n in (1, 2, 3)],
    )},
}


class Character:
    def __init__(self, path: Path) -> None:
        doc, blob = read_glb(path)
        nodes = doc["nodes"]
        above = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}

        def world(i: int) -> np.ndarray:
            return (world(above[i]) if i in above else np.eye(4)) @ node_matrix(nodes[i])

        holder = next((i for i, node in enumerate(nodes) if "mesh" in node), None)
        if holder is None:
            raise SystemExit(f"export: {path.name} has no mesh")
        prim = doc["meshes"][nodes[holder]["mesh"]]["primitives"][0]
        attributes = prim["attributes"]

        def read(key: str) -> np.ndarray | None:
            return accessor(doc, blob, attributes[key]).astype(np.float64) if key in attributes else None

        self.name = "model"
        self.positions = read("POSITION")
        self.normals, self.tangents, self.uv = read("NORMAL"), read("TANGENT"), read("TEXCOORD_0")
        self.faces = accessor(doc, blob, prim["indices"]).reshape(-1, 3).astype(np.int64)
        # Face shapes (the face stage's morph targets): how far each one moves every vertex, and turns its normal.
        mesh = doc["meshes"][nodes[holder]["mesh"]]
        targets = prim.get("targets", [])
        names = mesh.get("extras", {}).get("targetNames") or [f"shape_{k}" for k in range(len(targets))]
        self.morphs: dict[str, np.ndarray] = {}
        self.morph_normals: dict[str, np.ndarray] = {}
        for name, target in zip(names, targets):
            self.morphs[name] = accessor(doc, blob, target["POSITION"]).astype(np.float64)
            if "NORMAL" in target:
                self.morph_normals[name] = accessor(doc, blob, target["NORMAL"]).astype(np.float64)

        material = doc["materials"][prim["material"]] if "material" in prim else {}
        pbr = material.get("pbrMetallicRoughness", {})
        self.colour = tuple(pbr.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0)))
        self.pictures: dict[str, bytes] = {}  # albedo, normal, orm: PNG or JPEG bytes
        for key, entry in (("albedo", pbr.get("baseColorTexture")), ("normal", material.get("normalTexture")),
                           ("orm", pbr.get("metallicRoughnessTexture"))):
            if entry is not None:
                self.pictures[key] = image_bytes(doc, blob, entry["index"])
        # The red channel of the metallic-roughness picture holds occlusion only when the material says so.
        self.has_occlusion = "orm" in self.pictures and material.get("occlusionTexture", {}).get("index") == pbr["metallicRoughnessTexture"]["index"]

        self.bones: list[str] = []
        self.parents: list[int] = []
        self.local = np.zeros((0, 4, 4))
        self.bind = np.zeros((0, 4, 4))
        self.weights = np.zeros((len(self.positions), 0))
        self.clips: list[dict] = []
        # A clear shell of glass (glasslib.py), the mesh's other primitive: its own places and faces, its colour
        # with how much it holds back, and the one bone it rides on.
        self.glass: dict | None = None
        materials = doc.get("materials", [])
        for other in doc["meshes"][nodes[holder]["mesh"]]["primitives"][1:]:
            if "material" in other and materials[other["material"]].get("name") == "glass":
                a = other["attributes"]
                self.glass = {"positions": accessor(doc, blob, a["POSITION"]).astype(np.float64),
                              "normals": accessor(doc, blob, a["NORMAL"]).astype(np.float64),
                              "uv": accessor(doc, blob, a["TEXCOORD_0"]).astype(np.float64),
                              "faces": accessor(doc, blob, other["indices"]).reshape(-1, 3).astype(np.int64),
                              "colour": tuple(materials[other["material"]]["pbrMetallicRoughness"]["baseColorFactor"]),
                              "bone": int(accessor(doc, blob, a["JOINTS_0"])[0, 0]) if "JOINTS_0" in a else None}
        if "skin" not in nodes[holder]:
            placed = world(holder)
            self.positions = self.positions @ placed[:3, :3].T + placed[:3, 3]
            if self.glass:
                self.glass["positions"] = self.glass["positions"] @ placed[:3, :3].T + placed[:3, 3]
            return

        skin = doc["skins"][nodes[holder]["skin"]]
        joints = skin["joints"]
        column = {node: k for k, node in enumerate(joints)}
        self.bones = [nodes[j].get("name", f"bone_{k}") for k, j in enumerate(joints)]
        self.parents = [column.get(above.get(j), -1) for j in joints]
        # A bone with no bone above it carries whatever stands above it in the file.
        self.local = np.array([node_matrix(nodes[j]) if p >= 0 else world(j) for j, p in zip(joints, self.parents)])
        if "inverseBindMatrices" in skin:
            inverse = accessor(doc, blob, skin["inverseBindMatrices"]).astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)
            self.bind = np.linalg.inv(inverse)
        else:
            self.bind = np.array([world(j) for j in joints])
        index = accessor(doc, blob, attributes["JOINTS_0"]).astype(np.int64)
        weight = accessor(doc, blob, attributes["WEIGHTS_0"]).astype(np.float64)
        self.weights = np.zeros((len(self.positions), len(joints)))
        np.add.at(self.weights, (np.arange(len(index))[:, None], index), weight)
        self.weights /= np.maximum(self.weights.sum(axis=1, keepdims=True), 1e-12)

        for animation in doc.get("animations", []):
            stop = max(float(doc["accessors"][s["input"]]["max"][0]) for s in animation["samplers"])
            frames = int(round(stop * FPS)) + 1
            at = np.arange(frames) / FPS
            tracks: dict[int, dict[str, np.ndarray]] = {}
            morphs: dict[str, np.ndarray] = {}
            for channel in animation["channels"]:
                if channel["target"]["path"] == "weights" and channel["target"].get("node") == holder and names:
                    sampler = animation["samplers"][channel["sampler"]]
                    times = accessor(doc, blob, sampler["input"]).reshape(-1).astype(np.float64)
                    values = accessor(doc, blob, sampler["output"]).astype(np.float64).reshape(len(times), -1)
                    for k, name in enumerate(names[:values.shape[1]]):
                        curve = np.interp(at, times, values[:, k])
                        if np.abs(curve).max() > 1e-6:
                            morphs[name] = curve
                    continue
                bone, what = column.get(channel["target"].get("node")), channel["target"]["path"]
                if bone is None or what not in ("translation", "rotation"):
                    continue
                sampler = animation["samplers"][channel["sampler"]]
                times = accessor(doc, blob, sampler["input"]).reshape(-1).astype(np.float64)
                values = accessor(doc, blob, sampler["output"]).astype(np.float64)
                if what == "rotation":  # the same turn can be written with either sign; keep neighbours on one side
                    flip = np.cumprod(np.where(np.sum(values[1:] * values[:-1], axis=1) < 0.0, -1.0, 1.0))
                    values[1:] *= flip[:, None]
                if len(times) != frames or np.abs(times - at).max() > 1e-4:
                    values = np.stack([np.interp(at, times, values[:, k]) for k in range(values.shape[1])], axis=1)
                if what == "rotation":
                    values /= np.linalg.norm(values, axis=1, keepdims=True)
                if what == "translation" and self.parents[bone] < 0:
                    lifted = world(above[joints[bone]]) if joints[bone] in above else np.eye(4)
                    values = values @ lifted[:3, :3].T + lifted[:3, 3]
                tracks.setdefault(bone, {})[what] = values
            self.clips.append({"name": animation.get("name", f"clip_{len(self.clips)}"), "frames": frames, "tracks": tracks, "morphs": morphs})

    # -- changes an engine asks for -----------------------------------------

    def resize(self, factor: float, shift: np.ndarray) -> None:
        """Every length times ``factor``, after moving the model by ``shift``."""
        shift = np.asarray(shift, np.float64)
        self.positions = (self.positions + shift) * factor
        self.morphs = {name: delta * factor for name, delta in self.morphs.items()}
        if self.glass:
            self.glass["positions"] = (self.glass["positions"] + shift) * factor
        if not self.bones:
            return
        self.bind[:, :3, 3] = (self.bind[:, :3, 3] + shift) * factor
        roots = np.array(self.parents) < 0
        self.local[roots, :3, 3] += shift
        self.local[:, :3, 3] *= factor
        for clip in self.clips:
            for bone, track in clip["tracks"].items():
                if "translation" in track:
                    track["translation"] = (track["translation"] + (shift if roots[bone] else 0.0)) * factor

    def rename(self, table: dict[str, str]) -> int:
        new = [table.get(name, name) for name in self.bones]
        changed = sum(a != b for a, b in zip(new, self.bones))
        self.bones = new
        return changed

    def add_root(self, name: str = "root") -> None:
        """A bone at the origin above all the others, which Unreal expects."""
        if not self.bones or name in self.bones:
            return
        self.bones = [name, *self.bones]
        self.parents = [-1, *[p + 1 if p >= 0 else 0 for p in self.parents]]
        self.local = np.concatenate([np.eye(4)[None], self.local])
        self.bind = np.concatenate([np.eye(4)[None], self.bind])
        self.weights = np.concatenate([np.zeros((len(self.weights), 1)), self.weights], axis=1)
        for clip in self.clips:
            clip["tracks"] = {bone + 1: track for bone, track in clip["tracks"].items()}

    # -- for checking -------------------------------------------------------

    def posed(self, clip: int, frame: int) -> np.ndarray:
        """Where the vertices are at one frame of one clip."""
        tracks = self.clips[clip]["tracks"]
        world = np.zeros((len(self.bones), 4, 4))
        done: set[int] = set()

        def place(k: int) -> np.ndarray:
            if k not in done:
                local = self.local[k].copy()
                track = tracks.get(k, {})
                if "rotation" in track:
                    local[:3, :3] = matrices(track["rotation"][frame])
                if "translation" in track:
                    local[:3, 3] = track["translation"][frame]
                world[k] = (place(self.parents[k]) if self.parents[k] >= 0 else np.eye(4)) @ local
                done.add(k)
            return world[k]

        moved = np.array([place(k) @ np.linalg.inv(self.bind[k]) for k in range(len(self.bones))])
        homogeneous = np.concatenate([self.positions, np.ones((len(self.positions), 1))], axis=1)
        return np.einsum("vb,bij,vj->vi", self.weights, moved, homogeneous)[:, :3]


def resized_glb(source: Path, target: Path, factor: float, shift: np.ndarray, bone_names: dict[str, str] | None = None,
                clip_names: dict[str, str] | None = None, about: dict | None = None, levels: list | None = None,
                shapes: list | None = None) -> None:
    """A copy of a GLB with every length times ``factor`` after moving the model by ``shift``, so the size is real
    and not carried by a scaled node, which engines handle badly on skinned models. Bones and clips can be renamed.

    ``levels``: lighter copies of the model, [(the vertices kept, faces among them)] (export/levels.py); they are
    stored with the MSFT_lod extension, so a viewer that does not know it shows the model alone.
    ``shapes``: collision shapes, [(node name, positions, faces)] in the model's own space, put in the scene as meshes
    without a material (named for the engine that reads them, such as Godot's -convcolonly)."""
    from bakelib import Appender, write_glb

    doc, blob = read_glb(source)
    blob = bytearray(blob)
    if about:
        doc.setdefault("asset", {"version": "2.0"}).setdefault("extras", {}).update(about)
    shift = np.asarray(shift, np.float64)
    nodes = doc["nodes"]
    above = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    holder = next(i for i, node in enumerate(nodes) if "mesh" in node)
    bones = {j for skin in doc.get("skins", []) for j in skin["joints"]}  # moved further down, with or without a node above them
    for i, node in enumerate(nodes):
        if i not in bones and (i == holder or i in above.values()) and i not in above and not np.allclose(node_matrix(node), np.eye(4), atol=1e-6):
            if "skin" not in node:
                raise SystemExit("export: this model's top node is moved or turned, which the GLB export does not handle")

    def floats(index: int, width: int) -> np.ndarray:
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        if acc["componentType"] != 5126 or view.get("byteStride", 4 * width) != 4 * width:
            raise SystemExit("export: this model stores its numbers in a way the GLB export does not handle")
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        return np.frombuffer(blob, np.float32, acc["count"] * width, start).reshape(acc["count"], width)

    moving = [nodes[holder]["mesh"]]  # meshes whose places are resized
    if levels or shapes:
        add = Appender(doc, bytes(blob))
        first = doc["meshes"][nodes[holder]["mesh"]]["primitives"][0]
        original = bytes(blob)

        def copied(index: int, keep: np.ndarray) -> int:
            acc = doc["accessors"][index]
            values = np.ascontiguousarray(accessor(doc, original, index)[keep])
            made = {"bufferView": add.view(values.tobytes(), 34962), "componentType": acc["componentType"], "count": len(values),
                    "type": acc["type"], **({"normalized": True} if acc.get("normalized") else {})}
            doc["accessors"].append(made)
            return len(doc["accessors"]) - 1

        def copied_target(index: int, keep: np.ndarray) -> int:
            """A morph target for a lighter copy: the kept vertices' moves, stored sparse like the face stage's."""
            values = np.ascontiguousarray(accessor(doc, original, index)[keep], np.float32)
            moved = np.nonzero(np.abs(values).max(axis=1) > 0)[0]
            made = {"componentType": 5126, "count": len(values), "type": "VEC3",
                    "min": [float(x) for x in values.min(axis=0)], "max": [float(x) for x in values.max(axis=0)]}
            if len(moved):
                kind = 5123 if len(values) < 65536 else 5125
                at = add.view(np.ascontiguousarray(moved, np.uint16 if kind == 5123 else np.uint32).tobytes())
                made["sparse"] = {"count": len(moved), "indices": {"bufferView": at, "componentType": kind},
                                  "values": {"bufferView": add.view(values[moved].tobytes())}}
            doc["accessors"].append(made)
            return len(doc["accessors"]) - 1

        def indices(faces: np.ndarray) -> int:
            values = np.ascontiguousarray(faces.reshape(-1), np.uint32)
            doc["accessors"].append({"bufferView": add.view(values.tobytes(), 34963), "componentType": 5125, "count": len(values), "type": "SCALAR"})
            return len(doc["accessors"]) - 1

        def mesh(name: str, primitives: list) -> int:
            doc["meshes"].append({"name": name, "primitives": primitives})
            moving.append(len(doc["meshes"]) - 1)
            return len(doc["meshes"]) - 1

        base = nodes[holder].get("name", "model")
        lighter = []
        for k, (keep, faces) in enumerate(levels or [], 1):
            primitive = {key: value for key, value in first.items() if key not in ("attributes", "indices")}
            primitive["attributes"] = {key: copied(index, keep) for key, index in first["attributes"].items()}
            primitive["indices"] = indices(faces)
            if "targets" in first:
                primitive["targets"] = [{key: copied_target(index, keep) for key, index in target.items()} for target in first["targets"]]
            rest = doc["meshes"][nodes[holder]["mesh"]]["primitives"][1:]  # glass, shared and not made lighter
            node = {"name": f"{base}_LOD{k}", "mesh": mesh(f"{base}_LOD{k}", [primitive, *rest])}
            whole = doc["meshes"][nodes[holder]["mesh"]]
            for key in ("weights", "extras"):
                if key in whole:
                    doc["meshes"][node["mesh"]][key] = whole[key]
            if "skin" in nodes[holder]:
                node["skin"] = nodes[holder]["skin"]
            nodes.append(node)
            lighter.append(len(nodes) - 1)
        for animation in doc.get("animations", []):  # the face moves on every copy, from the same keys
            for channel in [c for c in animation["channels"] if c["target"]["path"] == "weights" and c["target"].get("node") == holder]:
                animation["channels"] += [{"sampler": channel["sampler"], "target": {"node": n, "path": "weights"}} for n in lighter]
        if lighter:
            nodes[holder].setdefault("extensions", {})["MSFT_lod"] = {"ids": lighter}
            doc.setdefault("extensionsUsed", [])
            if "MSFT_lod" not in doc["extensionsUsed"]:
                doc["extensionsUsed"].append("MSFT_lod")
        scene = doc["scenes"][doc.get("scene", 0)]
        for name, positions, faces in shapes or []:
            points = np.ascontiguousarray(positions, np.float32)
            position = add.attribute(points, "VEC3")
            doc["accessors"][position]["min"] = [float(x) for x in points.min(axis=0)]
            doc["accessors"][position]["max"] = [float(x) for x in points.max(axis=0)]
            nodes.append({"name": name, "mesh": mesh(name, [{"attributes": {"POSITION": position}, "indices": indices(faces)}])})
            scene["nodes"].append(len(nodes) - 1)
        blob = bytearray(add.blob())

    resized: set[int] = set()
    for prim in [prim for m in moving for prim in doc["meshes"][m]["primitives"]]:  # the model, glass, lighter copies, shapes
        if prim["attributes"]["POSITION"] in resized:
            continue
        resized.add(prim["attributes"]["POSITION"])
        points = floats(prim["attributes"]["POSITION"], 3)
        points[:] = (points.astype(np.float64) + shift) * factor
        acc = doc["accessors"][prim["attributes"]["POSITION"]]
        acc["min"], acc["max"] = [float(x) for x in points.min(axis=0)], [float(x) for x in points.max(axis=0)]
    for prim in [prim for m in moving for prim in doc["meshes"][m]["primitives"]]:
        for morph in prim.get("targets", []):  # face shapes: moves, so only longer or shorter
            index = morph.get("POSITION")
            if index is None or index in resized:
                continue
            resized.add(index)
            acc = doc["accessors"][index]
            if "bufferView" in acc:
                moves = floats(index, 3)
                moves *= factor
            if "sparse" in acc:
                view = doc["bufferViews"][acc["sparse"]["values"]["bufferView"]]
                start = view.get("byteOffset", 0) + acc["sparse"]["values"].get("byteOffset", 0)
                moves = np.frombuffer(blob, np.float32, acc["sparse"]["count"] * 3, start)
                moves *= factor
            acc["min"], acc["max"] = [float(x) * factor for x in acc["min"]], [float(x) * factor for x in acc["max"]]

    if "skin" in nodes[holder]:
        skin = doc["skins"][nodes[holder]["skin"]]
        joints = set(skin["joints"])
        top = {j for j in joints if above.get(j) not in joints}
        for j in joints:
            node = nodes[j]
            if "matrix" in node:
                raise SystemExit("export: this model's bones are stored as matrices, which the GLB export does not handle")
            place = np.array(node.get("translation", (0.0, 0.0, 0.0)), np.float64)
            node["translation"] = [float(x) for x in (place + (shift if j in top else 0.0)) * factor]
            if bone_names and node.get("name") in bone_names:
                node["name"] = bone_names[node["name"]]
        if "inverseBindMatrices" in skin:
            stored = floats(skin["inverseBindMatrices"], 16)
            bind = np.linalg.inv(stored.astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1))
            bind[:, :3, 3] = (bind[:, :3, 3] + shift) * factor
            stored[:] = np.linalg.inv(bind).transpose(0, 2, 1).reshape(-1, 16)
        seen: set[int] = set()
        for animation in doc.get("animations", []):
            if clip_names and animation.get("name") in clip_names:
                animation["name"] = clip_names[animation["name"]]
            for channel in animation["channels"]:
                output = animation["samplers"][channel["sampler"]]["output"]
                if channel["target"]["path"] != "translation" or output in seen:
                    continue
                seen.add(output)
                values = floats(output, 3)
                values[:] = (values.astype(np.float64) + (shift if channel["target"].get("node") in top else 0.0)) * factor
    write_glb(target, doc, bytes(blob))
