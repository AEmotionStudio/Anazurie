"""Writing binary FBX files (version 7.4) with numpy and zlib only.

Covers what a game character needs: a mesh with normals, tangents and UVs (and lighter copies of it, or collision shapes), a
material with its pictures (embedded or beside the file), a skeleton with skin
weights and a bind pose, face shapes (blend shapes), and any number of animation clips.

The file is Y up, right-handed, in centimetres: what Unity and Unreal expect.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

VERSION = 7400
SECOND = 46186158000  # FBX time units in a second
SEP = b"\x00\x01"  # between an object's name and its class
FILE_ID = bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1")
FOOT_ID = bytes.fromhex("fabcab09d0c8d466b176fb831cf7267e")
FOOT_END = bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")
STAMP = "1970-01-01 10:00:00:000"
FRAME_RATES = {24: 11, 25: 10, 30: 6, 48: 12, 50: 8, 60: 3}  # FBX's numbers for common frame rates
ARRAYS = {"float64": b"d", "float32": b"f", "int32": b"i", "int64": b"l"}
ALWAYS_CLOSED = {"AnimationStack", "AnimationLayer"}


# -- the file format --------------------------------------------------------


class Long(int):
    """A whole number stored in 64 bits (object ids and times). Plain ints are stored in 32."""


class Node:
    def __init__(self, name: str, *values, children: list | None = None) -> None:
        self.name, self.values, self.children = name, values, children if children is not None else []

    def add(self, name: str, *values) -> "Node":
        self.children.append(Node(name, *values))
        return self.children[-1]


def encoded_value(value) -> bytes:
    if isinstance(value, bool):
        return b"C" + struct.pack("<?", value)
    if isinstance(value, Long):
        return b"L" + struct.pack("<q", value)
    if isinstance(value, (int, np.integer)):
        return b"I" + struct.pack("<i", value)
    if isinstance(value, (float, np.floating)):
        return b"D" + struct.pack("<d", value)
    if isinstance(value, str):
        value = value.encode()
        return b"S" + struct.pack("<I", len(value)) + value
    if isinstance(value, bytes):
        return b"R" + struct.pack("<I", len(value)) + value
    if isinstance(value, np.ndarray):
        raw = np.ascontiguousarray(value).tobytes()
        packed, how = (zlib.compress(raw, 1), 1) if len(raw) > 128 else (raw, 0)
        return ARRAYS[value.dtype.name] + struct.pack("<III", value.size, how, len(packed)) + packed
    raise TypeError(f"cannot store {type(value).__name__} in an FBX file")


def encoded(node: Node, start: int, last: bool) -> bytes:
    values = b"".join(encoded_value(v) for v in node.values)
    name = node.name.encode()
    body = values
    at = start + 13 + len(name) + len(values)
    if node.children:
        for k, child in enumerate(node.children):
            part = encoded(child, at, k == len(node.children) - 1)
            body += part
            at += len(part)
        body += b"\0" * 13
    elif (not node.values and not last) or node.name in ALWAYS_CLOSED:
        body += b"\0" * 13
    end = start + 13 + len(name) + len(body)
    return struct.pack("<IIIB", end, len(node.values), len(values), len(name)) + name + body


def write_nodes(path: Path, nodes: list[Node]) -> None:
    out = bytearray(b"Kaydara FBX Binary  \x00\x1a\x00" + struct.pack("<I", VERSION))
    for node in nodes:
        out += encoded(node, len(out), False)
    out += b"\0" * 13
    out += FOOT_ID + b"\0" * 4
    out += b"\0" * ((-len(out) % 16) or 16)
    out += struct.pack("<I", VERSION) + b"\0" * 120 + FOOT_END
    path.write_bytes(out)


# -- properties -------------------------------------------------------------

KINDS = {
    "int": ("int", "Integer", ""),
    "double": ("double", "Number", ""),
    "bool": ("bool", "", ""),
    "enum": ("enum", "", ""),
    "time": ("KTime", "Time", ""),
    "string": ("KString", "", ""),
    "url": ("KString", "XRefUrl", ""),
    "colour": ("Color", "", "A"),
    "rgb": ("ColorRGB", "Color", ""),
    "number": ("Number", "", "A"),
    "translation": ("Lcl Translation", "", "A"),
    "rotation": ("Lcl Rotation", "", "A"),
    "scaling": ("Lcl Scaling", "", "A"),
    "object": ("object", "", ""),
}


def properties(*entries) -> Node:
    """A Properties70 block from (name, kind, value...) entries."""
    block = Node("Properties70")
    for name, kind, *values in entries:
        block.add("P", name, *KINDS[kind], *[float(v) if isinstance(v, (float, np.floating)) else v for v in values])
    return block


def flat(matrix: np.ndarray) -> np.ndarray:
    """A 4x4 matrix the way FBX stores it: column by column."""
    return np.asarray(matrix, np.float64).T.reshape(-1).copy()


# -- rotations --------------------------------------------------------------


def matrices(quaternions: np.ndarray) -> np.ndarray:
    """Rotation matrices from quaternions stored x, y, z, w."""
    q = np.asarray(quaternions, np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-20)
    x, y, z, w = (q[..., k] for k in range(4))
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=-2)


def euler(rotation: np.ndarray) -> np.ndarray:
    """Degrees about X, Y and Z, applied in that order (FBX's default), from rotation matrices."""
    r = np.asarray(rotation, np.float64)
    y = -np.arcsin(np.clip(r[..., 2, 0], -1.0, 1.0))
    x = np.arctan2(r[..., 2, 1], r[..., 2, 2])
    z = np.arctan2(r[..., 1, 0], r[..., 0, 0])
    return np.degrees(np.stack([x, y, z], axis=-1))


def steady(angles: np.ndarray) -> np.ndarray:
    """The same turns over time, written so that no angle jumps between one frame and the next. Each turn can be
    written two ways and with any number of whole turns added; the nearest to the frame before is taken."""
    out = np.array(angles, np.float64)
    for t in range(1, len(out)):
        other = np.array([out[t, 0] + 180.0, 180.0 - out[t, 1], out[t, 2] + 180.0])
        best = None
        for choice in (out[t], other):
            choice = choice - 360.0 * np.round((choice - out[t - 1]) / 360.0)
            if best is None or np.abs(choice - out[t - 1]).sum() < np.abs(best - out[t - 1]).sum():
                best = choice
        out[t] = best
    return out


# -- the document -----------------------------------------------------------


class Ids:
    def __init__(self) -> None:
        self.next = 1_000_000

    def __call__(self) -> Long:
        self.next += 1
        return Long(self.next)


def named(name: str, kind: str) -> str:
    return (name.encode() + SEP + kind.encode()).decode("latin-1")


def write_fbx(path: Path, *, positions: np.ndarray, faces: np.ndarray, normals: np.ndarray | None = None,
              tangents: np.ndarray | None = None, uv: np.ndarray | None = None, name: str = "model",
              colour: tuple = (1.0, 1.0, 1.0), pictures: dict | None = None, bones: dict | None = None,
              clips: list | None = None, fps: int = 30, glass: dict | None = None, more: list | None = None,
              lod_group: str | None = None, material_name: str | None = None, morphs: dict | None = None,
              morph_normals: dict | None = None) -> dict:
    """Write a mesh, and any more that go with it.

    ``uv`` counts V from the top, as glTF does; ``tangents`` are xyz + handedness, as glTF's.
    ``pictures``: {"DiffuseColor" or "NormalMap": (file name, bytes or None)}; bytes are embedded, None means
    the picture lies beside the FBX under that name.
    ``bones``: {"names", "parents", "local" [B,4,4], "bind" [B,4,4] world at bind, "weights" [V,B]}.
    ``clips``: [{"name", "frames", "tracks": {bone: {"translation": [T,3], "rotation": [T,4] x y z w}},
    "morphs": {shape name: [T] weights 0 to 1}}]; "morphs" may be left out.
    ``glass``: {"colour": (r, g, b, a), "first_face": n}: the faces from n on are clear glass, a second material.
    ``more``: further meshes, {"name", "positions", "faces"} and as the first may have "normals", "tangents", "uv",
    "weights" (moved by the same skeleton), "glass" (the first face of glass), "material" (False: none, for a
    collision shape) and "lod" (True: a lighter copy of the first).
    ``morphs``: the first mesh's blend shapes, {name: [V,3] how far each vertex moves}; ``morph_normals`` the same for
    its normals, for any of them. A mesh in ``more`` may have its own "morphs" and "morph_normals".
    ``lod_group``: put the first mesh and its lighter copies, in order, under a level-of-detail group of this name.
    """
    ids = Ids()
    objects, links = Node("Objects"), Node("Connections")
    pictures, clips = pictures or {}, clips or []

    def link(child: Long, parent: Long, slot: str | None = None) -> None:
        links.add("C", "OP", child, parent, slot) if slot else links.add("C", "OO", child, parent)

    # The meshes: the model first, then any lighter copies of it and collision shapes.
    def model(node_id: Long, label: str, kind: str, local: np.ndarray) -> None:
        node = objects.add("Model", node_id, named(label, "Model"), kind)
        node.add("Version", 232)
        node.children.append(properties(
            ("Lcl Translation", "translation", *local[:3, 3]),
            ("Lcl Rotation", "rotation", *euler(local[:3, :3])),
            ("Lcl Scaling", "scaling", 1.0, 1.0, 1.0),
            ("DefaultAttributeIndex", "int", 0),
            ("InheritType", "enum", 1),
        ))
        node.add("MultiLayer", 0)
        node.add("MultiTake", 0)
        node.add("Shading", True)
        node.add("Culling", "CullingOff")

    def add_mesh(mesh: dict) -> tuple[Long, Long]:
        faces = np.asarray(mesh["faces"], np.int32)
        corners = faces.copy()
        corners[:, 2] = -corners[:, 2] - 1  # the last corner of each polygon is marked this way
        geometry_id, model_id = ids(), ids()
        geometry = objects.add("Geometry", geometry_id, named(mesh["name"], "Geometry"), "Mesh")
        geometry.children.append(properties())
        geometry.add("GeometryVersion", 124)
        geometry.add("Vertices", np.asarray(mesh["positions"], np.float64).reshape(-1))
        geometry.add("PolygonVertexIndex", corners.reshape(-1))
        layer = Node("Layer", 0)
        layer.add("Version", 100)

        def element(kind: str, label: str, mapping: str, reference: str, **arrays) -> None:
            block = geometry.add(kind, 0)
            block.add("Version", 101)
            block.add("Name", label)
            block.add("MappingInformationType", mapping)
            block.add("ReferenceInformationType", reference)
            for key, values in arrays.items():
                block.add(key, values)
            entry = layer.add("LayerElement")
            entry.add("Type", kind)
            entry.add("TypedIndex", 0)

        normals = mesh.get("normals")
        if normals is not None:
            normals = np.asarray(normals, np.float64)
            element("LayerElementNormal", "", "ByVertice", "Direct", Normals=normals.reshape(-1))
            if mesh.get("tangents") is not None:
                t = np.asarray(mesh["tangents"], np.float64)
                across = np.cross(normals, t[:, :3]) * t[:, 3:4]
                element("LayerElementBinormal", "", "ByVertice", "Direct", Binormals=across.reshape(-1))
                element("LayerElementTangent", "", "ByVertice", "Direct", Tangents=t[:, :3].reshape(-1))
        if mesh.get("uv") is not None:
            up = np.asarray(mesh["uv"], np.float64) * [1.0, -1.0] + [0.0, 1.0]  # FBX counts V from the bottom
            element("LayerElementUV", "UVMap", "ByPolygonVertex", "IndexToDirect", UV=up.reshape(-1), UVIndex=faces.reshape(-1))
        if mesh.get("glass") is not None:
            which = (np.arange(len(faces)) >= mesh["glass"]).astype(np.int32)
            element("LayerElementMaterial", "", "ByPolygon", "IndexToDirect", Materials=which)
        elif mesh.get("material", True):
            element("LayerElementMaterial", "", "AllSame", "IndexToDirect", Materials=np.zeros(1, np.int32))
        geometry.children.append(layer)
        model(model_id, mesh["name"], "Mesh", np.eye(4))
        link(geometry_id, model_id)
        add_blend_shapes(mesh, geometry_id)
        return model_id, geometry_id

    channels: dict[int, dict[str, Long]] = {}  # for each mesh (by id of its geometry), its blend shape channels by name

    def add_blend_shapes(mesh: dict, geometry_id: Long) -> None:
        """One BlendShape deformer on the mesh, a channel for each shape, and the shape: the vertices it moves and by
        how much (and how it turns their normals)."""
        shapes = mesh.get("morphs") or {}
        if not shapes:
            return
        turns = mesh.get("morph_normals") or {}
        deformer_id = ids()
        deformer = objects.add("Deformer", deformer_id, named(mesh["name"], "Deformer"), "BlendShape")
        deformer.add("Version", 100)
        deformer.children.append(properties())
        link(deformer_id, geometry_id)
        mine = channels.setdefault(geometry_id, {})
        for label, delta in shapes.items():
            delta = np.asarray(delta, np.float64)
            turn = turns.get(label)
            moving = np.abs(delta).max(axis=1) > 0
            if turn is not None:
                moving |= np.abs(np.asarray(turn)).max(axis=1) > 0
            moved = np.nonzero(moving)[0]
            if not len(moved):
                moved = np.zeros(1, np.int64)  # an engine may refuse an empty shape; one vertex that stays put
            channel_id, shape_id = ids(), ids()
            channel = objects.add("Deformer", channel_id, named(label, "SubDeformer"), "BlendShapeChannel")
            channel.add("Version", 100)
            channel.add("DeformPercent", 0.0)
            channel.add("FullWeights", np.array([100.0]))
            channel.children.append(properties(("DeformPercent", "number", 0.0)))
            shape = objects.add("Geometry", shape_id, named(label, "Geometry"), "Shape")
            shape.add("Version", 100)
            shape.add("Indexes", moved.astype(np.int32))
            shape.add("Vertices", delta[moved].reshape(-1))
            if turn is not None:
                shape.add("Normals", np.asarray(turn, np.float64)[moved].reshape(-1))
            link(channel_id, deformer_id)
            link(shape_id, channel_id)
            mine[label] = channel_id

    meshes = [{"name": name, "positions": positions, "faces": faces, "normals": normals, "tangents": tangents, "uv": uv,
               "weights": bones["weights"] if bones else None, "glass": glass["first_face"] if glass else None, "lod": True,
               "morphs": morphs, "morph_normals": morph_normals}]
    meshes += list(more or [])
    top = Long(0)
    if lod_group:
        # Unreal reads a group of this kind as the levels of detail of one mesh, the first the most detailed.
        top, attribute_id = ids(), ids()
        objects.add("NodeAttribute", attribute_id, named(lod_group, "NodeAttribute"), "LodGroup").children.append(properties())
        model(top, lod_group, "LodGroup", np.eye(4))
        link(attribute_id, top)
        link(top, Long(0))
    placed = []
    for mesh in meshes:
        model_id, geometry_id = add_mesh(mesh)
        link(model_id, top if lod_group and mesh.get("lod") else Long(0))
        placed.append((mesh, model_id, geometry_id))
    model_id = placed[0][1]

    # The material and its pictures.
    material_id = ids()
    material = objects.add("Material", material_id, named(material_name or name, "Material"), "")
    material.add("Version", 102)
    material.add("ShadingModel", "phong")
    material.add("MultiLayer", 0)
    material.children.append(properties(
        ("DiffuseColor", "colour", *[float(c) for c in colour[:3]]),
        ("DiffuseFactor", "number", 1.0),
        ("AmbientColor", "colour", 0.0, 0.0, 0.0),
        ("SpecularColor", "colour", 0.0, 0.0, 0.0),
        ("SpecularFactor", "number", 0.0),
        ("Shininess", "number", 20.0),
        ("ShininessExponent", "number", 20.0),
        ("ReflectionFactor", "number", 0.0),
    ))
    for mesh, mesh_id, _ in placed:
        if mesh.get("material", True):
            link(material_id, mesh_id)
    if glass:
        clear_id = ids()
        clear = objects.add("Material", clear_id, named("glass", "Material"), "")
        clear.add("Version", 102)
        clear.add("ShadingModel", "phong")
        clear.add("MultiLayer", 0)
        tint, opacity = [float(c) for c in glass["colour"][:3]], float(glass["colour"][3])
        clear.children.append(properties(
            ("DiffuseColor", "colour", *tint),
            ("DiffuseFactor", "number", 1.0),
            ("TransparentColor", "colour", 1.0, 1.0, 1.0),
            ("TransparencyFactor", "number", 1.0 - opacity),
            ("Opacity", "number", opacity),
            ("SpecularColor", "colour", 1.0, 1.0, 1.0),
            ("SpecularFactor", "number", 0.5),
            ("Shininess", "number", 90.0),
            ("ShininessExponent", "number", 90.0),
        ))
        for mesh, mesh_id, _ in placed:
            if mesh.get("glass") is not None:
                link(clear_id, mesh_id)
    for slot, (file_name, data) in pictures.items():
        label = Path(file_name).stem
        texture_id, video_id = ids(), ids()
        texture = objects.add("Texture", texture_id, named(label, "Texture"), "")
        texture.add("Type", "TextureVideoClip")
        texture.add("Version", 202)
        texture.add("TextureName", named(label, "Texture"))
        texture.children.append(properties(("UVSet", "string", "UVMap"), ("UseMaterial", "bool", 1)))
        texture.add("Media", named(label, "Video"))
        texture.add("FileName", file_name)
        texture.add("RelativeFilename", file_name)
        texture.add("ModelUVTranslation", 0.0, 0.0)
        texture.add("ModelUVScaling", 1.0, 1.0)
        texture.add("Texture_Alpha_Source", "None")
        texture.add("Cropping", 0, 0, 0, 0)
        video = objects.add("Video", video_id, named(label, "Video"), "Clip")
        video.add("Type", "Clip")
        video.children.append(properties(("Path", "url", file_name)))
        video.add("UseMipMap", 0)
        video.add("Filename", file_name)
        video.add("RelativeFilename", file_name)
        if data is not None:
            video.add("Content", bytes(data))
        link(video_id, texture_id)
        link(texture_id, material_id, slot)

    # The skeleton, a skin for each mesh that moves with it, and the bind pose.
    bone_ids: list[Long] = []
    if bones:
        parents = list(bones["parents"])
        local, bind = np.asarray(bones["local"], np.float64), np.asarray(bones["bind"], np.float64)
        length = max(float(np.ptp(np.asarray(positions, np.float64), axis=0).max()) * 0.02, 1e-6)
        for k, label in enumerate(bones["names"]):
            bone_id, attribute_id = ids(), ids()
            bone_ids.append(bone_id)
            attribute = objects.add("NodeAttribute", attribute_id, named(label, "NodeAttribute"), "LimbNode")
            attribute.children.append(properties(("Size", "double", length)))
            attribute.add("TypeFlags", "Skeleton")
            model(bone_id, label, "LimbNode", local[k])
            link(attribute_id, bone_id)
        for k, parent in enumerate(parents):
            link(bone_ids[k], bone_ids[parent] if parent >= 0 else Long(0))
        skinned = [(mesh, mesh_id, geometry_id) for mesh, mesh_id, geometry_id in placed if mesh.get("weights") is not None]
        for mesh, _, geometry_id in skinned:
            weights = np.asarray(mesh["weights"], np.float64)
            skin_id = ids()
            skin = objects.add("Deformer", skin_id, named(mesh["name"], "Deformer"), "Skin")
            skin.add("Version", 101)
            skin.add("Link_DeformAcuracy", 50.0)
            link(skin_id, geometry_id)
            for k, label in enumerate(bones["names"]):
                cluster_id = ids()
                cluster = objects.add("Deformer", cluster_id, named(label, "SubDeformer"), "Cluster")
                cluster.add("Version", 100)
                cluster.add("UserData", "", "")
                moved = np.nonzero(weights[:, k] > 0.0)[0]
                if len(moved):
                    cluster.add("Indexes", moved.astype(np.int32))
                    cluster.add("Weights", weights[moved, k].astype(np.float64))
                cluster.add("Transform", flat(np.linalg.inv(bind[k])))  # the mesh as the bone sees it at bind
                cluster.add("TransformLink", flat(bind[k]))  # the bone at bind
                link(cluster_id, skin_id)
                link(bone_ids[k], cluster_id)
        pose = objects.add("Pose", ids(), named("BindPose", "Pose"), "BindPose")
        pose.add("Type", "BindPose")
        pose.add("Version", 100)
        pose.add("NbPoseNodes", len(bone_ids) + len(skinned))
        for node_id, matrix in [*[(mesh_id, np.eye(4)) for _, mesh_id, _ in skinned], *zip(bone_ids, bind)]:
            entry = pose.add("PoseNode")
            entry.add("Node", node_id)
            entry.add("Matrix", flat(matrix))

    # The clips: one stack and one layer each, a curve for every moving number.
    step = SECOND // fps
    longest = 0
    takes = Node("Takes")
    takes.add("Current", "")
    for clip in clips if bones else []:
        stop = Long(step * max(clip["frames"] - 1, 1))
        longest = max(longest, stop)
        stack_id, layer_id = ids(), ids()
        stack = objects.add("AnimationStack", stack_id, named(clip["name"], "AnimStack"), "")
        stack.children.append(properties(("LocalStart", "time", Long(0)), ("LocalStop", "time", stop),
                                         ("ReferenceStart", "time", Long(0)), ("ReferenceStop", "time", stop)))
        objects.add("AnimationLayer", layer_id, named(clip["name"], "AnimLayer"), "")
        link(layer_id, stack_id)
        take = takes.add("Take", clip["name"])
        take.add("FileName", clip["name"] + ".tak")
        take.add("LocalTime", Long(0), stop)
        take.add("ReferenceTime", Long(0), stop)
        times = np.arange(clip["frames"], dtype=np.int64) * step
        for bone, track in clip["tracks"].items():
            moving = {}
            if "translation" in track:
                moving["Lcl Translation"] = ("T", np.asarray(track["translation"], np.float64))
            if "rotation" in track:
                moving["Lcl Rotation"] = ("R", steady(euler(matrices(track["rotation"]))))
            for slot, (label, values) in moving.items():
                curves_id = ids()
                curves = objects.add("AnimationCurveNode", curves_id, named(label, "AnimCurveNode"), "")
                curves.children.append(properties(*[(f"d|{axis}", "number", float(values[0, k])) for k, axis in enumerate("XYZ")]))
                link(curves_id, layer_id)
                link(curves_id, bone_ids[bone], slot)
                for k, axis in enumerate("XYZ"):
                    curve_id = ids()
                    curve = objects.add("AnimationCurve", curve_id, named("", "AnimCurve"), "")
                    curve.add("Default", float(values[0, k]))
                    curve.add("KeyVer", 4008)
                    curve.add("KeyTime", times)
                    curve.add("KeyValueFloat", values[:, k].astype(np.float32))
                    curve.add("KeyAttrFlags", np.array([24836], np.int32))  # straight lines between keys
                    curve.add("KeyAttrDataFloat", np.array([0.0, 0.0, 9.419963346924634e-30, 0.0], np.float32))
                    curve.add("KeyAttrRefCount", np.array([len(times)], np.int32))
                    link(curve_id, curves_id, f"d|{axis}")
        for label, weights in (clip.get("morphs") or {}).items():  # blend shapes, in percent, on every mesh that has them
            percent = np.asarray(weights, np.float64) * 100.0
            for mine in channels.values():
                if label not in mine:
                    continue
                curves_id, curve_id = ids(), ids()
                curves = objects.add("AnimationCurveNode", curves_id, named("DeformPercent", "AnimCurveNode"), "")
                curves.children.append(properties(("d|DeformPercent", "number", float(percent[0]))))
                link(curves_id, layer_id)
                link(curves_id, mine[label], "DeformPercent")
                curve = objects.add("AnimationCurve", curve_id, named("", "AnimCurve"), "")
                curve.add("Default", float(percent[0]))
                curve.add("KeyVer", 4008)
                curve.add("KeyTime", times)
                curve.add("KeyValueFloat", percent.astype(np.float32))
                curve.add("KeyAttrFlags", np.array([24836], np.int32))
                curve.add("KeyAttrDataFloat", np.array([0.0, 0.0, 9.419963346924634e-30, 0.0], np.float32))
                curve.add("KeyAttrRefCount", np.array([len(times)], np.int32))
                link(curve_id, curves_id, "d|DeformPercent")

    # Everything around the objects.
    header = Node("FBXHeaderExtension")
    header.add("FBXHeaderVersion", 1003)
    header.add("FBXVersion", VERSION)
    header.add("EncryptionType", 0)
    stamp = header.add("CreationTimeStamp")
    for key, value in (("Version", 1000), ("Year", 1970), ("Month", 1), ("Day", 1), ("Hour", 10), ("Minute", 0), ("Second", 0), ("Millisecond", 0)):
        stamp.add(key, value)
    header.add("Creator", "Anazurie")
    info = header.add("SceneInfo", named("GlobalInfo", "SceneInfo"), "UserData")
    info.add("Type", "UserData")
    info.add("Version", 100)
    meta = info.add("MetaData")
    for key, value in (("Version", 100), ("Title", ""), ("Subject", ""), ("Author", ""), ("Keywords", ""), ("Revision", ""), ("Comment", "")):
        meta.add(key, value)
    info.children.append(properties(("DocumentUrl", "url", path.name), ("SrcDocumentUrl", "url", path.name),
                                    ("Original|ApplicationName", "string", "Anazurie"),
                                    ("LastSaved|ApplicationName", "string", "Anazurie")))

    settings = Node("GlobalSettings")
    settings.add("Version", 1000)
    settings.children.append(properties(
        ("UpAxis", "int", 1), ("UpAxisSign", "int", 1), ("FrontAxis", "int", 2), ("FrontAxisSign", "int", 1),
        ("CoordAxis", "int", 0), ("CoordAxisSign", "int", 1), ("OriginalUpAxis", "int", -1), ("OriginalUpAxisSign", "int", 1),
        ("UnitScaleFactor", "double", 1.0), ("OriginalUnitScaleFactor", "double", 1.0),
        ("AmbientColor", "rgb", 0.0, 0.0, 0.0), ("DefaultCamera", "string", "Producer Perspective"),
        ("TimeMode", "enum", FRAME_RATES.get(fps, 14)), ("TimeSpanStart", "time", Long(0)),
        ("TimeSpanStop", "time", Long(longest or SECOND)), ("CustomFrameRate", "double", float(fps)),
    ))

    documents = Node("Documents")
    documents.add("Count", 1)
    document = documents.add("Document", ids(), "Scene", "Scene")
    document.children.append(properties(("SourceObject", "object"), ("ActiveAnimStackName", "string", clips[0]["name"] if clips and bones else "")))
    document.add("RootNode", Long(0))

    counts: dict[str, int] = {"GlobalSettings": 1}
    for node in objects.children:
        counts[node.name] = counts.get(node.name, 0) + 1
    definitions = Node("Definitions")
    definitions.add("Version", 100)
    definitions.add("Count", sum(counts.values()))
    for kind, count in counts.items():
        definitions.add("ObjectType", kind).add("Count", count)

    write_nodes(path, [
        header, Node("FileId", FILE_ID), Node("CreationTime", STAMP), Node("Creator", "Anazurie"),
        settings, documents, Node("References"), definitions, objects, links, takes,
    ])
    return counts
