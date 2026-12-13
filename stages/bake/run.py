"""Bake stage: carry the detail of the raw mesh onto the textured one as a normal map.

For every texel of the textured model's UV layout: find the point on the model
it belongs to, look up the surface direction of the raw (full-detail) mesh at
that point, and store it relative to the model's own surface. The result is a
tangent-space normal map in the glTF convention, added to a copy of the
textured GLB together with the normals and tangents it was baked against.

CPU only: numpy and scipy from the bridge stage's environment.
"""

from __future__ import annotations

import io
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stagelib import Stage  # noqa: E402

FLOAT, UINT = 5126, 5125
COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}


# -- GLB reading and writing ---------------------------------------------------


def read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if data[:4] != b"glTF":
        raise SystemExit(f"bake: {path.name} is not a GLB file")
    json_len = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + json_len])
    rest = 20 + json_len
    if rest >= len(data):
        raise SystemExit(f"bake: {path.name} has no binary part")
    bin_len = struct.unpack_from("<I", data, rest)[0]
    return doc, data[rest + 8 : rest + 8 + bin_len]


def accessor(doc: dict, blob: bytes, index: int) -> np.ndarray:
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    width = COMPONENTS[acc["type"]]
    dtype = np.dtype(DTYPES[acc["componentType"]])
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride") or dtype.itemsize * width
    if stride == dtype.itemsize * width:
        flat = np.frombuffer(blob, dtype=dtype, count=acc["count"] * width, offset=start)
        return flat.reshape(acc["count"], width)
    raw = np.frombuffer(blob, dtype=np.uint8, count=acc["count"] * stride, offset=start).reshape(acc["count"], stride)
    return raw[:, : dtype.itemsize * width].copy().view(dtype).reshape(acc["count"], width)


def write_glb(path: Path, doc: dict, blob: bytes) -> None:
    doc["buffers"] = [{"byteLength": len(blob)}]
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(text), b"JSON"))
        fh.write(text)
        fh.write(struct.pack("<I4s", len(blob), b"BIN\0"))
        fh.write(blob)


class Appender:
    """Adds buffer views to the end of a GLB's binary part."""

    def __init__(self, doc: dict, blob: bytes) -> None:
        self.doc, self.parts, self.size = doc, [blob], len(blob)

    def view(self, payload: bytes, target: int | None = None) -> int:
        pad = -self.size % 4
        self.parts.append(b"\0" * pad)
        self.size += pad
        view = {"buffer": 0, "byteOffset": self.size, "byteLength": len(payload)}
        if target:
            view["target"] = target
        self.parts.append(payload)
        self.size += len(payload)
        self.doc["bufferViews"].append(view)
        return len(self.doc["bufferViews"]) - 1

    def attribute(self, values: np.ndarray, kind: str) -> int:
        values = np.ascontiguousarray(values, dtype=np.float32)
        acc = {"bufferView": self.view(values.tobytes(), 34962), "componentType": FLOAT, "count": len(values), "type": kind}
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def blob(self) -> bytes:
        return b"".join(self.parts)


# -- geometry ---------------------------------------------------------------


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)


def smooth_normals(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals. Vertices that share a position (split
    along UV seams) get the same normal, so seams do not show in shading."""
    _, weld = np.unique(positions, axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    p = positions.astype(np.float64)
    face_n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
    total = np.zeros((int(weld.max()) + 1, 3))
    for corner in range(3):
        np.add.at(total, weld[faces[:, corner]], face_n)
    return unit(total)[weld].astype(np.float32)


def tangents(positions: np.ndarray, uv: np.ndarray, faces: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Per-vertex tangents (xyz + handedness) for glTF: computed with V flipped,
    bitangent = cross(normal, tangent) * w."""
    p = positions.astype(np.float64)
    st = uv.astype(np.float64) * [1.0, -1.0]
    e1, e2 = p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]]
    d1, d2 = st[faces[:, 1]] - st[faces[:, 0]], st[faces[:, 2]] - st[faces[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    ok = np.abs(det) > 1e-20
    r = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)[:, None]
    # Direction only, weighted by the triangle's size, so slivers in the UV
    # layout do not swing the result.
    area = np.linalg.norm(np.cross(e1, e2), axis=1, keepdims=True)
    face_t = unit((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r) * area
    face_b = unit((e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r) * area
    t, b = np.zeros_like(p), np.zeros_like(p)
    for corner in range(3):
        np.add.at(t, faces[:, corner], face_t)
        np.add.at(b, faces[:, corner], face_b)
    n = normals.astype(np.float64)
    t = t - n * np.sum(n * t, axis=1, keepdims=True)
    lost = np.linalg.norm(t, axis=1) < 1e-12
    if lost.any():  # no usable UV direction here: any direction across the normal will do
        helper = np.where(np.abs(n[lost, 0:1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
        t[lost] = np.cross(n[lost], helper)
    t = unit(t)
    w = np.where(np.sum(np.cross(n, t) * b, axis=1) < 0.0, -1.0, 1.0)
    return np.concatenate([t, w[:, None]], axis=1).astype(np.float32)


def rasterise(uv: np.ndarray, faces: np.ndarray, size: int) -> np.ndarray:
    """Face index for every texel whose centre lies inside a triangle in UV
    space (-1 elsewhere). Triangles are handled in batches of similar size."""
    tri = uv[faces].astype(np.float64) * size - 0.5  # texel centres sit at whole numbers
    lo = np.ceil(tri.min(axis=1) - 1e-6).astype(np.int64)
    hi = np.floor(tri.max(axis=1) + 1e-6).astype(np.int64)
    span = (hi - lo + 1).max(axis=1)
    owner = np.full((size, size), -1, dtype=np.int32)
    flat = owner.reshape(-1)
    cap = 4
    remaining = np.nonzero(span > 0)[0]
    while len(remaining):
        fits = span[remaining] <= cap
        batch, remaining = remaining[fits], remaining[~fits]
        grid = np.stack(np.meshgrid(np.arange(cap), np.arange(cap), indexing="xy"), axis=-1).reshape(-1, 2)
        step = max(1, 4_000_000 // (cap * cap))
        for start in range(0, len(batch), step):
            ids = batch[start : start + step]
            px = lo[ids][:, None, :] + grid[None, :, :]  # (n, cap², 2)
            a, b, c = (tri[ids, k][:, None, :] for k in range(3))
            area = (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
            with np.errstate(divide="ignore", invalid="ignore"):
                w0 = ((b[..., 0] - px[..., 0]) * (c[..., 1] - px[..., 1]) - (b[..., 1] - px[..., 1]) * (c[..., 0] - px[..., 0])) / area
                w1 = ((c[..., 0] - px[..., 0]) * (a[..., 1] - px[..., 1]) - (c[..., 1] - px[..., 1]) * (a[..., 0] - px[..., 0])) / area
            w2 = 1.0 - w0 - w1
            eps = -1e-4
            inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
            inside &= (px[..., 0] >= 0) & (px[..., 0] < size) & (px[..., 1] >= 0) & (px[..., 1] < size)
            rows, cols = np.nonzero(inside)
            flat[px[rows, cols, 1] * size + px[rows, cols, 0]] = ids[rows]
        cap *= 2
    return owner


def load_raw(path: Path, transform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (in the prepared mesh's frame) and vertex normals of the raw mesh."""
    import trimesh

    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_geometry()
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise SystemExit(f"bake: no triangles found in {path}")
    v = np.asarray(loaded.vertices, dtype=np.float64)
    f = np.asarray(loaded.faces, dtype=np.int64)
    face_n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for corner in range(3):
        np.add.at(n, f[:, corner], face_n)
    rotation = transform[:3, :3]
    v = v @ rotation.T + transform[:3, 3]
    # Normals transform by the inverse transpose; for a uniform scale that is the same direction.
    n = unit(n @ np.linalg.inv(rotation))
    used = np.zeros(len(v), dtype=bool)
    used[f.reshape(-1)] = True
    return v[used].astype(np.float32), n[used].astype(np.float32)


def main() -> None:
    stage = Stage(Path(__file__).resolve().parent)
    p = stage.params
    if not p["enabled"]:
        stage.log("not enabled; the textured model is the final result")
        stage.finish({}, {"skipped": True})
        return
    from PIL import Image
    from scipy import ndimage
    from scipy.spatial import cKDTree

    size = int(p["size"])
    timings: dict[str, float] = {}
    textured = stage.job_path(stage.previous_result("texture")["outputs"]["mesh"])
    bridge = stage.previous_result("bridge")
    raw_path = stage.job_path(bridge["outputs"]["raw_mesh"])
    transform = np.asarray(bridge["metrics"]["raw_to_prepared"], dtype=np.float64)
    for path in (textured, raw_path):
        if not path.is_file():
            raise SystemExit(f"bake: file not found: {path}")

    stage.progress("load", 0.0, "Loading the textured model")
    t = time.monotonic()
    doc, blob = read_glb(textured)
    primitives = [prim for mesh in doc.get("meshes", []) for prim in mesh.get("primitives", [])]
    if len(primitives) != 1 or "TEXCOORD_0" not in primitives[0]["attributes"] or "indices" not in primitives[0]:
        raise SystemExit("bake: expected a textured model with one mesh and one UV set")
    prim = primitives[0]
    if "material" not in prim:
        raise SystemExit("bake: the textured model has no material to add a normal map to")
    positions = accessor(doc, blob, prim["attributes"]["POSITION"]).astype(np.float32)
    uv = accessor(doc, blob, prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
    faces = accessor(doc, blob, prim["indices"]).reshape(-1, 3).astype(np.int64)
    normals = smooth_normals(positions, faces)
    tangent = tangents(positions, uv, faces, normals)

    stage.progress("load", 0.08, f"Loading {raw_path.name}")
    raw_v, raw_n = load_raw(raw_path, transform)
    timings["load"] = time.monotonic() - t
    stage.log(f"model: {len(faces):,} faces; detailed mesh: {len(raw_v):,} vertices")

    stage.progress("layout", 0.25, "Mapping the model onto the texture")
    t = time.monotonic()
    owner = rasterise(uv, faces, size)
    ys, xs = np.nonzero(owner >= 0)
    timings["layout"] = time.monotonic() - t
    if len(ys) == 0:
        raise SystemExit("bake: the model's UV layout covers no texels")

    stage.progress("bake", 0.35, f"Baking {len(ys):,} texels")
    t = time.monotonic()
    tree = cKDTree(raw_v)
    extent = float((positions.max(axis=0) - positions.min(axis=0)).max())
    reach = float(p["max_distance"]) * extent
    image = np.empty((size, size, 3), dtype=np.uint8)
    image[:] = (128, 128, 255)
    missed = 0
    chunk = 1_000_000
    for start in range(0, len(ys), chunk):
        y, x = ys[start : start + chunk], xs[start : start + chunk]
        f = faces[owner[y, x]]
        a, b, c = (uv[f[:, k]].astype(np.float64) * size - 0.5 for k in range(3))
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        area = np.where(np.abs(area) < 1e-20, 1.0, area)
        w0 = ((b[:, 0] - x) * (c[:, 1] - y) - (b[:, 1] - y) * (c[:, 0] - x)) / area
        w1 = ((c[:, 0] - x) * (a[:, 1] - y) - (c[:, 1] - y) * (a[:, 0] - x)) / area
        bary = np.clip(np.stack([w0, w1, 1.0 - w0 - w1], axis=1), 0.0, 1.0).astype(np.float32)
        bary /= bary.sum(axis=1, keepdims=True)

        def mix(values: np.ndarray) -> np.ndarray:
            return sum(values[f[:, k]] * bary[:, k : k + 1] for k in range(3))

        point = mix(positions)
        n = unit(mix(normals))
        tan = mix(tangent[:, :3])
        tan = unit(tan - n * np.sum(n * tan, axis=1, keepdims=True))
        bit = np.cross(n, tan) * tangent[f[:, 0], 3:4]

        distance, index = tree.query(point, k=4, distance_upper_bound=reach, workers=-1)
        found = np.isfinite(distance)
        candidates = raw_n[np.where(found, index, 0)]  # (n, 4, 3)
        # Nearby vertices that face the other way belong to another surface (the back of a thin part).
        facing = np.clip(np.einsum("nkj,nj->nk", candidates, n), 0.0, None)
        weight = np.where(found, facing / (distance.clip(max=reach) ** 2 + (reach * 1e-3) ** 2), 0.0)
        detail = np.einsum("nk,nkj->nj", weight, candidates)
        none = np.linalg.norm(detail, axis=1) < 1e-12
        missed += int(none.sum())
        detail = unit(np.where(none[:, None], n, detail))
        local = np.stack([np.sum(detail * tan, axis=1), np.sum(detail * bit, axis=1), np.sum(detail * n, axis=1)], axis=1)
        local[:, 2] = np.maximum(local[:, 2], 0.25)  # never lean more than about 75 degrees: stray lookups on thin parts would shade black
        image[y, x] = np.round(unit(local) * 127.5 + 127.5).clip(0, 255).astype(np.uint8)
        stage.progress("bake", 0.35 + 0.5 * min(1.0, (start + chunk) / len(ys)), f"Baking {len(ys):,} texels")
    timings["bake"] = time.monotonic() - t

    stage.progress("write", 0.88, "Writing the normal map")
    t = time.monotonic()
    # Spread the edge colours outwards so texture filtering never pulls in the flat background.
    covered = owner >= 0
    distance, (near_y, near_x) = ndimage.distance_transform_edt(~covered, return_indices=True)
    spread = ~covered & (distance <= max(4, size // 128))
    image[spread] = image[near_y[spread], near_x[spread]]
    picture = Image.fromarray(image, "RGB")
    normal_path = stage.out_dir / "normal.png"
    picture.save(normal_path, optimize=False, compress_level=6)
    encoded = io.BytesIO()
    picture.save(encoded, "PNG", compress_level=6)

    out = Appender(doc, blob)
    prim["attributes"]["NORMAL"] = out.attribute(normals, "VEC3")
    prim["attributes"]["TANGENT"] = out.attribute(tangent, "VEC4")
    doc.setdefault("images", []).append({"bufferView": out.view(encoded.getvalue()), "mimeType": "image/png"})
    texture = {"source": len(doc["images"]) - 1}
    if doc.get("samplers"):
        texture["sampler"] = 0
    doc.setdefault("textures", []).append(texture)
    doc["materials"][prim["material"]]["normalTexture"] = {"index": len(doc["textures"]) - 1, "texCoord": 0}
    final_path = stage.out_dir / "final.glb"
    write_glb(final_path, doc, out.blob())
    timings["write"] = time.monotonic() - t

    stage.finish(
        outputs={"mesh": stage.relative(final_path), "normal": stage.relative(normal_path)},
        metrics={
            "size": size,
            "faces": int(len(faces)),
            "raw_vertices": int(len(raw_v)),
            "texels": int(len(ys)),
            "coverage": round(len(ys) / (size * size), 3),
            "texels_without_detail": missed,
            "bytes": final_path.stat().st_size,
            "timings": {k: round(v, 1) for k, v in timings.items()},
        },
    )


if __name__ == "__main__":
    main()
