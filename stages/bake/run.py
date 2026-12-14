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
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bakelib import Appender, rasterise, smooth_normals, tangents, texel_weights, unit, write_glb  # noqa: E402
from glblib import accessor, read_glb  # noqa: E402
from stagelib import Stage  # noqa: E402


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
    if not textured.is_file():
        raise SystemExit(f"bake: textured model not found: {textured}")
    if not raw_path.is_file():
        raise SystemExit("bake: the full-detail mesh is gone (removed to free space?). Run the job again from Geometry to rebuild it.")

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
        bary = texel_weights(uv, f, x, y, size)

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
