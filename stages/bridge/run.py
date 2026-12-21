"""Bridge stage: turn a raw generated mesh into one that can be textured.

Steps: load -> remove a ground plate -> reduce to a face budget -> drop loose
parts -> normalise size and position -> UV unwrap -> write GLB.

The transform applied to the mesh is recorded in result.json so that a later
step (for example a normal-map bake from the raw mesh) can line the two up.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from meshlib import keep_large_parts, reduce_faces  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ground  # noqa: E402
from stagelib import Stage  # noqa: E402


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        # Bake node transforms and merge every geometry into one mesh.
        loaded = loaded.to_geometry()
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise SystemExit(f"bridge: no triangles found in {path}")
    return loaded


def has_uvs(mesh: trimesh.Trimesh) -> bool:
    uv = getattr(mesh.visual, "uv", None)
    return uv is not None and len(uv) == len(mesh.vertices)


def drop_small_parts(mesh: trimesh.Trimesh, min_fraction: float) -> tuple[trimesh.Trimesh, int]:
    """Remove disconnected pieces with fewer than min_fraction of all faces."""
    keep, removed = keep_large_parts(np.asarray(mesh.faces), len(mesh.vertices), min_fraction)
    if removed == 0:
        return mesh, 0
    return mesh.submesh([np.nonzero(keep)[0]], append=True, repair=False), removed


def normalise(vertices: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Centre the bounding box on the origin and scale its longest side to `size`."""
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    centre = (lo + hi) / 2.0
    extent = float((hi - lo).max())
    if extent <= 0:
        raise SystemExit("bridge: mesh has zero size")
    scale = size / extent
    transform = np.eye(4)
    transform[:3, :3] *= scale
    transform[:3, 3] = -centre * scale
    return (vertices - centre) * scale, transform


def unwrap(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import xatlas

    vmapping, indices, uvs = xatlas.parametrize(vertices.astype(np.float32), faces.astype(np.uint32))
    return vertices[vmapping], indices.astype(np.int64), uvs.astype(np.float64)


def main() -> None:
    stage = Stage(Path(__file__).resolve().parent)
    p = stage.params
    timings: dict[str, float] = {}

    if p.get("input_mesh"):
        source = stage.job_path(p["input_mesh"])
    else:
        source = stage.job_path(stage.previous_result("geometry")["outputs"]["mesh"])
    if not source.is_file():
        raise SystemExit(f"bridge: mesh not found: {source}")

    stage.progress("load", 0.0, f"Loading {source.name}")
    t = time.monotonic()
    mesh = load_mesh(source)
    faces_in, vertices_in = len(mesh.faces), len(mesh.vertices)
    input_had_uvs = has_uvs(mesh)
    timings["load"] = time.monotonic() - t
    stage.log(f"loaded {faces_in:,} faces, {vertices_in:,} vertices, uvs={input_had_uvs}")

    keep_uvs = input_had_uvs and not p["unwrap"]
    if not keep_uvs:
        # Meshes that arrive with UVs or split normals have duplicated vertices
        # along seams. Weld them so the surface is connected again; otherwise
        # every UV island looks like a loose part and reduction tears at seams.
        mesh = trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces), process=False)
        mesh.merge_vertices(merge_tex=True, merge_norm=True)
        stage.log(f"welded to {len(mesh.vertices):,} vertices")
    plate: dict = {"found": False}
    if p["remove_ground_plate"]:
        if keep_uvs:
            stage.log("the mesh keeps its UVs, so a ground plate would not be removed")
        else:
            t = time.monotonic()
            found = ground.find_plate(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64))
            if found:
                stage.progress("plate", 0.1, "Removing the ground plate")
                before = len(mesh.faces)
                v, f, filled = ground.cut_below(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64),
                                                found["height"])
                mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
                plate = {"found": True, **found, "faces_removed": before - len(f), "openings_filled": filled}
                stage.log(f"removed a ground plate ({found['share']} of the footprint facing up at the bottom): "
                          f"{before - len(f):,} faces, {filled} openings filled")
            timings["plate"] = time.monotonic() - t
    target = int(p["target_faces"])
    reduced = False
    if faces_in > target:
        if keep_uvs:
            stage.log("face budget exceeded but UVs are being kept, so the mesh is not reduced")
        else:
            stage.progress("reduce", 0.15, f"Reducing {faces_in:,} faces to {target:,}")
            t = time.monotonic()
            v, f = reduce_faces(np.asarray(mesh.vertices), np.asarray(mesh.faces), target)
            mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
            reduced = True
            timings["reduce"] = time.monotonic() - t

    stage.progress("clean", 0.45, "Removing loose parts")
    t = time.monotonic()
    parts_removed = 0
    if not keep_uvs:
        mesh, parts_removed = drop_small_parts(mesh, float(p["min_part_fraction"]))
        mesh.remove_unreferenced_vertices()
    # Checked before unwrapping, which splits vertices along UV seams.
    watertight = bool(mesh.is_watertight)
    timings["clean"] = time.monotonic() - t

    vertices, transform = normalise(np.asarray(mesh.vertices, dtype=np.float64), float(p["size"]))
    faces = np.asarray(mesh.faces, dtype=np.int64)

    if keep_uvs:
        uvs = np.asarray(mesh.visual.uv, dtype=np.float64)
    elif p["unwrap"]:
        stage.progress("unwrap", 0.55, f"Unwrapping {len(faces):,} faces")
        t = time.monotonic()
        vertices, faces, uvs = unwrap(vertices, faces)
        timings["unwrap"] = time.monotonic() - t
    else:
        uvs = None  # left for the texture stage, which unwraps on the GPU

    stage.progress("write", 0.95, "Writing prepared mesh")
    t = time.monotonic()
    material = trimesh.visual.material.PBRMaterial(
        name="anazurie", baseColorFactor=[200, 200, 200, 255], metallicFactor=0.0, roughnessFactor=0.8
    )
    prepared = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=material) if uvs is not None else None,
        process=False,
    )
    prepared.vertex_normals  # computed now so the GLB carries smooth normals
    out_path = stage.out_dir / "prepared.glb"
    prepared.export(out_path)
    timings["write"] = time.monotonic() - t

    uv_range = None if uvs is None else [uvs.min(axis=0).tolist(), uvs.max(axis=0).tolist()]
    stage.finish(
        outputs={"mesh": stage.relative(out_path), "raw_mesh": stage.relative(source)},
        metrics={
            "faces_in": faces_in,
            "vertices_in": vertices_in,
            "faces_out": int(len(faces)),
            "vertices_out": int(len(vertices)),
            "input_had_uvs": input_had_uvs,
            "reduced": reduced,
            "parts_removed": parts_removed,
            "ground_plate": plate,
            "has_uvs": uvs is not None,
            "uv_range": uv_range,
            "watertight": watertight,
            "raw_to_prepared": transform.tolist(),
            "bytes": out_path.stat().st_size,
            "timings": {k: round(v, 1) for k, v in timings.items()},
        },
    )


if __name__ == "__main__":
    main()
