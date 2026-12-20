"""Retopology stage: make a low-poly game mesh from the prepared mesh, with LATO.2 or by taking triangles away.

This file runs in the bridge stage's environment (`.prepare` is a link to it); LATO.2 has its own, `.venv`.

LATO.2 runs through the ComfyUI-LATO2 runner (vendor/ComfyUI-LATO2, GPL-3.0),
started here as its own process. The runner removes hidden inner walls, runs
LATO.2 in its normalised frame, rebuilds the faces as one surface and moves the
result back onto the input, so the low-poly mesh sits exactly where the
prepared mesh does.

What this file adds: the stage contract, removal of loose parts, and measurements
of the result (open and non-manifold edges, folds, parts, distance to the
prepared mesh) so that a bad mesh shows up in result.json rather than passing
silently.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from meshlib import keep_large_parts, reduce_faces  # noqa: E402
from stagelib import Stage  # noqa: E402

STAGE_DIR = Path(__file__).resolve().parent
LATO_MOST = 5000  # vertices
ROOT = STAGE_DIR.parent.parent
PORT = STAGE_DIR / "vendor" / "ComfyUI-LATO2"
LATO = STAGE_DIR / "vendor" / "LATO.2"
RUNNER = PORT / "runners" / "lato2_runner.py"
WEIGHTS = ("vflow.pt", "vvae.pt", "offset_head.pt", "tflow.pt", "tvae.pt", "voxel_encoder.pt")
PROGRESS_PREFIX = "[lato2 progress]"
SAMPLES = 100_000  # surface points measured from, per mesh
REFERENCE_SAMPLES = 1_000_000  # surface points measured to; their spacing (about 0.001) is the floor of the result


GRID = 243  # steps from one end of the model to the other on which LATO.2 places its vertices
SNAP_STEPS = 1.5


def models_dir() -> Path:
    return Path(os.environ.get("STUDIO_LATO2_MODELS", ROOT / "models" / "lato2"))


def check_setup(models: Path) -> None:
    missing = [str(p) for p in (RUNNER, LATO / "scripts" / "e2e_inference.py") if not p.is_file()]
    missing += [str(models / name) for name in WEIGHTS if not (models / name).is_file()]
    if missing:
        raise SystemExit("retopo: not set up (missing " + ", ".join(missing) + "). Run `scripts/studio.sh models`.")


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_geometry()
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise SystemExit(f"retopo: no triangles found in {path}")
    return trimesh.Trimesh(vertices=np.asarray(loaded.vertices), faces=np.asarray(loaded.faces), process=False)


def drop_small_parts(mesh: trimesh.Trimesh, min_fraction: float) -> tuple[trimesh.Trimesh, int]:
    """Remove disconnected pieces with fewer than min_fraction of all faces (the bridge stage's rule)."""
    keep, removed = keep_large_parts(np.asarray(mesh.faces), len(mesh.vertices), min_fraction)
    if removed == 0:
        return mesh, 0
    kept = trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces)[keep], process=False)
    kept.remove_unreferenced_vertices()
    return kept, removed


def fix_winding(mesh: trimesh.Trimesh, reference: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int]:
    """Turn faces over so that each faces the way the detailed mesh does at that place.

    LATO.2's rebuilt surface comes back with some faces the wrong way round. Edges whose two faces are wound
    against each other split the mesh into regions; inside a region all faces agree with their neighbours, so a
    region is right or wrong as a whole. Each region is compared with the nearest parts of the reference mesh
    and turned over when it faces the other way. Going by the reference, not by which side encloses a volume,
    matters because the rebuilt surface can pass through itself, which leaves a whole limb or a cloak
    consistently wound and still inside out.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    vertices, faces = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces).copy()
    count = len(faces)
    a, b = faces[:, [0, 1, 2]].reshape(-1), faces[:, [1, 2, 0]].reshape(-1)
    face = np.repeat(np.arange(count), 3)
    key = np.minimum(a, b) * (len(vertices) + 1) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    pair = np.nonzero(key[order][1:] == key[order][:-1])[0]
    i, j = order[pair], order[pair + 1]
    agree = a[i] != a[j]  # the two faces run along the shared edge in opposite directions, as they should
    graph = coo_matrix((np.ones(int(agree.sum())), (face[i][agree], face[j][agree])), shape=(count, count))
    regions, label = connected_components(graph, directed=False)

    points, source = trimesh.sample.sample_surface(reference, REFERENCE_SAMPLES, seed=np.random.default_rng(0))
    reference_normals = np.asarray(reference.face_normals)[source]
    cross = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    area = np.linalg.norm(cross, axis=1)
    normal = cross / np.maximum(area, 1e-20)[:, None]
    distance, index = cKDTree(points).query(vertices[faces].mean(axis=1), k=8)
    # Near points count for more, so on a thin part the side the face lies on outweighs the far side.
    weight = 1.0 / (distance ** 2 + (distance[:, :1] + 1e-6) ** 2)
    agreement = np.einsum("nk,nk->n", weight, np.einsum("nkj,nj->nk", reference_normals[index], normal)) / weight.sum(axis=1)
    wrong = np.bincount(label, weights=area * agreement, minlength=regions) < 0
    flip = wrong[label]
    faces[flip] = faces[flip][:, ::-1]
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False), int(flip.sum())


def onto_surface(mesh: trimesh.Trimesh, reference: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int]:
    """Move each vertex onto the surface it stands for. The model places them on a grid of GRID steps, so teeth, collars
    and glasses come out crumpled. A vertex moves at most SNAP_STEPS of those, only to a surface that faces the same
    way, and not where a triangle would fold over. Returns the mesh and how many vertices moved."""
    from scipy.spatial import cKDTree

    limit = SNAP_STEPS * float(np.ptp(reference.vertices, axis=0).max()) / GRID
    points, face = trimesh.sample.sample_surface(reference, 1_500_000, seed=0)
    start, faces = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces)
    out = np.asarray(mesh.vertex_normals)
    reach, near = cKDTree(points).query(start, k=24, distance_upper_bound=1.5 * limit, workers=-1)
    found = np.isfinite(reach)
    facing = np.zeros(found.shape)
    facing[found] = (np.asarray(reference.face_normals)[face[near[found]]] * np.repeat(out[:, None], 24, axis=1)[found]).sum(axis=1)
    good = found & (facing > 0.5)
    has = np.flatnonzero(good.any(axis=1))
    chosen = face[near[has, good[has].argmax(axis=1)]]
    goal = start.copy()
    goal[has] = trimesh.triangles.closest_point(np.asarray(reference.triangles)[chosen], start[has])
    goal[np.linalg.norm(goal - start, axis=1) > limit] = start[np.linalg.norm(goal - start, axis=1) > limit]

    def normals(vertices: np.ndarray) -> np.ndarray:
        a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
        n = np.cross(b - a, c - a)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)

    before = normals(start)
    pairs = np.asarray(mesh.face_adjacency)
    flat = (before[pairs[:, 0]] * before[pairs[:, 1]]).sum(axis=1)
    place = goal.copy()
    for _ in range(20):  # put back what folds, until nothing does
        now = normals(place)
        turned = (now * before).sum(axis=1) < 0.3
        folded = ((now[pairs[:, 0]] * now[pairs[:, 1]]).sum(axis=1) < -0.5) & (flat >= -0.5)
        turned[pairs[folded].ravel()] = True
        back = np.unique(faces[turned])
        back = back[(place[back] != start[back]).any(axis=1)]
        if not len(back):
            break
        place[back] = start[back]
    return trimesh.Trimesh(vertices=place, faces=faces, process=False), int((place != start).any(axis=1).sum())


def topology(mesh: trimesh.Trimesh) -> dict:
    """Counts that say whether the mesh is one clean surface."""
    faces = np.asarray(mesh.faces)
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, per_edge = np.unique(edges, axis=0, return_counts=True)
    # A fold: two faces sharing an edge that point nearly opposite ways.
    normals = mesh.face_normals
    pairs = mesh.face_adjacency
    folded = int((np.einsum("ij,ij->i", normals[pairs[:, 0]], normals[pairs[:, 1]]) < -0.5).sum()) if len(pairs) else 0
    parts = int(trimesh.graph.connected_component_labels(pairs, node_count=len(faces)).max() + 1) if len(faces) else 0
    # Two faces that run along a shared edge in the same direction are wound against each other: the surface
    # changes sides there. fix_winding() leaves only those where the surface passes through itself.
    directed = faces[:, [0, 1, 2]].reshape(-1) * (int(faces.max()) + 1) + faces[:, [1, 2, 0]].reshape(-1) if len(faces) else np.zeros(0, dtype=np.int64)
    against = int((np.unique(directed, return_counts=True)[1] > 1).sum())
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(faces)),
        "edges": int(len(per_edge)),
        "open_edges": int((per_edge == 1).sum()),
        "non_manifold_edges": int((per_edge > 2).sum()),
        "folded_edges": folded,
        "edges_wound_against": against,
        "parts": parts,
        "watertight": bool(mesh.is_watertight),
    }


def surface_distance(low: trimesh.Trimesh, high: trimesh.Trimesh) -> dict:
    """How far the two surfaces are apart: from points sampled on each to the nearest of many points on the other.

    In the mesh's own units; the prepared mesh's longest side is 1 by default, so these read as a share of its size.
    Distances are to the nearest sampled point, not to the surface itself, so they cannot go below the spacing of
    the reference points (about 0.001 of the size at a million points).
    """
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    to_high = cKDTree(trimesh.sample.sample_surface(high, REFERENCE_SAMPLES, seed=rng)[0]).query(
        trimesh.sample.sample_surface(low, SAMPLES, seed=rng)[0])[0]
    to_low = cKDTree(trimesh.sample.sample_surface(low, REFERENCE_SAMPLES, seed=rng)[0]).query(
        trimesh.sample.sample_surface(high, SAMPLES, seed=rng)[0])[0]

    def summary(d: np.ndarray) -> dict:
        return {"mean": round(float(d.mean()), 5), "p99": round(float(np.percentile(d, 99)), 5), "max": round(float(d.max()), 5)}

    return {"low_to_prepared": summary(to_high), "prepared_to_low": summary(to_low)}


def run_lato(stage: Stage, source: Path, raw_out: Path, view_out: Path, models: Path) -> list[str]:
    p = stage.params
    command = [
        str(STAGE_DIR / ".venv" / "bin" / "python"), "-u", str(RUNNER),
        "--repo", str(LATO), "--ckpt", str(models), "--dino_hub_dir", str(models / "dinov2"),
        "--input", str(source), "--output", str(raw_out), "--condition_image", str(view_out),
        "--vert_num", str(int(p["vertex_count"])), "--seed", str(int(p["seed"])),
        "--vflow_steps", str(int(p["vflow_steps"])), "--tflow_steps", str(int(p["tflow_steps"])),
        "--cfg", str(float(p["cfg"])),
        # The CPU renderer: no nvdiffrast, and not Open3D's, which gives black pictures without a display.
        "--renderer", "numpy",
        "--solidify" if p["remove_inner_walls"] else "--no-solidify",
        "--surface" if p["rebuild_surface"] else "--no-surface",
    ]
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    process = subprocess.Popen(
        command, cwd=str(PORT / "runners"), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1
    )
    lines: list[str] = []
    assert process.stdout is not None
    try:
        for line in process.stdout:
            line = line.rstrip("\n")
            lines.append(line)
            if line.startswith(PROGRESS_PREFIX):
                number, _, text = line[len(PROGRESS_PREFIX):].strip().partition(" ")
                try:
                    # The runner counts 0-100; this stage keeps the last tenth for its own checks.
                    stage.progress("lato2", round(float(number) / 100.0 * 0.9, 3), text or None)
                except ValueError:
                    pass
            else:
                stage.log(line)
    except BaseException:
        process.kill()  # do not leave the runner on the graphics card
        raise
    if process.wait() != 0:
        raise SystemExit(f"retopo: LATO.2 failed with exit code {process.returncode}; see the log above")
    if not raw_out.is_file():
        raise SystemExit("retopo: LATO.2 finished without writing a mesh; see the log above")
    return lines


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    if not p["enabled"]:
        stage.log("not enabled; no low-poly mesh is made")
        stage.finish({}, {"skipped": True})
        return

    lato = p["method"] == "lato2"
    models = models_dir()
    if lato:
        check_setup(models)
        p["vertex_count"] = min(int(p["vertex_count"]), LATO_MOST)
    source = stage.job_path(stage.previous_result("bridge")["outputs"]["mesh"])
    if not source.is_file():
        raise SystemExit(f"retopo: prepared mesh not found: {source}")
    if lato:
        stage.require_free_gpu("lato2", 8000)

    timings: dict[str, float] = {}
    raw_out = stage.out_dir / "lato_raw.glb"
    view_out = stage.out_dir / "conditioning.png"
    out_path = stage.out_dir / "lowpoly.glb"
    for stale in (raw_out, view_out, out_path):
        stale.unlink(missing_ok=True)

    prepared = load_mesh(source)
    t = time.monotonic()
    if lato:
        stage.progress("lato2", 0.0, f"Rebuilding {source.name} with about {int(p['vertex_count']):,} vertices")
        run_lato(stage, source, raw_out, view_out, models)
        raw = load_mesh(raw_out)
    else:
        stage.progress("reduce", 0.1, f"Reducing {source.name} to about {int(p['vertex_count']):,} vertices")
        whole = trimesh.Trimesh(vertices=np.asarray(prepared.vertices), faces=np.asarray(prepared.faces), process=False)
        whole.merge_vertices()
        vertices, faces = reduce_faces(np.asarray(whole.vertices), np.asarray(whole.faces), 2 * int(p["vertex_count"]))
        raw = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    timings[p["method"]] = time.monotonic() - t

    stage.progress("clean", 0.92, "Removing loose parts")
    t = time.monotonic()
    raw_counts = topology(raw)
    mesh = trimesh.Trimesh(vertices=np.asarray(raw.vertices), faces=np.asarray(raw.faces), process=False)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh, parts_removed = drop_small_parts(mesh, float(p["min_part_fraction"]))
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) == 0:
        raise SystemExit("retopo: nothing was left of the mesh after cleaning")
    faces_turned = moved = 0
    if lato:
        mesh, faces_turned = fix_winding(mesh, prepared)
        mesh, moved = onto_surface(mesh, prepared)
    timings["clean"] = time.monotonic() - t

    stage.progress("measure", 0.95, "Measuring the result")
    t = time.monotonic()
    counts = topology(mesh)
    distance = surface_distance(mesh, prepared)
    timings["measure"] = time.monotonic() - t

    stage.progress("write", 0.98, "Writing low-poly mesh")
    material = trimesh.visual.material.PBRMaterial(
        name="anazurie", baseColorFactor=[200, 200, 200, 255], metallicFactor=0.0, roughnessFactor=0.8
    )
    low = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces),
        visual=trimesh.visual.TextureVisuals(material=material), process=False,
    )
    low.vertex_normals  # computed now so the GLB carries smooth normals
    low.export(out_path)

    outputs = {"mesh": stage.relative(out_path)}
    if lato:
        outputs["raw_mesh"] = stage.relative(raw_out)
    if view_out.is_file():
        outputs["view"] = stage.relative(view_out)
    stage.log(
        f"{len(prepared.faces):,} -> {counts['faces']:,} faces, {counts['vertices']:,} vertices; "
        f"open edges {counts['open_edges']}, non-manifold {counts['non_manifold_edges']}, folds {counts['folded_edges']}, "
        f"parts {counts['parts']}; mean distance {distance['low_to_prepared']['mean']}"
    )
    stage.finish(
        outputs=outputs,
        metrics={
            "method": p["method"],
            "faces_in": int(len(prepared.faces)),
            **counts,
            "parts_removed": parts_removed,
            "faces_turned": faces_turned,
            "vertices_moved_onto_surface": moved,
            "as_returned": raw_counts,
            "distance": distance,
            "bytes": out_path.stat().st_size,
            "timings": {k: round(v, 1) for k, v in timings.items()},
        },
    )


if __name__ == "__main__":
    main()
