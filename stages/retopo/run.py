"""Retopology stage: make a low-poly game mesh from the prepared mesh, with LATO.2, with AutoRemesher's quads, or by
taking triangles away.

This file runs in the bridge stage's environment (`.prepare` is a link to it); LATO.2 has its own, `.venv`.

LATO.2 runs through the ComfyUI-LATO2 runner (vendor/ComfyUI-LATO2, GPL-3.0),
started here as its own process. The runner removes hidden inner walls, runs
LATO.2 in its normalised frame, rebuilds the faces as one surface and moves the
result back onto the input, so the low-poly mesh sits exactly where the
prepared mesh does.

LATO.2 part by part (lato2_parts.py, the paper's part-wise generation): PartLLM splits the mesh first, with the
parts stage's code, then each part gets its vertices alone and LATO.2 joins them all at once.

AutoRemesher 1.2 (MIT, vendor/autoremesher, unpacked from its AppImage) is a program with a command line: an OBJ goes
in, quads come out. Its own window library needs a display (X or XWayland), even with no window shown.

What this file adds: the stage contract, removal of loose parts, and measurements
of the result (open and non-manifold edges, folds, parts, distance to the
prepared mesh) so that a bad mesh shows up in result.json rather than passing
silently.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from meshlib import keep_large_parts, reduce_faces  # noqa: E402
from stagelib import Stage, child_failed  # noqa: E402

STAGE_DIR = Path(__file__).resolve().parent
LATO_MOST = 5000  # vertices
PARTS_MOST = 8000  # vertices, part by part: LATO.2 joins at most 10,000 and places about a tenth more than asked
ROOT = STAGE_DIR.parent.parent
PORT = STAGE_DIR / "vendor" / "ComfyUI-LATO2"
LATO = STAGE_DIR / "vendor" / "LATO.2"
RUNNER = PORT / "runners" / "lato2_runner.py"
BY_PARTS = STAGE_DIR / "lato2_parts.py"
PARTS_STAGE = STAGE_DIR.parent / "parts" / "run.py"
PARTS_SMALLEST = 0.0005  # the parts stage's default: patches with less of the surface join a neighbour
# A closed piece thinner on average than this share of the model's size encloses nothing. On the test character
# such pieces measured under 0.000025; real thin parts, such as the arms of sunglasses, from 0.0004.
FLAT = 0.0001
WEIGHTS = ("vflow.pt", "vvae.pt", "offset_head.pt", "tflow.pt", "tvae.pt", "voxel_encoder.pt")
PROGRESS_PREFIX = "[lato2 progress]"
SAMPLES = 100_000  # surface points measured from, per mesh
REFERENCE_SAMPLES = 1_000_000  # surface points measured to; their spacing (about 0.001) is the floor of the result


AUTOREMESHER = STAGE_DIR / "vendor" / "autoremesher" / "AppRun"

GRID = 243  # steps from one end of the model to the other on which LATO.2 places its vertices
SNAP_STEPS = 1.5
THIN_EDGE = 0.01  # how near, as a share of the model's size, the detailed mesh must fold the same way for a fold to be real


def models_dir() -> Path:
    return Path(os.environ.get("STUDIO_LATO2_MODELS", ROOT / "models" / "lato2"))


def check_setup(models: Path) -> None:
    missing = [str(p) for p in (RUNNER, LATO / "scripts" / "e2e_inference.py") if not p.is_file()]
    missing += [str(models / name) for name in WEIGHTS if not (models / name).is_file()]
    if missing:
        raise SystemExit("retopo: not set up (missing " + ", ".join(missing) + "). Run `scripts/studio.sh models`.")


def partllm_ready() -> bool:
    """Whether the parts stage's PartLLM is set up, which part by part needs."""
    parts = load_parts_stage()
    try:
        parts.check_setup(parts.models_dir())
    except SystemExit:
        return False
    return True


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


def drop_flat_pieces(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int]:
    """Remove closed pieces that enclose next to nothing: two layers of faces lying on each other.

    LATO.2 can wrap a flat patch of the surface, such as the sealed underside of a foot, in a shell of its own as well
    as covering it with the main mesh. Such a shell is closed, so its volume says how thick it is on average."""
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    size = float((mesh.bounds[1] - mesh.bounds[0]).max())
    keep = np.ones(len(mesh.faces), dtype=bool)
    dropped = 0
    for k in range(int(labels.max()) + 1 if len(labels) else 0):
        mine = np.flatnonzero(labels == k)
        piece = mesh.submesh([mine], append=True)
        if not piece.is_watertight or piece.area <= 0:
            continue
        if abs(float(piece.volume)) / float(piece.area) < FLAT * size:
            keep[mine] = False
            dropped += 1
    if not dropped:
        return mesh, 0
    kept = trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces)[keep], process=False)
    kept.remove_unreferenced_vertices()
    return kept, dropped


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


def thin_edge_folds(mesh: trimesh.Trimesh, folds: np.ndarray, reference: trimesh.Trimesh) -> np.ndarray:
    """Which folds (rows of mesh.face_adjacency) the reference has too: near the fold's edge it has faces turned the
    way of each of the two faces, as at the edge of a shirt's hem or a lens. Those belong to the shape."""
    from scipy.spatial import cKDTree

    if not len(folds):
        return np.zeros(0, dtype=bool)
    points, source = trimesh.sample.sample_surface(reference, REFERENCE_SAMPLES, seed=np.random.default_rng(0))
    reference_normals = np.asarray(reference.face_normals)[source]
    tree = cKDTree(points)
    normals = mesh.face_normals
    pairs = mesh.face_adjacency[folds]
    middle = np.asarray(mesh.vertices)[mesh.face_adjacency_edges[folds]].mean(axis=1)
    radius = THIN_EDGE * float(np.ptp(reference.vertices, axis=0).max())
    real = np.zeros(len(pairs), dtype=bool)
    for i, near in enumerate(tree.query_ball_point(middle, radius)):
        if near:
            facing = reference_normals[near]
            real[i] = bool((facing @ normals[pairs[i, 0]] > 0.5).any() and (facing @ normals[pairs[i, 1]] > 0.5).any())
    return real


def topology(mesh: trimesh.Trimesh, reference: trimesh.Trimesh | None = None) -> dict:
    """Counts that say whether the mesh is one clean surface. Given the detailed mesh, folds it has too (thin edges)
    are counted apart from the folds that are faults."""
    faces = np.asarray(mesh.faces)
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, per_edge = np.unique(edges, axis=0, return_counts=True)
    # A fold: two faces sharing an edge that point nearly opposite ways.
    normals = mesh.face_normals
    pairs = mesh.face_adjacency
    fold = np.einsum("ij,ij->i", normals[pairs[:, 0]], normals[pairs[:, 1]]) < -0.5 if len(pairs) else np.zeros(0, dtype=bool)
    thin = int(thin_edge_folds(mesh, np.flatnonzero(fold), reference).sum()) if reference is not None else 0
    folded = int(fold.sum()) - thin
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
        **({"thin_edges": thin} if reference is not None else {}),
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


def read_polygons(path: Path) -> tuple[np.ndarray, list[list[int]]]:
    """The vertices and faces of an OBJ file, faces kept as polygons (trimesh would cut them into triangles)."""
    vertices, faces = [], []
    with path.open() as f:
        for line in f:
            if line.startswith("v "):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                # "f 1 2 3 4", "f 1/1 2/2 ...", or negative numbers counted from the end
                ids = [int(item.split("/")[0]) for item in line.split()[1:]]
                faces.append([i - 1 if i > 0 else len(vertices) + i for i in ids])
    return np.asarray(vertices, dtype=np.float64).reshape(-1, 3), faces


def clean_polygons(faces: list[list[int]]) -> tuple[list[list[int]], int]:
    """Drop polygons that repeat another one, and those with fewer than three corners.

    AutoRemesher remeshes each island on its own and joins them afterwards; where islands meet, a few quads come out
    twice. Cut into triangles from different corners, the two copies no longer look the same, so they have to go
    before that. Returns the polygons kept and how many were dropped.
    """
    seen, kept = set(), []
    for face in faces:
        face = [v for i, v in enumerate(face) if v != face[i - 1]]  # a corner given twice in a row
        key = tuple(sorted(face))
        if len(set(face)) < 3 or key in seen:
            continue
        seen.add(key)
        kept.append(face)
    return kept, len(faces) - len(kept)


def triangulate(vertices: np.ndarray, faces: list[list[int]]) -> np.ndarray:
    """Cut polygons into triangles. A quad is cut along its shorter diagonal, which keeps it flatter; longer polygons
    are fanned from their first corner."""
    triangles = []
    for face in faces:
        if len(face) == 4:
            a, b, c, d = face
            if np.linalg.norm(vertices[a] - vertices[c]) <= np.linalg.norm(vertices[b] - vertices[d]):
                triangles += [(a, b, c), (a, c, d)]
            else:
                triangles += [(a, b, d), (b, c, d)]
        else:
            triangles += [(face[0], face[i], face[i + 1]) for i in range(1, len(face) - 1)]
    return np.asarray(triangles, dtype=np.int64).reshape(-1, 3)


def write_polygons(path: Path, vertices: np.ndarray, faces: list[list[int]]) -> None:
    with path.open("w") as f:
        f.write("# Anazurie low-poly mesh, quads as AutoRemesher made them\n")
        f.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in vertices)
        f.writelines("f " + " ".join(str(v + 1) for v in face) + "\n" for face in faces)


def autoremesher_command(source: Path, out: Path, report: Path, quads: int) -> tuple[list[str], dict]:
    """The command line, and the environment it needs. Its window library has only the X plug-in; with no display
    at all it can run inside xvfb-run, when that is installed."""
    command = [str(AUTOREMESHER), "-i", str(source), "-o", str(out), "--report", str(report),
               # Its default adaptivity (1): smaller quads where the surface bends. Even quads (0) lost both hands,
               # the collar and the shirt's edges on a test character; with 1 it keeps much more (the stage's
               # check, worst 1 % of the detailed surface: 0.024 against 0.108 of the model's size).
               "--target-quads", str(quads), "--adaptivity", "1"]
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "xcb"
    if not env.get("DISPLAY"):
        xvfb = shutil.which("xvfb-run")
        if not xvfb:
            raise SystemExit("retopo: AutoRemesher needs a display (X or XWayland), or xvfb-run when there is none. "
                             "Install xvfb, or choose another way of making the low-poly mesh.")
        command = [xvfb, "-a", *command]
    return command, env


def run_autoremesher(stage: Stage, prepared: trimesh.Trimesh, work: Path, quads_out: Path) -> tuple[trimesh.Trimesh, dict]:
    """Remesh into quads. Returns the mesh cut into triangles, for the GLB, and what AutoRemesher reported; the quads
    themselves are written to quads_out."""
    whole = trimesh.Trimesh(vertices=np.asarray(prepared.vertices), faces=np.asarray(prepared.faces), process=False)
    whole.merge_vertices()
    source, out, report = work / "autoremesher_in.obj", work / "autoremesher_out.obj", work / "autoremesher_report.txt"
    whole.export(source)
    # A closed quad mesh has about as many quads as vertices. With adaptivity on, AutoRemesher made about half the
    # quads asked for on our characters (4,880 of 9,400), so twice the number is asked for.
    quads = 2 * int(stage.params["vertex_count"])
    command, env = autoremesher_command(source, out, report, quads)
    stage.progress("autoremesher", 0.1, f"Remeshing into about {quads // 2:,} quads")
    done = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in done.stdout.splitlines():
        stage.log(line)
    if done.returncode != 0 or not out.is_file():
        raise child_failed(f"retopo: AutoRemesher failed with exit code {done.returncode}; see the log above", done.returncode)
    vertices, polygons = read_polygons(out)
    polygons, dropped = clean_polygons(polygons)
    if not polygons:
        raise SystemExit("retopo: AutoRemesher returned no faces")
    sides = np.bincount([len(face) for face in polygons])
    write_polygons(quads_out, vertices, polygons)
    for temporary in (source, out, report):
        temporary.unlink(missing_ok=True)
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangulate(vertices, polygons), process=False)
    return mesh, {"quads": int(sides[4]) if len(sides) > 4 else 0, "other_polygons": int(len(polygons) - (sides[4] if len(sides) > 4 else 0)),
                  "repeated_polygons_dropped": dropped}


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
    return run_runner(stage, command, raw_out, 0.0, 0.9)


def run_lato_by_parts(stage: Stage, labels: Path, source: Path, raw_out: Path, models: Path) -> list[str]:
    p = stage.params
    command = [
        str(STAGE_DIR / ".venv" / "bin" / "python"), "-u", str(BY_PARTS),
        "--repo", str(LATO), "--ckpt", str(models), "--dino_hub_dir", str(models / "dinov2"),
        "--input", str(source), "--labels", str(labels), "--output", str(raw_out),
        "--vert_num", str(int(p["vertex_count"])), "--seed", str(int(p["seed"])),
        "--vflow_steps", str(int(p["vflow_steps"])), "--tflow_steps", str(int(p["tflow_steps"])),
        "--cfg", str(float(p["cfg"])), "--renderer", "numpy",
    ]
    return run_runner(stage, command, raw_out, 0.3, 0.6)


def load_parts_stage():
    """The parts stage's run.py as a module (both stages use the bridge environment)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("anazurie_parts_stage", PARTS_STAGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PartsView:
    """What the parts stage's functions read from their stage, answered from this one."""

    def __init__(self, stage: Stage) -> None:
        self.stage, self.out_dir = stage, stage.out_dir
        self.params = {"seed": int(stage.params["seed"]), "min_part_fraction": PARTS_SMALLEST}

    def progress(self, _name: str, value: float, text: str | None = None) -> None:
        self.stage.progress("parts", round(0.3 * float(value), 3), text)

    def log(self, line: str) -> None:
        self.stage.log(line)


def split_into_parts(stage: Stage, source: Path, target: Path) -> dict:
    """PartLLM's split of the prepared mesh, one part number per face, saved with the mesh it belongs to."""
    parts = load_parts_stage()
    models = parts.models_dir()
    parts.check_setup(models)
    view = PartsView(stage)
    wanted = int(stage.params["part_count"])
    stage.progress("parts", 0.0, f"Finding about {wanted} parts")
    model = parts.Model(source)
    points, scores, names = parts.ask_partllm(view, model, models, max(wanted, parts.FEWEST_ASKED))
    labels, info = parts.detailed_labels(view, model, points, scores, wanted)
    np.savez(target, labels=labels, positions=model.positions, faces=model.faces)
    share = np.bincount(labels, weights=model.area) / model.area.sum()
    stage.log(f"split into {len(np.unique(labels))} parts; PartLLM's names for them: {', '.join(names)}")
    return {"parts": int(len(np.unique(labels))), "names": names,
            "shares": [round(float(x), 4) for x in share if x > 0], **info}


def run_runner(stage: Stage, command: list[str], raw_out: Path, start: float, span: float) -> list[str]:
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
                    stage.progress("lato2", round(start + float(number) / 100.0 * span, 3), text or None)
                except ValueError:
                    pass
            else:
                stage.log(line)
    except BaseException:
        process.kill()  # do not leave the runner on the graphics card
        raise
    if process.wait() != 0:
        raise child_failed(f"retopo: LATO.2 failed with exit code {process.returncode}; see the log above", process.returncode, "\n".join(lines[-40:]))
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

    warnings = []
    if p["method"] == "auto":  # the server chooses before it starts the stage; started by hand, choose here
        p["method"] = "lato2_parts" if partllm_ready() else "lato2"
    if p["method"] == "lato2" and not partllm_ready():
        warnings.append("Made with plain LATO.2, because PartLLM is not set up. LATO.2 part by part keeps faces, glasses and "
                        "fingers much better: on realistic faces plain LATO.2 loses the eyes and nose, and their texture comes "
                        "out broken. Set up PartLLM with `scripts/studio.sh models`.")
        stage.log(warnings[-1])
    by_parts = p["method"] == "lato2_parts"
    lato = p["method"] == "lato2" or by_parts
    quads = p["method"] == "autoremesher"
    models = models_dir()
    if lato:
        check_setup(models)
        if not BY_PARTS.is_file() and by_parts:
            raise SystemExit(f"retopo: missing {BY_PARTS}")
        most = PARTS_MOST if by_parts else LATO_MOST
        if int(p["vertex_count"]) > most:
            stage.log(f"{int(p['vertex_count']):,} vertices asked; {p['method']} makes {most:,} at most")
            p["vertex_count"] = most
    if quads and not AUTOREMESHER.is_file():
        raise SystemExit(f"retopo: AutoRemesher is not set up (missing {AUTOREMESHER}). Run `scripts/studio.sh models`.")
    source = stage.job_path(stage.previous_result("bridge")["outputs"]["mesh"])
    if not source.is_file():
        raise SystemExit(f"retopo: prepared mesh not found: {source}")
    if lato:
        stage.require_free_gpu("lato2", 8000)

    timings: dict[str, float] = {}
    raw_out = stage.out_dir / "lato_raw.glb"
    view_out = stage.out_dir / "conditioning.png"
    out_path = stage.out_dir / "lowpoly.glb"
    quads_out = stage.out_dir / "lowpoly_quads.obj"
    labels_out = stage.out_dir / "part_labels.npz"
    for stale in (raw_out, view_out, out_path, quads_out, labels_out):
        stale.unlink(missing_ok=True)

    prepared = load_mesh(source)
    t = time.monotonic()
    quad_counts: dict = {}
    split: dict = {}
    if by_parts:
        split = split_into_parts(stage, source, labels_out)
        timings["parts"] = time.monotonic() - t
        if not (p["remove_inner_walls"] and p["rebuild_surface"]):
            stage.log("part by part always removes inner walls and rebuilds the surface")
        stage.progress("lato2", 0.3, f"Rebuilding {split['parts']} parts with about {int(p['vertex_count']):,} vertices")
        t = time.monotonic()
        run_lato_by_parts(stage, labels_out, source, raw_out, models)
        raw = load_mesh(raw_out)
        labels_out.unlink(missing_ok=True)
    elif lato:
        stage.progress("lato2", 0.0, f"Rebuilding {source.name} with about {int(p['vertex_count']):,} vertices")
        run_lato(stage, source, raw_out, view_out, models)
        raw = load_mesh(raw_out)
    elif quads:
        raw, quad_counts = run_autoremesher(stage, prepared, stage.out_dir, quads_out)
    else:
        stage.progress("reduce", 0.1, f"Reducing {source.name} to about {int(p['vertex_count']):,} vertices")
        whole = trimesh.Trimesh(vertices=np.asarray(prepared.vertices), faces=np.asarray(prepared.faces), process=False)
        whole.merge_vertices()
        vertices, faces = reduce_faces(np.asarray(whole.vertices), np.asarray(whole.faces), 2 * int(p["vertex_count"]))
        raw = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    timings[p["method"]] = time.monotonic() - t

    stage.progress("clean", 0.92, "Removing loose parts")
    t = time.monotonic()
    raw_counts = topology(raw, prepared)
    mesh = trimesh.Trimesh(vertices=np.asarray(raw.vertices), faces=np.asarray(raw.faces), process=False)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh, parts_removed = drop_small_parts(mesh, float(p["min_part_fraction"]))
    flat_removed = 0
    if lato:
        mesh, flat_removed = drop_flat_pieces(mesh)
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) == 0:
        raise SystemExit("retopo: nothing was left of the mesh after cleaning")
    faces_turned = moved = 0
    if lato or quads:
        mesh, faces_turned = fix_winding(mesh, prepared)
    if lato:
        mesh, moved = onto_surface(mesh, prepared)
    timings["clean"] = time.monotonic() - t

    stage.progress("measure", 0.95, "Measuring the result")
    t = time.monotonic()
    counts = topology(mesh, prepared)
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
    if quads_out.is_file():
        outputs["quad_mesh"] = stage.relative(quads_out)
    stage.log(
        f"{len(prepared.faces):,} -> {counts['faces']:,} faces, {counts['vertices']:,} vertices; "
        f"open edges {counts['open_edges']}, non-manifold {counts['non_manifold_edges']}, folds {counts['folded_edges']} (and {counts['thin_edges']} thin edges the model has too), "
        f"parts {counts['parts']}; mean distance {distance['low_to_prepared']['mean']}"
    )
    stage.finish(
        outputs=outputs,
        metrics={
            "method": p["method"],
            **({"warnings": warnings} if warnings else {}),
            "faces_in": int(len(prepared.faces)),
            **counts,
            "parts_removed": parts_removed,
            "flat_pieces_removed": flat_removed,
            **({"split": split} if split else {}),
            "faces_turned": faces_turned,
            "vertices_moved_onto_surface": moved,
            "as_returned": raw_counts,
            **({"polygons": quad_counts} if quad_counts else {}),
            "distance": distance,
            "bytes": out_path.stat().st_size,
            "timings": {k: round(v, 1) for k, v in timings.items()},
        },
    )


if __name__ == "__main__":
    main()
