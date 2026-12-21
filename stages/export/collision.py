"""Collision shapes: a few convex hulls around the model, for a game engine's physics, made by Hullyeah.

Hullyeah 0.4.0 (MIT or Apache-2.0, https://github.com/wrong-nebula/hullyeah) is a program of its own, set up by
scripts/setup-hullyeah.sh in vendor/hullyeah. Its `decompose` splits a shape into convex pieces of at most 32 corners.
On a character standing with its arms out, one piece held both arms and the chest, however many were asked for; so when
the job has been split into parts (the parts stage), each part gets hulls of its own.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HULLYEAH = Path(__file__).resolve().parent / "vendor" / "hullyeah" / "hullyeah"
CORNERS = 32  # the most corners one hull may have; engines take up to 255


def available() -> bool:
    return HULLYEAH.is_file()


def hulls(pieces: list[tuple[str, np.ndarray, np.ndarray]], most: int) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]:
    """Convex hulls around ``pieces`` [(name, positions, faces)], at most ``most`` in all (and at least one a piece), in
    the pieces' own space. Returns [(positions, faces)] and what Hullyeah said of them."""
    import trimesh

    if not available():
        raise SystemExit("export: collision shapes need Hullyeah; run scripts/setup-hullyeah.sh")
    scene = trimesh.Scene()
    for name, positions, faces in pieces:
        scene.add_geometry(trimesh.Trimesh(vertices=positions, faces=faces, process=False), node_name=name, geom_name=name)
    with tempfile.TemporaryDirectory() as folder:
        source, made = Path(folder) / "pieces.glb", Path(folder) / "hulls.glb"
        scene.export(source)
        command = [str(HULLYEAH), "eval", "--no-strict", "--in", str(source), "--glb", str(made), "--json", "-e",
                   f"| decompose(max_hulls={int(most)}, max_verts={CORNERS}, per_part={'true' if len(pieces) > 1 else 'false'})"]
        run = subprocess.run(command, capture_output=True, text=True, timeout=600)
        if run.returncode != 0 or not made.is_file():
            raise SystemExit(f"export: Hullyeah could not make collision shapes: {(run.stderr or run.stdout).strip()[-400:]}")
        report = json.loads(run.stdout) if run.stdout.strip().startswith("{") else {}
        out = trimesh.load(made, force="scene")
        shapes = []
        for node in sorted(out.graph.nodes_geometry):
            if not node.startswith("UCX_"):
                continue
            place, geometry = out.graph[node]
            mesh = out.geometry[geometry].copy()
            mesh.apply_transform(place)
            shapes.append((np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)))
    if not shapes:
        raise SystemExit("export: Hullyeah made no collision shapes")
    info = {"hulls": len(shapes), "parts": len(pieces), "most_corners": max(len(p) for p, _ in shapes)}
    for key in ("concavity", "hull_volume_ratio"):
        if key in report:
            info[key] = report[key]
    return shapes, info


def pieces_of(character, parts: Path | None) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """The model as one piece, or split as the parts stage split it: each triangle takes the part whose surface is next to it."""
    whole = [("model", character.positions, character.faces)]
    if parts is None:
        return whole
    from scipy.spatial import cKDTree

    from glblib import accessor, read_glb

    doc, blob = read_glb(parts)
    names, points = [], []
    for node in doc["nodes"]:  # a part is a node: its surface, then the filled cuts, as primitives of one mesh
        if "mesh" not in node:
            continue
        names.append(node.get("name", f"part_{len(names) + 1:02d}"))
        points.append(np.vstack([accessor(doc, blob, prim["attributes"]["POSITION"]).astype(np.float64)
                                 for prim in doc["meshes"][node["mesh"]]["primitives"]]))
    if len(names) < 2:
        return whole
    owner = np.concatenate([np.full(len(p), k) for k, p in enumerate(points)])
    middles = character.positions[character.faces].mean(axis=1)
    _, nearest = cKDTree(np.concatenate(points)).query(middles)
    label = owner[nearest]
    out = []
    for k, name in enumerate(names):
        mine = character.faces[label == k]
        if len(mine) < 4:
            continue
        used = np.unique(mine)
        renumber = np.full(len(character.positions), -1, np.int64)
        renumber[used] = np.arange(len(used))
        out.append((name, character.positions[used], renumber[mine]))
    return out if len(out) > 1 else whole
