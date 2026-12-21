"""Mesh work: the low-poly mesh moved onto the detailed one, and cutting into parts."""

import json
import os
import shutil
import sys

import numpy as np
import pytest
import trimesh
from conftest import STAGES, load


def test_vertices_on_a_grid_go_back_onto_the_surface():
    retopo = load("retopo")
    detailed = trimesh.creation.icosphere(subdivisions=5, radius=0.5)
    low = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    step = 1.0 / retopo.GRID
    low = trimesh.Trimesh(np.round(low.vertices / step) * step, low.faces, process=False)
    off = lambda mesh: np.abs(np.linalg.norm(mesh.vertices, axis=1) - 0.5).mean()
    moved, count = retopo.onto_surface(low, detailed)
    assert count > 0.9 * len(low.vertices) and off(moved) < 0.2 * off(low)
    assert np.linalg.norm(moved.vertices - low.vertices, axis=1).max() <= retopo.SNAP_STEPS * step * 1.001
    assert retopo.topology(moved)["folded_edges"] == 0 and moved.is_watertight


def test_a_vertex_far_from_any_surface_stays():
    retopo = load("retopo")
    low = trimesh.creation.icosphere(subdivisions=2, radius=0.4)
    moved, count = retopo.onto_surface(low, trimesh.creation.icosphere(subdivisions=4, radius=0.5))
    assert count == 0 and np.allclose(moved.vertices, low.vertices)


def test_reducing_makes_a_closed_mesh_of_the_wanted_size(stage_of, tmp_path):
    (tmp_path / "job" / "bridge").mkdir(parents=True)
    trimesh.creation.icosphere(subdivisions=6, radius=0.5).export(tmp_path / "job" / "bridge" / "mesh.glb")
    retopo = load("retopo")
    stage = stage_of("retopo", {"enabled": True, "method": "reduce", "vertex_count": 2000}, {"bridge": {"outputs": {"mesh": "bridge/mesh.glb"}}})
    sys.argv = ["run.py", "--job", str(stage.job_dir)]
    retopo.main()
    result = json.loads((tmp_path / "job" / "retopo" / "result.json").read_text())
    low = trimesh.load(tmp_path / "job" / result["outputs"]["mesh"], force="mesh")
    low.merge_vertices()
    assert "raw_mesh" not in result["outputs"] and low.is_watertight and 1800 < len(low.vertices) < 2200


@pytest.mark.parametrize("cuts", [1, 2, 3])
def test_parts_are_closed_and_add_up(cuts):
    import partslib

    ball = trimesh.creation.icosphere(subdivisions=3)
    places, corner = np.asarray(ball.vertices, np.float64), np.asarray(ball.faces)
    middle = places[corner].mean(axis=1)
    labels = sum((middle[:, k] > 0.1 * k).astype(int) << k for k in range(cuts))
    made = partslib.cut(places, corner, labels)
    places = np.concatenate([places, made.extra]) if len(made.extra) else places
    total = 0.0
    for part in np.unique(labels):
        faces = np.concatenate([corner[labels == part], *made.caps[int(part)]])
        assert partslib.open_edges(faces) == 0
        total += partslib.volume(places, faces)
    assert total == pytest.approx(ball.volume, rel=1e-6)


def test_small_loose_bits_are_dropped():
    bridge = load("bridge")
    body, crumb = trimesh.creation.icosphere(subdivisions=4), trimesh.creation.box(extents=[.01] * 3)
    crumb.apply_translation([3, 0, 0])
    kept, removed = bridge.drop_small_parts(trimesh.util.concatenate([body, crumb]), 0.005)
    assert removed == 1 and len(kept.faces) == len(body.faces)


def test_an_island_cut_for_its_length_keeps_its_sharpness():
    """A piece cut off a long island used to be laid out again without a limit, which could squeeze half of it away."""
    unwrap = load("unwrap")
    t = np.linspace(0, 4 * np.pi, 60)
    path = np.stack([np.cos(t), 0.15 * t, np.sin(t)], axis=1)
    around = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    outward = path * [1, 0, 1]
    rings = path[:, None] + 0.12 * (np.cos(around)[None, :, None] * outward[:, None] + np.sin(around)[None, :, None] * np.array([0, 1.0, 0]))
    a = (np.arange(59)[:, None] * 8 + np.arange(8)).reshape(-1)
    b = (np.arange(59)[:, None] * 8 + (np.arange(8) + 1) % 8).reshape(-1)
    surface = unwrap.Surface(rings.reshape(-1, 3), np.concatenate([np.stack([a, b, a + 8], 1), np.stack([b, b + 8, a + 8], 1)]))
    islands = unwrap.Islands(surface, unwrap.starting_patches(surface, 40.0), 1.5)
    islands.join_all()
    layouts, how = islands.finish()
    assert how["too_long"] >= 1
    for vertex, faces, uv in layouts:
        flat, area = unwrap.reference_triangles(surface.v[vertex], faces)
        stats = unwrap.measure(flat, area, uv, faces)[1]
        assert stats["folded"] == 0 and stats["squeezed"] <= unwrap.SQUEEZED_ISLAND


def test_whiskers_that_hang_on_by_a_fold_stay():
    """Where a thin part is folded flat, four triangles meet at one edge, and it used to count as loose."""
    import meshlib

    body = trimesh.creation.icosphere(subdivisions=3)
    a, b = body.edges_unique[0]
    count = len(body.vertices)
    faces = np.concatenate([body.faces, [[a, b, count], [b, a, count]], [[count + 1, count + 2, count + 3]]])
    keep, removed = meshlib.keep_large_parts(faces, count + 4, 0.01)
    assert removed == 1 and keep[:-1].all() and not keep[-1]


def test_reducing_keeps_to_the_number_asked_for():
    import meshlib

    ball = trimesh.creation.icosphere(subdivisions=5)
    _, faces = meshlib.reduce_faces(np.asarray(ball.vertices), np.asarray(ball.faces), 2000)
    assert 1500 < len(faces) <= 2000 * meshlib.OVER


def test_triangles_seen_from_behind_are_turned_and_keep_their_own_normals():
    lowbake = load("lowbake")
    ball = trimesh.creation.icosphere(subdivisions=3)
    places, good = np.asarray(ball.vertices, np.float32), np.asarray(ball.faces, np.int64)
    bad = good.copy()
    patch = ball.triangles_center[:, 1] > 0.6
    bad[patch] = bad[patch][:, ::-1]
    uv = places[:, :2] * 0.5 + 0.5
    out, out_uv, faces, side, turned = lowbake.turn_outwards(places, uv, bad)
    assert turned == patch.sum() and len(np.unique(side)) == 1 and len(out) == len(places)
    assert np.allclose(out[faces].mean(axis=1), ball.triangles_center, atol=1e-6)
    normals = lowbake.smooth_normals(out, faces, side)
    assert ((normals * out).sum(axis=1) > 0.99).all()

    # A sheet seen from both sides stays as it is; where its two halves face opposite ways, each has its own normals.
    sheet = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
    halves = np.array([[0, 1, 2], [0, 3, 2]])
    out, _, faces, side, turned = lowbake.turn_outwards(sheet, sheet[:, :2], halves)
    normals = lowbake.smooth_normals(out, faces, side)
    assert turned == 0 and len(out) == 6
    assert np.allclose(normals[faces[0], 2], 1) and np.allclose(normals[faces[1], 2], -1)


def test_quads_read_from_obj_drop_repeats_and_keep_their_corners(tmp_path):
    retopo = load("retopo")
    obj = tmp_path / "quads.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 2 0 0\nv 2 1 0\n"
                   "f 1/1 2/2 3/3 4/4\nf -4 -1 -2 -3\nf 3 2 4 1\nf 2 5 6 3\nf 1 1 2\n")
    vertices, faces = retopo.read_polygons(obj)
    assert len(vertices) == 6 and faces[1] == [2, 5, 4, 3]
    kept, dropped = retopo.clean_polygons(faces)
    # The second face is the first one's neighbour; the third repeats the first from another corner; the last has
    # two corners only.
    assert kept == [[0, 1, 2, 3], [2, 5, 4, 3], [1, 4, 5, 2]] and dropped == 2


def test_quads_are_cut_along_their_shorter_diagonal():
    retopo = load("retopo")
    kite = np.array([[0, 0, 0], [1, -2, 0], [2, 0, 0], [1, 2, 0]], dtype=float)  # 0-2 is the shorter diagonal
    assert {tuple(sorted(t)) for t in retopo.triangulate(kite, [[0, 1, 2, 3]]).tolist()} == {(0, 1, 2), (0, 2, 3)}
    turned = kite[[1, 2, 3, 0]]  # now 1-3 is
    assert {tuple(sorted(t)) for t in retopo.triangulate(turned, [[0, 1, 2, 3]]).tolist()} == {(0, 1, 3), (1, 2, 3)}
    pentagon = np.vstack([kite, [[-1, 0, 0]]])
    assert len(retopo.triangulate(pentagon, [[0, 1, 2, 3, 4]])) == 3


def test_autoremesher_without_a_display_needs_xvfb(tmp_path, monkeypatch):
    retopo = load("retopo")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr(retopo.shutil, "which", lambda name: "/usr/bin/xvfb-run" if name == "xvfb-run" else None)
    command, env = retopo.autoremesher_command(tmp_path / "in.obj", tmp_path / "out.obj", tmp_path / "r.txt", 900)
    assert command[:2] == ["/usr/bin/xvfb-run", "-a"] and env["QT_QPA_PLATFORM"] == "xcb" and "900" in command
    monkeypatch.setattr(retopo.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="display"):
        retopo.autoremesher_command(tmp_path / "in.obj", tmp_path / "out.obj", tmp_path / "r.txt", 900)
    monkeypatch.setenv("DISPLAY", ":0")
    command, _ = retopo.autoremesher_command(tmp_path / "in.obj", tmp_path / "out.obj", tmp_path / "r.txt", 900)
    assert command[0] == str(retopo.AUTOREMESHER)


@pytest.mark.skipif(not (STAGES / "retopo" / "vendor" / "autoremesher" / "AppRun").is_file(), reason="AutoRemesher not set up")
@pytest.mark.skipif(not os.environ.get("DISPLAY") and not shutil.which("xvfb-run"), reason="no display")
def test_autoremesher_makes_quads_of_about_the_wanted_count(stage_of, tmp_path):
    (tmp_path / "job" / "bridge").mkdir(parents=True)
    trimesh.creation.icosphere(subdivisions=6, radius=0.5).export(tmp_path / "job" / "bridge" / "mesh.glb")
    retopo = load("retopo")
    stage = stage_of("retopo", {"enabled": True, "method": "autoremesher", "vertex_count": 1000}, {"bridge": {"outputs": {"mesh": "bridge/mesh.glb"}}})
    sys.argv = ["run.py", "--job", str(stage.job_dir)]
    retopo.main()
    result = json.loads((tmp_path / "job" / "retopo" / "result.json").read_text())
    vertices, quads = retopo.read_polygons(tmp_path / "job" / result["outputs"]["quad_mesh"])
    assert sum(len(q) == 4 for q in quads) > 0.9 * len(quads) and 400 < len(vertices) < 2500
    low = trimesh.load(tmp_path / "job" / result["outputs"]["mesh"], force="mesh")
    low.merge_vertices()
    assert low.is_watertight and result["metrics"]["faces_turned"] == 0


def load_by_parts():
    import importlib.util
    if "lato2_parts" not in sys.modules:
        spec = importlib.util.spec_from_file_location("lato2_parts", STAGES / "retopo" / "lato2_parts.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["lato2_parts"] = module
        spec.loader.exec_module(module)
    return sys.modules["lato2_parts"]


def test_part_budgets_allow_for_lato2_placing_more_than_asked():
    parts = load_by_parts()
    labels = np.arange(10)
    area = np.array([0.0255, 0.0248, 0.0056, 0.011, 0.7161, 0.1478, 0.0109, 0.0064, 0.0251, 0.0269])
    asked = parts.budgets(labels, area, 4700)
    # Small parts get the floor, the others share the rest by surface.
    assert asked[0] == parts.FEWEST and asked[2] == parts.FEWEST
    assert asked[4] > 3 * asked[5] > 3 * parts.FEWEST
    small = [k for k, n in asked.items() if n == parts.FEWEST]
    expected = parts.OVER_SMALL * parts.FEWEST * len(small) + parts.OVER_LARGE * sum(n for k, n in asked.items() if k not in small)
    assert abs(expected - 4700) < 50
    # One part never gets more than LATO.2 places in a whole model.
    assert parts.budgets(np.array([0]), np.array([1.0]), 20000)[0] == parts.MOST_PER_PART


def test_tiny_parts_join_their_nearest_neighbour():
    parts = load_by_parts()
    middle = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [5.0, 0, 0], [5.1, 0, 0], [0.21, 0, 0]])
    area = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.001])
    labels = np.array([0, 0, 0, 1, 1, 2])
    joined = parts.join_small(labels, middle, area)
    assert joined.tolist() == [0, 0, 0, 1, 1, 0]


def test_flat_closed_pieces_are_dropped_and_thin_ones_stay():
    retopo = load("retopo")
    body = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    temple = trimesh.creation.box(extents=(0.5, 0.01, 0.01))  # a sunglasses arm: thin, but it encloses something
    temple.apply_translation((2.0, 0, 0))
    # Two layers of the same square, wound against each other: closed, enclosing nothing.
    square = np.array([[0, 0, 0], [0.3, 0, 0], [0.3, 0, 0.3], [0, 0, 0.3]], dtype=float) + (0, -2.0, 0)
    flat = trimesh.Trimesh(square, [[0, 1, 2], [0, 2, 3], [2, 1, 0], [3, 2, 0]], process=False)
    mesh = trimesh.util.concatenate([body, temple, flat])
    kept, dropped = retopo.drop_flat_pieces(mesh)
    assert dropped >= 1  # trimesh may count the two layers as two pieces
    assert len(kept.faces) == len(body.faces) + len(temple.faces)


def test_part_by_part_asks_for_lato2_and_partllm():
    import tomllib
    manifest = tomllib.loads((STAGES / "retopo" / "stage.toml").read_text())
    method = next(s for s in manifest["settings"] if s["key"] == "method")
    assert "lato2_parts" in method["choices"]
    needed = {r["model"] for r in manifest["requires"] if r.get("when") == "method=lato2_parts"}
    assert needed == {"lato2", "partllm"}


def test_folds_the_model_has_too_count_as_thin_edges_not_faults():
    retopo = load("retopo")
    # Two faces sharing the edge x = 0, the second folded back over the first: normals +z and -z.
    folded = trimesh.Trimesh([[0, 0, 0], [0, 1, 0], [-1, 0.5, 0], [-1, 0.5, 0.001]], [[0, 1, 2], [1, 0, 3]], process=False)
    assert np.dot(*folded.face_normals) < -0.5
    sheet = trimesh.creation.box(extents=(2.0, 2.0, 0.002))  # a thin sheet: faces turned both ways at every place
    plain = trimesh.Trimesh([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], [[0, 1, 2], [0, 2, 3]], process=False)
    on_sheet = retopo.topology(folded, sheet)
    assert on_sheet["folded_edges"] == 0 and on_sheet["thin_edges"] == 1
    on_plain = retopo.topology(folded, plain)
    assert on_plain["folded_edges"] == 1 and on_plain["thin_edges"] == 0
    assert "thin_edges" not in retopo.topology(folded) and retopo.topology(folded)["folded_edges"] == 1
