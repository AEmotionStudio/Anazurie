"""Levels of detail and collision shapes in the export."""

import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from conftest import STAGES, box, load

run = load("export")
import collision  # noqa: E402
import levels  # noqa: E402

needs_meshoptimizer = pytest.mark.skipif(not levels.available(), reason="meshoptimizer not built (scripts/setup-bridge.sh)")
needs_hullyeah = pytest.mark.skipif(not collision.available(), reason="Hullyeah not set up (scripts/setup-hullyeah.sh)")


def write_sheet(path: Path) -> Path:
    """A bumpy sheet in two UV islands that meet along x = 0: the vertices there are doubled, one for each island."""
    from bakelib import Appender, write_glb

    side = np.linspace(-1, 1, 41)
    x, y = np.meshgrid(side, side)
    flat = np.stack([x.ravel(), y.ravel()], axis=1)
    rows, cols = x.shape
    places, uv, faces = [], [], []
    for island, keep in ((0, flat[:, 0] <= 1e-9), (1, flat[:, 0] >= -1e-9)):
        index = np.full(len(flat), -1)
        index[keep] = np.arange(keep.sum()) + sum(len(p) for p in places)
        p = flat[keep]
        places.append(np.column_stack([p, 0.08 * np.sin(4 * p[:, 0]) * np.cos(3 * p[:, 1])]))
        uv.append((p + 1) / 4 + [0.5 * island, 0])
        for r in range(rows - 1):
            for c in range(cols - 1):
                a, b, d, e = r * cols + c, r * cols + c + 1, (r + 1) * cols + c, (r + 1) * cols + c + 1
                if keep[[a, b, d, e]].all():
                    faces += [(index[a], index[b], index[e]), (index[a], index[e], index[d])]
    positions = np.concatenate(places).astype(np.float32)
    normals = np.tile(np.array([0, 0, 1], np.float32), (len(positions), 1))
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "sheet", "mesh": 0}],
           "accessors": [], "bufferViews": [], "buffers": [{"byteLength": 0}]}
    add = Appender(doc, b"")

    def stored(values, component, kind, **more):
        doc["accessors"].append({"bufferView": add.view(values.tobytes()), "componentType": component, "count": len(values), "type": kind, **more})
        return len(doc["accessors"]) - 1

    doc["meshes"] = [{"primitives": [{"attributes": {
        "POSITION": stored(positions, 5126, "VEC3", min=positions.min(0).tolist(), max=positions.max(0).tolist()),
        "NORMAL": stored(normals, 5126, "VEC3"), "TEXCOORD_0": stored(np.concatenate(uv).astype(np.float32), 5126, "VEC2")},
        "indices": stored(np.array(faces, np.uint32).reshape(-1), 5125, "SCALAR"), "material": 0}]}]
    doc["materials"] = [{"name": "plain", "pbrMetallicRoughness": {"baseColorFactor": [.5, .5, .5, 1]}}]
    write_glb(path, doc, add.blob())
    return path


def glb_json(data: bytes) -> dict:
    return json.loads(data[20:20 + struct.unpack("<I", data[12:16])[0]])


@needs_meshoptimizer
def test_a_level_keeps_the_models_own_vertices_and_its_texture_seam(tmp_path):
    sheet = run.Character(write_sheet(tmp_path / "sheet.glb"))
    planned = levels.plan(sheet, 2)
    made = np.array([entry["faces"] for _, _, entry in planned])
    assert (np.abs(made / (len(sheet.faces) / np.array([2, 4])) - 1) < 0.01).all()  # half, then a quarter
    for lighter in levels.copies(sheet, planned):
        _, original = np.unique(np.concatenate([sheet.positions, lighter.positions]), axis=0, return_inverse=True)
        assert set(original[len(sheet.positions):]) <= set(original[:len(sheet.positions)])  # no vertex is new
        island = lighter.uv[:, 0] >= 0.5 - 1e-9
        assert (island[lighter.faces].all(axis=1) | ~island[lighter.faces].any(axis=1)).all()  # no triangle spans both islands
        assert np.allclose(lighter.positions[:, :2].min(axis=0), [-1, -1]) and np.allclose(lighter.positions[:, :2].max(axis=0), [1, 1])


@needs_meshoptimizer
def test_a_skinned_level_moves_with_the_same_skeleton(figure):
    character = run.Character(figure)
    for lighter in levels.copies(character, levels.plan(character, 1)):
        assert lighter.bones == character.bones and np.allclose(lighter.weights.sum(axis=1), 1.0)


@needs_meshoptimizer
def test_the_glb_holds_its_levels_as_msft_lod(tmp_path):
    source = write_sheet(tmp_path / "sheet.glb")
    planned = levels.plan(run.Character(source), 2)
    out = tmp_path / "out.glb"
    run.resized_glb(source, out, 2.0, np.array([0.0, 1.0, 0.0]), levels=[(used, faces) for used, faces, _ in planned])
    doc = glb_json(out.read_bytes())
    lod = doc["nodes"][0]["extensions"]["MSFT_lod"]["ids"]
    assert [doc["nodes"][k]["name"] for k in lod] == ["sheet_LOD1", "sheet_LOD2"] and "MSFT_lod" in doc["extensionsUsed"]
    assert doc["scenes"][0]["nodes"] == [0]  # a viewer that does not know the extension shows the model alone
    for k in lod:
        position = doc["accessors"][doc["meshes"][doc["nodes"][k]["mesh"]]["primitives"][0]["attributes"]["POSITION"]]
        assert np.allclose(position["min"][:2], [-2, 0]) and np.allclose(position["max"][:2], [2, 4])  # resized like the model


@needs_meshoptimizer
def test_the_fbx_has_a_lod_group_for_unreal_and_lod_names_for_unity(tmp_path):
    character = run.Character(write_sheet(tmp_path / "sheet.glb"))
    lighter = levels.copies(character, levels.plan(character, 2))
    hull = box(np.zeros(3), np.ones(3), 0.1)
    run.fbx_file(character, tmp_path / "unreal.fbx", {}, lighter, [hull])
    unreal = (tmp_path / "unreal.fbx").read_bytes()
    assert b"LodGroup" in unreal and b"model_LOD2\x00\x01Model" in unreal and b"UCX_model_LOD0_01\x00\x01Model" in unreal
    run.fbx_file(character, tmp_path / "unity.fbx", {}, lighter, group=False)
    unity = (tmp_path / "unity.fbx").read_bytes()
    assert b"LodGroup" not in unity and b"model_LOD0\x00\x01Model" in unity and b"model_LOD1\x00\x01Model" in unity
    run.fbx_file(character, tmp_path / "plain.fbx", {})
    assert b"LOD" not in (tmp_path / "plain.fbx").read_bytes()


def test_godot_gets_its_collision_shapes_as_convcolonly_nodes(stage_of, tmp_path):
    source = write_sheet(tmp_path / "sheet.glb")
    stage = stage_of("export", {}, {})
    target = stage.out_dir / "godot.zip"
    run.package(stage, "godot", source, "detailed", target, 1.7, run.Extras(shapes=[box(np.zeros(3), np.ones(3), 0.1)] * 2))
    with zipfile.ZipFile(target) as archive:
        doc = glb_json(archive.read("character.glb"))
        note = archive.read("README.txt").decode()
    named = [doc["nodes"][k]["name"] for k in doc["scenes"][0]["nodes"]]
    assert "collision_01-convcolonly" in named and "collision_02-convcolonly" in named
    assert "StaticBody3D" in note


def test_a_model_with_a_skeleton_gets_no_collision_shapes(stage_of, figure):
    stage = stage_of("export", {"lods": 0, "collision": "hulls", "hulls": 8}, {})
    extras, info = run.extras_for(stage, figure, "rigged")
    assert extras.shapes == [] and "skeleton" in info["collision"]["skipped"]


@needs_hullyeah
def test_hulls_are_made_part_by_part(tmp_path):
    import trimesh

    post = trimesh.creation.box((0.2, 1.0, 0.2))
    post.apply_translation((0, 0.5, 0))
    beam = trimesh.creation.box((1.0, 0.2, 0.2))
    beam.apply_translation((0.6, 1.1, 0))
    whole = trimesh.util.concatenate([post, beam])
    character = type("Model", (), {"positions": np.asarray(whole.vertices), "faces": np.asarray(whole.faces)})()
    # The parts file as the parts stage writes it: one node a part.
    scene = trimesh.Scene()
    for name, piece in (("part_01_Post", post), ("part_02_Beam", beam)):
        scene.add_geometry(piece, node_name=name, geom_name=name)
    parts = tmp_path / "parts.glb"
    parts.write_bytes(scene.export(file_type="glb"))
    pieces = collision.pieces_of(character, parts)
    assert sorted(name for name, _, _ in pieces) == ["part_01_Post", "part_02_Beam"]
    shapes, info = collision.hulls(pieces, 4)
    assert info["parts"] == 2 and 2 <= len(shapes) <= 4
    low, high = whole.bounds
    for points, faces in shapes:
        assert (points >= low - 1e-3).all() and (points <= high + 1e-3).all()
        assert trimesh.Trimesh(points, faces).is_convex
