"""The face stage's own parts, which need no models: more vertices, the lip cut and the mouth's pocket, and face shapes
(morph targets) written into the GLB and carried by the export into GLB and FBX."""

import sys
from collections import Counter

import numpy as np
import pytest
import trimesh
from conftest import STAGES, load

sys.path.insert(0, str(STAGES / "face"))
import meshcut  # noqa: E402

face = load("face")
export = load("export")
NAMES = ["eyeBlinkLeft", "eyeBlinkRight", "jawOpen"]


def edge_uses(faces: np.ndarray, weld: np.ndarray) -> Counter:
    """How many triangles use each edge, edges matched by place."""
    a, b = weld[faces], weld[np.roll(faces, -1, axis=1)]
    return Counter(zip(np.minimum(a, b).ravel().tolist(), np.maximum(a, b).ravel().tolist()))


def test_more_vertices_keep_the_surface_closed():
    ball = trimesh.creation.icosphere(subdivisions=2)
    pos, faces = np.asarray(ball.vertices), np.asarray(ball.faces)
    marked = pos[faces].mean(axis=1)[:, 2] > 0.6
    new_pos, new_faces, (lifted,) = meshcut.refine(pos, faces, marked, [pos[:, 2:]])
    assert len(new_faces) > len(faces) + 3 * marked.sum()
    assert np.array_equal(new_pos[:len(pos)], pos)  # old vertices keep their numbers and places
    assert set(edge_uses(new_faces, meshcut.welded(new_pos)).values()) == {2}  # no cracks
    assert np.allclose(lifted[:, 0], new_pos[:, 2])  # what each vertex carries is shared out with it
    assert trimesh.Trimesh(new_pos, new_faces, process=False).is_winding_consistent


def grid(n: int = 12):
    ys, xs = np.mgrid[0:n, 0:n] / (n - 1)
    pos = np.stack([xs.ravel(), ys.ravel(), np.zeros(n * n)], axis=1)
    k = np.arange(n * n).reshape(n, n)
    a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel()
    return pos, np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])


def test_the_lips_come_apart_and_the_pocket_closes_the_gap():
    pos, faces = grid()
    xs, ys = np.array([0.2, 0.5, 0.8]), np.array([0.53, 0.5, 0.53])
    new_pos, new_faces, _, side, pairs, ends = meshcut.cut(pos, faces, [], pos[:, :2], xs, ys, np.ones(len(pos), bool))
    assert len(pairs) >= 5 and len(ends) == 2
    for upper, lower in pairs:
        assert upper != lower and np.allclose(new_pos[upper], new_pos[lower])
        assert side[upper] == -1 and side[lower] == 1
    together = [f for f in new_faces if {*f} & {u for u, _ in pairs} and {*f} & {l for _, l in pairs}]
    assert not together  # no triangle holds both lips
    border = sum(1 for uses in edge_uses(faces, np.arange(len(pos))).values() if uses == 1)
    opened = sum(1 for uses in edge_uses(new_faces, np.arange(len(new_pos))).values() if uses == 1)
    assert opened == border + 2 * (len(pairs) + 1)  # a slit, its two lips each as long as the cut

    points, tris, chain = meshcut.mouth_pocket(new_pos, pairs, ends, 0.1, np.array([0.0, 0.0, -1.0]))
    assert len(points) == len(chain) and (points[:, 2] < 0).all()
    every = np.concatenate([new_pos, points])
    closed = edge_uses(np.concatenate([new_faces, tris]), np.arange(len(every)))
    assert sum(1 for uses in closed.values() if uses == 1) == border  # only the grid's own rim is left open


def with_a_clip(path, tmp_path):
    """The test figure with a one-second clip that nods the head."""
    from bakelib import Appender, write_glb
    from glblib import read_glb

    doc, blob = read_glb(path)
    add = Appender(doc, blob)
    head = next(i for i, node in enumerate(doc["nodes"]) if node.get("name") == "Head")
    times = np.arange(31, dtype=np.float32) / 30
    turn = np.stack([np.sin(times * 0.3), np.zeros(31), np.zeros(31), np.cos(times * 0.3)], axis=1).astype(np.float32)
    doc["accessors"] += [{"bufferView": add.view(times.tobytes()), "componentType": 5126, "count": 31, "type": "SCALAR", "min": [0.0], "max": [1.0]},
                         {"bufferView": add.view(turn.tobytes()), "componentType": 5126, "count": 31, "type": "VEC4"}]
    n = len(doc["accessors"])
    doc["animations"] = [{"name": "Idle", "samplers": [{"input": n - 2, "output": n - 1, "interpolation": "LINEAR"}],
                          "channels": [{"sampler": 0, "target": {"node": head, "path": "rotation"}}]}]
    out = tmp_path / "nodding.glb"
    write_glb(out, doc, add.blob())
    return out


@pytest.fixture
def faced(figure, tmp_path):
    """The figure written by the face stage with three shapes: the head moves forward on jawOpen, and a blink in its clip."""
    model = face.Model(with_a_clip(figure, tmp_path))
    head = model.pos[:, 1] > 0.86
    targets = {name: np.zeros_like(model.pos, dtype=np.float32) for name in NAMES}
    targets["jawOpen"][head] = [0.0, -0.01, 0.02]
    targets["eyeBlinkLeft"][head & (model.pos[:, 0] > 0)] = [0.0, -0.005, 0.0]
    weights = np.zeros((31, 3), np.float32)
    weights[10:20, 0] = 1.0
    out = tmp_path / "faced.glb"
    face.write(model, out, targets, {0: weights}, face.normal_deltas(model.pos, model.faces, targets))
    return out, targets, weights


def test_face_shapes_are_stored_sparse_and_read_back(faced):
    from glblib import read_glb

    out, targets, weights = faced
    doc, _ = read_glb(out)
    prim = doc["meshes"][0]["primitives"][0]
    assert doc["meshes"][0]["extras"]["targetNames"] == NAMES and doc["meshes"][0]["weights"] == [0.0] * 3
    moving = doc["accessors"][prim["targets"][2]["POSITION"]]
    assert "sparse" in moving and "bufferView" not in moving and moving["sparse"]["count"] == int(np.any(targets["jawOpen"], axis=1).sum())
    assert "sparse" not in doc["accessors"][prim["targets"][1]["POSITION"]]  # a shape that moves nothing stores nothing
    character = export.Character(out)
    for name in NAMES:
        assert np.allclose(character.morphs[name], targets[name], atol=1e-7)
    assert np.abs(character.morph_normals["jawOpen"]).max() > 0  # the head's sides turn as it is pushed out of shape
    assert set(character.clips[0]["morphs"]) == {"eyeBlinkLeft"}
    assert np.allclose(character.clips[0]["morphs"]["eyeBlinkLeft"], weights[:, 0], atol=1e-6)


def test_the_export_resizes_the_shapes_and_gives_them_to_lighter_copies(faced, tmp_path):
    from glblib import accessor, read_glb

    out, targets, _ = faced
    character = export.Character(out)
    used = np.arange(0, len(character.positions), 2)
    keep = np.isin(character.faces, used).all(axis=1)
    renumber = np.full(len(character.positions), -1)
    renumber[used] = np.arange(len(used))
    big = tmp_path / "big.glb"
    export.resized_glb(out, big, 2.0, np.array([0.0, 0.5, 0.0]), levels=[(used, renumber[character.faces[keep]])])
    assert np.allclose(export.Character(big).morphs["jawOpen"], 2.0 * targets["jawOpen"], atol=1e-6)
    doc, blob = read_glb(big)
    lighter = doc["meshes"][1]
    assert lighter["extras"]["targetNames"] == NAMES and len(lighter["primitives"][0]["targets"]) == 3
    assert np.allclose(accessor(doc, blob, lighter["primitives"][0]["targets"][2]["POSITION"]), 2.0 * targets["jawOpen"][used], atol=1e-6)
    lod = next(i for i, node in enumerate(doc["nodes"]) if node.get("mesh") == 1)
    assert any(c["target"] == {"node": lod, "path": "weights"} for c in doc["animations"][0]["channels"])


def test_fbx_gets_blend_shapes_and_their_curves(faced, tmp_path):
    out, _, _ = faced
    target = tmp_path / "faced.fbx"
    info = export.export_fbx(out, target, 1.7)
    data = target.read_bytes()
    assert info["face_shapes"] == 3
    assert data.count(b"\x00\x01SubDeformerS\x11\x00\x00\x00BlendShapeChannel") == 3
    assert data.count(b"\x00\x01GeometryS\x05\x00\x00\x00Shape") == 3
    assert b"BlendShape" in data and b"d|DeformPercent" in data
    assert data.count(b"\x07Normals") >= 3  # the mesh's own, and the shapes that turn normals
