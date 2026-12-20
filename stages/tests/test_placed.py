"""Joints placed by hand: they go where they were put, nothing else moves, and the model keeps its shape at rest."""

import json
import sys

import numpy as np
import pytest
from conftest import STAGES

sys.path[:0] = [str(STAGES / "rig"), str(STAGES)]
placed = pytest.importorskip("placed")
from bakelib import write_glb  # noqa: E402
from glblib import accessor  # noqa: E402
from riglib import BONES, Rig, humanoid  # noqa: E402


def person(tmp_path, convention="mixamo"):
    """A cloud of triangles in the size of a person with arms out, rigged with the standard skeleton."""
    rng = np.random.default_rng(0)
    points = (rng.random((300, 3)) * [1.0, 1.8, 0.3] - [0.5, 0, 0.15]).astype(np.float32)
    points[:2] = [[-0.5, 0, -0.15], [0.5, 1.8, 0.15]]
    faces = np.arange(300, dtype=np.uint32)
    blob = points.tobytes() + faces.tobytes()
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 300, "type": "VEC3", "min": points.min(0).tolist(), "max": points.max(0).tolist()},
            {"bufferView": 1, "componentType": 5125, "count": 300, "type": "SCALAR"}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 3600}, {"buffer": 0, "byteOffset": 3600, "byteLength": 1200}],
        "buffers": [{"byteLength": len(blob)}],
    }
    write_glb(tmp_path / "bare.glb", doc, blob)
    assert placed.person(tmp_path / "bare.glb", tmp_path / "person.glb", convention)
    return Rig(tmp_path / "person.glb")


def at_rest(rig):
    """Each bone's matrix times its inverse bind matrix: all the same when the model stands as it was made."""
    skin = rig.doc["skins"][0]
    return rig.rest_world @ accessor(rig.doc, bytes(rig.blob), skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)


@pytest.mark.parametrize("convention", list(BONES))
def test_the_standard_skeleton_is_a_person(tmp_path, convention):
    rig = person(tmp_path, convention)
    assert rig.names == BONES[convention]
    assert humanoid(rig, convention)[0]
    left, right = rig.heads[20], rig.heads[21]
    assert left[0] == pytest.approx(0.4, abs=1e-3) and right[0] == pytest.approx(-0.4, abs=1e-3)


def test_only_the_moved_joint_moves(tmp_path):
    rig = person(tmp_path)
    before, elbow = rig.heads.copy(), np.array([0.31, 1.2, 0.02])
    placed.move(rig, {18: elbow})
    rig.save(tmp_path / "moved.glb", rig.weights)
    after = Rig(tmp_path / "moved.glb")
    before[18] = elbow
    np.testing.assert_allclose(after.heads, before, atol=1e-5)
    np.testing.assert_allclose(at_rest(after), np.broadcast_to(np.eye(4), (22, 4, 4)), atol=1e-5)


def test_weights_come_back_by_name(tmp_path):
    rig = person(tmp_path)
    rig.weights = np.random.default_rng(1).dirichlet(np.ones(4), 300) @ np.eye(22)[[0, 5, 9, 18]]
    rig.save(tmp_path / "skinned.glb", rig.weights)
    np.testing.assert_allclose(placed.weights_from(tmp_path / "skinned.glb", rig), rig.weights, atol=2e-2)


def test_reading_the_setting():
    assert placed.read("  ") is None
    given = placed.read(json.dumps({"skeleton": "ab", "at": {"3": [0, 1, 2]}}))
    assert given["skeleton"] == "ab" and given["at"][3].tolist() == [0, 1, 2]
    for wrong in ("{", "[]", '{"skeleton":"a","at":{"1":[0,1]}}', '{"skeleton":"a","at":{"1":[0,1,"x"]}}'):
        with pytest.raises(SystemExit):
            placed.read(wrong)


def test_a_bone_that_is_not_there(tmp_path):
    with pytest.raises(SystemExit, match="no bone 22"):
        placed.move(person(tmp_path), {22: np.zeros(3)})


def test_painted_weights_are_put_in_as_given(tmp_path):
    rig = person(tmp_path)
    assert placed.read_painted("") is None
    painted = placed.read_painted(json.dumps({"skeleton": "ab", "at": {"0": [[3, 0.25], [9, 0.75]], "5": [[18, 2]]}}))
    assert painted["at"][0] == [(3, 0.25), (9, 0.75)]
    assert placed.paint(tmp_path / "person.glb", painted) == 2
    after = Rig(tmp_path / "person.glb")
    assert after.weights[0, 3] == pytest.approx(0.25, abs=1e-3) and after.weights[0, 9] == pytest.approx(0.75, abs=1e-3)
    assert after.weights[5, 18] == pytest.approx(1.0, abs=1e-3)  # shares are made whole
    np.testing.assert_allclose(after.weights[1:5], rig.weights[1:5], atol=1e-3)  # the others are as they were
    with pytest.raises(SystemExit):
        placed.paint(tmp_path / "person.glb", {"skeleton": "ab", "at": {10**7: [(0, 1.0)]}})
    for wrong in ('{"at": {}}', '{"skeleton": "a", "at": {"1": [[0, -1]]}}', '{"skeleton": "a", "at": {"1": []}}'):
        with pytest.raises(SystemExit):
            placed.read_painted(wrong)
