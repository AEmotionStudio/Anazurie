"""Clips from the Mesh2Motion library: read into the stage's own form of motion, named, and closed into loops."""

import json
import struct
import sys

import numpy as np
import pytest
from conftest import STAGES, load

sys.path[:0] = [str(STAGES / "animate"), str(STAGES)]
library = pytest.importorskip("library")
run = load("animate")

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
PLACES = np.array([[0, .51, 0], [.07, .48, 0], [-.07, .48, 0], [0, .56, 0], [.09, .25, 0], [-.09, .25, 0], [0, .63, 0], [.1, .06, 0],
                   [-.1, .06, 0], [0, .71, 0], [.12, .01, .05], [-.12, .01, .05], [0, .79, 0], [.04, .78, 0], [-.04, .78, 0], [0, .84, 0],
                   [.1, .73, 0], [-.1, .73, 0], [.17, .73, 0], [-.17, .73, 0], [.26, .73, 0], [-.26, .73, 0]]) * 1.8


def glb(path, frames=24):
    """A person skeleton with Unreal's names, under a root node, whose left thigh swings forward and back."""
    nodes = [{"name": "root", "children": [1]}]
    for j, name in enumerate(library.JOINTS):
        here = PLACES[j] - (PLACES[PARENTS[j]] if PARENTS[j] >= 0 else 0)
        nodes.append({"name": name, "translation": here.tolist(), "children": [k + 1 for k, p in enumerate(PARENTS) if p == j]})
    times = (np.arange(frames) / 24).astype(np.float32)
    angle = np.sin(np.arange(frames) / frames * 2 * np.pi) * 0.6
    turns = np.stack([np.sin(angle / 2), 0 * angle, 0 * angle, np.cos(angle / 2)], 1).astype(np.float32)
    blob = times.tobytes() + turns.tobytes()
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [n for n in nodes],
           "animations": [{"name": "Swing", "samplers": [{"input": 0, "output": 1}], "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}]}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": frames, "type": "SCALAR", "min": [0], "max": [float(times[-1])]},
                         {"bufferView": 1, "componentType": 5126, "count": frames, "type": "VEC4"}],
           "bufferViews": [{"buffer": 0, "byteLength": 4 * frames}, {"buffer": 0, "byteOffset": 4 * frames, "byteLength": 16 * frames}],
           "buffers": [{"byteLength": len(blob)}]}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 28 + len(text) + len(blob)) + struct.pack("<I", len(text)) + b"JSON" + text
                     + struct.pack("<I", len(blob)) + b"BIN\0" + blob)
    return angle


def test_a_clip_becomes_motion_the_stage_reads(tmp_path):
    angle = glb(tmp_path / "swing.glb")
    motion = library.motion(tmp_path / "swing.glb")
    np.savez(tmp_path / "clip.npz", **motion)
    body, turns, _, check = run.read_clip(tmp_path / "clip.npz")
    assert check < 1e-6
    np.testing.assert_allclose(body.joints[0], 0, atol=1e-9)
    assert motion["at"][0, [10, 11], 1].min() == pytest.approx(0, abs=1e-6)  # at rest the toes stand on the floor
    assert len(turns) == round(23 / 24 * 30) + 1
    # The left knee swings forward and back as the thigh turns about x.
    knee = motion["at"][:, 4]
    assert knee[:, 2].max() > 0.2 and knee[:, 2].min() < -0.2
    assert np.abs(angle).max() == pytest.approx(0.6, abs=0.01)


def test_loops_end_where_they_began():
    turns = np.tile(np.eye(3), (10, 22, 1, 1))
    turns[:, 1] = [run.about_upright(np.array([a]))[0] for a in np.linspace(0, 0.9, 10)]
    root = np.zeros((10, 3))
    closed, _ = library.round_trip(turns, root)
    assert len(closed) == 11 and np.allclose(closed[-1], closed[0])
    same, _ = library.round_trip(closed, np.zeros((11, 3)))
    assert len(same) == 11


def test_names_from_the_catalogue(tmp_path):
    manifest = {"rigs": {"human": {"animations": [
        {"name": "Rest Pose", "file": "human/animations/rest-pose.glb", "tags": [], "loop": False, "root_motion": False, "duration": 1},
        {"name": "Walk", "file": "human/animations/walk.glb", "tags": ["locomotion", "quaternius"], "loop": True, "root_motion": False, "duration": 1.6}]}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    clips = library.catalogue(tmp_path)
    assert [c["name"] for c in clips] == ["Walk"] and clips[0]["tags"] == ["locomotion"]
    picked = library.picked(["walk", "Walk"], {"walk"}, tmp_path)
    assert [c["as"] for c in picked] == ["Walk 2"] and picked[0]["path"] == tmp_path / "clips" / "walk.npz"
    with pytest.raises(SystemExit, match="no clip called Fly"):
        library.picked(["Fly"], set(), tmp_path)
    with pytest.raises(SystemExit, match="not set up"):
        library.picked(["Walk"], set(), tmp_path / "nothing")
    assert library.wanted(" Walk ;; Jog;") == ["Walk", "Jog"]
