"""A weapon in the hand: read from any GLB, its handle found, joined to the skin on a bone under the hand."""

import json
import struct
import sys

import numpy as np
import pytest
from conftest import STAGES

sys.path[:0] = [str(STAGES / "rig"), str(STAGES)]
import weapon  # noqa: E402
from riglib import Rig  # noqa: E402


def box(low, high):
    low, high = np.array(low, float), np.array(high, float)
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = [f for a, b, c, d in quads for f in ((a, b, c), (a, c, d))]
    return corners, np.array(faces)


def sword(path, along=1):
    """A sword lying along axis `along`: a narrow handle from 0 to 0.2, a wide blade from 0.2 to 1, in metres."""
    def placed(low, high):
        lo, hi = [-0.015, -0.015, -0.015], [0.015, 0.015, 0.015]
        lo[along], hi[along] = low, high
        return lo, hi
    handle = box(*placed(0.0, 0.2))
    lo, hi = placed(0.2, 1.0)
    lo, hi = [v * (3 if k != along else 1) for k, v in enumerate(lo)], [v * (3 if k != along else 1) for k, v in enumerate(hi)]
    lo[(along + 1) % 3], hi[(along + 1) % 3] = -0.005, 0.005  # the blade is flat
    blade = box(lo, hi)
    positions = np.concatenate([handle[0], blade[0]]).astype(np.float32)
    faces = np.concatenate([handle[1], blade[1] + 8]).astype(np.uint16).reshape(-1)
    blob = positions.tobytes() + faces.tobytes()
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "sword", "mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
           "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.8, 0.9, 1.0], "metallicFactor": 1.0, "roughnessFactor": 0.3}}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3",
                          "min": positions.min(0).tolist(), "max": positions.max(0).tolist()},
                         {"bufferView": 1, "componentType": 5123, "count": len(faces), "type": "SCALAR"}],
           "bufferViews": [{"buffer": 0, "byteLength": positions.nbytes}, {"buffer": 0, "byteOffset": positions.nbytes, "byteLength": faces.nbytes}],
           "buffers": [{"byteLength": len(blob)}]}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    blob += b"\0" * (-len(blob) % 4)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 28 + len(text) + len(blob)) + struct.pack("<I", len(text)) + b"JSON" + text
                     + struct.pack("<I", len(blob)) + b"BIN\0" + blob)


def test_the_handle_is_the_narrow_end(tmp_path):
    sword(tmp_path / "sword.glb", along=0)
    read = weapon.read_weapon(tmp_path / "sword.glb")
    grip, turn, length = weapon.grip_of(read["positions"])
    assert length == pytest.approx(1.0, abs=1e-3)
    assert 0.0 < grip[0] < 0.2  # on the handle
    assert (turn @ [1.0, 0, 0])[2] == pytest.approx(1.0, abs=1e-6)  # the blade points forward
    assert np.linalg.det(turn) == pytest.approx(1.0)


def test_reading_the_grip():
    assert weapon.read_grip("") is None
    grip = weapon.read_grip(json.dumps({"at": [0, 0.1, 0], "turn": [0, 0, 0, 2], "size": 0.5}))
    assert np.allclose(grip["turn"], [0, 0, 0, 1])
    for wrong in ('{"at": [0, 0], "turn": [0, 0, 0, 1], "size": 1}', '{"at": [0, 0, 0], "turn": [0, 0, 0, 1], "size": 0}', "[1]"):
        with pytest.raises(SystemExit):
            weapon.read_grip(wrong)
    q = weapon.quaternion_of(weapon.matrix_of(np.array([0.2, -0.3, 0.1, 0.9]) / np.linalg.norm([0.2, -0.3, 0.1, 0.9])))
    assert np.allclose(np.abs(q), np.abs(np.array([0.2, -0.3, 0.1, 0.9]) / np.linalg.norm([0.2, -0.3, 0.1, 0.9])))
