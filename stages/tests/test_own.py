"""Animations of the user's own: a person's skeleton told by its bone names, an animal's by its shape, both turned to
face +Z, and loops told by their ends."""

import json
import struct
import sys

import numpy as np
from conftest import STAGES
from test_beasts import dog
from test_library import PARENTS, PLACES

sys.path[:0] = [str(STAGES / "animate"), str(STAGES)]
import own  # noqa: E402
from riglib import BONES  # noqa: E402


def write(path, names, parents, places, moving, name="mixamo.com", frames=25, loop=True):
    """A GLB of a skeleton under an empty top node; node `moving` turns about x and, with `loop`, comes back."""
    nodes = [{"name": "Armature", "children": [k + 1 for k, p in enumerate(parents) if p < 0]}]
    for j, bone in enumerate(names):
        here = np.asarray(places[j]) - (places[parents[j]] if parents[j] >= 0 else 0)
        nodes.append({"name": bone, "translation": here.tolist(), "children": [k + 1 for k, p in enumerate(parents) if p == j]})
    times = (np.arange(frames) / 24).astype(np.float32)
    share = np.arange(frames) / (frames - 1)
    angle = np.sin(share * 2 * np.pi) * 0.6 if loop else share * 0.6
    turns = np.stack([np.sin(angle / 2), 0 * angle, 0 * angle, np.cos(angle / 2)], 1).astype(np.float32)
    blob = times.tobytes() + turns.tobytes()
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes,
           "animations": [{"name": name, "samplers": [{"input": 0, "output": 1}], "channels": [{"sampler": 0, "target": {"node": moving + 1, "path": "rotation"}}]}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": frames, "type": "SCALAR", "min": [0], "max": [float(times[-1])]},
                         {"bufferView": 1, "componentType": 5126, "count": frames, "type": "VEC4"}],
           "bufferViews": [{"buffer": 0, "byteLength": 4 * frames}, {"buffer": 0, "byteOffset": 4 * frames, "byteLength": 16 * frames}],
           "buffers": [{"byteLength": len(blob)}]}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 28 + len(text) + len(blob)) + struct.pack("<I", len(text)) + b"JSON" + text
                     + struct.pack("<I", len(blob)) + b"BIN\0" + blob)


def test_a_person_facing_away_with_prefixed_names(tmp_path):
    away = PLACES * [-1, 1, -1]  # turned round: faces -Z
    write(tmp_path / "Hero Walk.glb", [f"mixamorig:{n}" for n in BONES["mixamo"]], PARENTS, away, moving=1)
    found, why = own.clips_in(tmp_path / "Hero Walk.glb")
    assert why is None and len(found) == 1
    title, motion, kind = found[0]
    assert (title, kind) == ("Hero Walk", "person")  # "mixamo.com" says nothing, so the file's name is used
    assert motion["rest"][1, 0] > 0 > motion["rest"][2, 0]  # turned round: the left thigh on +x
    assert np.allclose(motion["rest"][0], 0) and motion["sole"] < 0
    assert abs(motion["at"][0, :, 1].min()) < 1e-6  # the floor under the lowest joint
    entries, doubts = own.picked(tmp_path, ["Hero Walk.glb", "gone.glb"], {"hero walk"}, tmp_path / "out")
    assert entries[0]["as"] == "Hero Walk 2" and entries[0]["loop"] is True and entries[0]["kind"] == "person"
    assert len(doubts) == 1 and "gone.glb" in doubts[0]


def test_a_four_legged_animal_by_its_shape(tmp_path):
    names, parents, heads = dog()
    write(tmp_path / "dog.glb", names, parents, heads * [1, 1, -1], moving=1, name="Armature|Trot", loop=False)  # faces -Z
    (title, motion, kind), = own.clips_in(tmp_path / "dog.glb")[0]
    assert (title, kind) == ("Trot", "animal")
    head = list(motion["names"]).index("head")
    assert motion["rest"][head, 2] > motion["rest"][0, 2]  # turned to face +Z
    assert not own.loops(motion)


def test_a_lion_with_a_persons_names_is_an_animal(tmp_path):
    lying = PLACES[:, [0, 2, 1]] * [1, 1, 1] + [0, 0.3, 0]  # the body along z instead of up
    write(tmp_path / "lion.glb", BONES["mixamo"], PARENTS, lying, moving=1)
    found, why = own.clips_in(tmp_path / "lion.glb")
    assert not found or found[0][2] != "person"


def test_an_animal_of_any_build_faces_its_head():
    import own

    # A snake lying along x, its head at +x and named; and a bird standing, its wings higher than its head.
    count = 12
    parents = [-1, *range(count - 1)]
    line = np.stack([np.linspace(-1, 1, count), np.full(count, 0.05), np.zeros(count)], axis=1)
    names = [f"spine{k}" for k in range(count - 1)] + ["head"]
    towards = own.heading(parents, line, names)
    assert towards[0] > 0.9 * np.linalg.norm(towards)
    flipped = own.heading(parents, line[::-1].copy(), names)  # the same names on a snake lying the other way
    assert flipped[0] < -0.9 * np.linalg.norm(flipped)
    # hips 0, chest 1 above it and ahead, head 2; wings from the chest, higher than the head; tail 5 behind; legs 6, 7.
    parents = [-1, 0, 1, 1, 1, 0, 0, 0]
    heads = np.array([[0, .5, 0], [0, .6, .2], [0, .7, .4], [.8, .9, .1], [-.8, .9, .1], [0, .55, -.5], [.1, 0, 0], [-.1, 0, 0]], float)
    towards = own.heading(parents, heads, [""] * 8)
    assert towards[2] > 0.9 * np.linalg.norm(towards)
