"""Secondary motion: loose bones swing after the body."""

import numpy as np
from conftest import FIGURE, load, write_figure
from riglib import Rig

load("animate")
import springs  # noqa: E402

TAIL = [("Tail1", "Hips", (0, .50, -.05), (0, .40, -.20)), ("Tail2", "Tail1", (0, .40, -.20), (0, .25, -.33)),
        ("Tail3", "Tail2", (0, .25, -.33), (0, .06, -.42))]
FRAMES = 61  # two seconds, the last frame the first again


def rig_with_tail(tmp_path):
    return Rig(write_figure(tmp_path / "tailed.glb", FIGURE + TAIL))


def clip(rig, hips):
    """Every bone of the figure keeps its pose but the hips move to these places; the tail is left to the springs."""
    tracks = {k: np.tile([0.0, 0.0, 0.0, 1.0], (len(hips), 1)) for k, name in enumerate(rig.names) if not name.startswith("Tail")}
    return {"frames": len(hips), "tracks": tracks, "place": {rig.names.index("Hips"): np.asarray(hips, float)}}


def tail_end(rig, made):
    """Where the end of the tail is in each frame."""
    tip = rig.names.index("Tail3")
    local = np.linalg.inv(rig.rest_world[tip]) @ [*springs._reach(rig, tip), 1.0]
    return np.einsum("fij,j->fi", springs._posed(rig, made)[:, tip], local)[:, :3]


def test_the_tail_swings_and_the_rest_of_the_body_is_left_alone(tmp_path):
    rig = rig_with_tail(tmp_path)
    made = clip(rig, [(0.0, .5, 0.0)] * FRAMES)
    assert [rig.names[k] for k in springs.loose_bones(rig, [made])] == ["Tail1", "Tail2", "Tail3"]
    # Standing still, nothing swings and no track is added.
    before = set(made["tracks"])
    assert springs.swing(rig, made, springs.loose_bones(rig, [made]), looped=True) == {"swung": 0.0, "seam": 0.0}
    assert set(made["tracks"]) == before


def test_a_loop_swings_back_into_its_start(tmp_path):
    rig = rig_with_tail(tmp_path)
    side = 0.08 * np.sin(2 * np.pi * np.arange(FRAMES) / (FRAMES - 1))
    made = clip(rig, np.stack([side, np.full(FRAMES, .5), np.zeros(FRAMES)], axis=1))
    loose = springs.loose_bones(rig, [made])
    measured = springs.swing(rig, made, loose, looped=True)
    assert measured["swung"] > 0.004 and measured["seam"] < 0.002
    assert all(rig.names.index(name) in made["tracks"] for name in ("Tail1", "Tail2", "Tail3"))
    first, last = (np.array([made["tracks"][k][i] for k in loose]) for i in (0, -1))
    assert np.abs(np.abs((first * last).sum(axis=1)) - 1.0).max() < 1e-4  # the loop's end is its start


def test_the_tail_stays_above_the_floor(tmp_path):
    rig = rig_with_tail(tmp_path)
    drop = np.r_[np.linspace(0.0, 0.12, 20), np.full(FRAMES - 20, 0.12)]
    made = clip(rig, np.stack([np.zeros(FRAMES), .5 - drop, np.zeros(FRAMES)], axis=1))
    floor = float(rig.positions[:, 1].min())
    springs.swing(rig, made, springs.loose_bones(rig, [made]), looped=False)
    assert tail_end(rig, made)[:, 1].min() >= floor - 1e-6


def test_fingers_toes_and_bodies_without_limbs_do_not_swing(tmp_path):
    rig = rig_with_tail(tmp_path)
    made = clip(rig, [(0.0, .5, 0.0)] * 3)
    for name in ("LeftHand", "LeftFoot", "LeftToeBase"):
        del made["tracks"][rig.names.index(name)]
    assert [rig.names[k] for k in springs.loose_bones(rig, [made])] == ["Tail1", "Tail2", "Tail3"]
    assert springs.loose_bones(rig, [made], limbless=True) == []


def test_the_shapes_as_written_follow_the_swung_tail(tmp_path):
    rig = rig_with_tail(tmp_path)
    weights = rig.weights / rig.weights.sum(axis=1, keepdims=True)
    still = clip(rig, [(0.0, .5, 0.0)] * 3)
    assert np.allclose(springs.shapes(rig, still, weights)[0], rig.positions, atol=1e-5)
    side = 0.08 * np.sin(2 * np.pi * np.arange(FRAMES) / (FRAMES - 1))
    made = clip(rig, np.stack([side, np.full(FRAMES, .5), np.zeros(FRAMES)], axis=1))
    springs.swing(rig, made, springs.loose_bones(rig, [made]), looped=True)
    tail = rig.weights[:, rig.names.index("Tail3")] > 0.5
    shapes = springs.shapes(rig, made, weights)
    # the tail's tip in the shapes is where the swung bone has it
    tip = rig.names.index("Tail3")
    posed = springs._posed(rig, made)
    moved = posed[:, tip] @ np.linalg.inv(rig.rest_world[tip])
    for f in (0, FRAMES // 3, FRAMES - 1):
        expected = (moved[f] @ np.c_[rig.positions[tail], np.ones(tail.sum())].T).T[:, :3]
        assert np.allclose(shapes[f][tail], expected, atol=1e-5)
