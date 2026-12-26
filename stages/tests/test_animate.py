"""Putting a clip on a skeleton."""

import numpy as np
import pytest
from conftest import FIGURE, load, write_figure
from riglib import Rig
from scipy.spatial.transform import Rotation

import creature
import joins

run = load("animate")
FRAMES = 90


def about_x(angle):
    return Rotation.from_rotvec(np.multiply.outer(angle, [1.0, 0.0, 0.0])).as_matrix()


def person():
    """The standard body, 1.7 m, arms straight out, in SMPL-H's order of joints."""
    at = np.zeros((22, 3))
    middle = {0: .95, 3: 1.07, 6: 1.2, 9: 1.28, 12: 1.45, 15: 1.55}
    for joint, height in middle.items():
        at[joint, 1] = height
    for left, place in {1: (.07, .88, 0), 4: (.1, .5, 0), 7: (.09, .09, 0), 10: (.1, .03, .12), 13: (.08, 1.38, 0), 16: (.18, 1.4, 0), 18: (.44, 1.4, 0), 20: (.69, 1.4, 0)}.items():
        at[left], at[left + 1] = place, (-place[0], *place[1:])
    return run.Body(at, 0.0)


def clip(arms=80.0, stride=0.4):
    """Walking: legs and arms swing once a second. ``arms``: how far they hang down, in degrees."""
    body = person()
    turns = np.tile(np.eye(3), (FRAMES, 22, 1, 1))
    phase = 2 * np.pi * np.arange(FRAMES) / run.FPS
    for side, joint in ((1, 1), (-1, 2)):
        swing = side * stride * np.sin(phase)
        turns[:, joint] = about_x(-swing)
        turns[:, joint + 3] = about_x(0.3 * (1 - np.cos(phase + (side < 0) * np.pi)))
        turns[:, joint + 15] = Rotation.from_euler("z", -side * np.radians(arms)).as_matrix()
    root = np.zeros((FRAMES, 3))
    root[:, 1], root[:, 2] = 0.95, np.arange(FRAMES) / run.FPS
    return body, turns, root


def fitted(path, **how):
    rig = Rig(path)
    body, turns, root = clip(**how)
    return run.Fit(rig, "mixamo", body, rig.weights), turns, root


def test_a_walk_loops_without_a_gap_and_the_feet_hold(figure):
    fit, turns, root = fitted(figure)
    first, last = run.steady(root)
    a, b, off = run.find_loop(run.looks(turns, root, fit.body)[first:last])
    assert abs((b - a + 1) % run.FPS - 1) <= 1 and off <= run.LOOP_GOOD  # whole steps, to a frame
    turns, root = run.closed(turns, root, a + first, b + first)
    result, room = run.with_room(fit, turns, root, True, True)
    metrics, _ = run.measure(fit, fit.rig.weights, result, True)
    assert metrics["loop_gap"] < 1e-4
    assert metrics["foot_slide"] <= metrics["foot_slide_before"] + 1e-6 and metrics["foot_slide"] < 0.02
    assert metrics["below_floor"] < 0.05
    assert room["hands_inside_body"] == 0.0


def test_arms_are_held_out_only_as_far_as_a_stout_body_needs(figure, tmp_path):
    slim, turns, root = fitted(figure, arms=75.0)
    _, room = run.with_room(slim, turns, root, False, True)
    assert room["arms_held_out_degrees"] == [0, 0]
    stout, turns, root = fitted(write_figure(tmp_path / "stout.glb", belly=.22), arms=90.0)
    plain = run.retarget(stout, turns, root, False, True)
    assert stout.room.shares(plain, ("left hand", "right hand")).mean() > 0.3
    _, room = run.with_room(stout, turns, root, False, True)
    assert min(room["arms_held_out_degrees"]) > 0
    assert room["hands_inside_body"] < 0.05


def test_rotations_stay_rotations(figure):
    fit, turns, root = fitted(figure)
    result, _ = run.with_room(fit, turns, root, False, True)
    turn, at = result["fixed"]
    assert np.allclose(np.linalg.det(turn), 1.0)
    rotations, place = run.tracks(fit, turn, at)
    assert all(np.allclose(np.linalg.norm(q, axis=1), 1.0) and ((q[1:] * q[:-1]).sum(axis=1) >= 0).all() for q in rotations.values())
    assert len(place) == 1


def test_a_bone_the_motion_does_not_drive_gets_no_track_when_it_only_follows(tmp_path):
    tail = [("Ponytail", "Head", (0, .95, -.05), (0, .80, -.10))]
    fit, turns, root = fitted(write_figure(tmp_path / "ponytail.glb", FIGURE + tail))
    result, _ = run.with_room(fit, turns, root, False, True)
    turn, at = result["fixed"]
    turn = turn * 1.0001  # blended turns are not quite rotations
    rotations, _ = run.tracks(fit, turn, at)
    ponytail, head = fit.rig.names.index("Ponytail"), fit.rig.names.index("Head")
    assert ponytail not in fit.joint_of and np.array_equal(turn[:, ponytail], turn[:, head])
    assert ponytail not in rotations  # so the springs swing it


def test_inside_a_box_even_with_a_side_missing():
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    faces = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    points = np.array([[.5, .5, .3], [1.5, .5, .5], [.5, -.2, .5]])
    assert run.inside(points, corners[faces]).tolist() == [True, False, False]
    assert run.inside(points, corners[faces[:-2]]).tolist() == [True, False, False]


@pytest.mark.parametrize("loops", [True, False])
def test_the_jump_where_windows_join_is_spread(loops):
    parents, rest = np.array([-1, 0, 1]), np.array([[0, 1, 0], [0, 2, 0], [0, 3, 0]], float)
    frames, join = 41, 19
    angle = 0.3 * np.sin(2 * np.pi * np.arange(frames) / (frames - 1))
    angle[join + 1:-1] += 0.2
    own = np.tile(np.eye(3), (frames, 3, 1, 1))
    own[:, 1] = about_x(angle)
    turn, at = own.copy(), np.tile(rest, (frames, 1, 1))
    turn[:, 2] = turn[:, 1]
    at[:, 2] = at[:, 1] + turn[:, 1] @ (rest[2] - rest[1])
    places = [join, frames - 2] if loops else [join]
    new_turn, new_at = joins.eased(turn, at, parents, rest, places, loops)
    jump = lambda x: np.linalg.norm(x[join + 1, 2] - x[join, 2])
    assert jump(new_at) < 0.5 * jump(at)
    assert np.allclose(np.linalg.det(new_turn), 1.0)
    assert np.allclose(np.linalg.norm(new_at[:, 2] - new_at[:, 1], axis=1), 1.0)
    if loops:
        assert np.allclose(new_at[0], new_at[-1])


def test_clips_and_descriptions_are_read():
    assert run.clips_wanted("Walk: A person walks; Walk: again;\nsomeone jumps very high") == [
        ("Walk", "A person walks"), ("Walk 2", "again"), ("someone jumps very", "someone jumps very high")]
    assert creature.described("A dog wags their tail") == "An object wags its tail."


@pytest.mark.parametrize("said, told, on_the_spot", [
    # an animal nobody listed: the model was told "An object a fox walks forward", and stood still
    ("A fox walks forward", "An object walks forward.", "An object walks in place."),
    ("the old grey wolf with long legs runs", "An object runs.", "An object runs in place."),
    ("A bird takes off and flies", "An object takes off and flies.", "An object takes off and flies."),
    ("A hippopotamus yawns", "An object yawns.", "An object yawns."),
    ("fox walks slowly forward", "An object walks slowly forward.", "An object walks slowly in place."),
    ("It takes off and flies", "An object takes off and flies.", "An object takes off and flies."),
    ("It walks forward, wagging its tail.", "An object walks forward, wagging its tail.", "An object walks in place, wagging its tail."),
    # these are about where it goes, so they are left alone
    ("It walks backward", "An object walks backward.", "An object walks backward."),
    ("A bear walks in a circle", "An object walks in a circle.", "An object walks in a circle."),
    ("It walks in place", "An object walks in place.", "An object walks in place."),
    ("An object", "An object.", "An object."),
])
def test_a_creature_is_described_as_the_model_learnt(said, told, on_the_spot):
    assert creature.described(said) == told
    assert creature.described(said, True) == on_the_spot


def test_a_walk_repeats_and_one_that_ends_in_a_fall_does_not():
    assert all(creature.repeats(p) for p in ("A fox walks forward", "It gallops", "it swims, waving its tail"))
    assert not any(creature.repeats(p) for p in ("It runs, stumbles and falls over", "It walks and then sits down", "It stands", "It runs and stops"))


def test_clips_written_for_a_creature_are_told_apart():
    assert creature.meant(run.clips_wanted("Walk: it walks forward; Fly: It flaps its wings"))
    assert not creature.meant(run.clips_wanted("Walk: it walks; Wave: A person waves"))
    assert not creature.meant(run.clips_wanted("Sit: a person sits; Italic: someone leans")) and not creature.meant([])


def test_sinking_into_the_floor_is_said():
    clip = lambda name, deep: {"name": name, "metrics": {"below_floor": deep}}
    assert run.floor_warnings([clip("Idle", 0.02), {"name": "Fly", "metrics": {}}]) == []
    said = run.floor_warnings([clip("Idle", 0.02), clip("Walk", 0.31)])
    assert len(said) == 1 and "Walk" in said[0] and "Idle" not in said[0] and "31%" in said[0]


def test_a_walking_creature_comes_down_to_the_floor(figure):
    rig = Rig(figure)
    frames = 121
    turn = np.tile(np.eye(3), (frames, len(rig.names), 1, 1))
    at = np.tile(rig.heads, (frames, 1, 1))
    over = 0.3 + 0.1 * np.cos(2 * np.pi * np.arange(frames) / (frames - 1))
    at[:, :, 1] += over[:, None]
    down = lambda prompt: creature.let_down(rig, rig.weights, turn, at, [], prompt, True)
    left = over - down("it walks forward")
    assert left.min() > -1e-9 and left.max() < 0.05 and left[0] == pytest.approx(left[-1])
    assert np.allclose(down("it jumps"), 0.2)
    assert np.allclose(down("it flies in place"), 0.0)


def test_a_clip_that_flies_is_taken_into_the_air(figure):
    rig = Rig(figure)
    frames = 4
    turn = np.tile(np.eye(3), (frames, len(rig.names), 1, 1))
    at = np.tile(rig.heads, (frames, 1, 1))
    size = float(np.ptp(rig.positions, axis=0).max())
    flying = creature.settled(rig, rig.weights, turn.copy(), at.copy(), True, True, [], 0, False, "Fly: it flaps its wings")
    standing = creature.settled(rig, rig.weights, turn.copy(), at.copy(), True, True, [], 0, False, "Flap: it flaps its wings")
    assert flying["metrics"]["off_the_floor"] == pytest.approx(creature.AIR, abs=1e-3)
    assert abs(min(float(s[:, 1].min()) for s in flying["shapes"]) - rig.positions[:, 1].min() - creature.AIR * size) < 1e-6
    assert standing["metrics"]["off_the_floor"] == 0.0 and standing["metrics"]["lifted_into_the_air"] == 0.0
