"""Ready-made clips for four-legged animals: the skeleton taken apart into its lines, and a clip carried across."""

import sys

import numpy as np
from conftest import STAGES

sys.path[:0] = [str(STAGES / "animate"), str(STAGES)]
import beasts  # noqa: E402


def dog(stretch: float = 1.0):
    """A small four-legged skeleton facing +z: hips, back, neck and head, a tail, and four legs of two bones."""
    names, parents, heads = [], [], []

    def add(name, parent, at):
        names.append(name), parents.append(parent), heads.append(at)
        return len(names) - 1

    hips = add("hips", -1, (0, 1, 0))
    chest = add("chest", add("spine", hips, (0, 1, 0.5 * stretch)), (0, 1, stretch))
    add("head", add("neck", chest, (0, 1.4, 1.2 * stretch)), (0, 1.6, 1.4 * stretch))
    add("tail_2", add("tail_1", hips, (0, 1, -0.3)), (0, 0.9, -0.6))
    for top, z in ((hips, 0.0), (chest, stretch)):
        for x in (0.25, -0.25):
            add("foot", add("knee", add("leg", top, (x, 0.9, z)), (x, 0.5, z)), (x, 0.0, z))
    return names, parents, np.array(heads, float)


class Stand:
    """What beasts.Target reads of a rig."""

    def __init__(self, names, parents, heads):
        self.names, self.parents, self.heads, self.positions = names, parents, heads, heads
        self.children = [[k for k, p in enumerate(parents) if p == j] for j in range(len(parents))]

    def order(self):
        out, stack = [], [k for k, p in enumerate(self.parents) if p < 0]
        while stack:
            out.append(k := stack.pop())
            stack.extend(self.children[k])
        return out


def test_lines_are_found_by_place_not_by_name():
    names, parents, heads = dog()
    found = beasts.lines(parents, heads)
    assert {"back", "neck", "tail", "front left", "front right", "back left", "back right"} <= set(found)
    assert names[found["neck"][-1]] == "head" and names[found["tail"][-1]] == "tail_2"
    assert heads[found["front left"][-1]][0] > 0 > heads[found["front right"][-1]][0]  # left is +x, as the model faces +z
    assert heads[found["back left"][-1]][2] < heads[found["front left"][-1]][2]


def test_three_legs_are_refused():
    names, parents, heads = dog()
    heads[-1, 1] = 0.6  # one foot drawn up off the ground
    try:
        beasts.lines(parents, heads)
    except ValueError:
        return
    raise AssertionError("expected four feet to be required")


def test_a_clip_moves_another_build_and_keeps_its_stance():
    names, parents, heads = dog()
    _, their_parents, their_rest = dog(stretch=1.6)  # a longer animal
    frames = 3
    world = np.tile(np.eye(3), (frames, len(their_parents), 1, 1))
    world[:, their_parents.index(-1) + 1] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # the spine bends 90 degrees
    at = np.tile(their_rest, (frames, 1, 1))
    at[1, :, 1] += 0.2  # the clip's hips rise in the middle frame
    clip = {"parents": np.array(their_parents), "rest": their_rest, "world": world, "at": at}
    turns, places = beasts.Target(Stand(names, parents, heads)).moved(clip)
    assert not np.isnan(turns).any()
    assert np.allclose(turns[:, 0], np.eye(3)) and np.allclose(turns[:, 1], world[:, 1])
    assert np.allclose(turns[:, 5], np.eye(3)) and np.allclose(places[0, 0], heads[0])  # the tail stays as it is
    assert places[1, 0, 1] > heads[0, 1]  # and the hips rise with the clip's, in proportion to the legs


def build(parts):
    """A skeleton from (name, parent name, place) rows."""
    names = [p[0] for p in parts]
    parents = [names.index(p[1]) if p[1] else -1 for p in parts]
    return names, parents, np.array([p[2] for p in parts], float)


def spider():
    rows = [("hips", None, (0, 0.3, 0)), ("head", "hips", (0, 0.3, 0.3)), ("head_tip", "head", (0, 0.3, 0.45)),
            ("tail", "hips", (0, 0.3, -0.4)), ("tail_tip", "tail", (0, 0.35, -0.7)), ("anchor_l", "hips", (0.1, 0.3, 0.1)),
            ("anchor_r", "hips", (-0.1, 0.3, 0.1))]
    for side, x in (("l", 1), ("r", -1)):
        for i, z in enumerate((0.4, 0.15, -0.1, -0.35)):
            rows += [(f"leg_{i}_{side}", f"anchor_{side}", (0.25 * x, 0.45, z)), (f"tip_{i}_{side}", f"leg_{i}_{side}", (0.6 * x, 0.0, z * 1.4))]
    return build(rows)


def test_a_spider_has_eight_legs_though_they_hang_from_one_bone_a_side():
    names, parents, heads = spider()
    found = beasts.body(parents, heads, names)
    assert names[found["main"][0]] == "head_tip" and names[found["main"][-1]] == "tail_tip"
    legs = [limb for limb in found["limbs"] if limb["kind"] == "leg"]
    assert len(legs) == 8 and sum(limb["side"] == "left" for limb in legs) == 4


def test_a_snake_lying_along_x_is_one_line_from_its_head():
    rows = [("Hips", None, (0, 0.02, 0))]
    for i in range(1, 8):
        rows.append((f"Spine{i}", "Hips" if i == 1 else f"Spine{i - 1}", (-0.1 * i, 0.02, 0.02 * (i % 2))))
    rows.append(("Head", "Spine7", (-0.8, 0.03, 0)))
    for i in range(1, 8):
        rows.append((f"Tail{i}", "Hips" if i == 1 else f"Tail{i - 1}", (0.1 * i, 0.02, 0.02 * (i % 2))))
    names, parents, heads = build(rows)
    found = beasts.body(parents, heads, names)
    assert found["lying"] and not found["limbs"]
    assert names[found["main"][0]] == "Head" and names[found["main"][-1]] == "Tail7" and len(found["main"]) == len(names)


def test_front_legs_held_up_follow_the_front_legs_of_a_clip():
    """A dragon sitting up, its front legs held like arms, follows a dragon on four legs: legs to legs, arms to the rest."""
    names, parents, heads = dog()
    four = beasts.body(parents, heads, names)
    sitting = heads.copy()
    for k, name in enumerate(names):  # the front legs (on the chest) are lifted off the ground
        if parents[k] >= 0 and names[parents[k]] == "chest" and name == "leg":
            for j in (k, k + 1, k + 2):
                sitting[j, 1] += 0.6
    up = beasts.body(parents, sitting, names)
    assert sorted(limb["kind"] for limb in up["limbs"]) == ["arm", "arm", "leg", "leg"]
    paired = beasts.pairs(up["limbs"], four["limbs"])
    assert len(paired) == 4 and len({id(theirs) for _, theirs in paired}) == 4
    for mine, theirs in paired:
        assert mine["side"] == theirs["side"]
        assert (mine["kind"] == "arm") == (theirs["at"] < 1.0)  # the arms take the clip's front legs


def dragon(up: float = 0.6):
    """A dragon on four legs with its wings held up, a second finger on each, and its tail curled aside on the ground."""
    names, parents, heads = dog()
    rows = [(n, p, tuple(h)) for n, p, h in zip(names, parents, heads.tolist())]
    rows[names.index("tail_1")] = ("tail_1", 0, (0, 0.6, -0.6))
    rows[names.index("tail_2")] = ("tail_2", names.index("tail_1"), (0.05, 0.1, -1.1))
    rows.append(("tail_3", names.index("tail_2"), (0.4, 0.0, -1.3)))
    for side, x in (("l", 1), ("r", -1)):
        at = len(rows)
        rows += [(f"wing_1_{side}", names.index("spine"), (0.2 * x, 1.1, 0.4)), (f"wing_2_{side}", at, (0.6 * x, 1.1 + up, 0.0)),
                 (f"wing_3_{side}", at + 1, (0.9 * x, 1.1 + 2 * up, -0.2)), (f"wing_tip_{side}", at + 2, (1.7 * x, 1.1 + 2 * up, -0.5)),
                 (f"finger_{side}", at + 1, (0.88 * x, 1.1 + 1.9 * up, -0.2)), (f"finger_tip_{side}", at + 4, (1.2 * x, 1.1 + up, -0.5))]
    return [r[0] for r in rows], [r[1] for r in rows], np.array([r[2] for r in rows], float)


def test_a_tail_curled_on_the_ground_is_no_leg_and_raised_wings_are_no_ears():
    names, parents, heads = dragon()
    found = beasts.body(parents, heads, names)
    assert names[found["main"][0]] == "head" and names[found["main"][-1]] == "tail_3"
    assert sorted(limb["kind"] for limb in found["limbs"]) == ["leg"] * 4 + ["wing"] * 2
    assert {names[limb["joints"][-1]] for limb in found["limbs"] if limb["kind"] == "wing"} == {"wing_tip_l", "wing_tip_r"}


def test_raised_wings_beat_with_the_clip_and_do_not_cross():
    names, parents, heads = dragon()
    _, their_parents, their_rest = dragon(up=0.0)  # the clip's wings are level
    turned = np.radians([0.0, 65.0, 0.0, -50.0])  # and beat far up and down
    world = np.tile(np.eye(3), (4, len(names), 1, 1))
    for k, name in enumerate(names):
        if name.startswith(("wing", "finger")):
            for f, a in enumerate(turned * (1 if name.endswith("l") else -1)):
                world[f, k] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    clip = {"parents": np.array(their_parents), "rest": their_rest, "world": world, "at": np.tile(their_rest, (4, 1, 1))}
    turns, places = beasts.Target(Stand(names, parents, heads)).moved(clip)
    tip = {side: places[:, names.index(f"wing_tip_{side}")] for side in "lr"}
    assert np.ptp(tip["l"][:, 1]) > 1.5 and np.allclose(tip["l"][:, 1], tip["r"][:, 1])
    for side, x in (("l", 1), ("r", -1)):
        parts = [k for k, name in enumerate(names) if name.startswith(("wing", "finger")) and name.endswith(side)]
        assert (places[:, parts, 0] * x > 0).all()  # each wing stays on its own side
        assert np.allclose(turns[:, names.index(f"finger_{side}")], turns[:, names.index(f"wing_3_{side}")])


def test_a_winged_body_walks_thigh_to_thigh_though_the_clip_has_bones_before_it():
    names, parents, heads = dragon()
    theirs, their_parents, their_rest = dragon(up=0.0)
    thighs = [k for k, name in enumerate(theirs) if name == "leg" and their_parents[k] == 0]
    for k in thighs:  # the clip's hind legs hang from the hips by a low bone between
        theirs.append("link"), their_parents.append(0)
        their_rest = np.vstack([their_rest, [their_rest[k, 0] / 2, 0.7, 0.0]])
        their_parents[k] = len(theirs) - 1
    clip = {"parents": np.array(their_parents), "rest": their_rest}
    followed = dict(beasts.Target(Stand(names, parents, heads)).follow(clip))
    for k in (k for k, name in enumerate(names) if name == "leg" and parents[k] == 0):
        assert followed[k] in thighs and followed[k + 1] == followed[k] + 1  # and the knee the knee
