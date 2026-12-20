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
