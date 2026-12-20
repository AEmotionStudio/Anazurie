"""Ready-made clips for four-legged animals, carried from Mesh2Motion's skeleton onto the model's own.

The two skeletons have little in common but their shape: four legs that reach the ground, a back from the hips to the
shoulders, a neck and head in front, often a tail behind. So both are taken apart into those lines of bones, by where
the joints are, not by what they are called (a rigging model names a dog's bones as if it were a person). Along each
line, every bone of the model follows the bone of the clip at the same share of the line's length, and the hips rise
and fall in proportion to the height of the legs. Bones on no line, such as ears, move with the bone above them."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from riglib import Rig  # noqa: E402

FEET = 0.25  # of the height: an end of the skeleton lower than this is a foot
LINES = ("back", "neck", "tail", "front left", "front right", "back left", "back right")


def lines(parents: list[int], heads: np.ndarray) -> dict[str, list[int]]:
    """The skeleton's lines of joints, each from the joint it hangs from to its end. Facing +Z, left at +X, y up.
    Raises ValueError when there are not four feet."""
    count = len(parents)
    children = [[k for k in range(count) if parents[k] == j] for j in range(count)]
    root = parents.index(-1)

    def path(end: int) -> list[int]:
        out = [end]
        while parents[out[-1]] >= 0:
            out.append(parents[out[-1]])
        return out[::-1]

    ends = [k for k in range(count) if not children[k]]
    low, high = heads[:, 1].min(), heads[:, 1].max()
    feet = sorted((k for k in ends if heads[k, 1] < low + FEET * (high - low)), key=lambda k: heads[k, 1])
    # One end for each leg: the lowest end of every branch that reaches the ground.
    legs: list[int] = []
    for k in feet:
        # Two ends whose lines part below half the height, such as a toe and a heel, are on one leg.
        if all(heads[path(k)[branch_of(path(k), path(o))], 1] > low + 0.5 * (high - low) for o in legs):
            legs.append(k)
    if len(legs) != 4:
        raise ValueError(f"the skeleton has {len(legs)} feet, not four")
    others = [k for k in ends if k not in legs and not any(k in path(f) for f in legs)]
    if not others:
        raise ValueError("the skeleton has no head")
    head = max(others, key=lambda k: heads[k, 2])
    spine = path(head)
    tails = [k for k in others if heads[k, 2] < heads[root, 2] and branch_of(path(k), spine) == 0]
    out: dict[str, list[int]] = {}
    front, back = sorted(legs, key=lambda k: -heads[k, 2])[:2], sorted(legs, key=lambda k: -heads[k, 2])[2:]
    joins = []
    for name, pair in (("front", front), ("back", back)):
        for k in pair:
            side = "left" if heads[k, 0] > heads[root, 0] else "right"
            if f"{name} {side}" in out:  # both on one side: tell them apart by which is further out
                side = "right"
            leg = path(k)
            at = branch_of(leg, spine)
            out[f"{name} {side}"] = leg[at:]
            joins.append(at)
    shoulders = max(branch_of(path(k), spine) for k in front)
    out["back"] = spine[:shoulders + 1]
    out["neck"] = spine[shoulders:]
    if tails:
        tail = path(min(tails, key=lambda k: heads[k, 2]))
        out["tail"] = tail[branch_of(tail, spine):]
    return out


def branch_of(line: list[int], spine: list[int]) -> int:
    """How far along ``line`` it still follows ``spine``: the index of the last joint they share."""
    at = 0
    while at + 1 < min(len(line), len(spine)) and line[at + 1] == spine[at + 1]:
        at += 1
    return at


def shares(line: list[int], heads: np.ndarray) -> np.ndarray:
    """How far along the line each joint is, from 0 to 1."""
    steps = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(heads[line], axis=0), axis=1))]
    return steps / max(steps[-1], 1e-12)


class Target:
    """The model's skeleton taken apart into lines, and which bone of a clip each of its bones follows."""

    def __init__(self, rig: Rig) -> None:
        self.rig = rig
        self.lines = lines(rig.parents, rig.heads)
        self.root = rig.parents.index(-1)
        self.tail = self.lines.get("tail", [])[1:]
        # What run.py asks of a fit when it writes the clips and their picture.
        self.link, self.carried = [self.root], []
        self.ground = float(rig.positions[:, 1].min())
        self.feet = [self.lines[name][-1] for name in LINES[3:]]

    def follow(self, clip: dict) -> list[tuple[int, int]]:
        """For each bone of the model that a line drives: the clip's bone it follows."""
        rig, source = self.rig, lines(list(clip["parents"]), clip["rest"])
        out = []
        for name, line in self.lines.items():
            theirs = source.get(name)
            if not theirs or len(line) < 2:
                continue
            along, along_theirs = shares(line, rig.heads), shares(theirs, clip["rest"])
            # A leg's or the tail's first joint is the body's; the back drives it.
            first = 0 if name in ("back", "neck") else 1
            for i in range(first, len(line) - 1):
                middle = (along[i] + along[i + 1]) / 2
                s = int(np.clip(np.searchsorted(along_theirs, middle) - 1, 0, len(theirs) - 2))
                if first and s == 0:
                    s = min(1, len(theirs) - 2)
                out.append((line[i], theirs[s]))
        return out

    def moved(self, clip: dict) -> tuple[np.ndarray, np.ndarray]:
        """The clip on the model: each bone's turn since rest [frames, bones, 3, 3], and its place [frames, bones, 3]."""
        rig = self.rig
        world, at = clip["world"].astype(np.float64), clip["at"].astype(np.float64)
        frames, count = len(world), len(rig.names)
        turns = np.full((frames, count, 3, 3), np.nan)
        source_root = list(clip["parents"]).index(-1)
        turns[:, self.root] = world[:, source_root]
        # Each bone turns as far from its rest as the clip's does, so the model keeps its own build and stance; matching
        # the clip's bone directions instead would bend a dog into a fox's crouch and turn it aside.
        for bone, theirs in self.follow(clip):
            turns[:, bone] = world[:, theirs]
        # The hips go up and down, and sway, as far as the legs are long in proportion.
        legs = np.mean([rig.heads[self.root, 1] - rig.heads[k, 1] for k in self.feet])
        their_legs = clip["rest"][source_root, 1] - np.mean([clip["rest"][line[-1], 1] for line in lines(list(clip["parents"]), clip["rest"]).values()
                                                             if len(line) > 2 and clip["rest"][line[-1], 1] < 0.1 * clip["rest"][:, 1].max()])
        scale = legs / max(their_legs, 1e-9)
        places = np.empty((frames, count, 3))
        for k in rig.order():
            p = rig.parents[k]
            if p < 0:
                places[:, k] = rig.heads[k] + (at[:, source_root] - clip["rest"][source_root]) * scale
                continue
            if np.isnan(turns[0, k, 0, 0]):
                turns[:, k] = turns[:, p]
            places[:, k] = places[:, p] + turns[:, p] @ (rig.heads[k] - rig.heads[p])
        return turns, places
