"""Ready-made clips for animals, carried from Mesh2Motion's skeletons onto the model's own.

The skeletons have little in common but their shape. So both are taken apart the same way, by where the joints are,
not by what they are called (a rigging model names a dog's bones as if it were a person): a main line from the tip of
the head to the tip of the tail, and the limbs that branch from it: legs that reach the ground, wings that reach far
out to the side, and arms, which are everything else of some length (a kaiju's arms, a shark's fins). A body much
longer than high, such as a snake, lies on the ground, and its main line is the longest way through its skeleton.
Along the main line and each limb, every bone of the model follows the bone of the clip at the same share of the
line's length: in front of the hips and behind them separately, for a standing body. The limbs are paired by kind,
side and place along the body; one left over follows a limb of another kind nearby, so a dragon whose front legs are
held up like arms still moves them. Bones on no line, such as ears, move with the bone above them."""

from __future__ import annotations

import itertools
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from riglib import Rig  # noqa: E402

FEET = 0.25  # of the height: an end of the skeleton lower than this is a foot (own.py's check of four-legged files)
LINES = ("back", "neck", "tail", "front left", "front right", "back left", "back right")


SMALL = 0.08  # of the main line's length: a branch reaching less than this (a horn, a tooth) is no limb
FLOOR = 0.15  # of the skeleton's height: an end this near the lowest joint is a foot
MIDDLE = 0.02  # of the main line's length: a branch ending this near the middle (a jaw, a chest) is no limb
LYING = 0.1  # of its length: a skeleton less high than this lies on the ground, as a snake does
ASIDE = 0.15  # of the way along: a line further from the middle than this, halfway to its end, is a wing or a leg, no tail
LEVEL = 0.75  # of the way a wing held up is lowered to the clip's slope: less and the wings cross above the back, more and they
              # cross under the belly (5 % of a dragon's wings past its middle at this, 33 % at none, 9 % at all of it)
HEAD = 0.12   # of the main line: a branch nearer the front than this (an ear, a jaw) belongs to the head

def longest(parents: list[int], heads: np.ndarray, ends: list[int], path) -> tuple[int, int]:
    """The two ends furthest apart along the bones."""
    def length(a, b):
        pa, pb = path(a), path(b)
        common = len([1 for x, y in zip(pa, pb) if x == y])
        line = pa[common - 1:][::-1] + pb[common:]
        return float(np.linalg.norm(np.diff(heads[line], axis=0), axis=1).sum())
    return max(((a, b) for a in ends for b in ends if a < b), key=lambda pair: length(*pair))


def aside(line: np.ndarray) -> float:
    """How far a line of places has gone to the side halfway to its end, as a share of the way there."""
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    half = along[-1] / 2
    return float(abs(np.interp(half, along, line[:, 0]) - line[0, 0]) / max(half, 1e-12))


def body(parents: list[int], heads: np.ndarray, names: list[str] | None = None) -> dict:
    """The skeleton taken apart: `main`, its joints from the tip of the head to the tip of the tail; `anchor`, where the
    hips are on it (None for a body lying down, `lying`); and `limbs`, each with its `kind` (leg, wing or arm), `side`,
    `joints` from the one on the main line to its end, and `at`, where it leaves the main line (see positions); a wing held
    up steeply is `raised`."""
    count = len(parents)
    names_of = lambda k: "" if names is None else str(names[k])  # a lying body's head may be told by its name
    children = [[k for k in range(count) if parents[k] == j] for j in range(count)]
    root = parents.index(-1)
    def path(end):
        out = [end]
        while parents[out[-1]] >= 0:
            out.append(parents[out[-1]])
        return out[::-1]
    low = heads[:, 1].min()
    middle = heads[root, 0]
    ends = [k for k in range(count) if not children[k]]
    extent = float(np.ptp(heads, axis=0).max())
    height = float(np.ptp(heads[:, 1]))
    grounded = [k for k in ends if heads[k, 1] < low + FLOOR * height and abs(heads[k, 0] - middle) > MIDDLE * extent]
    lying = not (grounded and height > LYING * extent)
    if not lying:
        # Standing: the head is high and in front, the tail behind, both near the middle.
        head = max(ends, key=lambda k: heads[k, 2] - 3 * abs(heads[k, 0] - middle))
        behind = [k for k in ends if k not in grounded and heads[k, 2] < heads[root, 2]]
        tail_end = max(behind, key=lambda k: -heads[k, 2] - 3 * abs(heads[k, 0] - middle)) if behind else root
        if behind and aside(heads[path(tail_end)]) > ASIDE:
            # That is a wing: the tail's tip may lie on the ground, curled to one side, where it passes for a foot.
            # It goes back further than down, as a leg does not.
            tails = [k for k in ends if heads[root, 2] - heads[k, 2] > abs(heads[root, 1] - heads[k, 1]) and aside(heads[path(k)]) <= ASIDE]
            tail_end = min(tails, key=lambda k: heads[k, 2]) if tails else tail_end
    else:
        # Lying or swimming, perhaps not along z: the main line is the longest way through the skeleton.
        head, tail_end = longest(parents, heads, ends, path)
        if not re.search("head", names_of(head) + names_of(parents[head]), re.IGNORECASE) and (re.search("head", names_of(tail_end) + names_of(parents[tail_end]), re.IGNORECASE) or heads[tail_end, 2] > heads[head, 2]):
            head, tail_end = tail_end, head
    to_head, to_tail = path(head), path(tail_end)
    split = 0
    while split + 1 < min(len(to_head), len(to_tail)) and to_head[split + 1] == to_tail[split + 1]:
        split += 1
    main = to_head[split:][::-1] + to_tail[split + 1:]
    split_at = len(to_head) - 1 - split  # where the line parts from the root: the hips, standing
    on_main = set(main)
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(heads[main], axis=0), axis=1))]
    size = float(along[-1])
    along /= max(size, 1e-12)
    height = float(np.ptp(heads[:, 1]))

    above = set(to_head[:split])  # between the root and the main line: a branch from there starts where the line parts

    def branch(k):
        p = path(k)
        at = max(i for i, j in enumerate(p) if j in on_main or j in above)
        return [to_head[split], *p[at + 1:]] if p[at] in above else p[at:]

    reach = lambda chain: float(np.linalg.norm(heads[chain[-1]] - heads[chain[0]]))
    feet = sorted((k for k in ends if k not in on_main and along[main.index(branch(k)[0])] >= HEAD and heads[k, 1] < low + FLOOR * height and abs(heads[k, 0] - middle) > MIDDLE * size), key=lambda k: -reach(branch(k)))
    limbs = []
    for k in feet:  # one leg for each foot; toes that part near the foot are on one leg
        chain = branch(k)
        same = False
        for limb in limbs:
            other = limb["joints"]
            part = max((i for i in range(min(len(chain), len(other))) if chain[i] == other[i]), default=-1)
            if part >= 0 and np.linalg.norm(heads[k] - heads[chain[part]]) < 0.5 * reach(chain):
                same = True
        if not same and reach(chain) >= SMALL * size:
            limbs.append({"kind": "leg", "joints": chain, "raised": False})
    taken = {j for limb in limbs for j in limb["joints"][1:]}
    others, wings = {}, {}
    sideways = lambda chain: float(abs(heads[chain[-1], 0] - heads[chain[0], 0]))
    is_wing = lambda chain: sideways(chain) > 0.6 * reach(chain) and reach(chain) > 0.3 * size
    upward = lambda chain: heads[chain[-1], 1] - heads[chain[0], 1] > 0.5 * reach(chain)  # an ear, a horn, a crest
    for k in ends:
        if k in on_main or k in taken:
            continue
        chain = branch(k)
        if any(j in taken for j in chain[1:]):
            continue
        first = chain[1]
        if first not in others or reach(chain) > reach(others[first]):
            others[first] = chain
        if is_wing(chain) and (first not in wings or sideways(chain) > sideways(wings[first])):
            wings[first] = chain
    # A wing held up reaches far out to the side as well, and has another across from it.
    raised = {first: wings[first] for first, chain in others.items() if upward(chain) and first in wings}
    if len({heads[chain[-1], 0] > middle for chain in raised.values()}) < 2:
        raised = {}
    for first, chain in others.items():
        chain = raised.get(first, chain)
        if reach(chain) < SMALL * size or along[main.index(chain[0])] < HEAD or abs(heads[chain[-1], 0] - middle) < MIDDLE * size:
            continue
        if upward(chain) and first not in raised:
            continue
        limbs.append({"kind": "wing" if is_wing(chain) else "arm", "joints": chain, "raised": first in raised})
    anchor = None if lying else split_at
    place = positions(main, heads, anchor)
    for limb in limbs:
        limb["side"] = "left" if heads[limb["joints"][-1], 0] > middle else "right"
        limb["at"] = float(place[main.index(limb["joints"][0])])
    return {"main": main, "root": root, "lying": lying, "anchor": anchor, "limbs": sorted(limbs, key=lambda l: (l["at"], l["side"]))}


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
    """The model's skeleton taken apart, and which bone of a clip each of its bones follows."""

    def __init__(self, rig: Rig) -> None:
        self.rig = rig
        self.body = body(rig.parents, rig.heads, rig.names)
        if len(self.body["main"]) < 3:
            raise ValueError("the skeleton has no line from a head to a tail")
        self.root = rig.parents.index(-1)
        self.limbless = self.body["lying"]
        main, anchor = self.body["main"], self.body["anchor"]
        self.tail = [] if anchor is None else main[anchor + 1:]
        # What run.py asks of a fit when it writes the clips and their picture.
        self.link, self.carried = [self.root], []
        self.ground = float(rig.positions[:, 1].min())
        self.lines = {"main": main, **{f"{limb['kind']} {limb['side']} {i + 1}": limb["joints"] for i, limb in enumerate(self.body["limbs"])}}

    def follow(self, clip: dict) -> list[tuple[int, int]]:
        """For each bone of the model that a line drives: the clip's bone it follows."""
        rig, theirs = self.rig, body(list(clip["parents"]), clip["rest"], names_in(clip))
        out = []
        mine_main, their_main = self.body["main"], theirs["main"]
        here, there = positions(mine_main, rig.heads, self.body["anchor"]), positions(their_main, clip["rest"], theirs["anchor"])
        for i in range(len(mine_main) - 1):
            owner = segment_owner(mine_main, i, rig.parents)
            s = int(np.clip(np.searchsorted(there, (here[i] + here[i + 1]) / 2) - 1, 0, len(their_main) - 2))
            out.append((owner, segment_owner(their_main, s, list(clip["parents"]))))
        winged = any(limb["raised"] for limb in self.body["limbs"])
        for mine, other in pairs(self.body["limbs"], theirs["limbs"]):
            line, their_line = mine["joints"], other["joints"]
            along, along_theirs = shares(line, rig.heads), shares(their_line, clip["rest"])
            if winged and mine["kind"] == other["kind"] == "leg":  # thigh to thigh, whatever joins it to the body
                line, their_line = line[thigh(line, rig.heads) - 1:], their_line[thigh(their_line, clip["rest"]) - 1:]
                along, along_theirs = np.r_[-1.0, shares(line[1:], rig.heads)], np.r_[-1.0, shares(their_line[1:], clip["rest"])]
            if mine["raised"]:  # two wings a little unlike still beat alike
                both = [shares(limb["joints"], rig.heads) for limb in self.body["limbs"] if limb["raised"]]
                along = np.mean(both, axis=0) if len({len(one) for one in both}) == 1 else along
            # A limb's first joint is on the main line, which drives it.
            for i in range(1, len(line) - 1):
                s = int(np.clip(np.searchsorted(along_theirs, (along[i] + along[i + 1]) / 2) - 1, 1, max(len(their_line) - 2, 1)))
                out.append((line[i], their_line[min(s, len(their_line) - 1)]))
        return out

    def moved(self, clip: dict) -> tuple[np.ndarray, np.ndarray]:
        """The clip on the model: each bone's turn since rest [frames, bones, 3, 3], and its place [frames, bones, 3]."""
        rig = self.rig
        world, at, rest = clip["world"].astype(np.float64), clip["at"].astype(np.float64), clip["rest"].astype(np.float64)
        frames, count = len(world), len(rig.names)
        turns = np.full((frames, count, 3, 3), np.nan)
        theirs = body(list(clip["parents"]), rest, names_in(clip))
        source_root = list(clip["parents"]).index(-1)
        # Each bone turns as far from its rest as the clip's does, so the model keeps its own build and stance; matching
        # the clip's bone directions instead would bend a dog into a fox's crouch and turn it aside.
        for bone, other in self.follow(clip):
            turns[:, bone] = world[:, other]
        # But a wing held up is first laid as level as the clip's, or its upstroke would take it through the other wing.
        for mine, other in pairs(self.body["limbs"], theirs["limbs"]):
            if mine["raised"] and other["kind"] == "wing":
                level = lowered(rig.heads[mine["joints"][1:]], rest[other["joints"][1:]])
                for bone in mine["joints"][1:-1]:
                    turns[:, bone] = turns[:, bone] @ level
                # A finger that starts beside the next joint turns with it, or the skin between them tears and flaps loose.
                for bone, after in zip(mine["joints"][1:-2], mine["joints"][2:-1]):
                    for k in rig.children[bone]:
                        if k != after and np.linalg.norm(rig.heads[k] - rig.heads[after]) < np.linalg.norm(rig.heads[k] - rig.heads[bone]):
                            turns[:, k] = turns[:, after]
        if not self.limbless and not theirs["lying"]:
            turns[:, self.root] = world[:, source_root]
        # The body is carried by the joint of the clip at the same place along the main line as the model's root, as
        # far as the model is large: by the height of the hips standing, by the length lying.
        mine_main, their_main = self.body["main"], theirs["main"]
        if self.root in mine_main:
            here = positions(mine_main, rig.heads, self.body["anchor"])[mine_main.index(self.root)]
            there = positions(their_main, rest, theirs["anchor"])
            carrier = their_main[int(np.argmin(np.abs(there - here)))]
        else:
            carrier = source_root
        if self.limbless or theirs["lying"] or rest[source_root, 1] < 1e-6:
            scale = length_of(mine_main, rig.heads) / max(length_of(their_main, rest), 1e-9)
        else:
            scale = (rig.heads[self.root, 1] - self.ground) / max(rest[source_root, 1] - rest[:, 1].min(), 1e-9)
        if np.isnan(turns[0, self.root, 0, 0]):
            turns[:, self.root] = world[:, carrier]
        places = np.empty((frames, count, 3))
        for k in rig.order():
            p = rig.parents[k]
            if p < 0:
                places[:, k] = rig.heads[k] + (at[:, carrier] - rest[carrier]) * scale
                continue
            if np.isnan(turns[0, k, 0, 0]):
                turns[:, k] = turns[:, p]
            places[:, k] = places[:, p] + turns[:, p] @ (rig.heads[k] - rig.heads[p])
        return turns, places


def thigh(line: list[int], heads: np.ndarray) -> int:
    """Where on a leg the thigh, or the upper arm, begins: after the last climb in its upper half."""
    height = heads[line, 1]
    middle = (height.max() + height.min()) / 2
    return max((i for i in range(2, len(line) - 1) if height[i] > height[i - 1] and height[i] > middle), default=1)


def lowered(mine: np.ndarray, theirs: np.ndarray) -> np.ndarray:
    """The turn about the body's length that brings one wing, a line of places, to the slope of another on its side."""
    (x, y), (u, v) = (mine[-1] - mine[0])[:2], (theirs[-1] - theirs[0])[:2]
    angle = LEVEL * ((np.arctan2(v, u) - np.arctan2(y, x) + np.pi) % (2 * np.pi) - np.pi)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def segment_owner(line: list[int], i: int, parents: list[int]) -> int:
    """The joint whose turn moves the bone from line[i] to line[i + 1]: the one above the other."""
    return line[i] if parents[line[i + 1]] == line[i] else line[i + 1]


def length_of(line: list[int], heads: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(heads[line], axis=0), axis=1).sum())


def positions(line: list[int], heads: np.ndarray, anchor: int | None) -> np.ndarray:
    """Where each joint of the main line is: from 0 at the head to 1 at the hips and on to 2 at the tip of the tail; or,
    for a body lying down, from 0 to 2 along all of it."""
    steps = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(heads[line], axis=0), axis=1))]
    if anchor is None:
        return 2 * steps / max(steps[-1], 1e-12)
    front, back = steps[anchor], steps[-1] - steps[anchor]
    return np.where(steps <= front, steps / max(front, 1e-12), 1 + (steps - front) / max(back, 1e-12) if back > 1e-12 else 1.0)


def pairs(mine: list[dict], theirs: list[dict]) -> list[tuple[dict, dict]]:
    """The clip's limb each of the model's limbs follows: of the same kind and side, in the same order along the body
    and as near in place as can be; then, for any left, one of another kind nearby that no other limb follows."""
    out, done, used = [], set(), set()
    for kinds in (("leg",), ("wing",), ("arm",), ("leg", "wing", "arm")):
        for side in ("left", "right"):
            if True:
                these = [i for i, limb in enumerate(mine) if i not in done and limb["side"] == side and limb["kind"] in kinds]
                those = [j for j, limb in enumerate(theirs) if j not in used and limb["side"] == side and limb["kind"] in kinds]
                if len(kinds) > 1 and not those:  # the last pass: a limb with none left shares the nearest
                    those = [j for j, limb in enumerate(theirs) if limb["side"] == side]
                if not these or not those:
                    continue
                if len(those) >= len(these):
                    best = min(itertools.combinations(those, len(these)),
                               key=lambda pick: sum(abs(mine[i]["at"] - theirs[j]["at"]) for i, j in zip(these, pick)))
                    chosen = list(zip(these, best))
                else:  # more of the model's than of the clip's: some follow the same one
                    chosen = [(i, min(those, key=lambda j: abs(mine[i]["at"] - theirs[j]["at"]))) for i in these]
                for i, j in chosen:
                    out.append((mine[i], theirs[j]))
                    done.add(i)
                    used.add(j)
    return out


def names_in(clip: dict) -> list[str] | None:
    """The clip's bone names, which a clip of the user's own may lack."""
    return [str(n) for n in clip["names"]] if "names" in clip else None
