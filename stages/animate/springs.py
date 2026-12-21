"""Secondary motion: bones that no clip moves, such as an animal's ears, a tail or a wing, swing after the body
instead of staying stiff.

Each such bone is a spring, as in VRM's spring bones: the far end of the bone is a weight that the bone's pose in the
clip pulls towards, with some drag. It lags behind when the body moves, swings past and settles. The bone keeps its
length, and its end stays above the floor, so a tail that lies on the ground slides along it rather than through it.
The result goes into the clip as ordinary rotations, so every engine plays it without a physics system of its own.

A clip that loops is run three times over and the last time kept, so that its end leads into its start."""

from __future__ import annotations

import re

import numpy as np
from scipy.spatial.transform import Rotation

from riglib import Rig, shortest_turn, unit

FPS = 30
STEPS = 4  # simulation steps to a frame
CYCLES = 3  # times a loop is run; the last is kept
DAMPING = 0.35  # of the critical damping: below 1 a bone swings past its pose before it settles
SLOWEST, FASTEST = 1.2, 5.0  # swings a second, for looseness 1 and 0
CLEARANCE = 0.02  # of the model's size: how far the end of a bone stays above the floor, at most
NOT_LOOSE = re.compile(r"hand|foot|toe|thumb|index|middle|ring|pinky|finger|weapon", re.I)
SHORTEST = 0.01  # of the model's size: a bone shorter than this has no end to swing
MOVED = 1e-4  # radians: a bone turned less than this all through a clip gets no track


def _local(rig: Rig, k: int) -> np.ndarray:
    p = rig.parents[k]
    above = rig.rest_world[p] if p >= 0 else rig.above_world[k]
    return np.linalg.inv(above) @ rig.rest_world[k]


def loose_bones(rig: Rig, clips: list[dict], limbless: bool = False) -> list[int]:
    """The bones to swing, parents first: those that no clip turns and that hold no bone a clip turns, that carry some of
    the skin and have a length: to the bone beyond them, or for a bone at an end, to the middle of its own skin. Fingers, toes and weapons are left out, and so is a body
    without limbs, whose whole length the clips move."""
    if limbless:
        return []
    turned = {k for clip in clips for k in clip["tracks"]}
    if not turned:
        return []
    carries = rig.weights.sum(axis=0) > 0
    out = []
    for k in rig.order():
        p = rig.parents[k]
        if p < 0 or k in turned or _reach(rig, k) is None:
            continue
        below = rig.subtree(k)
        if any(b in turned for b in below) or not carries[below].any():
            continue
        # Hanging from a bone at the end of a moving line (a hand, a foot): fingers and toes, which would only flop.
        ends_a_line = p in turned and not any(b in turned for b in rig.subtree(p) if b != p)
        if ends_a_line and not _head(rig, p):
            continue
        chain = [k]
        while rig.parents[chain[-1]] >= 0:
            chain.append(rig.parents[chain[-1]])
        if any(NOT_LOOSE.search(rig.names[b]) for b in chain):
            continue
        out.append(k)
    return out


def _head(rig: Rig, k: int) -> bool:
    """Whether a bone is the head: the highest end of the skeleton at rest, or named so."""
    if re.search(r"head|neck|skull", rig.names[k], re.I):
        return True
    ends = [b for b in range(len(rig.names)) if not rig.children[b] or all(not rig.weights[:, c].any() for c in rig.subtree(b) if c != b)]
    return k == max(ends, key=lambda b: rig.heads[b, 1]) if ends else False


def _reach(rig: Rig, k: int) -> np.ndarray | None:
    """Where the far end of bone ``k`` is at rest: the joint of the child that carries the most skin, or for a bone at
    an end, the middle of the skin it holds. None when that is too close to the joint to turn about."""
    if rig.children[k]:
        child = max(rig.children[k], key=lambda c: rig.weights[:, rig.subtree(c)].sum() + 1e-9 * np.linalg.norm(rig.heads[c] - rig.heads[k]))
        end = rig.heads[child]
    else:
        share = rig.weights[:, k]
        if share.sum() <= 0:
            return None
        end = (rig.positions * share[:, None]).sum(axis=0) / share.sum()
    size = float(np.ptp(rig.positions, axis=0).max())
    return end if np.linalg.norm(end - rig.heads[k]) > SHORTEST * size else None


def _posed(rig: Rig, clip: dict) -> np.ndarray:
    """Every bone's place in the world in each frame of the clip, as the clip poses it [frames, bones, 4, 4]."""
    frames = clip["frames"]
    out = np.zeros((frames, len(rig.names), 4, 4))
    for k in rig.order():
        local = np.tile(_local(rig, k), (frames, 1, 1))
        if k in clip["tracks"]:
            scale = np.linalg.norm(local[0, :3, :3], axis=0)
            local[:, :3, :3] = Rotation.from_quat(clip["tracks"][k]).as_matrix() * scale
        if k in clip["place"]:
            local[:, :3, 3] = clip["place"][k]
        p = rig.parents[k]
        out[:, k] = (out[:, p] if p >= 0 else rig.above_world[k]) @ local
    return out


def swing(rig: Rig, clip: dict, bones: list[int], looped: bool, looseness: float = 0.5) -> dict:
    """Swing the loose bones through one clip, adding their turns to its tracks. Returns what was measured: how far the
    ends of the bones swung from their poses, and for a loop how far apart its end and its start are, both as shares of
    the model's size."""
    if not bones or clip["frames"] < 2:
        return {}
    world = _posed(rig, clip)
    size = float(np.ptp(rig.positions, axis=0).max())
    floor = float(rig.positions[:, 1].min())
    loose = set(bones)
    end = {k: _reach(rig, k) for k in bones}
    rest_local = {k: _local(rig, k) for k in bones}
    reach = {k: (np.linalg.inv(rig.rest_world[k]) @ [*end[k], 1.0])[:3] for k in bones}
    length = {k: float(np.linalg.norm(end[k] - rig.heads[k])) for k in bones}
    lowest = {k: min(max(float(end[k][1]) - floor, 0.0), CLEARANCE * size) for k in bones}

    omega = 2.0 * np.pi * (FASTEST + (SLOWEST - FASTEST) * float(np.clip(looseness, 0.0, 1.0)))
    dt = 1.0 / (FPS * STEPS)
    pull, drag = (omega * dt) ** 2, 2.0 * DAMPING * omega * dt

    frames = clip["frames"]
    period = frames - 1 if looped else frames
    total = period * CYCLES + 1 if looped else frames
    keep_from = period * (CYCLES - 1) if looped else 0

    def animated(k: int, at: float) -> np.ndarray:
        """Bone ``k`` as the clip has it, between frames."""
        whole = int(np.floor(at))
        a, share = whole % period if looped else min(whole, frames - 1), at - whole
        b = (a + 1) % period if looped else min(a + 1, frames - 1)
        return world[a, k] * (1.0 - share) + world[b, k] * share

    tip, before = {}, {}
    placed: dict[int, np.ndarray] = {}
    turns = {k: np.zeros((frames, 3, 3)) for k in bones}
    swung = 0.0
    last = {}

    def step(at: float, first: bool) -> None:
        nonlocal swung
        placed.clear()
        for k in bones:
            p = rig.parents[k]
            above = placed[p] if p in placed else animated(p, at)
            target = above @ rest_local[k]
            head = target[:3, 3]
            goal = head + target[:3, :3] @ reach[k]
            if first:
                tip[k], before[k] = goal.copy(), goal.copy()
            now = tip[k]
            ahead = now + (now - before[k]) * (1.0 - drag) + (goal - now) * pull
            ahead = head + unit(ahead - head) * length[k]
            low = min(floor + lowest[k], max(float(goal[1]), floor))  # no higher than the clip holds it, never under the floor
            if ahead[1] < low and head[1] > low - length[k]:
                ahead[1] = low
                flat = ahead - head
                flat[1] = 0.0
                rise = low - head[1]
                ahead = head + unit(flat) * np.sqrt(max(length[k] ** 2 - rise ** 2, 0.0)) + [0.0, rise, 0.0]
            before[k], tip[k] = now, ahead
            turned = target.copy()
            turned[:3, :3] = shortest_turn(goal - head, ahead - head) @ target[:3, :3]
            placed[k] = turned
            swung = max(swung, float(np.linalg.norm(ahead - goal)))

    for f in range(total):
        for s in range(STEPS if f else 1):
            at = f - 1 + (s + 1) / STEPS if f else 0.0
            step(at, f == 0)
        if f == keep_from:
            last = {k: tip[k].copy() for k in bones}
            swung = 0.0
        if f >= keep_from:
            for k in bones:
                p = rig.parents[k]
                above = placed[p] if p in loose else animated(p, float(f))
                turns[k][f - keep_from] = np.linalg.inv(above[:3, :3]) @ placed[k][:3, :3]
    seam = max(float(np.linalg.norm(tip[k] - last[k])) for k in bones) if looped else None

    for k in bones:
        local = turns[k] / np.linalg.norm(turns[k], axis=1, keepdims=True)
        q = Rotation.from_matrix(local).as_quat()
        q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(axis=1) < 0, -1.0, 1.0))[:, None]
        rest = Rotation.from_matrix(rest_local[k][:3, :3] / np.linalg.norm(rest_local[k][:3, :3], axis=0))
        if (Rotation.from_quat(q) * rest.inv()).magnitude().max() > MOVED:
            clip["tracks"][k] = q
    return {"swung": round(swung / size, 4), **({"seam": round(seam / size, 4)} if looped else {})}
