"""The cloth kept off the arms: after the springs, and after NeDO, wherever a hand or an arm has gone into the cloth.

The springs keep the cloth bones' ends out of the legs, but the cloth hangs outside its bones, and a hand reaching down
comes in between: the wizard's hands went 7 cm into his robe picking something up, 4 cm sitting with them in his lap.
The cloth deepest in the arms is held by several bones at once, where the chains blend, so no single bone can be kept
out instead. So in each frame where cloth is inside the arms' capsules, it is pushed out to them, a little beyond,
and the cloth bones that hold it are fitted to that again (as NeDO's cloth is fitted back, drape.py), the rest of the
cloth held where it was; a few rounds, each starting where the last ended, a vertex counting the more the deeper it
was. Fitted frame by frame the cloth shook in a still pose, so the corrections are smoothed over about a sixth of a
second; smoothed, they run thin where the hand went deepest, so the frames still in the arms are fitted once more,
starting from the smoothed corrections. The bones get turns and places, like NeDO's.

Measured on the dancer and the wizard (build plan): a vertex inside the arms counting 1000 times flung the bones round
(by up to 166 degrees) and the rest of the cloth with them; 300 times keeps the rest within about 3 cm.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import cloth as nedo_cloth
import springs
from riglib import Rig

_spec = importlib.util.spec_from_file_location("drape", Path(__file__).resolve().parent.parent / "clothes" / "drape.py")
drape = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(drape)

ROOM = 0.003  # of the model's height: how far outside an arm's capsule the cloth is put
IMPORTANCE = 300.0  # how much more a vertex inside the arms counts in the fit than one held where it was, at most
ROUNDS = 8  # of pushing out and fitting, a frame
SMOOTH = 2.0  # frames: the corrections are smoothed over about twice this either side


def arm_capsules(rig: Rig, cloth: list[int]) -> list[tuple[int, int, float]]:
    return [c for c in nedo_cloth.colliders(rig, cloth) if rig.names[c[0]].endswith(("Arm", "Hand"))]


def pushed_out(v: np.ndarray, world: np.ndarray, arms: list, on_cloth: np.ndarray, room: float):
    """Where the cloth vertices inside the arms' capsules (and the room beyond) go, out from the bone; how deep the
    deepest is (negative when none is inside the capsules themselves); which went; and how far into the room each
    was, as a share of it (1 inside the capsule)."""
    out, deepest = v.copy(), -np.inf
    went, share = np.zeros(len(v), bool), np.zeros(len(v))
    for a, b, r in arms:
        pa, pb = world[a, :3, 3], world[b, :3, 3]
        ab = pb - pa
        u = (v - pa) @ ab / max(float(ab @ ab), 1e-12)
        near = pa + np.clip(u, 0.0, 1.0)[:, None] * ab
        off = v - near
        d = np.linalg.norm(off, axis=1)
        inside = on_cloth & (u >= 0) & (u <= 1) & (d < r + room)  # past the ends is the shoulder, elbow or fingertips
        if inside.any():
            deepest = max(deepest, float((r - d[inside]).max()))
            out[inside] = near[inside] + off[inside] / np.maximum(d[inside], 1e-12)[:, None] * (r + room)
            went |= inside
            share[inside] = np.maximum(share[inside], np.clip((r + room - d[inside]) / max(room, 1e-12), 0.0, 1.0))
    return out, deepest, went, share


def smoothed(delta: np.ndarray, looped: bool, sigma: float = SMOOTH) -> np.ndarray:
    """Corrections [frames, bones, 4, 4] smoothed over time: turns averaged as quaternions, shifts as they are."""
    frames, reach = len(delta), int(np.ceil(2 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    q = Rotation.from_matrix(delta[..., :3, :3].reshape(-1, 3, 3)).as_quat().reshape(frames, -1, 4)
    out = delta.copy()
    for f in range(frames):
        near = f + np.arange(-reach, reach + 1)
        near = near % (frames - 1) if looped and frames > 1 else np.clip(near, 0, frames - 1)
        qs = q[near] * np.sign((q[near] * q[f]).sum(-1, keepdims=True) + 1e-12)
        mean = (qs * kernel[:, None, None]).sum(0)
        out[f, :, :3, :3] = Rotation.from_quat(mean / np.linalg.norm(mean, axis=1, keepdims=True)).as_matrix()
        out[f, :, :3, 3] = (delta[near][..., :3, 3] * kernel[:, None, None]).sum(0)
    return out


def keep_off_arms(rig: Rig, clip: dict, looped: bool) -> dict:
    """Puts the cloth back outside the arms in every frame where it went in, by new turns and places for the cloth
    bones in the clip's tracks. Returns what was measured (in mm at a height of 1.7 m), or nothing when there are no
    cloth bones with arms to keep it off."""
    cloth = nedo_cloth.cloth_bones(rig)
    arms = arm_capsules(rig, cloth) if cloth else []
    if not arms or clip["frames"] < 1:
        return {}
    started = time.time()
    height = float(np.ptp(rig.positions[:, 1]))
    mm = 1700.0 / height
    w = rig.weights / np.maximum(rig.weights.sum(axis=1, keepdims=True), 1e-12)
    held = w[:, cloth].sum(axis=1)
    rows = np.nonzero(held > 0.05)[0]  # all the fitting needs: what the cloth bones hold
    pos, wr = rig.positions[rows], w[rows]
    on_cloth = held[rows] > 0.5
    fit_rows = np.arange(len(rows))

    def skin(moved: np.ndarray) -> np.ndarray:
        blend = np.einsum("vb,bij->vij", wr, moved)
        return np.einsum("vij,vj->vi", blend[:, :3, :3], pos) + blend[:, :3, 3]

    world = springs._posed(rig, clip)
    base = world @ np.linalg.inv(rig.rest_world)[None]
    frames = len(world)
    room = ROOM * height

    def fit(f: int, first: np.ndarray) -> np.ndarray:
        """The cloth bones' correction in frame f, from a first one: the cloth inside the arms pushed out of them and
        fitted to, round after round, the rest of the cloth held where the clip had it."""
        start = skin(base[f])
        m = base[f].copy()
        m[cloth] = first @ base[f][cloth]
        v = skin(m)
        target, ever, weight = start.copy(), np.zeros(len(v), bool), np.zeros(len(v))
        for _ in range(ROUNDS):
            out, _, went, share = pushed_out(v, world[f], arms, on_cloth, room)
            if not went.any():
                break
            target[ever] = v[ever]  # pushed before and out now: stays where it got to
            target[went] = out[went]
            ever |= went
            weight = np.maximum(weight, share)
            bones = [c for c in cloth if (wr[ever, c] > 0.05).any()]
            m = drape.fit_bones(pos, wr, m, bones, fit_rows, target, importance=1.0 + IMPORTANCE * weight)
            v = skin(m)
        return m[cloth] @ np.linalg.inv(base[f][cloth])

    def depth(f: int, correction: np.ndarray) -> tuple[float, bool]:
        m = base[f].copy()
        m[cloth] = correction @ base[f][cloth]
        _, deepest, went, _ = pushed_out(skin(m), world[f], arms, on_cloth, room)
        return deepest, bool(went.any())

    none = np.eye(4)[None].repeat(len(cloth), axis=0)
    delta = np.tile(none, (frames, 1, 1, 1))
    before = np.zeros(frames)
    hit = []
    for f in range(frames):
        before[f], went = depth(f, none)
        if went:
            hit.append(f)
            delta[f] = fit(f, none)
    if not hit:
        return {"arms_in_mm": [0.0, 0.0], "frames_kept_off": 0}
    delta = smoothed(delta, looped)  # fitted frame by frame the cloth shook; smoothed, the corrections run thin,
    for f in range(frames):  # so the frames still in the arms are fitted again, from the smoothed corrections
        if depth(f, delta[f])[1]:
            delta[f] = fit(f, delta[f])
    cloth_world = delta @ base[:, cloth] @ rig.rest_world[cloth]
    turns, places = nedo_cloth.as_tracks(rig, world, cloth_world, cloth)
    clip["tracks"].update(turns)
    clip["place"].update(places)
    after = np.array([depth(f, delta[f])[0] for f in range(frames)])
    return {"arms_in_mm": [round(float(max(before.max(), 0.0)) * mm, 1), round(float(max(after.max(), 0.0)) * mm, 1)],
            "frames_kept_off": len(hit), "seconds": round(time.time() - started, 1)}
