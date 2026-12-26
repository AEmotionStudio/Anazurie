"""Animate: write motion clips from lines of text and put them on the rigged model.

For people, one of two text-to-motion models writes each clip as the joint rotations of a
human skeleton, 30 frames a second: Kimodo (kimodo_motion.py) or HY-Motion 1.0,
which runs on the project's private ComfyUI. Both skeletons are brought to the
same 22 body joints (those of SMPL-H). The rest is this file's own work, in
numpy and scipy:

* loop: find two moments of the clip where pose and speed match, keep what is
  between them and close the small difference that is left;
* retarget: carry every joint's turn over to the bone of the same role, after
  working out how our model's rest pose differs from the standard one, and
  scale how far the body travels by the length of the legs;
* pose: a character drawn in a squat or with its feet wide apart walks with straighter
  legs and its feet under its hips, and a foot that is long for its leg tips less;
* room: on a stout body the arms are held further out, by the smallest angle that keeps
  the hands out of it, and the feet further apart when the legs would cross;
* feet: put each ankle where the scaled motion puts it (two-bone leg solve),
  and hold a foot still for as long as the source foot is on the ground;
* check: hands inside the body, foot slide, the gap at the loop point, tearing and sinking into the
  floor are measured for every clip on the finished animation.

Only an upright two-legged skeleton with known bone names can take these clips.
For every other body there is a third model, UniMate: creature.py prepares the
skeleton for it and fits what it writes, unimate_motion.py runs it.

Graphics card: about 2.5 GB with Kimodo. With HY-Motion about 5 GB; its text
model (Qwen3-8B, FP8) runs on the processor, and the ComfyUI process peaked at
17 GB of system memory.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bakelib import Appender, keep_note, shape_of, take_over, write_glb  # noqa: E402
from glblib import accessor, image_bytes, read_glb  # noqa: E402
from riglib import BONES, Rig, draw, edges_of, humanoid, rotation, shortest_turn, skinned, torn_edges, unit  # noqa: E402
from stagelib import Stage, child_failed  # noqa: E402

import beasts  # noqa: E402
import clearance  # noqa: E402
import cloth as nedo_cloth  # noqa: E402
import creature  # noqa: E402
import library  # noqa: E402
import own as own_clips  # noqa: E402
import springs  # noqa: E402
import video  # noqa: E402

STAGE_DIR = Path(__file__).resolve().parent
NODES = STAGE_DIR / "vendor" / "comfy_nodes"
PACK = NODES / "ComfyUI-HyMotion"
MODELS = STAGE_DIR / "vendor" / "comfy_models"
BODY = PACK / "assets" / "dump_wooden"
MODEL_FILES = {
    "dit": "hymotion/HY-Motion-1.0/latest.ckpt",
    "clip": "text_encoders/clip-vit-large-patch14.safetensors",
    "llm": "text_encoders/Qwen3-8B_fp8.safetensors",
}
KIMODO_FILES = ["kimodo/kimodo/model/kimodo_model.py", "kimodo_models/Kimodo-SOMA-RP-v1.2/model.safetensors",
                "kimodo_models/Qwen3-Embedding-0.6B/model.safetensors", "kimodo_models/text-adapter/adapter.safetensors"]
TITLES = {"kimodo": "Kimodo", "hy-motion": "HY-Motion", "unimate": "UniMate", "library": "the clip library"}
KIMODO_LONGEST = 10.0  # seconds; it was trained on clips up to this length
OWN = {"kimodo": {"steps": 100, "guidance": 2.0}, "hy-motion": {"steps": 50, "guidance": 5.0},
       "unimate": {"steps": 50, "guidance": 3.0}}  # when a setting is 0

FPS = 30
# The standard skeleton's 22 body joints: each one's parent. The bones that play their parts are in riglib.BONES, in this order.
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
PELVIS, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE, CHEST, NECK, HEAD = 0, 1, 2, 4, 5, 7, 8, 9, 12, 15
L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 16, 17, 20, 21
MIRROR = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20]  # each joint's partner on the other side
NEEDED = (PELVIS, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE)  # without these bones there is nothing to walk on

LOOP_SKIP = 6  # frames at each end of a clip that a loop may not start or end in
LOOP_SHORTEST = 0.7  # seconds
LOOP_NEAR_BEST = 1.3  # of the pairs of moments this close to the best match, the two furthest apart are used
LOOP_GOOD = 0.03  # metres: every match this close counts as equally good, so a calm idle keeps its length
LOOP_LIMIT = 0.09  # metres on the standard body: a worse match than this is not looped
LOOP_LEAVES_OUT = 0.12  # metres: a loop may not leave out a pose further than this from every pose inside it
TRAVELLING = 0.5  # metres a second on the standard body: a clip that gets faster than this is a walk or a run
STEADY_SHARE = 0.75  # of its full speed: what is slower, at the ends of the clip, is getting going or coming to a stop
STEADY_SHORTEST = 1.7  # seconds of full speed that a loop is looked for in
STANDING_LONGEST = 2.0  # seconds of standing at either end: more than this is part of what was asked for
CLOSE_OVER = 0.5  # seconds over which the difference left at the loop point is spread
STANDING_SPEED = 0.15  # metres a second on the standard body: a loop that travels slower than this stays where it is
CONTACT_SPEED = 0.30  # metres a second on the standard body: a foot slower than this, and low, is on the ground
CONTACT_HEIGHT = 0.05  # metres above the standing height of the ankle
CONTACT_SHORTEST = 3  # frames
PIN_EASE = 4  # frames over which a foot moves on to and off its held place
STRAIGHT = 0.95  # of their full length: how straight the legs of a character drawn in a squat are made
FOOT_LENGTH = 0.33  # of the leg: the standard body's foot. A longer one tips less, in proportion
FOOT_TIPS_LEAST = 0.35  # of what the motion asks
ARMS_OUT = np.radians([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])  # tried in turn
STANCES = (0.0, 0.25, 0.5, 0.75, 1.0)  # share of the modelled foot spread that is kept, tried in turn
INSIDE = 0.05  # share of a hand and forearm, or of a lower leg, that may be inside the rest of the body
INSIDE_WARN = 0.10  # of a hand, over the whole clip
NOT_AN_ANIMAL = "These clips are made for people, and this skeleton is not a person's, so they were left out: {clips}."
NO_ANIMAL = "These clips for animals were left out, because {why}: {clips}."
FLOOR_WARN = 0.05  # of the character's height: a clip in which something reaches further below the floor gets a warning
ROOM_FRAMES, ROOM_POINTS = 8, 90  # what the search for room looks at: moments of the clip, and points on each limb
TILE = 300
SHOTS = 6


def outputs_of(stage: Stage, name: str) -> dict:
    path = stage.job_dir / name / "result.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text()).get("outputs", {})


def metrics_of(stage: Stage, name: str) -> dict:
    path = stage.job_dir / name / "result.json"
    return json.loads(path.read_text()).get("metrics", {}) if path.is_file() else {}


def clips_wanted(text: str) -> list[tuple[str, str]]:
    """``Walk: A person walks forward; Wave: A person waves`` as (name, description) pairs."""
    out, seen = [], set()
    for part in re.split(r"[;\n]+", text):
        part = part.strip()
        if not part:
            continue
        name, _, prompt = part.partition(":")
        if not prompt.strip():
            name, prompt = " ".join(part.split()[:3]), part
        name = re.sub(r"[^A-Za-z0-9 _-]+", "", name).strip()[:32] or f"Clip {len(out) + 1}"
        base, n = name, 1
        while name.lower() in seen:
            n += 1
            name = f"{base} {n}"
        seen.add(name.lower())
        out.append((name, prompt.strip()))
    return out


def floor_warnings(clips: list[dict]) -> list[str]:
    """Which clips go through the floor, and what to do about it."""
    deep = {clip["name"]: clip["metrics"]["below_floor"] for clip in clips if (clip["metrics"].get("below_floor") or 0.0) > FLOOR_WARN}
    if not deep:
        return []
    return [f"The character sinks into the floor in {', '.join(deep)}, by up to {max(deep.values()):.0%} of its height. If it is an animal or has "
            'a tail or wings, write its clips as for a creature, beginning with "it": "Walk: it walks forward".']


# -- rotations -------------------------------------------------------------------


def from_rot6d(x: np.ndarray) -> np.ndarray:
    """The model's six numbers for a rotation, as a matrix."""
    a, b = x[..., 0::2], x[..., 1::2]
    first = unit(a)
    second = unit(b - (first * b).sum(-1, keepdims=True) * first)
    return np.stack([first, second, np.cross(first, second)], axis=-1)


def frame_of(up: np.ndarray, side: np.ndarray) -> np.ndarray:
    """A rotation whose second axis is ``up`` and whose first is as near ``side`` as that allows."""
    y = unit(up)
    x = unit(side - (side * y).sum(-1, keepdims=True) * y)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def part_of(turn: np.ndarray, share: np.ndarray) -> np.ndarray:
    """``share`` of each rotation: none of it at 0, all of it at 1."""
    from scipy.spatial.transform import Rotation

    vector = Rotation.from_matrix(turn.reshape(-1, 3, 3)).as_rotvec().reshape(turn.shape[:-2] + (3,))
    scaled = vector * np.asarray(share)[..., None]
    return Rotation.from_rotvec(scaled.reshape(-1, 3)).as_matrix().reshape(turn.shape)


def quaternions(matrices: np.ndarray) -> np.ndarray:
    """Rotations over time as x, y, z, w, without the sign flips that would make a player turn the long way round."""
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(matrices).as_quat()
    flip = np.cumprod(np.where((q[1:] * q[:-1]).sum(axis=1) < 0, -1.0, 1.0))
    q[1:] *= flip[:, None]
    return q


def heading(root: np.ndarray) -> np.ndarray:
    """Which way the body faces, as an angle about the upright axis; 0 is towards the viewer (+Z)."""
    forward = root[..., :, 2]
    return np.unwrap(np.arctan2(forward[..., 0], forward[..., 2]))


def about_upright(angle: np.ndarray) -> np.ndarray:
    c, s, zero, one = np.cos(angle), np.sin(angle), np.zeros_like(angle), np.ones_like(angle)
    return np.stack([np.stack([c, zero, s], -1), np.stack([zero, one, zero], -1), np.stack([-s, zero, c], -1)], -2)


# -- the standard body and a clip on it ----------------------------------------------


class Body:
    """The motion model's skeleton at rest: arms straight out, facing +Z, in metres."""

    def __init__(self, joints: np.ndarray, floor: float) -> None:
        self.joints, self.floor = joints, floor
        self.offsets = self.joints - np.where(np.array(PARENTS)[:, None] >= 0, self.joints[PARENTS], 0.0)

    @classmethod
    def standard(cls) -> Body:
        """The one HY-Motion uses."""
        joints = np.frombuffer((BODY / "j_template.bin").read_bytes(), dtype=np.float32).reshape(-1, 3).astype(np.float64)
        parents = np.frombuffer((BODY / "kintree.bin").read_bytes(), dtype=np.int32)
        if list(parents[:22]) != PARENTS:
            raise SystemExit("animate: the motion model's skeleton is not the one this stage was written for")
        skin = np.frombuffer((BODY / "v_template.bin").read_bytes(), dtype=np.float32).reshape(-1, 3)
        return cls(joints[:22], float(skin[:, 1].min()))

    def placed(self, turns: np.ndarray, root: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each joint's rotation in the world and its position, from the turns at the joints and where the pelvis is."""
        world = np.empty_like(turns)
        at = np.empty(turns.shape[:2] + (3,))
        world[:, 0], at[:, 0] = turns[:, 0], root
        for j in range(1, 22):
            p = PARENTS[j]
            world[:, j] = world[:, p] @ turns[:, j]
            at[:, j] = at[:, p] + world[:, p] @ self.offsets[j]
        return world, at


def read_clip(path: Path) -> tuple[Body, np.ndarray, np.ndarray, float]:
    """A clip as written by either motion model: the skeleton it is on, turns [frames, 22, 3, 3], pelvis position
    [frames, 3] with the floor at height 0, and how far the model's own joint positions are from the ones worked out
    here (a check on the conventions)."""
    data = np.load(path)
    if "world" in data:
        body, world = Body(data["rest"], float(data["sole"])), data["world"].astype(np.float64)
        turns = world.copy()
        turns[:, 1:] = np.swapaxes(world[:, PARENTS[1:]], -1, -2) @ world[:, 1:]
        theirs = data["at"].astype(np.float64)
        told = [j for j in range(22) if j != HEAD]  # Kimodo has a second neck joint below the head, left out here
    else:
        body, turns = Body.standard(), from_rot6d(data["rot6d"].astype(np.float64))[:, :22]
        theirs, told = data["keypoints3d"][:, :22].astype(np.float64), list(range(22))
    root = theirs[:, 0]
    _, at = body.placed(turns, root)
    return body, turns, root, float(np.abs(at - theirs)[:, told].max())


# -- looping ----------------------------------------------------------------------------


def looks(turns: np.ndarray, root: np.ndarray, body: Body) -> np.ndarray:
    """What two moments are compared by: where each joint is around the pelvis, how fast it moves, and how high the
    pelvis is, all as seen from the body's own heading. [frames, numbers], in metres."""
    world, at = body.placed(turns, root)
    back = about_upright(-heading(world[:, 0]))
    around = np.einsum("tab,tjb->tja", back, at - at[:, :1])
    speed = np.einsum("tab,tjb->tja", back, np.gradient(at, axis=0)) * 3.0  # the distance covered in a tenth of a second
    return np.concatenate([around.reshape(len(at), -1), speed.reshape(len(at), -1), at[:, :1, 1]], axis=1) / np.sqrt(22.0)


def find_loop(look: np.ndarray) -> tuple[int, int, float] | None:
    """Two moments that match, as far apart as a good match allows, with nothing of the motion left outside them:
    every pose of the clip must have one like it between the two (a walk's cycles have; a jump next to a stretch
    of standing has not, and then only a loop that takes in the jump will do). Returns the frames and how far
    apart the two moments look, or None when there is no such pair."""
    count, shortest = len(look), int(LOOP_SHORTEST * FPS)
    first, last = np.arange(LOOP_SKIP, count - LOOP_SKIP - shortest), np.arange(LOOP_SKIP + shortest, count - LOOP_SKIP)
    if not len(first):
        return None
    apart = np.linalg.norm(look[first][:, None] - look[last][None], axis=2)
    apart[last[None] - first[:, None] < shortest] = np.inf
    # How unlike anything inside each candidate loop the poses left outside it are.
    pose = np.concatenate([look[:, :66], look[:, -1:] * np.sqrt(22.0)], axis=1)[LOOP_SKIP:count - LOOP_SKIP]
    unlike = np.linalg.norm(pose[:, None] - pose[None], axis=2)
    left_out = np.zeros_like(apart)
    for i in range(len(first)):  # frame numbers below count from LOOP_SKIP
        nearest = np.minimum.accumulate(unlike[:, i:], axis=1)  # [pose, loop end - loop start]
        before = nearest[:i].max(axis=0) if i else np.zeros(nearest.shape[1])
        after = np.where(np.tri(nearest.shape[1], k=-1, dtype=bool), nearest[i:], 0.0).max(axis=0)
        left_out[i] = np.maximum(before, after)[np.maximum(last - LOOP_SKIP - i, 0)]  # ends before the start are ruled out above
    apart[left_out > LOOP_LEAVES_OUT] = np.inf
    if not np.isfinite(apart).any():
        return None
    good = apart <= max(LOOP_NEAR_BEST * apart.min(), LOOP_GOOD)
    length = np.where(good, last[None] - first[:, None], -1)
    i, j = np.unravel_index(np.argmax(length - apart * 1e-3), length.shape)
    return int(first[i]), int(last[j]), float(apart[i, j])


def steady(root: np.ndarray) -> tuple[int, int]:
    """The frames of a walk or a run without getting going at the start and coming to a stop at the end, which a loop
    must not repeat. The whole clip when it does not travel, or does something else as well."""
    count, around = len(root), FPS // 3
    step = np.linalg.norm(np.diff(root[:, [0, 2]], axis=0), axis=1) * FPS
    speed = np.convolve(np.pad(step, (around, around + 1), mode="edge"), np.ones(2 * around + 1) / (2 * around + 1), mode="valid")
    full = float(np.percentile(speed, 80))
    edges = np.flatnonzero(np.diff(np.r_[False, speed >= STEADY_SHARE * full, False].astype(int)))
    lengths = edges[1::2] - edges[::2]
    best = int(np.argmax(lengths))
    first, last = int(edges[2 * best]), int(edges[2 * best + 1])
    others = np.delete(lengths, best)
    standing = speed < 0.1 * full
    if (full < TRAVELLING or last - first < STEADY_SHORTEST * FPS or others.max(initial=0) > FPS // 2
            or max(standing[:first].sum(), standing[last:].sum()) > STANDING_LONGEST * FPS):
        return 0, count
    return first, last


def animal_looks(clip: dict) -> np.ndarray:
    """The same for a clip on any skeleton: of its 22 joints that move most, on a body as long as the standard one is tall."""
    at, turns = clip["at"], clip["world"][:, list(clip["parents"]).index(-1)]
    at = at * (video.TALL / float(np.ptp(clip["rest"], axis=0).max()))
    root = at[:, [list(clip["parents"]).index(-1)]]
    around = np.einsum("tab,tjb->tja", about_upright(-heading(turns)), at - root)
    most = np.argsort(-around.std(axis=0).sum(axis=1))[np.arange(22) % around.shape[1]]
    speed = np.gradient(around[:, most], axis=0) * 3.0
    return np.concatenate([around[:, most].reshape(len(at), -1), speed.reshape(len(at), -1), root[:, 0, 1:2]], axis=1) / np.sqrt(22.0)


def animal_loop(clip: dict) -> tuple[dict, float | None]:
    """The part of an animal's clip that repeats, with its ends made to meet, and how well they did; the whole clip and
    None when nothing repeats."""
    order, parents = [], list(clip["parents"])
    while len(order) < len(parents):
        order += [k for k in range(len(parents)) if k not in order and (parents[k] < 0 or parents[k] in order)]
    top = parents.index(-1)
    size = video.TALL / float(np.ptp(clip["rest"], axis=0).max())
    first, last = steady(clip["at"][:, top] * size)
    found = find_loop(animal_looks(clip)[first:last])
    if not found or found[2] > LOOP_LIMIT:
        return clip, None
    world, root = closed(clip["world"].astype(np.float64), clip["at"][:, top].astype(np.float64) * size, found[0] + first, found[1] + first)
    at = np.empty(world.shape[:2] + (3,))
    for k in order:
        p = parents[k]
        at[:, k] = root / size if p < 0 else at[:, p] + world[:, p] @ (clip["rest"][k] - clip["rest"][p]).astype(np.float64)
    return {**clip, "world": world, "at": at}, found[2]


def closed(turns: np.ndarray, root: np.ndarray, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """Frames a to b with the last made the same pose as the first: what differs is spread over the last half second."""
    turns, root = turns[a:b + 1].copy(), root[a:b + 1].copy()
    count = len(turns) - 1
    over = max(2, min(count // 2, int(CLOSE_OVER * FPS)))
    x = np.clip((np.arange(count + 1) - (count - over)) / over, 0.0, 1.0)
    share = x * x * (3.0 - 2.0 * x)
    missing = turns[0] @ np.swapaxes(turns[-1], -1, -2)
    turns = part_of(np.broadcast_to(missing, turns.shape), np.broadcast_to(share[:, None], turns.shape[:2])) @ turns
    root[:, 1] += share * (root[0, 1] - root[-1, 1])
    if np.linalg.norm((root[-1] - root[0])[[0, 2]]) < STANDING_SPEED * count / FPS:
        root += share[:, None] * (root[0] - root[-1])  # standing: the small drift is closed as well
    return turns, root


# -- putting a clip on our skeleton ---------------------------------------------------------


class Fit:
    """How the model's skeleton relates to the standard one: which bone plays which joint, the rotation that takes
    each bone's rest pose to the standard rest pose, and the sizes that travel and foot height are scaled by."""

    def __init__(self, rig: Rig, convention: str, body: Body, weights: np.ndarray) -> None:
        at = {name: k for k, name in enumerate(rig.names)}
        link = [at.get(name, -1) for name in BONES[convention]]
        missing = [BONES[convention][j] for j in NEEDED if link[j] < 0]
        if missing:
            raise SystemExit(f"animate: the skeleton has no {', '.join(missing)}")
        # Left and right are told by where the legs are, not by what they are called.
        self.sides_swapped = bool(rig.heads[link[L_HIP]][0] < rig.heads[link[R_HIP]][0])
        if self.sides_swapped:
            link = [link[MIRROR[j]] for j in range(22)]
        self.rig, self.body, self.link = rig, body, link
        self.joint_of = {bone: j for j, bone in enumerate(link) if bone >= 0}
        heads, rest = rig.heads, body.joints
        # Some skeletons have a bone above the hips. When it holds some of the surface, or has other bones under it
        # that do, all of that has to go where the hips go; an empty one stays where it is.
        below = set(rig.subtree(link[PELVIS]))
        above = [k for k in range(len(rig.names)) if k not in below]
        self.carried = above if above and weights[:, above].sum() > 0 else []
        self.moving = sorted(below | set(self.carried))

        def next_linked(j: int) -> int | None:
            """The joint below ``j`` on the standard skeleton whose bone the model has and which hangs under j's bone."""
            for child in (c for c in range(22) if PARENTS[c] == j):
                if link[child] >= 0:
                    return child
                deeper = next_linked(child)
                if deeper is not None:
                    return deeper
            return None

        self.align = np.tile(np.eye(3), (len(rig.names), 1, 1))
        for j in range(22):
            bone = link[j]
            if bone < 0:
                continue
            if j == PELVIS or (j == CHEST and link[L_SHOULDER] >= 0 and link[R_SHOULDER] >= 0 and link[NECK] >= 0):
                left, right, top = (L_HIP, R_HIP, next_linked_up(link, PELVIS)) if j == PELVIS else (L_SHOULDER, R_SHOULDER, NECK)
                if top is None:
                    continue
                ours = frame_of(heads[link[top]] - heads[bone], heads[link[left]] - heads[link[right]])
                theirs = frame_of(rest[top] - rest[j], rest[left] - rest[right])
                self.align[bone] = theirs @ ours.T
            elif j in (HEAD, L_ANKLE, R_ANKLE, 10, 11):
                continue  # head, feet and toes keep the way they were modelled
            elif j in (L_WRIST, R_WRIST):
                self.align[bone] = self.align[link[PARENTS[j]]] if link[PARENTS[j]] >= 0 else np.eye(3)
            else:
                child = next_linked(j)
                if child is not None and np.linalg.norm(heads[link[child]] - heads[bone]) > 1e-6:
                    self.align[bone] = shortest_turn(heads[link[child]] - heads[bone], rest[child] - rest[j])

        self.ground = float(rig.positions[:, 1].min())
        self.middle = (heads[link[L_HIP]] + heads[link[R_HIP]]) / 2
        body_middle = (rest[L_HIP] + rest[R_HIP]) / 2
        legs = ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE))
        long = np.mean([np.linalg.norm(heads[link[b]] - heads[link[a]]) for leg in legs for a, b in zip(leg, leg[1:])]) * 2.0
        ankles = np.mean([heads[link[leg[2]]][1] for leg in legs])
        # How far the hips come up when a character drawn in a squat stands on straight legs.
        self.raised = float(max(0.0, STRAIGHT * long - (self.middle[1] - ankles)))
        self.scale = float((self.middle[1] + self.raised - self.ground) / (body_middle[1] - body.floor))
        self.legs = []
        for hip, knee, ankle in legs:
            under_hip = (heads[link[hip]] - self.middle)[0] - self.scale * (rest[hip] - body_middle)[0]
            spread = (heads[link[ankle]] - self.middle) - self.scale * (rest[ankle] - body_middle)
            sole = rig.positions[weights[:, rig.subtree(link[ankle])].sum(axis=1) > 0.6] - heads[link[ankle]]
            foot = float(np.ptp(sole[:, [0, 2]], axis=0).max()) / long if len(sole) else 0.0
            self.legs.append({
                "joints": (hip, knee, ankle), "bones": (link[hip], link[knee], link[ankle]),
                "thigh": float(np.linalg.norm(heads[link[knee]] - heads[link[hip]])),
                "shin": float(np.linalg.norm(heads[link[ankle]] - heads[link[knee]])),
                "ankle_height": float(heads[link[ankle]][1] - self.ground),
                "body_ankle_height": float(rest[ankle][1] - body.floor),
                # From the foot under the hip, as in the motion, to where it was modelled.
                "under_hip": np.array([under_hip, 0.0, 0.0]), "modelled": np.array([spread[0], 0.0, spread[2]]),
                "tips": float(np.clip(FOOT_LENGTH / max(foot, 1e-6), FOOT_TIPS_LEAST, 1.0)),
                # The part of the surface the foot carries, around the ankle: what must not go through the floor.
                "sole": sole,
            })
        self.room = Room(self, weights)


def inside(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Which points lie inside a surface of triangles [faces, 3, 3], by how much of the view around them it fills. The
    surface may have holes, such as where an arm was left out."""
    if not len(points) or not len(corners):
        return np.zeros(len(points), dtype=bool)
    sides = corners[None].astype(np.float32) - points[:, None, None].astype(np.float32)
    a, b, c = sides[:, :, 0], sides[:, :, 1], sides[:, :, 2]
    la, lb, lc = (np.sqrt((v * v).sum(-1)) for v in (a, b, c))
    solid = (a * np.cross(b, c)).sum(-1)
    flat = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
    return np.abs(np.arctan2(solid, flat).sum(axis=1)) / (2.0 * np.pi) > 0.5


class Room:
    """Whether the limbs run into the rest of the body: which points to look at, and which faces they must stay out of."""

    def __init__(self, fit: Fit, weights: np.ndarray) -> None:
        rig, link = fit.rig, fit.link
        self.rig, self.weights = rig, weights

        def held_by(*joints: int) -> np.ndarray:
            bones = sorted({k for j in joints if link[j] >= 0 for k in rig.subtree(link[j])})
            return weights[:, bones].sum(axis=1)

        def some(share: np.ndarray, faces: np.ndarray) -> np.ndarray:
            """Points a limb carries, evenly picked, without those that are inside already as modelled."""
            found = np.flatnonzero(share > 0.6)
            found = found[np.linspace(0, len(found) - 1, min(len(found), ROOM_POINTS)).astype(int)] if len(found) else found
            return found[~inside(rig.positions[found], rig.positions[faces])]

        self.arms = link[L_SHOULDER] >= 0 and link[R_SHOULDER] >= 0
        trunk = rig.faces[(held_by(L_SHOULDER, R_SHOULDER)[rig.faces] < 0.3).all(axis=1)]
        # Each entry: the points, and the faces they must stay out of.
        self.limbs = {}
        for name, joints in (("left arm", (18, L_WRIST)), ("right arm", (19, R_WRIST)), ("left hand", (L_WRIST,)), ("right hand", (R_WRIST,))):
            self.limbs[name] = (some(held_by(*joints), trunk), trunk)
        for name, knee, other in (("left leg", L_KNEE, R_HIP), ("right leg", R_KNEE, L_HIP)):
            faces = rig.faces[(held_by(other)[rig.faces] > 0.6).all(axis=1)]
            self.limbs[name] = (some(held_by(knee), faces), faces)

    def shares(self, result: dict, names: tuple[str, ...], frames: int = ROOM_FRAMES) -> np.ndarray:
        """For each limb named, the share of it that is inside the body at moments spread over the clip. [limbs, moments]"""
        turn, at = result["fixed"]
        moments = np.unique(np.linspace(0, len(turn) - 1, frames).astype(int))
        out = np.zeros((len(names), len(moments)))
        for m, t in enumerate(moments):
            shape = skinned(self.rig, self.weights, turn[t], at[t])
            for n, name in enumerate(names):
                points, faces = self.limbs[name]
                out[n, m] = inside(shape[points], shape[faces]).mean() if len(points) else 0.0
        return out


def next_linked_up(link: list[int], j: int) -> int | None:
    """The first joint up the spine from ``j`` whose bone the model has."""
    for k in (3, 6, 9, 12, 15):
        if k > j and link[k] >= 0:
            return k
    return None


def positions(fit: Fit, turn: np.ndarray, hips_at: np.ndarray) -> np.ndarray:
    """Where every bone's joint is, from the bones' rotations and the position of the hips. [frames, bones, 3]."""
    rig, hips = fit.rig, fit.link[PELVIS]
    at = np.empty(turn.shape[:2] + (3,))
    for k in rig.order():
        p = rig.parents[k]
        if k == hips:
            at[:, k] = hips_at
        elif k in fit.carried:
            at[:, k] = hips_at + turn[:, hips] @ (rig.heads[k] - rig.heads[hips])
        elif p < 0:
            at[:, k] = rig.heads[k]
        else:
            at[:, k] = at[:, p] + turn[:, p] @ (rig.heads[k] - rig.heads[p])
    return at


def contacts(height: np.ndarray, flat: np.ndarray, rest_height: float) -> np.ndarray:
    """For each frame, whether the foot is on the ground: low and slow. Short flickers either way are removed."""
    speed = np.linalg.norm(np.gradient(flat, axis=0), axis=1) * FPS
    on = (speed < CONTACT_SPEED) & (height < rest_height + CONTACT_HEIGHT)
    for value in (False, True):  # first close short gaps, then drop short contacts
        edges = np.flatnonzero(np.diff(np.r_[False, on == value, False].astype(int)))
        for start, end in zip(edges[::2], edges[1::2]):
            if end - start < CONTACT_SHORTEST and start > 0 and end < len(on):
                on[start:end] = not value
    return on


def held(goal: np.ndarray, on: np.ndarray, floor_height: float) -> np.ndarray:
    """The ankle's path with every stretch of contact held at one place on the ground, eased in and out."""
    out = goal.copy()
    edges = np.flatnonzero(np.diff(np.r_[False, on, False].astype(int)))
    pull = np.zeros(len(goal))
    place = np.zeros_like(goal)
    for start, end in zip(edges[::2], edges[1::2]):
        spot = np.array([goal[start:end, 0].mean(), floor_height, goal[start:end, 2].mean()])
        for t in range(max(0, start - PIN_EASE), min(len(goal), end + PIN_EASE)):
            x = 1.0 if start <= t < end else 1.0 - (start - t if t < start else t - end + 1) / (PIN_EASE + 1)
            if x > pull[t]:
                pull[t], place[t] = x, spot
    ease = pull * pull * (3.0 - 2.0 * pull)
    return out + ease[:, None] * (place - out)


def retarget(fit: Fit, turns: np.ndarray, root: np.ndarray, loop: bool, lock_feet: bool, arms_out: tuple[float, float] = (0.0, 0.0),
             stance: float = 0.0) -> dict:
    """The clip on the model's skeleton, with the arms held out by these angles and this share of the modelled foot
    spread. Returns each bone's rotation away from rest [frames, bones, 3, 3] and its
    joint's position, with and without the foot work, and which frames each foot is on the ground."""
    from scipy.spatial.transform import Rotation

    rig, body, link, scale = fit.rig, fit.body, fit.link, fit.scale
    world, at = body.placed(turns, root)
    frames = len(turns)
    facing = about_upright(heading(world[:, 0]))
    for leg in fit.legs:
        if leg["tips"] < 1.0:  # a long foot on a short leg: tipped as far as a person's it would push the leg up
            ankle = leg["joints"][2]
            before = world[:, ankle].copy()
            level = np.swapaxes(facing, -1, -2) @ before
            world[:, ankle] = facing @ part_of(level, np.full(frames, leg["tips"]))
            world[:, ankle + 3] = world[:, ankle] @ np.swapaxes(before, -1, -2) @ world[:, ankle + 3]
    turn = np.empty((frames, len(rig.names), 3, 3))
    for k in rig.order():
        if k in fit.joint_of:
            turn[:, k] = world[:, fit.joint_of[k]] @ fit.align[k]
        elif rig.parents[k] >= 0:
            turn[:, k] = turn[:, rig.parents[k]]
        else:
            turn[:, k] = np.eye(3)

    for shoulder, angle, side in ((L_SHOULDER, arms_out[0], 1.0), (R_SHOULDER, arms_out[1], -1.0)):
        if angle:  # about the chest's forward axis; an arm that is raised already is left where it is
            chest, upper = world[:, CHEST], world[:, shoulder] @ unit(body.offsets[shoulder + 2])
            hangs = np.clip(-(upper * chest[:, :, 1]).sum(axis=1) / 0.5, 0.0, 1.0)
            out = Rotation.from_rotvec(chest[:, :, 2] * (side * angle * hangs)[:, None]).as_matrix()
            bones = rig.subtree(link[shoulder])
            turn[:, bones] = out[:, None] @ turn[:, bones]

    hips = link[PELVIS]
    turn[:, fit.carried] = turn[:, [hips]]
    middle = (at[:, L_HIP] + at[:, R_HIP]) / 2
    shift = np.array([fit.middle[0] - scale * middle[0, 0], fit.ground, fit.middle[2] - scale * middle[0, 2]])
    hips_at = shift + scale * middle - np.einsum("tab,b->ta", turn[:, hips], fit.middle - rig.heads[hips])
    plain = positions(fit, turn, hips_at)
    travel = scale * (at[-1, 0] - at[0, 0]) * np.array([1.0, 0.0, 1.0]) if loop else np.zeros(3)
    travel[np.abs(travel) < 1e-9] = 0.0

    turn_fixed = turn.copy()
    grounded = []
    for leg in fit.legs:
        hip, knee, ankle = leg["joints"]
        b_hip, b_knee, b_ankle = leg["bones"]
        goal = shift + scale * at[:, ankle] + np.einsum("tab,b->ta", facing, leg["under_hip"] + stance * (leg["modelled"] - leg["under_hip"]))
        goal[:, 1] = fit.ground + leg["ankle_height"] + scale * (at[:, ankle, 1] - leg["body_ankle_height"])
        on = contacts(at[:, ankle, 1], at[:, ankle][:, [0, 2]], leg["body_ankle_height"])
        if lock_feet:
            if loop:  # three laps end to end, so a contact that runs through the loop point is held as one
                laps = np.concatenate([goal[:-1] + lap * travel for lap in (-1, 0, 1)] + [goal[-1:] + travel])
                on_laps = np.r_[np.tile(on[:-1], 3), on[-1]]
                goal = held(laps, on_laps, fit.ground + leg["ankle_height"])[frames - 1:2 * frames - 1]
            else:
                goal = held(goal, on, fit.ground + leg["ankle_height"])
        grounded.append(on)
        if len(leg["sole"]):  # a foot that points down is lifted until its lowest point is on the floor
            foot = turn[:, b_ankle]
            lowest = goal[:, 1] + np.einsum("tb,nb->tn", foot[:, 1, :], leg["sole"]).min(axis=1)
            goal[:, 1] += np.maximum(fit.ground - lowest, 0.0)

        # Two-bone solve: the knee goes where the two lengths allow, on the side the source knee points to.
        start = plain[:, b_hip]
        reach = goal - start
        far = np.linalg.norm(reach, axis=1)
        low, high = abs(leg["thigh"] - leg["shin"]) * 1.02 + 1e-6, (leg["thigh"] + leg["shin"]) * 0.998
        length = np.clip(far, low, high)
        along = reach / np.maximum(far, 1e-9)[:, None]
        hint = unit(plain[:, b_knee] - start) + 0.3 * (world[:, hip] @ np.array([0.0, 0.0, 1.0]))
        pole = unit(hint - (hint * along).sum(1, keepdims=True) * along)
        near = (leg["thigh"] ** 2 - leg["shin"] ** 2 + length ** 2) / (2 * length)
        out = np.sqrt(np.maximum(leg["thigh"] ** 2 - near ** 2, 0.0))
        knee_at = start + near[:, None] * along + out[:, None] * pole
        ankle_at = start + length[:, None] * along
        turn_fixed[:, b_hip] = shortest_turn(plain[:, b_knee] - start, knee_at - start) @ turn[:, b_hip]
        turn_fixed[:, b_knee] = shortest_turn(plain[:, b_ankle] - plain[:, b_knee], ankle_at - knee_at) @ turn[:, b_knee]
        # Bones between or beside these (a twist bone, say) go with the bone above them.
        for k in rig.subtree(b_hip)[1:]:
            if k not in fit.joint_of:
                turn_fixed[:, k] = turn_fixed[:, rig.parents[k]]
    return {"plain": (turn, plain), "fixed": (turn_fixed, positions(fit, turn_fixed, hips_at)), "grounded": grounded,
            "travel": travel}


def with_room(fit: Fit, turns: np.ndarray, root: np.ndarray, loop: bool, lock_feet: bool) -> tuple[dict, dict]:
    """The clip on the model's skeleton with the arms and feet just far enough out, and what that took."""
    def tried(arms: tuple[float, float], stance: float) -> dict:
        return retarget(fit, turns, root, loop, lock_feet, arms, stance)

    def first_free(worst: list[float]) -> int:
        """The first try without trouble; when none is, the first that is about as good as the best."""
        free = [i for i, share in enumerate(worst) if share <= INSIDE]
        return free[0] if free else next(i for i, share in enumerate(worst) if share <= min(worst) + 0.02)

    worst = []
    for stance in STANCES:
        worst.append(float(fit.room.shares(tried((0.0, 0.0), stance), ("left leg", "right leg")).max()))
        if worst[-1] <= INSIDE:
            break
    stance = STANCES[first_free(worst)]
    angles = [0.0, 0.0]
    if fit.room.arms:
        sides: list[list[float]] = [[], []]
        for angle in ARMS_OUT:
            shares = fit.room.shares(tried((angle, angle), stance), ("left arm", "right arm")).max(axis=1)
            for side in (0, 1):
                sides[side].append(float(shares[side]))
            if shares.max() <= INSIDE:
                break
        angles = [float(ARMS_OUT[first_free(side)]) for side in sides]
    result = tried((angles[0], angles[1]), stance)
    hands = fit.room.shares(result, ("left hand", "right hand"), 2 * ROOM_FRAMES)
    return result, {
        "arms_held_out_degrees": [round(float(np.degrees(angle))) for angle in angles],
        "stance_kept": stance,
        "hands_inside_body": round(float(hands.mean()), 3),
        "hands_inside_body_worst": round(float(hands.mean(axis=0).max()), 3),
    }


# -- measuring a clip ---------------------------------------------------------------------------


def slide(at: np.ndarray, fit: Fit, grounded: list[np.ndarray]) -> float:
    """How fast the ankles move over the ground while they should be standing on it: heights of the model a second."""
    height = float(np.ptp(fit.rig.positions[:, 1]))
    speeds = []
    for leg, on in zip(fit.legs, grounded):
        path = at[:, leg["bones"][2]][:, [0, 2]]
        speed = np.linalg.norm(np.diff(path, axis=0), axis=1) * FPS / height
        speeds.append(speed[on[1:] & on[:-1]])
    speeds = np.concatenate(speeds)
    return round(float(speeds.mean()), 4) if len(speeds) else 0.0


def below_floor(rig: Rig, weights: np.ndarray, shapes: list[np.ndarray], ground: float) -> tuple[float, str | None]:
    """How far the model reaches below the floor in any frame, as a share of its height, and the bone holding the
    lowest vertex then."""
    height = float(np.ptp(rig.positions[:, 1]))
    lowest, lowest_bone = 0.0, None
    for shape in shapes:
        if shape[:, 1].min() - ground < lowest:
            lowest = float(shape[:, 1].min() - ground)
            lowest_bone = rig.names[int(np.argmax(weights[int(np.argmin(shape[:, 1]))]))]
    return round(-lowest / height, 4), lowest_bone


def measure(fit: Fit, weights: np.ndarray, result: dict, loop: bool) -> tuple[dict, list[np.ndarray]]:
    rig = fit.rig
    turn, at = result["fixed"]
    height = float(np.ptp(rig.positions[:, 1]))
    edges = edges_of(rig.faces)
    lengths = np.maximum(np.linalg.norm(rig.positions[edges[:, 0]] - rig.positions[edges[:, 1]], axis=1), 1e-12)
    torn, shapes = 0.0, []
    for t in range(len(turn)):
        shape = skinned(rig, weights, turn[t], at[t])
        shapes.append(shape)
        if t % 2 == 0:
            torn = max(torn, float(lengths[torn_edges(rig.positions, shape, edges, lengths)].sum() / lengths.sum()))
    lowest, lowest_bone = below_floor(rig, weights, shapes, fit.ground)
    reach = [np.linalg.norm(at[:, leg["bones"][2]] - at[:, leg["bones"][0]], axis=1) / (leg["thigh"] + leg["shin"]) for leg in fit.legs]
    out = {
        "frames": len(turn),
        "seconds": round((len(turn) - 1) / FPS, 2),
        "foot_on_ground_share": round(float(np.mean(result["grounded"])), 3),
        "foot_slide_before": slide(result["plain"][1], fit, result["grounded"]),
        "foot_slide": slide(at, fit, result["grounded"]),
        "torn_edges_worst_frame": round(torn, 4),
        "below_floor": lowest,
        "below_floor_part": lowest_bone,
        "legs_fully_stretched_share": round(float(np.mean(np.array(reach) > 0.997)), 3),
    }
    if loop:
        out["loop_gap"] = round(float(np.abs(shapes[-1] - result["travel"] - shapes[0]).max() / height), 5)
    return out, shapes


# -- writing ---------------------------------------------------------------------------------------


def tracks(fit: Fit, turn: np.ndarray, at: np.ndarray) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Each bone's rotation inside the bone above it, as the file stores it, for the bones that move; and in the same
    way the position of the hips, and of a bone above them that moves with them."""
    rig = fit.rig
    rest = rig.rest_world[:, :3, :3]
    world = turn @ rest
    out: dict[int, np.ndarray] = {}
    driven = set(getattr(fit, "joint_of", ()))
    for k, p in enumerate(rig.parents):
        # A bone the motion does not drive that only follows its parent has no track. Tested on the turns themselves: a
        # blended turn is not quite a rotation, which leaves such a bone a little off its rest, enough for a track of its
        # own, and a bone with a track is never left to swing (springs.py). A driven bone, such as a head held in line
        # with the neck, keeps its track, so that it is not swung.
        if p >= 0 and k not in driven and np.array_equal(turn[:, k], turn[:, p]):
            continue
        above = world[:, p] if p >= 0 else np.broadcast_to(rig.above_world[k][:3, :3], world[:, k].shape)
        local = np.swapaxes(above, -1, -2) @ world[:, k]
        at_rest = (rest[p] if p >= 0 else rig.above_world[k][:3, :3]).T @ rest[k]
        if np.abs(local - at_rest).max() > 1e-6:
            out[k] = quaternions(local)
    place = {}
    for k in {fit.link[PELVIS], *(k for k in fit.carried if rig.parents[k] < 0)}:
        p = rig.parents[k]
        if p >= 0:
            place[k] = np.einsum("tba,tb->ta", world[:, p], at[:, k] - at[:, p])
        else:
            above = rig.above_world[k]
            place[k] = (at[:, k] - above[:3, 3]) @ above[:3, :3]
    return out, place


def keyed_alike(nodes: list[dict], joint_nodes: list[int], clips: list[dict]) -> None:
    """Every clip keys every bone that any clip keys, holding the bone's rest where it has no motion of its own. A player
    leaves a bone a clip does not key where the last clip put it: Blender does, and so did the dancer's jog, swung on
    springs after a walk NeDO had moved the cloth bones in, torn to shreds by the walk's last places."""
    for what, rest_of in (("place", lambda node: node.get("translation", [0.0, 0.0, 0.0])),
                          ("tracks", lambda node: node.get("rotation", [0.0, 0.0, 0.0, 1.0]))):
        bones = set().union(*(clip[what] for clip in clips)) if clips else set()
        for clip in clips:
            for k in bones - set(clip[what]):
                clip[what][k] = np.tile(np.asarray(rest_of(nodes[joint_nodes[k]]), np.float32), (clip["frames"], 1))


def write_animated(path: Path, source: Path, fit: Fit, clips: list[dict]) -> None:
    doc, blob = read_glb(source)
    doc.pop("animations", None)
    add = Appender(doc, blob)
    keyed_alike(doc["nodes"], fit.rig.joint_nodes, clips)

    def stored(values: np.ndarray, kind: str, limits: bool = False) -> int:
        values = np.ascontiguousarray(values, dtype=np.float32)
        acc = {"bufferView": add.view(values.tobytes()), "componentType": 5126, "count": len(values), "type": kind}
        if limits:
            acc["min"], acc["max"] = [float(values.min())], [float(values.max())]
        doc["accessors"].append(acc)
        return len(doc["accessors"]) - 1

    animations = []
    for clip in clips:
        times = stored(np.arange(clip["frames"]) / FPS, "SCALAR", limits=True)
        samplers, channels = [], []

        def channel(node: int, what: str, values: np.ndarray, kind: str) -> None:
            samplers.append({"input": times, "output": stored(values, kind), "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": what}})

        for bone, values in clip["place"].items():
            channel(fit.rig.joint_nodes[bone], "translation", values, "VEC3")
        for bone, values in clip["tracks"].items():
            channel(fit.rig.joint_nodes[bone], "rotation", values, "VEC4")
        animations.append({"name": clip["name"], "samplers": samplers, "channels": channels})
    doc["animations"] = animations
    write_glb(path, doc, add.blob())


def vertex_colours(path: Path, count: int) -> np.ndarray:
    """The model's own colour at each vertex, read from its colour texture; grey when it has none."""
    import io

    from PIL import Image

    try:
        doc, blob = read_glb(path)
        prim = next(p for m in doc["meshes"] for p in m["primitives"] if "JOINTS_0" in p["attributes"])
        texture = doc["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        picture = np.asarray(Image.open(io.BytesIO(image_bytes(doc, blob, texture))).convert("RGB"), dtype=np.float64) / 255.0
        uv = accessor(doc, blob, prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
        x = np.clip((uv[:, 0] % 1.0) * picture.shape[1], 0, picture.shape[1] - 1).astype(int)
        y = np.clip((uv[:, 1] % 1.0) * picture.shape[0], 0, picture.shape[0] - 1).astype(int)
        return picture[y, x] ** 0.8
    except (KeyError, StopIteration, OSError, IndexError):
        return np.full((count, 3), 0.78)


def sheet(fit: Fit, clips: list[dict], colours: np.ndarray):
    """One row for each clip: six moments of it, seen a little from the side, and from above for a body without limbs,
    which lies on the ground. The view follows the model."""
    from PIL import Image, ImageDraw

    rig = fit.rig
    size = float(np.ptp(rig.positions, axis=0).max()) * 1.25
    lying = getattr(fit, "limbless", False)
    if lying:  # stretched out it is longer than it was drawn
        size = max(float(np.ptp(shape, axis=0).max()) for clip in clips for shape in clip["shapes"]) * 1.1
    from_above = rotation(np.array([1.0, 0.0, 0.0]), np.radians(50.0))
    out = Image.new("RGB", (TILE * SHOTS, (TILE + 22) * len(clips)), (24, 24, 28))
    pen = ImageDraw.Draw(out)
    usual = size
    for row, clip in enumerate(clips):
        shapes = clip["shapes"]
        if not lying:  # a high jump has to fit in as well
            size = max(usual, (max(float(shape[:, 1].max()) for shape in shapes) - fit.ground) * 1.1)
        for column, t in enumerate(np.linspace(0, len(shapes) - 1, SHOTS).round().astype(int)):
            shape = shapes[t]
            centre = np.array([shape[:, 0].mean(), fit.ground + size * 0.44, shape[:, 2].mean()])
            if lying:
                shape = shape @ from_above.T
                centre = (shape.min(axis=0) + shape.max(axis=0)) / 2
            tile = draw(shape, rig.faces, colours, None, rig.parents, centre, size, views=(-35.0,), view=TILE)
            out.paste(tile, (column * TILE, row * (TILE + 22) + 22))
        note = "loops" if clip["metrics"]["looped"] else "plays once"
        pen.text((8, row * (TILE + 22) + 5), f"{clip['name']}  ({clip['metrics']['seconds']} s, {note})", fill=(235, 235, 235))
    return out


# -- running the model -----------------------------------------------------------------------------------


class Progress:
    """Passes ComfyUI's progress on as one part of this stage's own."""

    def __init__(self, stage: Stage) -> None:
        self.stage, self.name, self.log = stage, stage.name, stage.log

    def progress(self, step: str, fraction: float | None = None, message: str | None = None) -> None:
        self.stage.progress("motion", round(0.05 + 0.75 * (fraction or 0.0), 3), "Writing the motion")


def workflow(wanted: list[tuple[str, str]], params: dict) -> dict:
    graph = {
        "model": {"class_type": "HYMotionDiTLoader", "inputs": {"model_name": "HY-Motion-1.0", "device": "cuda"}},
        "reader": {"class_type": "HYMotionTextEncoderLoader", "inputs": {
            "clip_name": Path(MODEL_FILES["clip"]).name, "llm_name": Path(MODEL_FILES["llm"]).name, "device": "cpu"}},
    }
    for i, (_, prompt) in enumerate(wanted):
        graph[f"text_{i}"] = {"class_type": "HYMotionTextEncode", "inputs": {"text_encoder": ["reader", 0], "text": prompt}}
        graph[f"motion_{i}"] = {"class_type": "HYMotionSampler", "inputs": {
            "dit_model": ["model", 0], "text_embeds": [f"text_{i}", 0], "duration": float(params["seconds"]),
            "seed": params["seed"] + i, "cfg_scale": float(params["guidance"]), "num_samples": 1,
            "validation_steps": params["steps"], "sampler_method": "dopri5", "align_ground": True}}
        graph[f"save_{i}"] = {"class_type": "HYMotionSaveNPZ", "inputs": {
            "motion_data": [f"motion_{i}", 0], "output_dir": "hymotion_npz", "filename_prefix": f"clip{i:02d}"}}
    return graph


def run_hy_motion(stage: Stage, wanted: list[tuple[str, str]], kept: Path) -> list[Path]:
    from comfylib import MODEL_PATHS, Comfy, newest

    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    model_paths = work / "model_paths.yaml"
    model_paths.write_text(MODEL_PATHS.read_text() + f"animate_nodes:\n  base_path: {NODES.parent}\n  custom_nodes: {NODES.name}\n")
    comfy = Comfy(Progress(stage), work, stage.out_dir / "comfy.log", model_paths=model_paths,
                  # The pack fills the text model's layers itself, which ComfyUI's lazy weight loading leaves empty.
                  extra_args=["--models-directory", str(MODELS), "--disable-dynamic-vram"])
    out = []
    try:
        comfy.wait_ready()
        weights = {f"motion_{i}": 20.0 for i in range(len(wanted))} | {"reader": 10.0, "model": 4.0} | {
            f"text_{i}": 6.0 for i in range(len(wanted))}
        comfy.run(workflow(wanted, stage.params), {}, weights, timeout_minutes=30, expected_seconds=60.0 + 45.0 * len(wanted))
        for i in range(len(wanted)):
            written = newest(comfy.dirs["output"], f"clip{i:02d}_", ".npz")
            if not written:
                raise SystemExit(f"animate: the motion model wrote nothing for clip {i + 1}; see animate/comfy.log")
            out.append(Path(shutil.move(written, kept / f"clip{i:02d}.npz")))
    finally:
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)
    return out


def run_kimodo(stage: Stage, wanted: list[tuple[str, str]], kept: Path) -> list[Path]:
    seconds = min(stage.params["seconds"], KIMODO_LONGEST)
    if seconds < stage.params["seconds"]:
        stage.log(f"Kimodo makes clips of up to {KIMODO_LONGEST:.0f} seconds; the length is set to that")
    request = kept / "request.json"
    request.write_text(json.dumps({
        "out": str(kept), "steps": stage.params["steps"], "guidance": stage.params["guidance"],
        "clips": [{"prompt": prompt, "frames": round(seconds * FPS), "seed": stage.params["seed"] + i}
                  for i, (_, prompt) in enumerate(wanted)]}))
    with open(stage.out_dir / "kimodo.log", "w") as log:
        running = subprocess.Popen([sys.executable, str(STAGE_DIR / "kimodo_motion.py"), str(request)],
                                   stdout=subprocess.PIPE, stderr=log, text=True)
        for line in running.stdout:
            log.write(line)
            if line.startswith('{"done"'):
                done = json.loads(line)["done"] / len(wanted)
                stage.progress("motion", round(0.1 + 0.7 * done, 3), "Writing the motion")
    if code := running.wait():
        raise child_failed("animate: Kimodo stopped with an error; see animate/kimodo.log", code, (stage.out_dir / "kimodo.log").read_text(errors="replace"))
    return [kept / f"clip{i:02d}.npz" for i in range(len(wanted))]


def drape_cloth(stage: Stage, rig: Rig, clips: list[dict], weights: np.ndarray, doubts: list[str]) -> dict | None:
    """When the clothes stage asked for NeDO: the cloth simulated through the clips, the result on the cloth bones, and
    the shapes and the floor measured again. Where NeDO is missing or fails, the springs' swing stays, with a warning."""
    made = outputs_of(stage, "clothes")
    path = stage.job_path(made["drape"]) if made.get("drape") else None
    if path is None or not path.is_file() or not clips:
        return None
    if not nedo_cloth.ready():
        doubts.append("NeDO is not set up (scripts/setup-nedo.sh), so the cloth swings on springs.")
        return {"failed": "not set up"}
    try:
        stage.require_free_gpu("cloth", 2000)
    except SystemExit as busy:
        doubts.append(f"The cloth swings on springs: {busy}")
        return {"failed": "the graphics card is busy"}
    stage.progress("cloth", 0.91, "Simulating the cloth with NeDO")
    data = np.load(path)
    draped = nedo_cloth.drape(rig, clips, dict(data), stage.out_dir / "_nedo", stage.log)
    if "failed" in draped:
        doubts.append(f"The cloth swings on springs: {draped['failed']}")
        return draped
    failed = [name for name, row in draped["clips"].items() if "failed" in row]
    for name in failed:
        doubts.append(f"NeDO failed on {name} ({draped['clips'][name]['failed']}), so the cloth swings on springs there.")
    for clip in clips:
        if clip["name"] in draped["clips"] and clip["name"] not in failed:
            clip["shapes"] = springs.shapes(rig, clip, weights)
            clip["metrics"]["below_floor"], clip["metrics"]["below_floor_part"] = below_floor(
                rig, weights, clip["shapes"], float(rig.positions[:, 1].min()))
    return draped


def main() -> None:
    stage = Stage(STAGE_DIR)
    params = stage.params
    if not params["enabled"]:
        stage.finish({}, {"skipped": True})
        return
    rig_out, rig_metrics = outputs_of(stage, "rig"), metrics_of(stage, "rig")
    source = stage.job_path(rig_out["mesh"]) if rig_out.get("mesh") else None
    # the clothes and hair stages' models, when they gave the rigged one cloth or hair cards and their bones
    for name in ("clothes", "hair"):
        made = outputs_of(stage, name)
        if made.get("mesh") and stage.job_path(made["mesh"]).is_file():
            source = stage.job_path(made["mesh"])
    if not source or not source.is_file():
        stage.finish({}, {"skipped": True, "reason": "no rigged model to animate"})
        return
    convention = json.loads((stage.job_dir / "rig" / "result.json").read_text())["params"]["bone_names"]
    rig = Rig(source)
    person = convention in BONES and bool(humanoid(rig, convention)[0])
    wanted = clips_wanted(params["clips"])
    ready, doubts = library.wanted(params["library"]), []
    mine = library.wanted(params.get("own", ""))
    if person and creature.meant(wanted) and stage.model_choice("creatures") != "skip":
        stage.log("the clips are written for a creature, so this upright skeleton is animated as one")
        person = False
    model = "library" if params["model"] == "library" else stage.model_choice("model" if person else "creatures")
    if model == "skip" and not ready and not mine:
        stage.finish({}, {"skipped": True, "reason": "the skeleton is not an upright two-legged one with known bone names, and no "
                          "motion model for other bodies (UniMate) is set up or switched on", "bones": rig_metrics.get("bones")})
        return
    if model in ("library", "skip") and wanted:
        stage.log(f"no motion model was chosen, so these clips are not made: {[name for name, _ in wanted]}")
        wanted = []
    picked = library.picked(ready, {name.lower() for name, _ in wanted}) if ready else []
    videos = [file for file in mine if video.is_video(file)]
    mine = [file for file in mine if file not in videos]
    taken = {name.lower() for name, _ in wanted} | {clip["as"].lower() for clip in picked}
    if mine:
        made, why = own_clips.picked(stage.job_dir / "input" / "clips", mine, taken, stage.out_dir / "_own")
        picked += made
        doubts += why
        taken |= {clip["as"].lower() for clip in made}
    timings: dict[str, float] = {}
    if videos:
        begun = time.monotonic()
        made, why = video.picked(stage, rig, source, rig.weights / np.maximum(rig.weights.sum(axis=1, keepdims=True), 1e-12), person,
                                 convention, videos, taken, PARENTS)
        timings["video"] = round(time.monotonic() - begun, 1)
        picked += made
        doubts += why
    # Clips for people only on a person; clips for animals on any skeleton, fitted by its shape (beasts.py).
    other = [clip["name"] for clip in picked if clip["kind"] == "person" and not person]
    if other:
        stage.log(f"ready clips left out, because they are for people and this skeleton is not a person's: {other}")
        doubts.append(NOT_AN_ANIMAL.format(clips=", ".join(other)))
        picked = [clip for clip in picked if clip["kind"] != "person" or person]
    target = None
    if any(clip["kind"] != "person" for clip in picked):
        try:
            target = beasts.Target(rig)
            stage.log(f"lines of the skeleton: { {name: [rig.names[k] for k in line] for name, line in target.lines.items()} }")
        except ValueError as error:
            doubts.append(NO_ANIMAL.format(why=error, clips=", ".join(clip["name"] for clip in picked if clip["kind"] != "person")))
            picked = [clip for clip in picked if clip["kind"] == "person"]
    if not wanted and not picked:
        stage.finish({}, {"skipped": True, "reason": "no clips that fit this skeleton" if ready or mine or videos else "no clips asked for", "warnings": doubts})
        return
    if not wanted:
        installed = True
    elif model == "unimate":
        installed = all((STAGE_DIR / "vendor" / f).is_file() for f in creature.FILES)
    elif model == "kimodo":
        installed = all((STAGE_DIR / "vendor" / f).is_file() for f in KIMODO_FILES)
    else:
        installed = all((MODELS / f).exists() for f in MODEL_FILES.values()) and all(
            f.is_file() for f in (PACK / "nodes_modular.py", BODY / "j_template.bin"))
    if not installed:
        raise SystemExit(f"animate: {TITLES[model]} is not set up; run `scripts/studio.sh models`")
    for key, own in OWN.get(model, {}).items():
        params[key] = params[key] or own

    started = time.monotonic()

    def lap(name: str) -> None:
        nonlocal started
        timings[name] = round(time.monotonic() - started, 1)
        started = time.monotonic()

    weights = rig.weights / np.maximum(rig.weights.sum(axis=1, keepdims=True), 1e-12)
    guide = None
    if model == "unimate" and wanted:
        known = dict(zip(BONES[convention], BONES["mixamo"])) if convention in BONES else {}
        try:
            guide = creature.Guide(rig, params["clips"], [known.get(name, name) for name in rig.names])
        except ValueError as error:
            stage.finish({}, {"skipped": True, "reason": str(error), "bones": rig_metrics.get("bones")})
            return
        stage.log(f"{guide.kind}: {dict(zip((rig.names[k] for k in guide.bones), guide.labels))}")
    # The motion takes most of the time. For a person it follows from the words alone, for a creature from its skeleton too;
    # when neither changed, as after a new texture, it is fitted again without being written again.
    made_from = {"version": 2 if guide else 1, "model": model, "clips": wanted, "shape": shape_of(source) if guide else None,
                 **{key: params[key] for key in ("seconds", "seed", "steps", "guidance")}}
    same = take_over(stage.job_dir, "animate", "_motion", made_from)
    given = [Path(p) for p in sorted((stage.out_dir / "_motion").glob("clip*.npz"))] if wanted and (same or params["reuse_motion"]) else []
    if len(given) == len(wanted):
        if wanted:
            stage.log("using the motion kept from the last run")
        files = given
    else:
        stage.require_free_gpu("animate", 6000 if model == "hy-motion" else 3500)
        stage.progress("motion", 0.02, f"Starting {TITLES[model]}")
        kept = stage.out_dir / "_motion"
        shutil.rmtree(kept, ignore_errors=True)
        kept.mkdir()
        if guide:
            files = creature.write_motion(stage, guide, wanted, kept)
        else:
            files = (run_kimodo if model == "kimodo" else run_hy_motion)(stage, wanted, kept)
        keep_note(kept, made_from)
    lap("model")
    if picked:
        stage.progress("library", 0.8, "Reading the ready clips")
        files += library.write(picked, stage.out_dir / "_library")
        wanted += [(clip["as"], f"{clip.get('title', library.SOURCE)}: {clip['name']}") for clip in picked]
        lap("library")

    stage.progress("fit", 0.82, "Fitting the motion to the skeleton")
    clips = []
    for (name, prompt), file in zip(wanted, files):
        from_library = next((clip for clip in picked if clip["as"] == name), None)
        if target and from_library and from_library["kind"] != "person":
            made, looped, match = dict(np.load(file)), bool(from_library["loop"] and params["loop"]), None
            if looped:
                made["world"], made["at"] = library.round_trip(made["world"], made["at"])
            elif from_library["loop"] is None and params["loop"]:  # from a video: its loop has to be found
                made, match = animal_loop(made)
                looped = match is not None
            turn, at = target.moved(made)
            clip = creature.settled(rig, weights, turn, at, looped, params["in_place"], target.tail,
                                    target.root, target.limbless, from_library["name"].split("/")[-1])
            if match is not None:
                clip["metrics"]["loop_match"] = round(match, 4)
            fit = guide or target
            rotations, place = tracks(target, clip["turn"], clip["at"])
            clip["metrics"] = {"prompt": prompt, **clip["metrics"]}
            stage.log(f"{name}: {clip['metrics']}")
            clips.append({"name": name, "frames": clip["frames"], "tracks": rotations, "place": place,
                          "metrics": clip["metrics"], "shapes": clip["shapes"]})
            continue
        if guide:
            clip = creature.fitted(guide, weights, file, params["in_place"], f"{name}: {prompt}")
            fit = guide
            rotations, place = tracks(guide, clip["turn"], clip["at"])
            clip["metrics"] = {"prompt": creature.described(prompt, params["loop"] and params["in_place"]), **clip["metrics"]}
            stage.log(f"{name}: {clip['metrics']}")
            clips.append({"name": name, "frames": clip["frames"], "tracks": rotations, "place": place,
                          "metrics": clip["metrics"], "shapes": clip["shapes"]})
            continue
        body, turns, root, check = read_clip(file)
        fit = Fit(rig, convention, body, weights)
        if check > 0.02 and not from_library:
            raise SystemExit(f"animate: the motion file does not follow the expected conventions (off by {check:.3f} m)")
        if check > 0.02:
            # A file's clip may stretch its bones, as a pose made by moving joints does; only its turns are used, on
            # the character's own bones, so it is kept.
            stage.log(f"{name}: the clip moves joints {check:.3f} m away from its own bones' lengths; its turns are used")
        found = None
        if from_library and from_library["loop"] is not None:
            # Its loops are made to repeat already; the other clips play once, as they were made. A clip of your own
            # has its loop found as the made ones have.
            if from_library["loop"] and params["loop"]:
                turns, root = library.round_trip(turns, root)
                found = (0, len(turns) - 1, 0.0)
        elif params["loop"]:
            first, last = steady(root)
            found = find_loop(looks(turns, root, body)[first:last])
            if found:
                found = (found[0] + first, found[1] + first, found[2])
        looped = bool(found and found[2] <= LOOP_LIMIT)
        if looped:
            turns, root = closed(turns, root, found[0], found[1])
        result, room = with_room(fit, turns, root, looped, params["lock_feet"])
        metrics, shapes = measure(fit, weights, result, looped)
        metrics |= room
        turn, at = result["fixed"]
        if looped and params["in_place"]:
            walked = np.linspace(0.0, 1.0, len(at))[:, None] * result["travel"]
            at[:, fit.moving] -= walked[:, None]
            shapes = [shape - step for shape, step in zip(shapes, walked)]
        rotations, place = tracks(fit, turn, at)
        metrics = {"prompt": prompt, "looped": looped, "loop_match": round(found[2], 4) if found else None,
                   "loop_frames": [found[0], found[1]] if looped else None,
                   "travel": [round(float(v), 4) for v in result["travel"]] if looped else None, **metrics}
        stage.log(f"{name}: {metrics}")
        clips.append({"name": name, "frames": len(turn), "tracks": rotations, "place": place, "metrics": metrics, "shapes": shapes})
    lap("fit")

    # Ears, tails, wings and the like that no clip moves swing after the body (springs.py).
    loose = springs.loose_bones(rig, clips, bool(guide and guide.limbless) or bool(target and target.limbless)) if params["secondary"] else []
    if loose:
        stage.progress("swing", 0.9, "Letting the loose parts swing")
        stage.log(f"bones that swing after the body: {[rig.names[k] for k in loose]}")
        for clip in clips:
            clip["metrics"]["swing"] = springs.swing(rig, clip, loose, clip["metrics"]["looped"], params["looseness"])
            # the picture and the floor as the clip is written: a skirt's bones hang straight from the hips until swung
            if any(k in clip["tracks"] for k in loose):
                clip["shapes"] = springs.shapes(rig, clip, weights)
                clip["metrics"]["below_floor"], clip["metrics"]["below_floor_part"] = below_floor(
                    rig, weights, clip["shapes"], float(rig.positions[:, 1].min()))
        lap("swing")

    # The clothes stage's NeDO motion: the cloth simulated through each clip and put back on its bones (cloth.py).
    draped = drape_cloth(stage, rig, clips, weights, doubts)
    if draped:
        lap("cloth")

    # Last, the cloth kept off the arms where a hand went into it, with springs and NeDO alike (clearance.py).
    if nedo_cloth.cloth_bones(rig) and clearance.arm_capsules(rig, nedo_cloth.cloth_bones(rig)):
        stage.progress("cloth", 0.92, "Keeping the cloth off the arms")
        for clip in clips:
            kept = clearance.keep_off_arms(rig, clip, bool(clip["metrics"].get("looped")))
            clip["metrics"]["arms"] = kept
            if kept.get("frames_kept_off"):
                clip["shapes"] = springs.shapes(rig, clip, weights)
                clip["metrics"]["below_floor"], clip["metrics"]["below_floor_part"] = below_floor(
                    rig, weights, clip["shapes"], float(rig.positions[:, 1].min()))
        lap("arms")

    stage.progress("write", 0.93, "Writing the animated model")
    out = stage.out_dir / "animated.glb"
    write_animated(out, source, fit, clips)
    picture = stage.out_dir / "clips.png"
    sheet(fit, clips, vertex_colours(source, len(rig.positions))).save(picture)
    lap("write")

    sunk = [clip["name"] for clip in clips if clip["metrics"].get("hands_inside_body", 0.0) > INSIDE_WARN]
    warnings = [f"The hands still sink into the body in {', '.join(sunk)}."] if sunk else []
    warnings += floor_warnings(clips) + doubts
    stage.finish({"mesh": stage.relative(out), "clips": stage.relative(picture)}, {
        "clips": {clip["name"]: clip["metrics"] for clip in clips},
        "bones_moved": sorted({rig.names[k] for clip in clips for k in clip["tracks"]}),
        "bones_swinging": [rig.names[k] for k in loose],
        "model": model,
        # For the licences that go with the result: the motion model only when it made some of the clips.
        "used_models": [model] * (model != "library" and len(clips) > len(picked)) + ["mesh2motion"] * any("title" not in clip for clip in picked)
        + ["mocapanything", "ben3"] * any(clip.get("title") == video.TITLE for clip in picked)
        + ["nedo"] * any("failed" not in row for row in (draped or {}).get("clips", {}).values()),
        **({"cloth": draped} if draped else {}),
        **({"skeleton": guide.kind if guide else "animal"} if not isinstance(fit, Fit) else {
            "bones_without_a_part": [BONES[convention][j] for j in range(22) if fit.link[j] < 0],
            "sides_swapped": fit.sides_swapped,
            "scale": round(fit.scale, 4)}),
        "bytes": out.stat().st_size,
        "timings": timings,
        "warnings": warnings,
    })


if __name__ == "__main__":
    main()
