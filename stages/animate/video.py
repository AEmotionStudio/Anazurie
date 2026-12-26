"""Videos as a source of motion: what a person or an animal does in one is done by the model.

A video lies beside the animation files of the user's own, in the job's input/clips folder. MoCapAnything V2 watches it
(video_motion.py) and says for every frame where each joint of our own skeleton would be and how it would be turned. It
sees every body a little differently built from how it is, so it is also shown the model itself standing still, from
all round, and only what differs from that is used. The turns come out on the model's own bones, which cannot stretch.

It says nothing of the way covered: that follows from the feet, since what stands on the ground stays where it is."""

from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "rig"))
import beasts  # noqa: E402
from bakelib import keep_note, shape_of, take_over  # noqa: E402
from beastnames import four_legged  # noqa: E402
from glblib import accessor, image_bytes  # noqa: E402
from riglib import BONES, Rig  # noqa: E402
from stagelib import child_failed  # noqa: E402

HERE = Path(__file__).resolve().parent
PYTHON = HERE.parent / "cutout" / ".venv" / "bin" / "python"
FILES = ["mocapanything/models/v2/video2pose2rot/model.py", "mocapanything_models/video2pos2rot_epoch60.pt",
         "mocapanything_models/t5-base/model.safetensors", "mocapanything_models/dinov2-large/model.safetensors"]
TITLE = "Your own video"
KINDS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
NOT_SET_UP = "MoCapAnything V2, which reads the motion from a video, is not set up; choose it under Models. Left out: {clips}."

FPS = 30
ROUND = 12  # pictures of the model standing still, from all round
HELD = 12  # frames each of them is held for
SIZE = 448  # pixels
FAR, WIDE = 2.6, 34.0  # the camera those pictures are taken with: how far away, for a model of size 1, and its angle
MOST_JOINTS = 150  # what the network has room for
# How much of a bone's turn is the network's own rather than worked out from where it puts the joints. Measured on
# twelve clips of four models whose true motion is known: the places are the better ones for legs that carry a person
# and for a tail, the turns for a head, which the places let hang.
OWN_TURNS = {"person": {"head": 1.0, "trunk": 0.5, "arm": 0.5, "leg": 0.0, "tail": 0.0},
             "animal": {"head": 1.0, "trunk": 0.4, "arm": 0.4, "leg": 0.4, "tail": 0.0}}
SMOOTH = 1.0  # frames: the places shake about four times as much as true motion does
SMOOTH_HEADING, SMOOTH_WAY = 4.0, 2.5
TALL = 1.7  # metres: the size a person's clip is given in, which the stage's limits are meant for
SOLES = 0.04  # of the height: what is this near the floor at rest is what it stands on
# What carries the body is near the floor and moves back under it. A video tells the second better than the first.
STANDS, STRIDES = 0.05, 0.01  # of the height; and of the height in a frame
SMOOTH_COURSE = 15.0  # frames over which the direction it walks in is told
TURNS_ROUND = np.radians(60.0)  # a body that turns further than this in a clip keeps the way it faced at the start
LOST, CUT = 0.3, 0.5  # of the frames


def is_video(file: str) -> bool:
    return Path(file).suffix.lower() in KINDS


def set_up() -> bool:
    return PYTHON.is_file() and all((HERE / "vendor" / file).is_file() for file in FILES)


# -- what the network is told of our skeleton -----------------------------------------------------------------


LIMB = {"Shoulder": ("shoulder {s}", "arm"), "Arm": ("arm {s} 01", "arm"), "ForeArm": ("arm {s} 02", "arm"), "Hand": ("hand {s}", "arm"),
        "UpLeg": ("leg {s} 01", "leg"), "Leg": ("leg {s} 02", "leg"), "Foot": ("leg {s} 03", "leg"), "ToeBase": ("leg {s} 04", "leg"),
        "Toe_End": ("leg {s} 05", "leg")}


def word(name: str) -> tuple[str, str] | None:
    """A bone of Mixamo's in the words the network was taught with, and the part of the body it belongs to."""
    if name in ("Hips", "Head", "HeadTop_End"):
        return {"Hips": ("hips", "trunk"), "Head": ("head", "head"), "HeadTop_End": ("head nub", "head")}[name]
    if (m := re.fullmatch(r"(Spine|Neck|Tail)(\d*)", name)):
        kind = m[1].lower()
        return f"{kind} {int(m[2] or 0) + (kind != 'tail'):02d}", {"spine": "trunk", "neck": "head", "tail": "tail"}[kind]
    if (m := re.fullmatch(r"(Left|Right)(.+)", name)):
        side = m[1].lower()
        if m[2] in LIMB:
            return LIMB[m[2]][0].format(s=side), LIMB[m[2]][1]
        if (finger := re.fullmatch(r"Hand[A-Za-z]+(\d)", m[2])):
            return f"finger {side} {int(finger[1]):02d}", "arm"
    return None


def by_shape(rig: Rig) -> dict[int, tuple[str, str]]:
    """The same for a body that has no names to go by, from its build."""
    shape = beasts.body(rig.parents, rig.heads, rig.names)
    main, anchor, limbs = shape["main"], shape["anchor"], shape["limbs"]
    out, place = {}, {k: i for i, k in enumerate(main)}
    front = min((place[limb["joints"][0]] for limb in limbs if limb["joints"][0] in place), default=min(2, len(main) - 1))
    hips = anchor if anchor is not None else len(main) - 1
    front = min(front, hips)
    for i, k in enumerate(main[:front][::-1]):
        last = i == front - 1
        out[k] = ("head" if last else f"neck {i + 1:02d}", "head")
    for i, k in enumerate(main[front:hips][::-1]):
        out[k] = (f"spine {i + 1:02d}", "trunk")
    out[main[hips]] = ("hips" if anchor is not None else "tail nub", "trunk")
    for i, k in enumerate(main[hips + 1:]):
        out[k] = (f"tail {i + 1:02d}", "tail")
    seen: dict[tuple[str, str], int] = {}
    for limb in limbs:
        # Of the legs on a side the front half are arms, as in the network's own animals.
        legs = [other["at"] for other in limbs if other["kind"] == "leg" and other["side"] == limb["side"]]
        kind = "arm" if limb["kind"] == "leg" and sum(at < limb["at"] for at in legs) < len(legs) // 2 else limb["kind"]
        start = seen.get((kind, limb["side"]), 0)
        for i, k in enumerate(limb["joints"][1:]):
            out.setdefault(k, (f"{kind} {limb['side']} {start + i + 1:02d}", "leg" if limb["kind"] == "leg" else "arm"))
        seen[kind, limb["side"]] = start + len(limb["joints"]) - 1
    return out


def words(rig: Rig, person: bool, convention: str) -> tuple[list[str], list[str]]:
    """For every bone a few words that say what it is, and the part of the body it belongs to. A bone of no known part
    (an ear, a toe, cloth) is named after what it hangs from."""
    if person:
        known = dict(zip(BONES[convention], BONES["mixamo"]))
        found = {k: word(known.get(name, name)) for k, name in enumerate(rig.names)}
    else:
        named = four_legged(rig)
        found = {k: word(name) for k, name in named.items()} if named else by_shape(rig)
    found = {k: v for k, v in found.items() if v}
    said, parts, used = [""] * len(rig.names), [""] * len(rig.names), {}
    for k in rig.order():
        above = rig.parents[k]
        if k in found:
            said[k], parts[k] = found[k]
        elif above < 0:
            said[k], parts[k] = "root", "trunk"
        else:
            parts[k] = parts[above]
            side = next((s for s in ("left", "right") if f" {s}" in said[above]), "")
            base = {"head": "ear", "tail": "tail", "trunk": "spine", "leg": f"leg {side}", "arm": f"finger {side}"}[parts[k]].strip()
            used[base] = used.get(base, 4) + 1
            said[k] = f"{base} {used[base]:02d}"
    four = not person and sum(f"{limb} {side} 01" in said for limb in ("arm", "leg") for side in ("left", "right")) == 4
    return [f"quadruped {w}" if four else w for w in said], parts


def about_upright(angle: np.ndarray) -> np.ndarray:
    c, s, zero, one = np.cos(angle), np.sin(angle), np.zeros_like(angle), np.ones_like(angle)
    return np.stack([np.stack([c, zero, s], -1), np.stack([zero, one, zero], -1), np.stack([-s, zero, c], -1)], -2)


class Painter:
    """Small pictures of the model on nothing (RGBA), from any side. Every triangle is covered with points closer
    together than the pixels, and the nearest point to the camera is seen."""

    def __init__(self, rig: Rig) -> None:
        from PIL import Image

        corners = rig.positions[rig.faces]
        self.centre = (rig.positions.min(axis=0) + rig.positions.max(axis=0)) / 2
        self.size = float(np.ptp(rig.positions, axis=0).max())
        gap = 0.6 * self.size * 2 * (FAR - 0.5) * np.tan(np.radians(WIDE / 2)) / SIZE
        longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
        steps = np.maximum(np.ceil(longest / gap).astype(int), 1)
        points, faces, shares = [], [], []
        for n in np.unique(steps):
            these = np.flatnonzero(steps == n)
            i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            up, down = i + j < n, i + j < n - 1  # the middles of the small triangles either way up
            a = np.r_[i[up] + 1 / 3, i[down] + 2 / 3] / n
            b = np.r_[j[up] + 1 / 3, j[down] + 2 / 3] / n
            share = np.stack([a, b, 1 - a - b], axis=1)
            points.append(np.einsum("sk,fkx->fsx", share, corners[these]).reshape(-1, 3))
            faces.append(np.repeat(these, len(share)))
            shares.append(np.tile(share, (len(these), 1)))
        self.points, face, share = np.concatenate(points), np.concatenate(faces), np.concatenate(shares)
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        self.normal = (normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20))[face]
        self.colour = np.full((len(face), 3), 200.0)
        try:
            texture = rig.doc["materials"][rig.prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            picture = np.asarray(Image.open(io.BytesIO(image_bytes(rig.doc, bytes(rig.blob), texture))).convert("RGB").resize((1024, 1024)), np.float32)
            uv = accessor(rig.doc, bytes(rig.blob), rig.prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
            at = (np.einsum("nk,nkx->nx", share, uv[rig.faces[face]]) % 1.0 * 1023).astype(int)
            self.colour = picture[at[:, 1], at[:, 0]]
        except (KeyError, IndexError, OSError):
            pass

    def picture(self, degrees: float) -> np.ndarray:
        """The model turned this far about the upright axis, as the camera in front of it sees it."""
        turn = about_upright(np.radians(degrees))
        p, normal = (self.points - self.centre) @ turn.T / self.size, self.normal @ turn.T
        away = FAR - p[:, 2]
        scale = SIZE / 2 / np.tan(np.radians(WIDE / 2)) / away
        x, y = (SIZE / 2 + p[:, 0] * scale).astype(int), (SIZE / 2 - p[:, 1] * scale).astype(int)
        inside = (x >= 0) & (x < SIZE) & (y >= 0) & (y < SIZE)
        pixel = np.where(inside, y * SIZE + x, 0)
        nearest = np.full(SIZE * SIZE, np.inf)
        np.minimum.at(nearest, pixel[inside], away[inside])
        front = np.flatnonzero(inside & (away <= nearest[pixel] + 1e-12))
        light = 0.75 + 0.25 * np.clip(normal[front] @ np.array([0.35, 0.76, 0.55]), 0.0, 1.0)
        out = np.zeros((SIZE * SIZE, 4), np.uint8)
        out[pixel[front], :3] = np.clip(self.colour[front] * light[:, None], 0, 255)
        out[pixel[front], 3] = 255
        return out.reshape(SIZE, SIZE, 4)


def watch(stage, rig: Rig, source: Path, person: bool, convention: str, paths: list[Path]) -> tuple[Path, dict]:
    """Runs the network on these videos, or takes what it said of the same ones for the same model before."""
    said, parts = words(rig, person, convention)
    order = rig.order()
    known = {"order": order, "parts": parts,
             "ankles": [rig.names.index(name) for name in np.array(BONES[convention])[[7, 8]] if name in rig.names] if person else []}
    kept = stage.out_dir / "_video"
    made_from = {"version": 1, "shape": shape_of(source), "words": said,
                 "videos": [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]}
    if take_over(stage.job_dir, "animate", "_video", made_from):
        stage.log("using what was read from the videos in the last run")
        return kept, known
    import shutil

    shutil.rmtree(kept, ignore_errors=True)
    kept.mkdir(parents=True)
    place = {k: i for i, k in enumerate(order)}
    parents = np.array([place.get(rig.parents[k], -1) for k in order])
    offset = np.where(parents[:, None] < 0, 0.0, rig.heads[order] - rig.heads[order][np.maximum(parents, 0)])
    painter = Painter(rig)
    np.savez(kept / "skeleton.npz", parents=parents, offset=offset / unit_of(rig), front=painter.picture(0.0),
             still=np.stack([painter.picture(360.0 * i / ROUND) for i in range(ROUND)]))
    request = kept / "request.json"
    request.write_text(json.dumps({"out": str(kept), "skeleton": str(kept / "skeleton.npz"), "words": [said[k] for k in order],
                                   "held": HELD, "videos": [str(path) for path in paths]}))
    stage.require_free_gpu("animate", 6500)
    with open(stage.out_dir / "video.log", "w") as log:
        running = subprocess.Popen([str(PYTHON), str(HERE / "video_motion.py"), str(request)], stdout=subprocess.PIPE, stderr=log, text=True)
        for line in running.stdout:
            log.write(line)
            if line.startswith('{"done"'):
                stage.progress("video", round(0.03 + 0.07 * json.loads(line)["done"], 3), "Reading the motion from the video")
    if code := running.wait():
        raise child_failed("animate: reading the video stopped with an error; see animate/video.log", code, (stage.out_dir / "video.log").read_text(errors="replace"))
    keep_note(kept, made_from)
    return kept, known


def unit_of(rig: Rig) -> float:
    """What the network calls 1: the farthest any joint is from the root along an axis."""
    return float(np.abs(rig.heads - rig.heads[rig.parents.index(-1)]).max())


# -- what the network says, on our bones --------------------------------------------------------------------------


def squared(m: np.ndarray) -> np.ndarray:
    """The rotation nearest to each matrix."""
    u, _, vt = np.linalg.svd(m)
    u[..., -1] *= np.linalg.det(u @ vt)[..., None]
    return u @ vt


def shortest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The turns [frames, 3, 3] that take each unit vector of a to that of b the shortest way."""
    v, c = np.cross(a, b), (a * b).sum(axis=-1)
    k = np.zeros((len(a), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 0], k[:, 1, 2], k[:, 2, 0], k[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]
    return np.eye(3) + k + k @ k / np.maximum(1 + c, 1e-3)[:, None, None]


def in_world(six: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """Each joint's turn in the picture's directions, from the network's six numbers for its turn against its parent."""
    a = six[..., :3] / np.maximum(np.linalg.norm(six[..., :3], axis=-1, keepdims=True), 1e-9)
    b = six[..., 3:] - (a * six[..., 3:]).sum(axis=-1, keepdims=True) * a
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-9)
    out = np.stack([a, b, np.cross(a, b)], axis=-2)
    for j, p in enumerate(parents):
        if p >= 0:
            out[:, j] = out[:, p] @ out[:, j]
    return out


def places_of(world: np.ndarray, parents: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Where the joints are, from the root, when their bones are turned so."""
    at = np.zeros(world.shape[:2] + (3,))
    for j, p in enumerate(parents):
        if p >= 0:
            at[:, j] = at[:, p] + world[:, p] @ offset[j]
    return at


def on_time(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The values at 30 frames a second."""
    ticks = np.arange(int(round((times[-1] - times[0]) * FPS)) + 1) / FPS + times[0]
    i = np.clip(np.searchsorted(times, ticks, side="right") - 1, 0, max(len(times) - 2, 0))
    share = np.clip((ticks - times[i]) / np.maximum(times[i + 1] - times[i], 1e-9), 0.0, 1.0)
    share = share.reshape(-1, *[1] * (values.ndim - 1))
    return values[i] * (1 - share) + values[i + 1] * share


def turned(position: np.ndarray, six: np.ndarray, still: dict, parents: np.ndarray, offset: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each bone's turn since rest [frames, bones, 3, 3], and which way the body faces in each frame (radians, 0
    towards the camera). `still` is what the network made of the model at rest from all round; `own` how much of each
    bone's turn is the network's own."""
    from scipy.ndimage import gaussian_filter1d

    frames, count = position.shape[:2]
    rest = places_of(np.tile(np.eye(3), (1, count, 1, 1)), parents, offset)[0]
    p = position - position[:, :1]
    side = (p[..., 0] * rest[:, 2] - p[..., 2] * rest[:, 0]).sum(axis=1)
    front = (p[..., 0] * rest[:, 0] + p[..., 2] * rest[:, 2]).sum(axis=1)
    facing = np.arctan2(*(gaussian_filter1d(v, SMOOTH_HEADING, mode="nearest") for v in (side, front)))
    p = gaussian_filter1d(p, SMOOTH, axis=0, mode="nearest")

    # How the network sees the model at rest from this side: between the two nearest of the pictures, seen from the
    # model's own front.
    angles = 2 * np.pi * np.arange(len(still["position"])) / len(still["position"])
    back = about_upright(-angles)
    seen = np.einsum("vab,vjb->vja", back, still["position"] - still["position"][:, :1])
    held = back[:, None] @ in_world(still["six"], parents)
    at = facing % (2 * np.pi) / (2 * np.pi) * len(angles)
    i, share = np.floor(at).astype(int) % len(angles), (at - np.floor(at))[:, None, None]
    facing_turn = about_upright(facing)
    seen = np.einsum("tab,tjb->tja", facing_turn, seen[i] * (1 - share) + seen[(i + 1) % len(angles)] * share)
    held = facing_turn[:, None] @ squared(held[i] * (1 - share[..., None]) + held[(i + 1) % len(angles)] * share[..., None])

    network = in_world(gaussian_filter1d(six, SMOOTH, axis=0, mode="nearest"), parents) @ np.swapaxes(held, -1, -2) @ facing_turn[:, None]
    size = np.linalg.norm(offset, axis=1).max()
    children = [[k for k in range(count) if parents[k] == j and np.linalg.norm(offset[k]) > 1e-3 * size] for j in range(count)]
    fitted, out = np.zeros((frames, count, 3, 3)), np.zeros((frames, count, 3, 3))

    def direction(v: np.ndarray) -> np.ndarray:
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

    for j in range(count):
        above = parents[j]
        turn = np.tile(np.eye(3), (frames, 1, 1)) if above < 0 else fitted[:, above] @ np.swapaxes(facing_turn, -1, -2)
        below = children[j]
        if len(below) == 1 and above >= 0:
            before = direction(np.einsum("tab,tb->ta", turn, seen[:, below[0]] - seen[:, j]))
            turn = shortest(before, direction(p[:, below[0]] - p[:, j])) @ turn
        elif below:
            before, now = seen[:, below] - seen[:, j:j + 1], p[:, below] - p[:, j:j + 1]
            turn = squared(np.einsum("tki,tkj->tij", now, before) + 0.15 * (before ** 2).sum(axis=(1, 2))[:, None, None] * turn)
        fitted[:, j] = turn @ facing_turn
        out[:, j] = squared((1 - own[j]) * fitted[:, j] + own[j] * network[:, j]) if below or above < 0 else out[:, above]
    return out, facing


def way(soles: np.ndarray, height: float, facing: np.ndarray) -> np.ndarray:
    """Where the root is in every frame [frames, 3], from the paths of the points it stands on, seen from the root: the
    lowest is on the floor, and what is on the floor does not move over it. `facing` [frames]: which way the body
    faces."""
    from scipy.ndimage import gaussian_filter1d

    def smooth(v: np.ndarray, over: float) -> np.ndarray:
        return gaussian_filter1d(v, over, axis=0, mode="nearest")

    lowest = soles[..., 1].min(axis=1)
    out = np.zeros((len(soles), 3))
    out[:, 1] = -smooth(lowest, SMOOTH)
    step = smooth(np.diff(soles, axis=0), SMOOTH) * [1.0, 0.0, 1.0]
    above = np.maximum(soles[1:, :, 1] - lowest[1:, None], soles[:-1, :, 1] - lowest[:-1, None])
    # A foot is in the air while it goes the way the body goes, forwards, backwards or aside: seen from the body, for
    # it may turn as it walks.
    seen = np.einsum("tab,tnb->tna", about_upright(-facing[1:]), step)
    course = smooth(((above - above.mean(axis=1, keepdims=True))[..., None] * seen).mean(axis=1), SMOOTH_COURSE)
    course = course / np.maximum(np.linalg.norm(course, axis=1, keepdims=True), 1e-12)
    back = -np.einsum("tna,ta->tn", seen, course)
    carries = back / (STRIDES * height) - (above / (STANDS * height)) ** 2
    share = np.exp(carries - carries.max(axis=1, keepdims=True))
    moved = -(step * share[..., None]).sum(axis=1) / share.sum(axis=1)[:, None]
    out[1:] += np.cumsum(smooth(moved, SMOOTH_WAY), axis=0)
    return out


def motion_of(made: dict, still: dict, rig: Rig, weights: np.ndarray, known: dict, person: bool, travels: bool) -> tuple[np.ndarray, np.ndarray]:
    """The video on the rig: each bone's turn since rest and its joint's place, the body facing +Z."""
    from scipy.ndimage import gaussian_filter1d

    order = known["order"]
    place = {k: i for i, k in enumerate(order)}
    parents = np.array([place.get(rig.parents[k], -1) for k in order])
    heads = rig.heads[order]
    offset = np.where(parents[:, None] < 0, 0.0, heads - heads[np.maximum(parents, 0)])
    own = np.array([OWN_TURNS["person" if person else "animal"][known["parts"][k]] for k in order])
    position, six = on_time(made["times"], made["position"]), on_time(made["times"], made["six"])
    turn, facing = turned(position.astype(np.float64), six.astype(np.float64), still, parents, offset / unit_of(rig), own)

    middle = np.arctan2(np.sin(facing).mean(), np.cos(facing).mean())
    off = np.abs(np.angle(np.exp(1j * (facing - middle))))
    front = middle if np.percentile(off, 95) < TURNS_ROUND else facing[0]
    turn = about_upright(np.array(-front)) @ turn
    at = places_of(turn, parents, offset)

    height, ground = float(np.ptp(rig.positions[:, 1])), float(rig.positions[:, 1].min())
    root = np.zeros((len(turn), 3)) + [0.0, heads[0, 1] - ground, 0.0]
    if travels:
        # What it stands on is skin of its legs near the floor, not a tail or a cloak that reaches it as well.
        limbs = weights[:, [k for k, part in enumerate(known["parts"]) if part == "leg" or (part == "arm" and not person)]].sum(axis=1) > 0.5
        low = rig.positions[:, 1] < ground + SOLES * height
        near = np.flatnonzero(low & limbs) if (low & limbs).any() else np.flatnonzero(low)
        near = near[np.linspace(0, len(near) - 1, min(len(near), 400)).round().astype(int)]
        soles = np.zeros((len(turn), len(near), 3))
        for i, k in enumerate(order):
            on = np.flatnonzero(weights[near, k] > 0)
            if len(on):
                soles[:, on] += weights[near[on], k][None, :, None] * (at[:, i, None] + (rig.positions[near[on]] - heads[i]) @ np.swapaxes(turn[:, i], -1, -2))
        root = way(soles, height, facing - front)
        ankles = [place[k] for k in known["ankles"]]
        if ankles:  # how far a foot tips is told too roughly to stand on its toes: the lower ankle is as high as at rest
            root[:, 1] = -gaussian_filter1d((at[:, ankles, 1] - heads[ankles, 1] + ground).min(axis=1), SMOOTH, mode="nearest")
    at = at + root[:, None]
    back = np.argsort(order)
    return turn[:, back], at[:, back]


def whole_part(made: dict) -> dict:
    """Without the frames at either end in which the body is not, or not wholly, in the picture: it walks in, or out."""
    whole = np.flatnonzero(made["seen"] & ~made["cut"])
    if made["cut"].mean() > CUT or not len(whole) or made["times"][whole[-1]] - made["times"][whole[0]] < 1.0:
        return made
    return {key: value[whole[0]:whole[-1] + 1] if key in ("position", "six", "times", "seen", "cut") else value for key, value in made.items()}


def as_person(rig: Rig, turn: np.ndarray, at: np.ndarray, convention: str, parents: list[int]) -> dict:
    """The clip on a person's 22 joints, as own.py gives them, on a body with the model's own proportions."""
    here = {name: k for k, name in enumerate(rig.names)}
    link = [here.get(name, -1) for name in BONES[convention]]
    if rig.heads[link[1]][0] < rig.heads[link[2]][0]:  # named for the other side: the left leg is the one on +x
        mirrored = [name.replace("Left", "@").replace("Right", "Left").replace("@", "Right") for name in BONES["mixamo"]]
        link = [link[BONES["mixamo"].index(name)] for name in mirrored]
    for j, bone in enumerate(link):
        if bone < 0:  # a joint the model does not have goes with the one above it
            link[j] = link[parents[j]]
    scale = TALL / float(np.ptp(rig.positions[:, 1]))
    rest = rig.heads[link] * scale
    return {"world": turn[:, link], "at": at[:, link] * scale, "rest": rest - rest[0],
            "sole": np.float64(rig.positions[:, 1].min() * scale - rest[0, 1])}


def picked(stage, rig: Rig, source: Path, weights: np.ndarray, person: bool, convention: str, files: list[str], taken: set[str],
           joints_above: list[int]) -> tuple[list[dict], list[str]]:
    """Entries like own.picked's for these videos, and for each that cannot be used, why."""
    folder, out = stage.job_dir / "input" / "clips", stage.out_dir / "_videos"
    doubts = [f"{file} is not among your own clips; add it again with the clip library under the view." for file in files
              if not (folder / Path(file).name).is_file()]
    files = [file for file in files if (folder / Path(file).name).is_file()]
    if files and not set_up():
        return [], [*doubts, NOT_SET_UP.format(clips=", ".join(files))]
    if files and len(rig.names) > MOST_JOINTS:
        return [], [*doubts, f"The skeleton has {len(rig.names)} bones, more than the {MOST_JOINTS} a video can move. Left out: {', '.join(files)}."]
    if not files:
        return [], doubts
    kept, known = watch(stage, rig, source, person, convention, [folder / Path(file).name for file in files])
    still, entries, taken = dict(np.load(kept / "still.npz")), [], set(taken)
    out.mkdir(parents=True, exist_ok=True)
    lying = not person and beasts.body(rig.parents, rig.heads, rig.names)["lying"]
    for i, file in enumerate(files):
        made = dict(np.load(kept / f"video{i:02d}.npz"))
        if len(made["times"]) < 10 or made["seen"].mean() < 1 - LOST:
            doubts.append(f"{file} was left out: " + ("it could not be read, or is shorter than half a second."
                          if len(made["times"]) < 10 else "no person or animal stands out from its background."))
            continue
        if made["cut"].mean() > CUT:
            doubts.append(f"In {file} the body runs out of the picture most of the time; what cannot be seen is guessed.")
        turn, at = motion_of(whole_part(made), still, rig, weights, known, person, not lying)
        if person:
            motion = as_person(rig, turn, at, convention, joints_above)
        else:
            motion = {"world": turn, "at": at, "rest": rig.heads - [0.0, rig.positions[:, 1].min(), 0.0],
                      "names": np.array(rig.names), "parents": np.array(rig.parents)}
        base = re.sub(r"[^A-Za-z0-9 _-]+", "", Path(file).stem).replace("_", " ").strip()[:32] or "Video"
        shown, n = base, 1
        while shown.lower() in taken:
            n += 1
            shown = f"{base} {n}"
        taken.add(shown.lower())
        npz = out / f"{i:02d}.npz"
        np.savez_compressed(npz, **{key: value if np.asarray(value).dtype.kind in "iU" else np.asarray(value, np.float32) for key, value in motion.items()})
        entries.append({"name": Path(file).name, "kind": "person" if person else "animal", "as": shown, "path": npz, "title": TITLE, "loop": None})
    return entries, doubts
