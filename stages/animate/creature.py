"""Motion for a skeleton of any kind: a bird, a snake, a dog, a robot. Used by run.py when the model is not an upright
two-legged character, or when UniMate is the motion model.

UniMate is told two things about a skeleton: where its joints are and what each one is called. Both matter. It learnt
from animals whose bones have names such as "Left Wing" and "Tail", and whose snakes hang from the middle of the body.
So every joint gets such a label here, and a body without limbs is taken apart from its middle instead of from one end.
The motion is then carried back to the model's own bones.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from riglib import Rig, edges_of, rotation, skinned, torn_edges  # noqa: E402
from stagelib import Stage, child_failed  # noqa: E402

STAGE_DIR = Path(__file__).resolve().parent
CODE = STAGE_DIR / "vendor" / "unimate"
FILES = ["unimate/unimate/models/denoiser/graph_adaln.py", "unimate_models/unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt",
         "unimate_models/unimate_uniml3d_f60_v3/dataset_stats.npy",
         "unimate_models/unimate_truebones_f60_v2/checkpoints/checkpoint_step_80000.pt", "unimate_models/unimate_truebones_f60_v2/dataset_stats.npy",
         "unimate_models/flan-t5-base/model.safetensors"]

FPS = 30
MOST_JOINTS = 71  # that the model takes
FEWEST_JOINTS = 5
LIMBLESS = 0.35  # side branches shorter than this share of the longest line of bones: a snake, a worm, a fish
WING = 1.5  # on a body that does not stand upright, arms longer than this many legs are wings
UNLIKE = 0.2  # of the model's size: a left and a right joint that differ more than this in height or depth are not a pair
NEAR_HEAD = 0.3  # of the model's size
MIDLINE = 0.03  # of the model's size: a joint nearer than this to the middle plane is on it

# What the rig calls its bones, and what the motion model learnt to call them.
NAMED = {
    "Hips": "Hips", "Spine": "Spine", "Spine1": "Spine", "Spine2": "Spine", "Neck": "Neck", "Head": "Head",
    "Shoulder": "Shoulder", "Arm": "Upper Arm", "ForeArm": "Forearm", "Hand": "Hand",
    "UpLeg": "Thigh", "Leg": "Shin", "Foot": "Foot", "ToeBase": "Toe",
}
WINGED = re.compile(r"\b(wings?|fl(y|ies|ying)|flap\w*|soar\w*|glid\w*|hover\w*)\b", re.IGNORECASE)
AIRBORNE = re.compile(r"\b(fl(y|ies|ying)|soar\w*|glid\w*|hover\w*)\b", re.IGNORECASE)
AIR = 0.2  # of the model's size: a clip that flies keeps its lowest point at least this far off the floor
GROUNDED = re.compile(r"\b(walk|crawl|creep|stalk|sneak|prowl|stroll|stand|sit|lie|lies|rest|idle|breath)\w*\b", re.IGNORECASE)
REPEATS = re.compile(r"\b(walk|run|running|trot|gallop|canter|jog|march|crawl|creep|slither|undulat|swim|fly|flies|flying|flap|hover|glid|soar)\w*\b", re.IGNORECASE)
ENDS = re.compile(r"\b(falls?|collapses?|dies?|death|stops?|lands?|sits?|lies|stumbles?|trips?|then|begins?|starts?)\b", re.IGNORECASE)
# Who a clip is about ends at the first word that ends as a verb does, or, after "a fox with long legs", at one of these.
DOES = re.compile(r"\b(is|walks|runs|trots|gallops|canters|jogs|jumps|leaps|hops|stands|sits|lies|rests|sleeps|looks|turns|flies|flaps|glides|soars|"
                  r"hovers|swims|crawls|creeps|slithers|strikes|bites|attacks|eats|drinks|grazes|sniffs|digs|barks|howls|roars|growls|wags|shakes|"
                  r"nods|raises|lowers|lifts|opens|stretches|rears|kicks|falls|dies|rolls|shifts|breathes|bows|crouches|moves|swings|waves|dances)\b", re.IGNORECASE)
VERB = re.compile(r"\b(?!its\b|this\b|always\b|as\b)[a-z]*[a-z](?<![su'])s\b", re.IGNORECASE)
IT = re.compile(r"\s*(an object|it|he|she|they|someone|somebody)\b\s*", re.IGNORECASE)
SOMEONE = re.compile(r"\s*(an?|the|my)\b", re.IGNORECASE)
GAIT = re.compile(r"\b(walks|runs|trots|gallops|canters|jogs|marches)((?: \w+ly)?)(?: forwards?)?"
                  r"(?=\s*[.,;]|\s*$|\s+(?:at|with|while|and|like|as|very|\w+ly)\b)", re.IGNORECASE)

def meant(wanted: list[tuple[str, str]]) -> bool:
    """Whether every clip is written the way the settings ask for with a creature: "it walks forward"."""
    return bool(wanted) and all(re.match(r"\s*(it|its|an object)\b", prompt, re.IGNORECASE) for _, prompt in wanted)


def repeats(prompt: str) -> bool:
    """Whether the movement is one that goes on and on, such as a walk, and not one that ends as something else."""
    return bool(REPEATS.search(prompt)) and not ENDS.search(prompt)


def described(text: str, on_the_spot: bool = False) -> str:
    """The description the way UniMate's training descriptions are written. They all begin with "An object" and never say
    which animal it is: told "An object a fox walks forward", the model took one step and stood still. ``on_the_spot``,
    for a clip that is kept in place anyway: nine in ten of the walks and runs it learnt from are "in place", few go
    "forward", and it steps wider and more steadily when told so."""
    text = re.sub(r"\btheir\b", "its", text.strip())
    if it := IT.match(text):
        text = "An object " + text[it.end():]
    elif someone := SOMEONE.match(text):
        rest = text[someone.end():]
        does, known = VERB.search(rest), DOES.search(rest)
        if known and re.search(r"\b(with|of|in|on|that|who)\b", rest[:does.start()] if does else ""):
            does = known
        text = "An object " + rest[does.start() if does else 0:].strip()
    elif not re.match(r"its\b", text, re.IGNORECASE) and (does := DOES.search(text)):  # "fox walks", "walks"
        text = "An object " + text[does.start():]
    else:
        text = "An object " + text[0].lower() + text[1:]
    if on_the_spot and "in place" not in text:
        text = GAIT.sub(r"\1\2 in place", text, count=1)
    return text.rstrip(". ") + "."


# -- the skeleton shown to the model ------------------------------------------------------------------


class Guide:
    """The skeleton shown to the motion model: ``bones`` are the rig's bones it consists of, parents first."""

    def __init__(self, rig: Rig, text: str, names: list[str]) -> None:
        """``names``: what each bone is called in Mixamo's naming, whatever the rig itself calls it."""
        self.rig = rig
        links: list[set[int]] = [set(c) for c in rig.children]
        for k, p in enumerate(rig.parents):
            if p >= 0:
                links[k].add(p)
        line = longest_line(rig, links)
        roots = [k for k, p in enumerate(rig.parents) if p < 0]
        if len(roots) != 1:
            raise ValueError("the rig has more than one root bone")
        whole = sum(np.linalg.norm(rig.heads[k] - rig.heads[p]) for k, p in enumerate(rig.parents) if p >= 0)
        along = length(rig, line)
        self.limbless = whole - along < LIMBLESS * along
        named = False
        if self.limbless:
            labels, line, root = limbless_labels(rig, links, line)
        else:
            labels, root, named = limb_labels(rig, names, bool(WINGED.search(text)))
        self.kind = "a body without limbs" if self.limbless else "labelled by bone names" if named else "labelled by the place of the joints"
        self.root = root

        kept = set(range(len(rig.names)))
        while len(kept) > MOST_JOINTS:  # leave out the tips that are closest to the bone above them: claws, feathers
            ends = [k for k in kept if sum(n in kept for n in links[k]) == 1 and k != root]
            kept.remove(min(ends, key=lambda k: min(np.linalg.norm(rig.heads[k] - rig.heads[n]) for n in links[k] if n in kept)))
        self.bones, above = [root], {root: -1}
        for k in self.bones:  # grows while it is read: level by level, as the model's training data is ordered
            for n in sorted(links[k] - above.keys()):
                if n in kept:
                    above[n] = k
                    self.bones.append(n)
        place = {k: i for i, k in enumerate(self.bones)}
        self.parents = np.array([place.get(above[k], -1) for k in self.bones])
        self.labels = [labels[k] for k in self.bones]
        # The model expects a body that faces forward (+Z). One with limbs does, as the rig stage needs it to. A snake
        # lies as it was drawn, curled and turned, and the model hardly moves a body it meets in such a pose. So it
        # is shown one that lies stretched out, and ``straight`` turns each of the rig's bones from the one to the other.
        self.straight = straightened(rig, line) if self.limbless else np.tile(np.eye(3), (len(rig.names), 1, 1))
        rest = rig.heads.copy()
        for k in rig.order():
            if rig.parents[k] >= 0:
                rest[k] = rest[rig.parents[k]] + self.straight[rig.parents[k]] @ (rig.heads[k] - rig.heads[rig.parents[k]])
        if self.limbless:
            rest -= rest[root] * [1.0, 0.0, 1.0]
            rest[:, 1] += (rig.heads[line][:, 1].min() - rig.positions[:, 1].min()) - rest[root][1]
        self.rest = rest[self.bones]

        # Which joint of the guide turns each of the rig's bones. A bone between the rig's root and the guide's
        # holds the stretch towards its child, which hangs from that child in the guide.
        self.turned_by = {k: i for i, k in enumerate(self.bones)}
        child, k = root, rig.parents[root]
        while k >= 0:
            self.turned_by[k] = place[child]
            child, k = k, rig.parents[k]
        self.rig_root = place[roots[0]]
        # What run.py asks of a fit when it writes the clips and their picture.
        self.link, self.carried = [roots[0]], []
        self.ground = float(rig.positions[:, 1].min())

    def on_rig(self, turn: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The motion of the guide's joints as that of the rig's bones: each one's turn since rest, and its place."""
        rig, frames = self.rig, len(turn)
        turns, places = np.empty((frames, len(rig.names), 3, 3)), np.empty((frames, len(rig.names), 3))
        for k in rig.order():
            p = rig.parents[k]
            turns[:, k] = turn[:, self.turned_by[k]] @ self.straight[k] if k in self.turned_by else turns[:, p]
            places[:, k] = at[:, self.rig_root] if p < 0 else places[:, p] + turns[:, p] @ (rig.heads[k] - rig.heads[p])
        return turns, places


def length(rig: Rig, line: list[int]) -> float:
    return float(np.linalg.norm(np.diff(rig.heads[line], axis=0), axis=1).sum())


def longest_line(rig: Rig, links: list[set[int]]) -> list[int]:
    """The longest way through the skeleton, from one tip to another."""
    def furthest(start: int) -> list[int]:
        best, stack = ([start], 0.0), [([start], 0.0)]
        while stack:
            way, far = stack.pop()
            if far > best[1]:
                best = (way, far)
            stack += [([*way, n], far + float(np.linalg.norm(rig.heads[n] - rig.heads[way[-1]]))) for n in links[way[-1]] if n not in way]
        return best[0]

    return furthest(furthest(0)[-1])


def straightened(rig: Rig, line: list[int]) -> np.ndarray:
    """For each bone, the turn that lays the line of bones out straight along +Z, from the tail to the head, with the
    belly down all the way."""
    steps = np.diff(rig.heads[line], axis=0)
    steps /= np.maximum(np.linalg.norm(steps, axis=1, keepdims=True), 1e-12)
    up = np.empty_like(steps)
    flat = int(np.argmin(np.abs(steps[:, 1])))  # where the body lies flat, up is up; from there it is carried along
    up[flat] = [0.0, 1.0, 0.0] - steps[flat, 1] * steps[flat]
    for i in [*range(flat + 1, len(steps)), *range(flat - 1, -1, -1)]:
        before, now = i - 1 if i > flat else i + 1, steps[i]
        a, b = steps[before], now
        u = up[before]
        # the smallest turn that takes the stretch before to this one, applied to its upward direction
        axis, cosine = np.cross(a, b), float(a @ b)
        up[i] = u + np.cross(axis, u) + np.cross(axis, np.cross(axis, u)) / max(1.0 + cosine, 1e-6)
        up[i] -= (up[i] @ now) * now
        up[i] /= max(np.linalg.norm(up[i]), 1e-12)
    up[flat] /= np.linalg.norm(up[flat])
    frames = np.stack([np.cross(up, steps), up, steps], axis=1)

    turns = np.full((len(rig.names), 3, 3), np.nan)
    for i, (a, b) in enumerate(zip(line, line[1:])):
        turns[a if rig.parents[b] == a else b] = frames[i]  # the bone that holds this stretch
    for k in rig.order():
        if np.isnan(turns[k, 0, 0]):  # a tip, or what hangs from the line, goes with the bone it hangs from
            turns[k] = turns[rig.parents[k]] if rig.parents[k] >= 0 else frames[line.index(k) - 1 if k in line else 0]
    return turns


def limbless_labels(rig: Rig, links: list[set[int]], line: list[int]) -> tuple[list[str], list[int], int]:
    """A snake, a worm or a fish: the line from the tail to the head, taken apart from its middle."""
    def thick(end: list[int]) -> float:
        """How thick the body is at this end of the line."""
        near = rig.positions[np.isin(rig.weights.argmax(axis=1), end)]
        if len(near) < 3:
            return 0.0
        return float(np.sqrt(np.linalg.svd(near - near.mean(axis=0), compute_uv=False)[1:].prod()) / np.sqrt(len(near)))

    few = max(2, len(line) // 5)
    size = float(np.ptp(rig.positions, axis=0).max())
    first, last = rig.heads[line[0]], rig.heads[line[-1]]
    # The head is the thicker end, the higher one, and the one nearer the viewer.
    a, b = thick(line[:few]), thick(line[-few:])
    votes = 2.0 * (b - a) / max(a, b, 1e-9) + 2.0 * (last[1] - first[1]) / size + (last[2] - first[2]) / size
    ends = [rig.names[line[0]].lower(), rig.names[line[-1]].lower()]
    if "head" in ends:  # the rig stage has already looked
        votes = 1.0 if ends[1] == "head" else -1.0
    if votes < 0:
        line = line[::-1]
    run = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(rig.heads[line], axis=0), axis=1))]
    middle = min(max(int(np.argmin(np.abs(run - run[-1] / 2))), 1), len(line) - 2)
    labels = [""] * len(rig.names)
    for i, k in enumerate(line):
        labels[k] = "Tail" if i < middle else "Hips" if i == middle else "Spine"
    labels[line[-1]] = "Head"
    if len(line) - middle > 4:
        labels[line[-2]] = "Neck"
    for i, k in enumerate(line):  # what hangs from the line: a jaw, fins
        todo = list(links[k] - set(line))
        for n in todo:
            side = rig.heads[n][0] - rig.heads[k][0]
            at_head = i >= len(line) - 2
            labels[n] = "Jaw" if at_head and abs(side) < MIDLINE * size else ("Left" if side > 0 else "Right") + (" Eye" if at_head else " Fin")
            if not at_head and abs(side) < MIDLINE * size:
                labels[n] = "Dorsal Fin" if rig.heads[n][1] > rig.heads[k][1] else "Pelvic Fin"
            for m in links[n] - {k}:
                if not labels[m] and m not in line:
                    labels[m] = labels[n]
                    todo += [c for c in rig.children[m]]
    for k in rig.order():
        if not labels[k]:
            labels[k] = labels[rig.parents[k]] if rig.parents[k] >= 0 else "Spine"
    return labels, line, line[middle]


def names_hold(rig: Rig, names: list[str]) -> bool:
    """Whether the rig's names fit where its bones are: it has hips, a spine, a head, two arms and two legs, each on its
    own side, and the feet are the lowest of them."""
    at = {name: rig.heads[k] for k, name in enumerate(names)}
    if not all(n in at for n in ("Hips", "Spine", "Head", *(s + b for s in ("Left", "Right") for b in ("Arm", "ForeArm", "UpLeg", "Leg", "Foot")))):
        return False
    size = float(np.ptp(rig.positions, axis=0).max())
    apart = all(at["Left" + b][0] - at["Right" + b][0] > 0.01 * size for b in ("Arm", "ForeArm", "UpLeg", "Foot"))
    low = all(at[s + "Foot"][1] < min(at["Hips"][1], at["Head"][1]) for s in ("Left", "Right"))
    # On one dog the rig called a front leg the head, and the neck an arm.
    mirrored = all(np.abs(at["Left" + b][1:] - at["Right" + b][1:]).max() < UNLIKE * size for b in ("Arm", "ForeArm", "UpLeg", "Leg"))
    return apart and low and mirrored


def head_part(rig: Rig, bone: int, above: int, middle: float, near: float) -> str:
    """What hangs from the head, told by where its tips are: two ears can share one bone at their foot."""
    tips = rig.heads[[k for k in rig.subtree(bone) if not rig.children[k]]]
    off = tips[:, 0] - middle
    if off.min() < -near and off.max() > near:
        return "Head"
    side = "" if abs(off.mean()) < near else "Left " if off.mean() > 0 else "Right "
    higher = tips[:, 1].max() > rig.heads[above][1]
    return side + ("Ear" if higher else "Eye") if side else "Head" if higher else "Jaw"


def limb_labels(rig: Rig, names: list[str], winged: bool) -> tuple[list[str], int, bool]:
    """Labels for a body with limbs, the joint it hangs from, and whether the rig's own names could be used."""
    root = next(k for k, p in enumerate(rig.parents) if p < 0)
    if not names_hold(rig, names):
        sys.path.insert(0, str(CODE))
        from data_process.joint_annotation.skeleton_parse import parse_labels  # UniMate's own rules, for rigs without names

        labels = [label or "" for label in parse_labels(rig.parents, rig.heads)]
        if "Head" in labels:  # those rules leave ears and the like without a label
            size, head = float(np.ptp(rig.positions, axis=0).max()), labels.index("Head")
            for k in rig.order():
                if not labels[k] and rig.parents[k] >= 0 and np.linalg.norm(rig.heads[k] - rig.heads[head]) < NEAR_HEAD * size:
                    labels[k] = head_part(rig, k, head, rig.heads[root][0], MIDLINE * size)
        if winged:
            labels = [re.sub(r"(Shoulder|Upper Arm|Forearm|Hand|[A-Za-z]* ?Finger)$", "Wing", label) for label in labels]
        return [label or "Bone" for label in labels], root, False

    size = float(np.ptp(rig.positions, axis=0).max())
    heads = rig.heads
    at = {name: k for k, name in enumerate(names)}
    up = heads[at["Head"]] - heads[at["Hips"]]
    upright = up[1] > 0.7 * np.linalg.norm(up)
    arm, leg = (max(float(np.linalg.norm(heads[k] - heads[at[b]])) for k in rig.subtree(at[b])) for b in ("LeftArm", "LeftUpLeg"))
    beside = upright and winged  # an upright dragon: wings as well as arms
    winged = not upright and (winged or arm > WING * leg)
    labels = [""] * len(rig.names)
    for k in rig.order():
        name, p = names[k], rig.parents[k]
        side = next((s for s in ("Left", "Right") if name.startswith(s)), "")
        part = NAMED.get(name[len(side):])
        above = labels[p] if p >= 0 else ""
        if part:
            labels[k] = f"{side} {part}".strip()
            if winged and part in ("Shoulder", "Upper Arm", "Forearm", "Hand"):
                labels[k] = f"{side} Wing"
        elif side and "Hand" in name:
            finger = next((f for f in ("Thumb", "Index", "Middle", "Ring", "Pinky") if f in name), "")
            labels[k] = f"{side} Wing" if winged else f"{side} {finger} Finger".replace("  ", " ")
        elif re.match(r"tail", name, re.IGNORECASE):  # it may hang from a bone behind the hips
            labels[k] = "Tail"
        elif above.endswith(("Foot", "Toe")):
            labels[k] = above.replace("Foot", "Toe")
        elif above.endswith(("Wing", "Tail", "Finger", "Ear", "Jaw")):
            labels[k] = above
        elif above == "Head":
            labels[k] = head_part(rig, k, p, heads[root][0], MIDLINE * size)
        elif beside and above.endswith("Shoulder"):  # the arm has its name, so this is the wing
            labels[k] = above.replace("Shoulder", "Wing")
        elif p >= 0:
            off = heads[k][0] - heads[p][0]
            side = "" if abs(heads[k][0] - heads[root][0]) < MIDLINE * size else "Left" if off > 0 else "Right"
            if above == "Hips":
                labels[k] = f"{side} Tail".strip()
            elif (winged or beside) and side:
                labels[k] = f"{side} Wing"
            else:
                labels[k] = above
        else:
            labels[k] = "Root"
    return labels, root, True


# -- running the model ---------------------------------------------------------------------------------------


def write_motion(stage: Stage, guide: Guide, wanted: list[tuple[str, str]], kept: Path) -> list[Path]:
    params = stage.params
    np.savez(kept / "skeleton.npz", parents=guide.parents, rest=guide.rest)
    # The first window is two seconds, every further one adds one and two thirds; a loop needs one to close it.
    windows = max(1 + round((params["seconds"] - 2.0) / (50 / FPS)), 2 if params["loop"] else 1)
    request = kept / "request.json"
    request.write_text(json.dumps({
        "out": str(kept), "skeleton": str(kept / "skeleton.npz"), "labels": guide.labels,
        "model": "animals" if guide.limbless else "general", "steps": params["steps"],
        "guidance": params["guidance"],
        "clips": [{"prompt": described(prompt, params["loop"] and params["in_place"]), "seed": params["seed"] + i, "windows": windows, "loop": params["loop"],
                   "repeats": repeats(prompt)}
                  for i, (_, prompt) in enumerate(wanted)]}))
    with open(stage.out_dir / "unimate.log", "w") as log:
        running = subprocess.Popen([sys.executable, str(STAGE_DIR / "unimate_motion.py"), str(request)],
                                   stdout=subprocess.PIPE, stderr=log, text=True)
        for line in running.stdout:
            log.write(line)
            if line.startswith('{"done"'):
                stage.progress("motion", round(0.1 + 0.7 * json.loads(line)["done"], 3), "Writing the motion")
    if code := running.wait():
        raise child_failed("animate: UniMate stopped with an error; see animate/unimate.log", code, (stage.out_dir / "unimate.log").read_text(errors="replace"))
    return [kept / f"clip{i:02d}.npz" for i in range(len(wanted))]


def envelope(need: np.ndarray, looped: bool, reach: int = 8) -> np.ndarray:
    """A smooth curve over the frames that is nowhere less than ``need``."""
    around = {"mode": "wrap"} if looped else {"mode": "edge"}
    period = need[:-1] if looped else need  # the last frame of a loop is its first
    wide = np.lib.stride_tricks.sliding_window_view(np.pad(period, 2 * reach, **around), 2 * reach + 1).max(axis=1)
    bell = np.hanning(2 * reach + 3)[1:-1]
    curve = np.convolve(wide, bell / bell.sum(), mode="valid")
    return np.r_[curve, curve[0]] if looped else curve


def let_down(rig: Rig, weights: np.ndarray, turn: np.ndarray, at: np.ndarray, tail: list[int], prompt: str, looped: bool) -> np.ndarray:
    """How far to lower each frame. The model knows nothing of a floor and can leave an animal walking in the air. One
    that walks has a foot on the ground all the time, so it follows its lowest part; one that gallops or jumps touches
    the ground at least once; one that flies stays where it is."""
    if WINGED.search(prompt):
        return np.zeros(len(turn))
    carried = weights[:, [k for k in range(len(rig.names)) if any(k in rig.subtree(t) for t in tail)]].sum(axis=1)
    body = np.flatnonzero(carried < 0.05)
    if not len(body):
        return np.zeros(len(turn))
    ground = float(rig.positions[:, 1].min())
    over = np.array([float(skinned(rig, weights, turn[t], at[t])[body, 1].min()) - ground for t in range(len(turn))])
    if GROUNDED.search(prompt):
        return -envelope(-over, looped)
    return np.full(len(turn), max(float(over.min()), 0.0))


def hold_up(rig: Rig, weights: np.ndarray, turn: np.ndarray, at: np.ndarray, tail: list[int], root: int, looped: bool) -> None:
    """Keep the tail off the floor. The model knows nothing of a floor, and a tail that hangs below the feet would
    lift the whole animal off them. In the frames that need it the tail is raised where it begins, as little as will
    do, and the frames around them join in."""
    tail = [k for k in rig.order() if any(k in rig.subtree(t) for t in tail)]
    firsts = [k for k in tail if rig.parents[k] not in tail]
    carried = weights[:, tail].sum(axis=1)
    swings, body = np.flatnonzero(carried > 0.5), np.flatnonzero(carried < 0.05)
    if not len(swings) or not len(body):
        return

    def lowest(at_t: np.ndarray, turn_t: np.ndarray, which: np.ndarray) -> float:
        shift = at_t - np.einsum("kab,kb->ka", turn_t, rig.heads)
        height = (weights[which] @ turn_t[:, 1]) * rig.positions[which]
        return float((height.sum(axis=1) + weights[which] @ shift[:, 1]).min())

    def raised(t: int, angle: float) -> tuple[np.ndarray, np.ndarray]:
        turns, places = turn[t].copy(), at[t].copy()
        lift = rotation(turn[t, root] @ [1.0, 0.0, 0.0], angle)
        for first in firsts:
            own = [k for k in tail if k in rig.subtree(first)]
            turns[own] = lift @ turn[t, own]
            places[own] = at[t, first] + (at[t, own] - at[t, first]) @ lift.T
        return turns, places

    floor = min(min(lowest(at[t], turn[t], body) for t in range(len(turn))), float(rig.positions[:, 1].min()))
    steps = np.radians(np.arange(0.0, 121.0, 5.0))
    need = np.zeros(len(turn))
    for t in range(len(turn)):
        best = (-np.inf, 0.0)
        for angle in steps:
            turns, places = raised(t, angle)
            low = lowest(places, turns, swings)
            if low > best[0]:
                best = (low, angle)
            if low >= floor:
                break
        need[t] = best[1]
    if not need.any():
        return
    angles = envelope(need, looped)
    for t in np.flatnonzero(angles > 0):
        turn[t], at[t] = raised(t, angles[t])


def fitted(guide: Guide, weights: np.ndarray, file: Path, in_place: bool, prompt: str = "") -> dict:
    """One clip on the rig: each bone's turn and place, the shape of every frame, and what was measured."""
    made = np.load(file)
    turn, at = guide.on_rig(made["turn"], made["at"])
    tail = [k for k, i in guide.turned_by.items() if guide.labels[i].endswith("Tail")]
    clip = settled(guide.rig, weights, turn, at, bool(made["loops"]), in_place, tail, guide.root, guide.limbless, prompt)
    clip["metrics"] = {"comes_back": round(float(made["back"]), 3), **clip["metrics"]}
    return clip


def settled(rig: Rig, weights: np.ndarray, turn: np.ndarray, at: np.ndarray, looped: bool, in_place: bool, tail: list[int], root: int,
            limbless: bool, prompt: str) -> dict:
    """A clip on the rig put on the ground: kept on the spot if asked, lowered onto the floor, its tail held up. Returns
    each bone's turn and place, the shape of every frame, and what was measured."""
    travel = (at[-1] - at[0]).mean(axis=0) * [1.0, 0.0, 1.0] if looped else np.zeros(3)
    if looped and in_place:
        at = at - (np.linspace(0.0, 1.0, len(at))[:, None] * travel)[:, None]
    if not limbless:
        at = at - let_down(rig, weights, turn, at, tail, prompt, looped)[:, None, None] * [0.0, 1.0, 0.0]
    if tail and not limbless:
        hold_up(rig, weights, turn, at, tail, root, looped)
    shapes = [skinned(rig, weights, turn[t], at[t]) for t in range(len(turn))]

    ground, height = float(rig.positions[:, 1].min()), float(np.ptp(rig.positions, axis=0).max())
    lowest = min(float(shape[:, 1].min()) for shape in shapes) - ground
    if lowest < 0 or limbless:  # the model only knows the joints, not how thick the body around them is
        at, shapes = at - [0.0, lowest, 0.0], [shape - [0.0, lowest, 0.0] for shape in shapes]
    lifted = 0.0
    if AIRBORNE.search(prompt) and not limbless:
        # The motion models flap a creature's wings where it stands; a clip that says it flies is taken into the air.
        low = min(float(shape[:, 1].min()) for shape in shapes) - ground
        lifted = max(AIR * height - low, 0.0)
        at, shapes = at + [0.0, lifted, 0.0], [shape + [0.0, lifted, 0.0] for shape in shapes]
    edges = edges_of(rig.faces)
    lengths = np.maximum(np.linalg.norm(rig.positions[edges[:, 0]] - rig.positions[edges[:, 1]], axis=1), 1e-12)
    torn = max(float(lengths[torn_edges(rig.positions, shape, edges, lengths)].sum() / lengths.sum()) for shape in shapes[::2])
    metrics = {
        "looped": looped, "frames": len(turn), "seconds": round((len(turn) - 1) / FPS, 2),
        "travel": [round(float(v), 4) for v in travel] if looped else None,
        "raised_by": round(max(-lowest, 0.0) / height, 4), "lifted_into_the_air": round(lifted / height, 4),
        "torn_edges_worst_frame": round(torn, 4),
        # How high off the floor its lowest point stays all through the clip: above 0 it flies the whole time.
        "off_the_floor": round(max(min(float(shape[:, 1].min()) for shape in shapes) - ground, 0.0) / height, 4),
        "moves": round(float(max(np.linalg.norm(shape - shapes[0], axis=1).max() for shape in shapes)) / height, 3),
    }
    if looped:
        gap = shapes[-1] - shapes[0] - (0.0 if in_place else travel)
        metrics["loop_gap"] = round(float(np.abs(gap).max()) / height, 5)
    return {"frames": len(turn), "turn": turn, "at": at, "shapes": shapes, "metrics": metrics}
