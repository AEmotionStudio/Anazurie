"""Rig: give the game model a skeleton and skin weights.

SkinTokens (one model that writes a skeleton and then each bone's weights)
runs on the project's private ComfyUI. Its result depends on the seed, so
several are tried and each try is measured:

* are the joints inside the body,
* does every part of the surface have a bone near it,
* when each joint is bent in turn, how much of the surface around it tears,
* how far its joints are from those of the other tries.

Joints the user dragged to other places, and a standard person's skeleton, are put in by placed.py; SkinTokens then only makes the weights.

A body without limbs, such as a snake, does not go to the model: limbless.py lays its bones along its middle.

The best try is used, unless the settings name another; all are drawn side by side and kept, so that choosing another,
or a new texture on the same model, does not run the model again. The chosen try's weights are tidied: vertices that share a
position (split along UV seams) get the same weights, so seams do not open
when the model bends; the weights are smoothed a little; small loose parts
move as one block; weak influences are dropped. Two pictures are written: the skeleton over the model, and the model
in a test pose with any torn faces marked.

The model run is on the graphics card (about 1 GB). Everything else is numpy,
scipy and pillow.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bakelib import keep_note, shape_of, take_over, with_look  # noqa: E402
from riglib import (  # noqa: E402
    BEND, Rig, bone_colours, draw, edges_of, humanoid, name_by_place, perpendicular, posed, rotation, sides_by_place, torn_edges, welded,
)
from stagelib import Stage  # noqa: E402

import beastnames  # noqa: E402
import glasslib  # noqa: E402
import limbless  # noqa: E402
import placed  # noqa: E402
import weapon  # noqa: E402
from facing import facing, read_shape, turn_model, turned  # noqa: E402

STAGE_DIR = Path(__file__).resolve().parent
ROOT = STAGE_DIR.parent.parent
NODES = STAGE_DIR / "vendor" / "comfy_nodes"
COMFY_MODELS = ROOT / "models" / "comfy"
CHECKPOINTS = {"full": "skintokens_bf16.safetensors", "int8": "skintokens_int8_convrot.safetensors"}

WEAK = 0.02  # influences below this are dropped
SMALL_PART = 0.08  # a part with fewer than this share of the vertices is loose
LONG_PART = 0.1  # a loose part longer than this share of the model may be a limb or a sleeve,
ONE_BONE = 0.9  # which bends, unless one bone is the strongest on this share of it

# The test pose of a two-legged character: degrees about the x, y and z axes, for the left side (mirrored for the right).
POSE = {0: (0, 0, 0), 1: (10, 15, 0), 2: (15, 30, 0), 3: (0, 0, -40), 4: (0, -60, 0), 5: (0, 0, 20), 6: (-50, 0, 8), 7: (70, 0, 0), 8: (-20, 0, 0)}


def outputs_of(stage: Stage, name: str) -> dict:
    path = stage.job_dir / name / "result.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text()).get("outputs", {})


def existing(stage: Stage, relative: str | None) -> Path | None:
    if not relative:
        return None
    path = stage.job_path(relative)
    return path if path.is_file() else None


# -- geometry -------------------------------------------------------------------


def parts_of(place: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """For each vertex, which connected part of the surface it belongs to."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    count = int(place.max()) + 1
    e = edges_of(place[faces])
    _, label = connected_components(csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(count, count)), directed=False)
    return label[place]


def bone_distance(points: np.ndarray, rig: Rig) -> np.ndarray:
    """Distance [points, bones] from each point to each bone: the lines from its joint to its children's joints."""
    out = np.empty((len(points), len(rig.names)))
    for k, head in enumerate(rig.heads):
        best = np.linalg.norm(points - head, axis=1)
        for child in rig.children[k]:
            along = rig.heads[child] - head
            t = np.clip(((points - head) @ along) / max(along @ along, 1e-12), 0.0, 1.0)
            best = np.minimum(best, np.linalg.norm(points - head - t[:, None] * along, axis=1))
        out[:, k] = best
    return out


def inside(points: np.ndarray, positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Which points are inside the surface. A line from the point along each axis, both ways, is counted against
    the triangles it crosses; the point is inside when most of the six cross an odd number. Voting keeps the answer
    steady on a surface with holes or parts pushed through each other."""
    votes = np.zeros(len(points), dtype=np.int64)
    triangles = positions[faces]
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        for k, point in enumerate(points):
            d = (b[:, v] - c[:, v]) * (a[:, u] - c[:, u]) + (c[:, u] - b[:, u]) * (a[:, v] - c[:, v])
            ok = np.abs(d) > 1e-18
            safe = np.where(ok, d, 1.0)
            w0 = ((b[:, v] - c[:, v]) * (point[u] - c[:, u]) + (c[:, u] - b[:, u]) * (point[v] - c[:, v])) / safe
            w1 = ((c[:, v] - a[:, v]) * (point[u] - c[:, u]) + (a[:, u] - c[:, u]) * (point[v] - c[:, v])) / safe
            w2 = 1.0 - w0 - w1
            hit = ok & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            height = w0[hit] * a[hit, axis] + w1[hit] * b[hit, axis] + w2[hit] * c[hit, axis]
            votes[k] += int((height > point[axis]).sum() % 2) + int((height < point[axis]).sum() % 2)
    return votes >= 4


def bend_test(rig: Rig, weights: np.ndarray) -> tuple[float, str, float]:
    """Bend every joint in turn, two ways, and measure how much of the surface around it tears: of the edges that
    the bend deforms (their two ends are carried by different amounts), the share by length that ends up under 0.4
    or over 2 times as long. Returns the mean over the joints, and the worst joint with its share."""
    place = welded(rig.positions)
    first = np.zeros(int(place.max()) + 1, dtype=np.int64)
    first[place] = np.arange(len(place))
    edges = first[edges_of(place[rig.faces])]
    lengths = np.maximum(np.linalg.norm(rig.positions[edges[:, 0]] - rig.positions[edges[:, 1]], axis=1), 1e-12)
    shares, worst = [], ("", 0.0)
    for k, p in enumerate(rig.parents):
        carried = weights[:, rig.subtree(k)].sum(axis=1)
        if p < 0 or carried.max() < 0.5:
            continue
        deformed = np.abs(carried[edges[:, 0]] - carried[edges[:, 1]]) > 0.05
        if not deformed.any():
            continue
        share = 0.0
        for axis in perpendicular(rig.heads[k] - rig.heads[p]):
            turn = rotation(axis, BEND)
            moved = rig.positions + carried[:, None] * ((rig.positions - rig.heads[k]) @ turn.T + rig.heads[k] - rig.positions)
            torn = torn_edges(rig.positions, moved, edges, lengths)
            share = max(share, float(lengths[torn].sum() / lengths[deformed].sum()))
        shares.append(share)
        if share > worst[1]:
            worst = (rig.names[k], share)
    return (float(np.mean(shares)) if shares else 1.0), worst[0], worst[1]


def disagreement(joints: np.ndarray, others: list[np.ndarray], extent: float) -> float:
    """Mean distance from each joint to the nearest joint of another try and back, as a share of the model's size."""
    from scipy.spatial import cKDTree

    if not others:
        return 0.0
    tree = cKDTree(joints)
    return float(np.mean([(cKDTree(o).query(joints)[0].mean() + tree.query(o)[0].mean()) / 2 for o in others]) / extent)


# -- judging a try ----------------------------------------------------------------


def measure(rig: Rig, convention: str) -> dict:
    """What a try is judged by. Lower is better for every number but ``joints_inside``."""
    place = welded(rig.positions)
    weights = same_at_seams(rig.weights, place)
    extent = float(np.linalg.norm(rig.positions.max(axis=0) - rig.positions.min(axis=0)))
    used = weights.sum(axis=0) > 1e-6
    within = inside(rig.heads[used], rig.positions, rig.faces)
    share = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    reach = float((share * bone_distance(rig.positions, rig)).sum(axis=1).mean() / extent)
    tear, worst_joint, worst_share = bend_test(rig, weights)
    upright, _ = humanoid(rig, convention)
    return {
        "bones": len(rig.names),
        "bones_with_weight": int(used.sum()),
        "joints_inside": round(float(within.mean()), 3),
        "bone_distance": round(reach, 4),
        "bend_tear": round(tear, 4),
        "worst_bend": worst_joint,
        "worst_bend_tear": round(worst_share, 3),
        "seam_difference": round(float(np.abs(rig.weights - weights).max()), 3),
        "humanoid": upright,
        "joints": rig.heads[used],
        "extent": extent,
    }


def penalty(m: dict) -> float:
    """One number for a try; the lowest wins. Tearing at bent joints counts most, then standing apart from the
    other tries, then surface far from its bones and joints outside the body. With bone names that tell, a try
    that is not an upright two-legged skeleton loses to one that is."""
    return round(4.0 * m["bend_tear"] + 8.0 * m["disagreement"] + 2.0 * m["bone_distance"] + 0.5 * (1.0 - m["joints_inside"])
                 + (0.5 if m["humanoid"] is False else 0.0), 4)


# Above this, even the best try is of no use. Of nine models, the seven that got a working skeleton scored 0.30 to 1.14
# and the two that did not 1.85 and 3.70.
WORST_PENALTY = 1.5
POOR = ("No usable skeleton came out of {tries} tries, so the model goes on without one. It works best when the picture shows "
        "the character upright, with the arms well away from the body: switch on Neutral pose to have it redrawn like that. "
        "You can also run this step again with a new seed, or put the bones right yourself: show Skeleton to correct and press Place bones.")
FACES = {"forward": 0.0, "right": 90.0, "left": -90.0, "away": 180.0}  # degrees, for what the setting says
TURNED = ("The model was seen from the side, so it was turned by {degrees} degrees to face forward. If it faces the wrong way now, "
          "set Faces in the Skeleton settings and run this step again.")
UNPAINTED = ("The weights you painted belong to another skeleton or an earlier shape of this model, so they were not used. "
             "Paint them again on this one.")
OTHER = ("The joints you placed belong to another skeleton or an earlier shape of this model, so they were not used. "
         "Use Place bones again if this skeleton needs it.")
ASTRAY_WARN = 0.05  # share of a limbless body's surface that lies away from its middle line
COILED = ("The body touches itself, as a coiled snake does, so its bones pass a loop by and that piece will not bend along. Use a "
          "picture where the body lies stretched out and no part of it touches another.")


# -- tidying the weights -------------------------------------------------------------


def same_at_seams(weights: np.ndarray, place: np.ndarray) -> np.ndarray:
    """Give vertices that share a position the mean of their weights."""
    total = np.zeros((int(place.max()) + 1, weights.shape[1]))
    np.add.at(total, place, weights)
    return (total / np.bincount(place)[:, None])[place]


def smoothed(weights: np.ndarray, place: np.ndarray, faces: np.ndarray, passes: int) -> np.ndarray:
    """Replace each vertex's weights by the mean of its neighbours', this many times. A bone's area then fades out
    over a few edges where it ended at one, which is what tears when a joint bends."""
    from scipy.sparse import csr_matrix

    count = int(place.max()) + 1
    e = edges_of(place[faces])
    near = csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(count, count))
    neighbours = np.maximum(np.asarray(near.sum(axis=1)).ravel(), 1.0)[:, None]
    first = np.zeros(count, dtype=np.int64)
    first[place] = np.arange(len(place))
    values = weights[first]
    for _ in range(passes):
        values = (near @ values) / neighbours
    return values[place]


def tidy(rig: Rig, passes: int) -> tuple[np.ndarray, dict]:
    place = welded(rig.positions)
    weights = smoothed(same_at_seams(rig.weights, place), place, rig.faces, passes)
    # Loose parts. A long one that several bones hold is a limb of its own (a skeleton's leg from hip to ankle, a hand in
    # a sleeve) and bends as the model meant it to. Any other moves as one block: a long one (hair, a robot's arm) on its
    # bone, a small one (a pouch, a button, an ear ring) with the mean of its weights, as on one bone alone it leaves
    # the surface it sits on wherever that follows two.
    part = parts_of(place, rig.faces)
    sizes = np.bincount(part)
    extent = float(np.ptp(rig.positions, axis=0).max())
    rigid = bending = 0
    for p in np.flatnonzero(sizes < SMALL_PART * len(part)):
        members = part == p
        long = np.linalg.norm(np.ptp(rig.positions[members], axis=0)) > LONG_PART * extent
        if long and np.bincount(rig.weights[members].argmax(axis=1)).max() < ONE_BONE * sizes[p]:
            bending += 1
            continue
        together = weights[members].mean(axis=0)
        if long:
            together = np.eye(weights.shape[1])[int(np.argmax(rig.weights[members].sum(axis=0)))]
        weights[members] = together
        rigid += 1
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    strongest = weights.max(axis=1, keepdims=True)
    weights[(weights < WEAK) & (weights < strongest)] = 0.0
    top = np.sort(weights, axis=1)[:, -4][:, None] if weights.shape[1] > 4 else 0.0
    weights[weights < top] = 0.0
    weights = same_at_seams(weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12), place)
    return weights, {"parts": int(len(sizes)), "parts_made_rigid": rigid, "parts_that_bend": bending,
                     "influences_per_vertex": round(float((weights > 0).sum(axis=1).mean()), 2)}


# -- pictures ---------------------------------------------------------------------------


def test_pose(rig: Rig, roles: dict[int, tuple[int, int]]) -> dict[int, np.ndarray]:
    """A pose that bends most joints at once. A two-legged character turns its head and body, lowers one arm and
    raises the other, bends its elbows and lifts a knee; anything else has every joint bent a little."""
    turns: dict[int, np.ndarray] = {}
    if roles:
        for bone, (part, sign) in roles.items():
            x, y, z = np.radians(POSE[part])
            if part >= 3 and sign < 0:  # the right side mirrors the left, and does a little less so the two differ
                x, y, z = 0.6 * x, -0.6 * y, -0.6 * z
            turns[bone] = rotation(np.array([0.0, 0.0, 1.0]), z) @ rotation(np.array([0.0, 1.0, 0.0]), y) @ rotation(np.array([1.0, 0.0, 0.0]), x)
        return turns
    for k, p in enumerate(rig.parents):
        if p >= 0 and rig.depth[k] >= 2:
            axis = perpendicular(rig.heads[k] - rig.heads[p])[rig.depth[k] % 2]
            turns[k] = rotation(axis, np.radians(25.0) * (1 if k % 2 else -1))
    return turns


def sheet(rigs: dict[int, Rig], first_seed: int, used: int):
    """The skeleton of every try, front and side, two tries to a row, each under the number that the setting takes."""
    from PIL import Image, ImageDraw

    tile, head = 300, 24
    rows = -(-len(rigs) // 2)
    out = Image.new("RGB", (4 * tile, rows * (tile + head)), (24, 24, 28))
    pen = ImageDraw.Draw(out)
    for i, (seed, rig) in enumerate(rigs.items()):
        low, high = rig.positions.min(axis=0), rig.positions.max(axis=0)
        share = rig.weights / np.maximum(rig.weights.sum(axis=1, keepdims=True), 1e-12)
        picture = draw(rig.positions, rig.faces, share @ bone_colours(len(rig.names)), rig.heads, rig.parents,
                       (low + high) / 2, float((high - low).max()) * 1.08, views=(0.0, 90.0), view=tile)
        x, y = i % 2 * 2 * tile, i // 2 * (tile + head)
        out.paste(picture, (x, y + head))
        note = f"Try {seed - first_seed + 1}: {len(rig.names)} bones" + ("  (used)" if seed == used else "")
        pen.text((x + 8, y + 6), note, fill=(255, 210, 60) if seed == used else (235, 235, 235))
    return out


# -- running the model ---------------------------------------------------------------------


class Progress:
    """Passes ComfyUI's progress on as one part of this stage's own."""

    def __init__(self, stage: Stage, low: float, span: float) -> None:
        self.stage, self.name, self.log = stage, stage.name, stage.log
        self.low, self.span, self.message = low, span, "Rigging"

    def progress(self, step: str, fraction: float | None = None, message: str | None = None) -> None:
        self.stage.progress("rig", round(self.low + self.span * (fraction or 0.0), 3), self.message)


def workflow(checkpoint: str, seed: int, params: dict, given: bool = False) -> dict:
    return {
        "model": {"class_type": "SkinTokensModelLoader", "inputs": {"model_name": checkpoint}},
        "file": {"class_type": "Load3DAdvanced", "inputs": {"model_file": "model.glb", "viewport_state": {}, "width": 512, "height": 512}},
        "rig": {"class_type": "SkinTokensGenerator", "inputs": {
            "model": ["model", 0], "model_3d": ["file", 0], "seed": seed, "num_beams": 10, "top_k": 5, "top_p": 0.95,
            "temperature": 1.0, "repetition_penalty": 2.0, "use_skeleton": given, "bone_names": params["bone_names"],
            "postprocess": False, "skeleton_style": params["skeleton_style"]}},
        "save": {"class_type": "SaveGLB", "inputs": {"mesh": ["rig", 0], "filename_prefix": f"rig_{seed}"}},
    }


def run_model(stage: Stage, source: Path, checkpoint: str, seeds: list[int], folder: str = "_tries", given: bool = False) -> dict[int, Path]:
    """One rigged model for each seed. ``given``: the model has its skeleton already, and only the weights are made."""
    from comfylib import MODEL_PATHS, Comfy, newest

    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    model_paths = work / "model_paths.yaml"
    model_paths.write_text(
        MODEL_PATHS.read_text()
        + f"rig:\n  base_path: {COMFY_MODELS}\n  checkpoints: checkpoints\n"
        + f"rig_nodes:\n  base_path: {NODES.parent}\n  custom_nodes: {NODES.name}\n"
    )
    progress = Progress(stage, 0.05, 0.0)
    comfy = Comfy(progress, work, stage.out_dir / "comfy.log", model_paths=model_paths)
    made: dict[int, Path] = {}
    try:
        shutil.copy(source, comfy.dirs["input"] / "model.glb")
        comfy.wait_ready()
        for i, seed in enumerate(seeds):
            progress.low, progress.span = 0.15 + 0.45 * i / len(seeds), 0.45 / len(seeds)
            progress.message = "Fitting the skin to the bones" if given else f"Rigging, try {i + 1} of {len(seeds)}"
            try:
                comfy.run(workflow(checkpoint, seed, stage.params, given), {}, {"rig": 10.0}, timeout_minutes=10, expected_seconds=10.0)
            except SystemExit as failure:
                # One seed can fail to finish a skeleton; the others still count.
                stage.log(f"try with seed {seed} failed: {failure}")
                if "out of memory" in str(failure) or comfy.process.poll() is not None:
                    raise
                continue
            written = newest(comfy.dirs["output"], f"rig_{seed}_", ".glb")
            if written:
                made[seed] = stage.out_dir / folder / f"seed_{seed}.glb"
                made[seed].parent.mkdir(exist_ok=True)
                shutil.move(written, made[seed])
    finally:
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)
    return made


def main() -> None:
    stage = Stage(STAGE_DIR)
    params = stage.params
    if not params["enabled"]:
        stage.finish({}, {"skipped": True})
        return
    # Only the game model is rigged. On the detailed model, with a hundred times the vertices, SkinTokens gave
    # skeletons of 42 to 92 bones that differed from seed to seed (measured on one model).
    source = existing(stage, outputs_of(stage, "lowbake").get("mesh"))
    if not source:
        stage.finish({}, {"skipped": True, "reason": "no game model to rig"})
        return
    started = time.monotonic()
    timings: dict[str, float] = {}

    def lap(name: str) -> None:
        nonlocal started
        timings[name] = round(time.monotonic() - started, 1)
        started = time.monotonic()

    out = stage.out_dir / "rigged.glb"
    wanted = placed.read(params["joints"])
    # A clear shell of glass is taken off while the skeleton is made, and put back on a bone at the end.
    glass = glasslib.taken_off(source, stage.out_dir / "body.glb")
    if glass:
        source = stage.out_dir / "body.glb"
    if params["body"] in ("auto", "limbless"):
        stage.progress("rig", 0.02, "Looking for limbs")
        body = limbless.rigged(source, out, params["bone_names"], sure=params["body"] == "limbless")
        if body is not None:
            doubts = [COILED] if body.astray > ASTRAY_WARN else []
            mark = placed.mark_of(out)
            moves = wanted["at"] if wanted else {}
            if wanted and wanted["skeleton"] != mark:
                moves = {}
                doubts.append(OTHER)
            if moves:
                limbless.placed(source, out, params["bone_names"], body, moves)
            placed.save_marked(out, mark, bool(moves))
            made = {"body": "limbless", "used_models": [], "astray": round(body.astray, 4), "joints_placed": len(moves)}
            painted = placed.read_painted(params["painted"])
            if painted and painted["skeleton"] != mark:
                doubts.append(UNPAINTED)
            elif painted:
                made["vertices_painted"] = placed.paint(out, painted)
            if glass:
                made["glass_on"] = glasslib.put_back(out, glass)
            lap("limbless")
            finish(stage, made, timings, lap, doubts=doubts)
            return
        if params["body"] == "limbless":
            raise SystemExit("rig: this model cannot be given a skeleton without limbs; set Body to auto")
    # Game engines, the motion models and the names of left and right all take a model to face forward.
    towards, seen = FACES.get(params["faces"]), {}
    if towards is None:
        stage.progress("rig", 0.03, "Finding out which way it faces")
        towards, seen = facing(*read_shape(source))
    doubts = []
    if towards:
        turn_model(source, stage.out_dir / "turned.glb", towards)
        source = stage.out_dir / "turned.glb"
        if glass:
            glass.positions, glass.normals = turned(glass.positions, towards), turned(glass.normals, towards)
        stage.log(f"the model faces {towards:.0f} degrees to the side and was turned to the front: {seen}")
        if seen:
            doubts = [TURNED.format(degrees=abs(round(towards)))]
    checkpoint = CHECKPOINTS[params["weights"]]
    if params["body"] == "person":
        base = stage.out_dir / "person.glb"
        if not placed.person(source, base, params["bone_names"]):
            raise SystemExit("rig: this model cannot be given a person's skeleton")
        with_look(base, None, base)
        made, pictures, chosen, usable = {"body": "person"}, {}, Rig(base), True
    else:
        chosen, base, made, pictures, usable = best_try(stage, source, checkpoint, lap)
    mark = placed.mark_of(base)
    moves = wanted["at"] if wanted else {}
    if wanted and wanted["skeleton"] != mark:
        moves = {}
        doubts.append(OTHER)
    if moves or params["body"] == "person":
        chosen, kept = fit_skin(stage, chosen, moves, mark, checkpoint)
        usable = True
        made |= {"joints_placed": len(moves), "skin_reused": kept}
        lap("skin")

    stage.progress("tidy", 0.75, "Tidying the weights")
    weights, tidied = tidy(chosen, params["smoothing"])
    chosen.save(out, weights)
    with_look(out, source, out)
    placed.save_marked(out, mark, bool(moves))
    lap("tidy")
    painted = placed.read_painted(params["painted"])
    if painted and painted["skeleton"] != mark:
        doubts.append(UNPAINTED)
    elif painted:
        made["vertices_painted"] = placed.paint(out, painted)
    if params["weapon"]:
        held = stage.job_path(params["weapon"])
        if not held.is_file():
            raise SystemExit(f"rig: the weapon's file {params['weapon']} is missing; choose the weapon again")
        stage.progress("weapon", 0.8, "Putting the weapon in the hand")
        made |= weapon.attach(out, held, params["bone_names"], params["weapon_hand"], weapon.read_grip(params["weapon_grip"]))
        lap("weapon")
    if glass:
        made["glass_on"] = glasslib.put_back(out, glass)
    finish(stage, {"weights": params["weights"], "faced": round(towards, 1), **made, **tidied}, timings, lap, usable, doubts, pictures=pictures)


def fit_skin(stage: Stage, rig: Rig, moves: dict[int, np.ndarray], mark: str, checkpoint: str) -> tuple[Rig, bool]:
    """Put the joints where the user wants them and have SkinTokens make the weights anew. Also whether they are from the last run."""
    params, folder = stage.params, stage.out_dir / "_placed"
    made_from = {"version": 1, "skeleton": mark, "at": {str(k): v.tolist() for k, v in sorted(moves.items())}, "weights": params["weights"], "seed": params["seed"]}
    bones = placed.counted(rig, params["bone_names"])
    placed.move(rig, moves)
    skinned = folder / f"seed_{params['seed']}.glb"
    kept = take_over(stage.job_dir, "rig", "_placed", made_from) and skinned.is_file()
    if not kept:
        need_model(checkpoint)
        stage.require_free_gpu("rig", 3000)
        stage.progress("rig", 0.05, "Starting SkinTokens")
        shutil.rmtree(folder, ignore_errors=True)
        ready = stage.out_dir / "placed.glb"
        placed.for_the_model(rig, bones, ready)
        if not run_model(stage, ready, checkpoint, [params["seed"]], "_placed", given=True):
            raise SystemExit("rig: SkinTokens could not fit the skin to these bones; see rig/comfy.log. Another seed may work.")
        ready.unlink()
        with_look(skinned, None, skinned)
        keep_note(folder, made_from)
    rig.weights = placed.weights_from(skinned, rig)
    return rig, kept


def need_model(checkpoint: str) -> None:
    if not (NODES / "ComfyUI-SkinTokens" / "nodes_skintokens.py").is_file() or not (COMFY_MODELS / "checkpoints" / checkpoint).exists():
        raise SystemExit("rig: SkinTokens is not set up; run `scripts/studio.sh models`")


def best_try(stage: Stage, source: Path, checkpoint: str, lap: Callable[[str], None]) -> tuple[Rig, Path, dict, dict[str, str], bool]:
    """Let SkinTokens make several skeletons and choose one: the rig, its file, what to note about it, pictures, and whether it is any good."""
    params = stage.params
    tries_dir = stage.out_dir / "_tries"
    made_from = {"version": 1, "shape": shape_of(source), **{key: params[key] for key in ("seed", "tries", "weights", "bone_names", "skeleton_style")}}
    kept = take_over(stage.job_dir, "rig", "_tries", made_from)
    if kept:
        stage.log("using the skeletons kept from the last run")
    else:
        need_model(checkpoint)

    seeds = [params["seed"] + i for i in range(params["tries"])]
    if not kept:
        stage.require_free_gpu("rig", 3000)
        stage.progress("rig", 0.02, "Starting SkinTokens")
        shutil.rmtree(tries_dir, ignore_errors=True)
        made = run_model(stage, source, checkpoint, seeds)
        if made:
            for path in made.values():
                with_look(path, None, path)
            keep_note(tries_dir, made_from)
    made = {seed: path for seed in seeds if (path := tries_dir / f"seed_{seed}.glb").is_file()}
    lap("model")
    if not made:
        raise SystemExit("rig: SkinTokens did not finish a skeleton for any seed; see rig/comfy.log. Try another seed.")

    stage.progress("judge", 0.62, "Comparing the tries")
    rigs = {seed: Rig(path) for seed, path in made.items()}
    renamed = {seed: name_by_place(rig, params["bone_names"]) or beastnames.name_beast(rig, params["bone_names"]) for seed, rig in rigs.items()}
    swapped = {seed: sides_by_place(rig, params["bone_names"]) for seed, rig in rigs.items()}
    tries = [{"seed": seed, "named_by_place": renamed[seed], "sides_swapped": swapped[seed], **measure(rig, params["bone_names"])} for seed, rig in rigs.items()]
    for t in tries:
        t["disagreement"] = round(disagreement(t["joints"], [o["joints"] for o in tries if o is not t], t["extent"]), 4)
        t["penalty"] = penalty(t)
    for t in tries:
        del t["joints"], t["extent"]
        stage.log(f"seed {t['seed']}: {t}")
    best = min(tries, key=lambda t: t["penalty"])
    if params["use_try"]:
        asked = next((t for t in tries if t["seed"] == params["seed"] + params["use_try"] - 1), None)
        if asked is None:
            raise SystemExit(f"rig: there is no try {params['use_try']}; there are {', '.join(str(t['seed'] - params['seed'] + 1) for t in tries)}")
        best = asked
    picture = stage.out_dir / "tries.png"
    sheet(rigs, params["seed"], best["seed"]).save(picture)
    usable = best["penalty"] <= WORST_PENALTY or not params["check"] or bool(params["use_try"])
    if not usable:
        stage.log(f"no usable skeleton: the best penalty is {best['penalty']}, the limit {WORST_PENALTY}")
    lap("judge")
    return rigs[best["seed"]], made[best["seed"]], {
        "body": "limbs",
        "seed_used": best["seed"],
        "try_used": best["seed"] - params["seed"] + 1,
        "tries_reused": kept,
        "tries": tries,
        "seam_difference_before": best["seam_difference"],
        "bend_tear_before": best["bend_tear"],
    }, {"tries": stage.relative(picture)}, usable


def finish(stage: Stage, made: dict, timings: dict[str, float], lap: Callable[[str], None], usable: bool = True,
           doubts: Sequence[str] = (), pictures: dict[str, str] | None = None) -> None:
    """Measure the rigged model, draw its two pictures and hand it on; only the pictures when the skeleton is not usable."""
    params = stage.params
    out = stage.out_dir / "rigged.glb"
    final = Rig(out)
    tear, worst_joint, worst_share = bend_test(final, final.weights)

    stage.progress("pictures", 0.85, "Drawing the skeleton")
    low, high = final.positions.min(axis=0), final.positions.max(axis=0)
    centre, size = (low + high) / 2, float((high - low).max()) * 1.08
    colours = (final.weights / np.maximum(final.weights.sum(axis=1, keepdims=True), 1e-12)) @ bone_colours(len(final.names))
    skeleton = stage.out_dir / "skeleton.png"
    draw(final.positions, final.faces, colours, final.heads, final.parents, centre, size).save(skeleton)

    upright, roles = humanoid(final, params["bone_names"])
    moved, moved_joints = posed(final, final.weights, test_pose(final, roles if upright else {}))
    edges = edges_of(final.faces)
    lengths = np.maximum(np.linalg.norm(final.positions[edges[:, 0]] - final.positions[edges[:, 1]], axis=1), 1e-12)
    torn = np.zeros(len(final.positions), dtype=bool)
    torn[edges[torn_edges(final.positions, moved, edges, lengths)].ravel()] = True
    marked = torn[final.faces].sum(axis=1) >= 2
    reach = np.abs(np.concatenate([moved, final.positions]) - centre).max() * 2.1
    grey = np.full((len(moved), 3), 0.78)
    pose = stage.out_dir / "pose_test.png"
    draw(moved, final.faces, grey, None, final.parents, centre, max(size, float(reach)), marked).save(pose)
    lap("pictures")

    metrics = {
        **made,
        "usable": usable,
        "warnings": [*doubts] if usable else [*doubts, POOR.format(tries=len(made["tries"]))],
        "bones": len(final.names),
        "bone_names": final.names,
        "humanoid": upright,
        "vertices": int(len(final.positions)),
        "bend_tear": round(tear, 4),
        "worst_bend": worst_joint,
        "worst_bend_tear": round(worst_share, 3),
        "pose_test_torn_faces": int(marked.sum()),
        "bytes": out.stat().st_size,
        "timings": timings,
    }
    model = {"mesh" if usable else "draft": stage.relative(out)}
    stage.finish({**model, "skeleton": stage.relative(skeleton), "pose_test": stage.relative(pose), **(pictures or {})}, metrics)


if __name__ == "__main__":
    main()
