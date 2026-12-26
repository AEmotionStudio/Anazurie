"""Loose cloth on spring bones for a rigged character: skirts, dresses, robes, coat tails, loincloths.

Steps: clothfind finds the cloth below the hips. Up to eight chains of bones hang from the hips around the legs, one in
each direction the cloth hangs, a little inside it. Each cloth vertex is bound to the two chains either side of it,
blended by angle and growing in from the hips. Where the cloth's hem is joined to the legs below the knees, the mesh is
cut, so that the cloth comes away from the ankles instead of stretching a sheet to them.

The animate stage swings these bones like any other loose bone, with three things written on them for it:

- the legs and arms as capsules the cloth is kept out of (on each chain's first bone, "colliders");
- how far a bone may swing from where the hips and legs would carry it (on each chain's first bone, "max_angle");
- where the old weights would carry each bone's end ("carried"): the swing starts from there, so cloth follows the legs
  as before and the springs add the sway.

A cape, or a coat open in front, hangs from above the waist, so the hips carry it and not the legs it was bound to. Over
a skirt it has chains of its own, and NeDO, when chosen, simulates the cape and leaves the skirt to the springs.

Cloth all round the legs from the hips to the ankles (a long dress, a robe) hides legs that were never modelled whole:
whatever is under it above the ankles goes with it, it is carried fully by the legs and swings less.

With Motion set to NeDO, the stage also writes which vertices are the cloth's own surface (drape.npz). The animate
stage then has NeDO simulate that surface through each clip, after the springs, and puts the result back on these
same bones (drape.py); where NeDO is missing or fails, the springs' swing stays.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_DIR.parent))
sys.path.insert(0, str(STAGE_DIR))
sys.path.append(str(STAGE_DIR.parent / "face"))

from riglib import welded  # noqa: E402
from skinlib import Model, add_bones, chain_weights, top_four, write  # noqa: E402
from stagelib import Stage  # noqa: E402

import clothfind  # noqa: E402
from clothfind import at_height, bone, leg_line, share_of  # noqa: E402

CARRY = 0.8  # how much a cloth bone goes where the old weights would carry it, rather than with the hips
LONG_CARRY = 1.0  # the same, for cloth to the ankles all round
SWING = 45  # degrees: how far a cloth bone may swing from where it would be carried
LONG_SWING = 15  # the same, for cloth to the ankles all round
INSET = 0.9  # of the cloth's distance from the middle between the legs: where the chains run
SEGMENT = 0.2  # of the leg's length: about how long each cloth bone is
RAMP = 0.1  # of the leg's length: from the hips, the binding grows from none to full over this length
SECTOR_VERTICES = 15  # a direction needs this many cloth vertices for a chain
BOTH_LEGS = 0.15  # below the knees, a vertex both legs hold more than this of is cloth (no leg's own skin)
OWN_SKIN = 20  # vertices: a leg bone holding at least this many of its own is no wider than them
CARRIED_FROM = 12  # cloth vertices around a bone's end whose old weights say where it is carried


def hang_from_hips(model: Model, cape: np.ndarray) -> None:
    """What the legs held of a cape goes to the hips, in the model and in the rig as read, which says where the springs'
    bones are carried. Held by the thighs, the edge the cape hangs from was pulled apart with each step: the hem went
    twice as deep, and NeDO tore it."""
    rig = model.rig
    legs = [k for side in ("Left", "Right") for k in rig.subtree(bone(rig, f"{side}UpLeg"))]
    rows, hips = np.nonzero(cape)[0], bone(rig, "Hips")
    for weights in (model.weights, rig.weights):
        given = weights[np.ix_(rows, legs)].sum(axis=1)
        weights[np.ix_(rows, legs)] = 0.0
        weights[rows, hips] += given


def leg_capsules(rig, pos: np.ndarray, idx: np.ndarray, cloth: np.ndarray, widest: float) -> list[list]:
    """The legs as capsules [from bone, to bone, radius]: no wider than the cloth's nearest approach to them, nor than
    the leg's own skin where it has enough of its own, nor than `widest` (half the hips' width: under a long dress
    the legs may have no skin of their own to measure)."""
    colliders = []
    for side in ("Left", "Right"):
        for a_name, b_name in ((f"{side}UpLeg", f"{side}Leg"), (f"{side}Leg", f"{side}Foot"), (f"{side}Foot", f"{side}ToeBase")):
            ka, kb = bone(rig, a_name), bone(rig, b_name)
            if ka is None or kb is None:
                continue
            a, b = rig.heads[ka], rig.heads[kb]
            length2 = max(float((b - a) @ (b - a)), 1e-12)

            def along_of(p: np.ndarray) -> np.ndarray:
                return ((p - a) @ (b - a)) / length2

            def from_axis(p: np.ndarray) -> np.ndarray:
                return np.linalg.norm(p - (a + np.clip(along_of(p), 0, 1)[:, None] * (b - a)), axis=1)

            u = along_of(pos[idx])
            along = (u > 0.25) & (u < 1.0)
            r = 0.9 * float(np.percentile(from_axis(pos[idx][along]), 10)) if along.sum() >= 10 else 0.9 * float(from_axis(pos[idx]).min())
            own = (rig.weights[:, ka] > 0.6) & ~cloth[:len(rig.positions)]
            if own.sum() >= OWN_SKIN:
                r = min(r, 1.1 * float(np.percentile(from_axis(rig.positions[own]), 90)))
            r = min(r, widest)
            colliders.append([rig.names[ka], rig.names[kb], round(r, 5)])
    return colliders


def arm_capsules(rig, cloth: np.ndarray) -> list[list]:
    """The arms as capsules [from bone, to bone, radius]: upper arm, forearm and hand (to the fingertips),
    each as wide as the middle of its own skin's distances from the bone, so a sleeve counts but not all of a wide one.
    Reaching down, the hands went up to 7 cm into the wizard's robe."""
    colliders = []
    weights = rig.weights / np.maximum(rig.weights.sum(axis=1, keepdims=True), 1e-12)
    for side in ("Left", "Right"):
        # the hand reaches to the middle finger's tip, or the index finger's, or the furthest joint before it
        tips = [bone(rig, f"{side}Hand{f}{n}") for f in ("Middle", "Index") for n in (4, 3, 2, 1)]
        finger = next((k for k in tips if k is not None), None)
        for ka, kb in ((bone(rig, f"{side}Arm"), bone(rig, f"{side}ForeArm")),
                       (bone(rig, f"{side}ForeArm"), bone(rig, f"{side}Hand")), (bone(rig, f"{side}Hand"), finger)):
            if ka is None or kb is None:
                continue
            a, b = rig.heads[ka], rig.heads[kb]
            rel = rig.positions[(weights[:, ka] > 0.6) & ~cloth[:len(rig.positions)]] - a
            u = rel @ (b - a) / max(float((b - a) @ (b - a)), 1e-12)
            along = (u > 0.1) & (u < 0.9)
            if along.sum() < OWN_SKIN:
                continue
            r = float(np.median(np.linalg.norm(rel[along] - u[along, None] * (b - a), axis=1)))
            colliders.append([rig.names[ka], rig.names[kb], round(r, 5)])
    return colliders


def cut_hem(model: Model, cloth: np.ndarray, below: float) -> int:
    """Gives the cloth's triangles their own copies of the vertices they share with the rest below the height `below`,
    so that the cloth comes away there. Returns how many vertices were copied; `cloth` must be extended by as many."""
    faces = model.faces
    mixed = cloth[faces].any(axis=1) & ~cloth[faces].all(axis=1)
    seam = np.unique(faces[mixed][~cloth[faces[mixed]]])
    seam = seam[model.pos[seam, 1] < below]
    if not len(seam):
        return 0
    copy = np.full(len(model.pos), -1)
    copy[seam] = len(model.pos) + np.arange(len(seam))
    rows = np.nonzero(mixed)[0]
    sub = faces[rows]
    swap = copy[sub] >= 0
    sub[swap] = copy[sub[swap]]
    faces[rows] = sub
    model.faces = faces
    model.pos = np.concatenate([model.pos, model.pos[seam]])
    model.weights = np.concatenate([model.weights, model.weights[seam]])
    for key in ("normals", "tangents", "uv"):
        if getattr(model, key) is not None:
            setattr(model, key, np.concatenate([getattr(model, key), getattr(model, key)[seam]]))
    return len(seam)


def place_chains(pos: np.ndarray, idx: np.ndarray, centre, top: float, leg_len: float, sectors: int):
    """One chain of joints per direction the cloth hangs in, a little inside it. Returns (chains, their angles, theta
    of each cloth vertex); angle 0 is straight ahead (+z), a quarter turn the model's left (+x)."""
    c = np.array([centre(y) for y in pos[idx, 1]])
    rel = pos[idx] - c
    theta = np.arctan2(rel[:, 0], rel[:, 2])
    radius = np.linalg.norm(rel[:, [0, 2]], axis=1)
    chains, angles = [], []
    for a in np.arange(sectors) * 2 * np.pi / sectors:
        sel = np.abs(np.angle(np.exp(1j * (theta - a)))) < np.pi / sectors
        if sel.sum() < SECTOR_VERTICES:
            continue
        ys = pos[idx[sel], 1]
        y_root, y_hem = min(top, float(np.percentile(ys, 98))), float(np.percentile(ys, 2))
        if y_root - y_hem < clothfind.SHORTEST * leg_len:
            continue
        segments = int(np.clip(round((y_root - y_hem) / (SEGMENT * leg_len)), 2, 5))
        joints = []
        for y in np.linspace(y_root, y_hem, segments + 1):
            near = np.abs(ys - y) < 0.08 * leg_len
            r = float(np.median(radius[sel][near])) if near.sum() >= 3 else float(np.median(radius[sel]))
            joints.append(centre(y) + INSET * r * np.array([np.sin(a), 0.0, np.cos(a)]))
        chains.append(np.array(joints))
        angles.append(float(a))
    return chains, angles, theta


def bind(model: Model, idx: np.ndarray, theta: np.ndarray, chains: list[np.ndarray], angles: list[float],
         columns: list[list[int]], ramp: float, sectors: int) -> None:
    """Each cloth vertex to the two chains either side of it, blended by angle; the rest of its weight stays."""
    count = model.weights.shape[1]
    ang = np.array(angles)
    gap = 2 * np.pi / sectors * 1.01
    w_new = np.zeros((len(idx), count))
    strength = np.zeros(len(idx))
    per_chain = [chain_weights(model.pos[idx], chains[k], columns[k][:-1], ramp, count) for k in range(len(chains))]
    for i in range(len(idx)):
        d = np.angle(np.exp(1j * (ang - theta[i])))  # from the vertex to each chain, -pi..pi
        ahead, behind = d >= 0, d < 0
        picks = []
        if ahead.any() and behind.any():
            after = int(np.argmin(np.where(ahead, d, np.inf)))
            before = int(np.argmax(np.where(behind, d, -np.inf)))
            ga, gb = d[after], -d[before]
            if ga + gb <= gap:
                picks = [(after, gb / (ga + gb)), (before, ga / (ga + gb))]
        if not picks:
            picks = [(int(np.argmin(np.abs(d))), 1.0)]
        for k, share in picks:
            w_new[i] += share * per_chain[k][0][i]
            strength[i] += share * per_chain[k][1][i]
    old = model.weights[idx]
    model.weights[idx] = old / np.maximum(old.sum(axis=1, keepdims=True), 1e-12) * (1 - strength[:, None]) + w_new


def sheet(model: Model, cloth: np.ndarray, chains: list[np.ndarray], out: Path) -> None:
    """The model from the front, the side and the back, the cloth tinted and the chains drawn on."""
    from facefind import Front

    lo, hi = model.pos.min(axis=0), model.pos.max(axis=0)
    span = float((hi - lo).max() * 1.1)
    mid = np.array([0.0, float((lo[1] + hi[1]) / 2)])
    centre = np.array([(lo[0] + hi[0]) / 2, 0.0, (lo[2] + hi[2]) / 2])
    keep = np.arange(len(model.faces))
    on_cloth = cloth[model.faces].mean(axis=1) > 0.5
    tiles = []
    for turn in (0, 90, 180):
        a = np.radians(turn)
        rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        view = Front((model.pos - centre) @ rot.T, model.faces, keep, model.uv, model.texture, frame=(mid, span))
        picture = view.picture.astype(float)
        tinted = (view.owner >= 0) & on_cloth[keep[np.maximum(view.owner, 0)]]
        picture[tinted] = 0.55 * picture[tinted] + 0.45 * np.array([230.0, 60.0, 60.0])
        image = Image.fromarray(picture.astype(np.uint8))
        draw = ImageDraw.Draw(image)
        for joints in chains:
            px = view.to_px(((joints - centre) @ rot.T)[:, :2])
            draw.line([tuple(map(float, q)) for q in px], fill=(255, 200, 0), width=2)
            for q in px:
                draw.ellipse([q[0] - 2, q[1] - 2, q[0] + 2, q[1] + 2], fill=(255, 240, 120))
        tiles.append(image.resize((360, 360)))
    out_img = Image.new("RGB", (3 * 360, 360), (24, 24, 28))
    for k, tile in enumerate(tiles):
        out_img.paste(tile, (k * 360, 0))
    out_img.save(out)


def dress(model: Model, sectors: int) -> dict:
    """Finds the cloth, adds its bones and binds it. Returns the metrics, with `chains` and `cloth` for the sheet, or a
    `reason` when there is nothing to do."""
    rig = model.rig
    if not clothfind.has_legs(rig):
        return {"reason": "no Mixamo-named hips and legs in the rig"}
    places = welded(rig.positions)
    found = clothfind.classify(rig, places)
    cloth = found.cloth
    if cloth.sum() < clothfind.SMALLEST:
        return {"reason": "no loose cloth found below the hips", "pelvis_run": found.run, "rings": found.kinds}
    cape = clothfind.find_cape(rig, places, cloth)
    if cape.any():
        hang_from_hips(model, cape)
    top, bottom = found.top, found.bottom
    leg_len = top - bottom
    knees = (top + bottom) / 2
    pos0 = rig.positions
    if found.long_closed:
        # whatever is under the cloth (boot shafts, the legs' lower halves) goes with it; only the feet stay
        on_foot = share_of(rig, ["LeftFoot", "RightFoot"]) > 0.5
        on_arm = share_of(rig, ["LeftShoulder", "RightShoulder"]) > 0.5
        cloth = cloth | ((pos0[:, 1] < knees) & ~on_foot & ~on_arm)
    # below the knees, what both legs hold is no leg's own skin: the cloth's underside between the ankles
    both = np.minimum(share_of(rig, ["LeftUpLeg"]), share_of(rig, ["RightUpLeg"])) > BOTH_LEGS
    underside = both & (pos0[:, 1] < knees) & ~found.cloth
    cloth = cloth | underside
    cut = cut_hem(model, cloth, knees)
    cloth = np.concatenate([cloth, np.ones(cut, bool)])
    old_weights = model.weights.copy()  # for NeDO: where the model's own bones carried everything, before the cloth bones
    pos = model.pos
    legs = [leg_line(rig, s) for s in ("Left", "Right")]

    def centre(y: float) -> np.ndarray:
        return (at_height(legs[0], y) + at_height(legs[1], y)) / 2

    idx = np.nonzero(cloth)[0]
    # A cape gets chains of its own, so that it and the skirt under it can each go their own way. NeDO then moves the
    # cape alone and the skirt stays on the springs: together they tangled, and the thighs came out between the folds.
    layers, surface = [idx], found.cloth
    if cape.any():
        own = np.concatenate([cape, np.zeros(cut, bool)])[idx]
        apart = [place_chains(pos, part, centre, top, leg_len, sectors)[0] for part in (idx[own], idx[~own])]
        if all(apart):
            layers, surface = [idx[own], idx[~own]], found.cloth & cape
    chains, angles, chain_layer = [], [], []
    placed = [place_chains(pos, part, centre, top, leg_len, sectors) for part in layers]
    if not placed[0][0]:
        return {"reason": "the cloth found is too short or too thin for chains of bones", "cloth_vertices": int(len(idx))}
    hips = bone(rig, "Hips")
    columns = add_bones(model, hips, [chain for part in placed for chain in part[0]], prefix="cloth")
    for part, (part_chains, part_angles, theta) in zip(layers, placed):
        bind(model, part, theta, part_chains, part_angles, columns[len(chains):len(chains) + len(part_chains)], RAMP * leg_len, sectors)
        chains += part_chains
        angles += part_angles
        chain_layer += [part] * len(part_chains)
    colliders = leg_capsules(rig, pos, idx, cloth, found.sep / 2) + arm_capsules(rig, cloth)

    # where the old weights would carry each bone's end: the cloth's old weights around it, mostly; the rest the hips
    from scipy.spatial import cKDTree

    old_w = rig.weights / np.maximum(rig.weights.sum(axis=1, keepdims=True), 1e-12)
    carry, widest = (LONG_CARRY, LONG_SWING) if found.long_closed else (CARRY, SWING)
    nodes, joints = model.doc["nodes"], model.skin["joints"]
    for c, cols in enumerate(columns):
        rest_cloth = chain_layer[c][chain_layer[c] < len(pos0)]
        tree = cKDTree(pos0[rest_cloth])
        nodes[joints[cols[0]]].setdefault("extras", {}).update(colliders=colliders, max_angle=widest)
        for j, col in enumerate(cols[:-1]):
            _, near = tree.query(chains[c][j + 1], k=min(CARRIED_FROM, len(rest_cloth)))
            w = old_w[rest_cloth[np.atleast_1d(near)]].mean(axis=0) * carry
            w[hips] += 1 - carry
            top4 = np.argsort(-w)[:4]
            nodes[joints[col]].setdefault("extras", {})["carried"] = [[rig.names[b], round(float(w[b]), 4)] for b in top4 if w[b] > 0.01]
    return {
        "cloth_vertices": int(len(idx)), "chains": len(chains), "bones": int(sum(len(c) for c in columns)),
        "joints_per_chain": [len(c) for c in chains], "directions": [int(round(np.degrees(a))) for a in angles],
        "long_closed": found.long_closed, "cut_vertices": int(cut), "cape_vertices": int(cape.sum()), "carry": carry, "max_angle": widest,
        "colliders": colliders, "rings": found.kinds, "_chains": chains, "_cloth": cloth,
        # for NeDO: the cloth's own surface (not what goes with it under a long dress, nor the hem's cut copies)
        "_surface": np.concatenate([surface, np.zeros(cut, bool)]), "_knees": knees, "_old": old_weights,
        "_riding": np.concatenate([underside, np.ones(cut, bool)]),
    }


# -- the stage ----------------------------------------------------------------------------------


def source_model(stage: Stage) -> Path | None:
    found = stage.previous_result("rig").get("outputs", {}).get("mesh") if (stage.job_dir / "rig" / "result.json").is_file() else None
    return stage.job_path(found) if found and stage.job_path(found).is_file() else None


def main() -> None:
    stage = Stage(STAGE_DIR)
    params = stage.params
    if not params["enabled"]:
        stage.finish({}, {"skipped": True})
        return
    source = source_model(stage)
    if source is None:
        stage.finish({}, {"skipped": True, "reason": "no rigged model"})
        return
    started = time.time()
    stage.progress("finding the cloth", 0.1)
    model = Model(source)
    metrics = dress(model, int(params["chains"]))
    if "reason" in metrics:
        stage.finish({}, {"skipped": True, **metrics})
        return
    stage.progress("writing", 0.8)
    chains, cloth = metrics.pop("_chains"), metrics.pop("_cloth")
    surface, knees, old, riding = metrics.pop("_surface"), metrics.pop("_knees"), metrics.pop("_old"), metrics.pop("_riding")
    out = stage.out_dir / "clothed.glb"
    write(model, out)
    sheet(model, cloth, chains, stage.out_dir / "clothes.png")
    outputs = {"mesh": stage.relative(out), "sheet": stage.relative(stage.out_dir / "clothes.png")}
    metrics["motion"] = params["motion"]
    metrics["used_models"] = []  # NeDO, when chosen, runs in the animate stage, which names it
    drape = stage.out_dir / "drape.npz"
    drape.unlink(missing_ok=True)
    if params["motion"] == "nedo":
        joints, weights = top_four(old)
        np.savez(drape, garment=surface, riding=riding, knees=knees, old_joints=joints.astype(np.int32), old_weights=weights.astype(np.float32))
        outputs["drape"] = stage.relative(drape)
    metrics["seconds"] = round(time.time() - started, 1)
    stage.log(f"{metrics['cloth_vertices']} cloth vertices, {metrics['chains']} chains, {metrics['bones']} bones"
              + (", to the ankles all round" if metrics["long_closed"] else ""))
    stage.finish(outputs, metrics)


if __name__ == "__main__":
    main()
