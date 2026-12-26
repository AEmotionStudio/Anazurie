"""The clothes stage's NeDO motion: after the springs, NeDO simulates the cloth through each clip, and the cloth bones
get its motion back as tracks of turns and places. The simulation runs in NeDO's own environment
(stages/clothes/drape.py, set up by scripts/setup-nedo.sh); this side hands it the model and the posed clips, and
turns what comes back into the clip's tracks. A clip NeDO fails on keeps the springs' swing.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from riglib import Rig
import springs

STAGES = Path(__file__).resolve().parent.parent
PYTHON = STAGES / "clothes" / "vendor" / "venv" / "bin" / "python"
RUNNER = STAGES / "clothes" / "drape.py"
TIMEOUT = 3600  # seconds, for all the clips
FPS = 30


def ready() -> bool:
    return PYTHON.is_file() and RUNNER.is_file() and (STAGES / "clothes" / "vendor" / "nedo" / "infer.py").is_file()


def cloth_bones(rig: Rig) -> list[int]:
    return [k for k, name in enumerate(rig.names) if name.startswith("cloth_")]


def colliders(rig: Rig, cloth: list[int]) -> list[tuple[int, int, float]]:
    """The legs' and arms' capsules the clothes stage wrote on its chains' first bones."""
    for k in cloth:
        named = rig.doc["nodes"][rig.joint_nodes[k]].get("extras", {}).get("colliders")
        if named:
            return [(rig.names.index(a), rig.names.index(b), float(r)) for a, b, r in named if a in rig.names and b in rig.names]
    return []


def as_tracks(rig: Rig, world: np.ndarray, cloth_world: np.ndarray, cloth: list[int]) -> tuple[dict, dict]:
    """The cloth bones' turns and places, each in its parent, for bone matrices in the model's space [frames, bones]."""
    full = world.copy()
    full[:, cloth] = cloth_world
    turns, places = {}, {}
    for k in cloth:
        local = np.linalg.inv(full[:, rig.parents[k]]) @ full[:, k]
        scale = np.linalg.norm(springs._local(rig, k)[:3, :3], axis=0)
        q = Rotation.from_matrix(local[:, :3, :3] / scale).as_quat()
        q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(axis=1) < 0, -1.0, 1.0))[:, None]
        turns[k], places[k] = q, local[:, :3, 3].copy()
    return turns, places


def drape(rig: Rig, clips: list[dict], drape_file: dict, work: Path, log=print) -> dict:
    """Simulates the cloth through every clip and writes the cloth bones' tracks into those NeDO managed. Returns what
    was measured, per clip by name, with `failed` for those that kept the springs, or `failed` for all."""
    cloth = cloth_bones(rig)
    if not cloth:
        return {"failed": "the model has no cloth bones"}
    garment, knees = drape_file["garment"], float(drape_file["knees"])
    count = min(len(garment), len(rig.positions))  # hair cards, added later, are no cloth
    surface = np.zeros(len(rig.positions), bool)
    surface[:count] = garment[:count]
    cloth = [k for k in cloth if (rig.weights[surface, k] > 0).any()]  # a skirt under a cape stays on the springs
    if not cloth:
        return {"failed": "no cloth bone holds the cloth to simulate"}
    # the cloth's underside between the ankles and the hem's copies cut from them ride on the simulated cloth
    riding = np.zeros(len(rig.positions), bool)
    if "riding" in drape_file:
        riding[:count] = drape_file["riding"][:count]
    # how the model's own bones held each vertex before the cloth bones; hair cards keep what they have
    weights = rig.weights / np.maximum(rig.weights.sum(axis=1, keepdims=True), 1e-12)
    old = weights.copy()
    old[:count] = 0.0
    rows = np.repeat(np.arange(count), 4)
    np.add.at(old, (rows, drape_file["old_joints"][:count].astype(int).ravel()), drape_file["old_weights"][:count].ravel())
    tubes = colliders(rig, cloth)
    work.mkdir(parents=True, exist_ok=True)
    for earlier in work.glob("clip_*"):
        shutil.rmtree(earlier)
    worlds = [springs._posed(rig, clip) for clip in clips]
    np.savez(work / "in.npz", positions=rig.positions, faces=rig.faces,
             weights=weights, old_weights=old, rest_world=rig.rest_world,
             names=np.array(rig.names), cloth=np.array(cloth), garment=surface, riding=riding, knees=knees, fps=FPS,
             tube_a=np.array([a for a, _, _ in tubes], int), tube_b=np.array([b for _, b, _ in tubes], int),
             tube_r=np.array([r for _, _, r in tubes], float), clips=len(clips),
             **{f"world_{i}": w for i, w in enumerate(worlds)},
             **{f"looped_{i}": bool(clip["metrics"].get("looped")) for i, clip in enumerate(clips)})
    out = work / "out.npz"
    out.unlink(missing_ok=True)
    try:
        run = subprocess.run([str(PYTHON), str(RUNNER), str(work / "in.npz"), str(out), str(work)],
                             capture_output=True, text=True, timeout=TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        return {"failed": f"NeDO took longer than {TIMEOUT // 60} minutes"}
    (work / "nedo.log").write_text(run.stdout + run.stderr)
    if run.returncode != 0 or not out.is_file():
        tail = (run.stderr.strip().splitlines() or ["no message"])[-1]
        return {"failed": f"NeDO stopped: {tail[:300]}"}
    made = np.load(out)
    metrics = json.loads(str(made["metrics"]))
    per_clip = {}
    for row in metrics.pop("clips"):
        i = row.pop("clip")
        clip = clips[i]
        if f"cloth_world_{i}" in made:
            turns, places = as_tracks(rig, worlds[i], made[f"cloth_world_{i}"], cloth)
            clip["tracks"].update(turns)
            clip["place"].update(places)
        per_clip[clip["name"]] = row
        log(f"NeDO, {clip['name']}: {row}")
    return {**metrics, "clips": per_clip}
