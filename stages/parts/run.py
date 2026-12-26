"""Parts stage: the finished model as separate pieces, closed where they were cut.

PartLLM looks at points on the surface and says which part each belongs to (partllm.py, its own process and Python
environment). This file turns that into clean borders on the mesh, cuts along them and fills the openings
(partslib.py), and writes one object per part. Texture, UVs and shading of the surface stay as they were.

What trying it showed, and what is done about it:
* PartLLM's borders are good, its names often wrong. Parts are numbered, largest first; its name is kept as a guess.
* Asked for fewer than ten parts it can leave out most of the model. It is never asked for fewer; parts are joined here.
* It can skip some of the surface. Large skipped patches become parts of their own, small ones join a neighbour.

Parts the user picked by clicking on the model (pick.py, GeoSAM2) are cut out as they were shown. PartLLM splits what is
left, or it stays in one piece and PartLLM is not needed.

Runs in the bridge stage's environment (`.venv` is a link to it).
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

STAGE_DIR = Path(__file__).resolve().parent
ROOT = STAGE_DIR.parent.parent
sys.path.insert(0, str(STAGE_DIR.parent))
sys.path.insert(0, str(STAGE_DIR))
import partslib as pl  # noqa: E402
from bakelib import Appender, smooth_normals, write_glb  # noqa: E402
from glblib import accessor, image_bytes, read_glb  # noqa: E402
from stagelib import Stage, child_failed  # noqa: E402

MODEL_PYTHON = STAGE_DIR / "vendor" / ".venv" / "bin" / "python"
WEIGHTS = "partllm_int8.safetensors"
PROGRESS_PREFIX = "[partllm progress]"
POINTS = 81_920  # what PartLLM was trained on
FEWEST_ASKED = 10
PICK_PYTHON = STAGE_DIR.parent / "geometry" / ".venv" / "bin" / "python"
PICK_FILES = (PICK_PYTHON, STAGE_DIR / "vendor" / "GeoSAM2" / "sam2" / "configs" / "geosam2.yaml", STAGE_DIR / "vendor" / "geosam2-bf16.pt")
SCRAP = 0.15  # a part of PartLLM's of which less than this is left beside the picked ones is given up
OWN_PART = 0.02  # a skipped patch with at least this share of the surface becomes a part
GAME_SAMPLES = 400_000


def models_dir() -> Path:
    return Path(os.environ.get("STUDIO_PARTLLM_MODELS", ROOT / "models" / "partllm"))


def check_setup(models: Path) -> None:
    check_files((MODEL_PYTHON, STAGE_DIR / "vendor" / "PartLLM" / "verl" / "models" / "transformers" / "qwen3_vl.py", models / WEIGHTS))


def check_files(needed: tuple[Path, ...]) -> None:
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise SystemExit("parts: not set up (missing " + ", ".join(missing) + "). Run `scripts/studio.sh models`.")


def find_model(stage: Stage, names: tuple[str, ...]) -> Path | None:
    for name in names:
        result = stage.job_dir / name / "result.json"
        relative = json.loads(result.read_text()).get("outputs", {}).get("mesh") if result.is_file() else None
        if relative and stage.job_path(relative).is_file():
            return stage.job_path(relative)
    return None


class Model:
    """The one textured mesh of a finished model."""

    def __init__(self, path: Path) -> None:
        self.doc, self.blob = read_glb(path)
        holders = [node for node in self.doc["nodes"] if "mesh" in node]
        if len(holders) != 1 or len(self.doc["meshes"][holders[0]["mesh"]]["primitives"]) != 1 or "skin" in holders[0]:
            raise SystemExit(f"parts: {path.name} is not a single unrigged mesh")
        if any(key in node for node in self.doc["nodes"] for key in ("matrix", "translation", "rotation", "scale")):
            raise SystemExit(f"parts: the mesh in {path.name} is moved or turned, which this stage does not handle")
        primitive = self.doc["meshes"][holders[0]["mesh"]]["primitives"][0]
        self.attributes = {key: accessor(self.doc, self.blob, index) for key, index in primitive["attributes"].items()
                           if key in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0")}
        self.positions = self.attributes["POSITION"]
        self.faces = accessor(self.doc, self.blob, primitive["indices"]).reshape(-1, 3).astype(np.int64)
        self.material = json.loads(json.dumps(self.doc["materials"][primitive["material"]])) if "material" in primitive else {}
        self.weld = pl.weld_vertices(self.positions)
        self.places = np.zeros((int(self.weld.max()) + 1, 3))
        self.places[self.weld] = self.positions
        self.normals, self.area = pl.face_vectors(self.positions, self.faces)
        self.middle = self.positions[self.faces].astype(np.float64).mean(axis=1)
        self.near = pl.neighbours(self.positions, self.faces, self.weld)
        self._picture: np.ndarray | None = None

    def colours(self, uv: np.ndarray) -> np.ndarray:
        """The colour picture at these places, 0-255."""
        from PIL import Image

        pbr = self.material.get("pbrMetallicRoughness", {})
        factor = np.array(pbr.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0))[:3])
        if "baseColorTexture" not in pbr or "TEXCOORD_0" not in self.attributes:
            return np.tile(255.0 * factor, (len(uv), 1))
        if self._picture is None:
            self._picture = np.asarray(Image.open(io.BytesIO(image_bytes(self.doc, self.blob, pbr["baseColorTexture"]["index"]))).convert("RGB"))
        high, wide = self._picture.shape[:2]
        x = np.clip((uv[:, 0] * wide).astype(np.int64), 0, wide - 1)
        y = np.clip((uv[:, 1] * high).astype(np.int64), 0, high - 1)
        return self._picture[y, x].astype(np.float64)


def ask_partllm(stage: Stage, model: Model, models: Path, count: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Where it was asked about, its scores there (a row per part, the last one for "no part") and its names."""
    points, face, weights = pl.sample(model.positions, model.faces, POINTS, int(stage.params["seed"]))
    uv = model.attributes.get("TEXCOORD_0")
    at = np.einsum("nk,nkj->nj", weights, uv[model.faces[face]]) if uv is not None else np.zeros((len(points), 2))
    given = stage.out_dir / "points.npz"
    np.savez(given, points=points, normals=model.normals[face], colours=model.colours(at))
    command = [str(MODEL_PYTHON), "-u", str(STAGE_DIR / "partllm.py"), "--models", str(models), "--input", str(given),
               "--output", str(stage.out_dir), "--parts", str(count), "--seed", str(int(stage.params["seed"]))]
    process = subprocess.Popen(command, cwd=str(STAGE_DIR), env={**os.environ, "PYTHONUNBUFFERED": "1"}, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
    assert process.stdout is not None
    said: list[str] = []
    try:
        for line in process.stdout:
            line = line.rstrip("\n")
            said.append(line)
            if line.startswith(PROGRESS_PREFIX):
                number, _, text = line[len(PROGRESS_PREFIX):].strip().partition(" ")
                stage.progress("partllm", round(0.02 + 0.78 * float(number) / 100.0, 3), text or None)
            else:
                stage.log(line)
    except BaseException:
        process.kill()  # do not leave it on the graphics card
        raise
    if process.wait() != 0:
        raise child_failed(f"parts: PartLLM failed with exit code {process.returncode}; see the log above", process.returncode, "\n".join(said[-40:]))
    answer = stage.out_dir / f"parts_{count}.npz"
    with np.load(answer) as got:
        scores, names = got["scores"].astype(np.float32), [str(n) for n in got["names"]]
    given.unlink()
    answer.unlink()
    return points, scores, names


def detailed_labels(stage: Stage, model: Model, points: np.ndarray, scores: np.ndarray, wanted: int) -> tuple[np.ndarray, dict]:
    """A part number for every triangle, from the scores at the points."""
    smallest = float(stage.params["min_part_fraction"])
    chance = np.exp(scores - scores.max(axis=0, keepdims=True))
    chance = (chance / chance.sum(axis=0, keepdims=True)).T
    owner = pl.sample(model.positions, model.faces, POINTS, int(stage.params["seed"]))[1]
    distance, index = cKDTree(points).query(model.middle, k=6, workers=-1)
    # Points on the other side of a thin wall do not count.
    facing = np.clip(np.einsum("nkj,nj->nk", model.normals[owner][index], model.normals), 0.0, 1.0) + 1e-3
    weight = facing / (distance + 1e-4 + distance.mean())
    opinion = np.einsum("nk,nkp->np", weight / weight.sum(axis=1, keepdims=True), chance[index])
    labels = pl.smooth(opinion, model.positions, model.faces, model.near).argmax(axis=1)
    skipped = scores.shape[0] - 1
    share = float(model.area[labels == skipped].sum() / model.area.sum())
    labels = pl.join_specks(labels, model.area, model.near, smallest)
    labels, added = pl.claim_skipped(labels, skipped, model.middle, model.area, model.near, OWN_PART)
    labels = pl.join_specks(labels, model.area, model.near, smallest)
    found = len(np.unique(labels))
    info = {"found": found, "skipped_surface": round(share, 4), "parts_from_skipped": added}
    if wanted and found > wanted:
        # Remember which of PartLLM's parts each joined part is mostly made of, for the name.
        joined = pl.join_to_count(labels, model.middle, model.area, model.near, wanted)
        table = np.zeros((int(joined.max()) + 1, int(labels.max()) + 1))
        np.add.at(table, (joined, labels), model.area)
        labels = table.argmax(axis=1)[joined]
    return labels, info


def game_labels(stage: Stage, game: Model, model: Model, labels: np.ndarray) -> np.ndarray:
    """The game model's triangles take the part of the detailed surface next to them that faces the same way."""
    points, face, _ = pl.sample(model.positions, model.faces, GAME_SAMPLES, 0)
    inside = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], np.float64)
    inside /= inside.sum(axis=1, keepdims=True)
    spots = np.einsum("sk,nkj->nsj", inside, game.positions[game.faces].astype(np.float64)).reshape(-1, 3)
    distance, index = cKDTree(points).query(spots, k=8, workers=-1)
    normal = np.repeat(game.normals, len(inside), axis=0)
    weight = (np.clip(np.einsum("nkj,nj->nk", model.normals[face[index]], normal), 0.0, 1.0) + 1e-3) / (distance + 1e-4)
    votes = np.zeros((len(game.faces), int(labels.max()) + 1))
    triangle = np.repeat(np.arange(len(game.faces)), len(inside) * index.shape[1])
    np.add.at(votes, (triangle, labels[face[index]].reshape(-1)), weight.reshape(-1))
    votes /= votes.sum(axis=1, keepdims=True)
    result = pl.smooth(votes, game.positions, game.faces, game.near, rounds=3, keep=0.5).argmax(axis=1)
    return pl.join_specks(result, game.area, game.near, float(stage.params["min_part_fraction"]))


def picked_parts(text: str) -> list[dict]:
    """What the `picked` setting says: [{"name": ..., "pieces": [{"at": [x, y, z], "add": true, "guess": 0}, ...]}, ...]."""
    if not text.strip():
        return []
    try:
        parts = json.loads(text)
        found = [{"name": " ".join(str(part.get("name", "")).split())[:40], "pieces": [
            {"at": [float(x) for x in piece["at"]], "add": bool(piece.get("add", True)), "guess": int(piece.get("guess", 0))} for piece in part["pieces"]]}
            for part in parts]
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise SystemExit("parts: the setting for picked parts cannot be read; pick them again in the 3D view") from error
    return [part for part in found if part["pieces"]]


def ask_geosam2(stage: Stage, source: Path, parts: list[dict], faces: int) -> np.ndarray:
    """Which triangles each picked part has: a row for each. Clicks made on this very model were kept by the 3D view."""
    given, answer = stage.out_dir / "picked.json", stage.out_dir / "picked.npz"
    given.write_text(json.dumps(parts))
    process = subprocess.run([str(PICK_PYTHON), "-u", str(STAGE_DIR / "pick.py"), "write", str(source), str(stage.job_dir / "picks"), str(given), str(answer)],
                             cwd=str(STAGE_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if process.returncode != 0:
        why = (process.stdout.strip().splitlines() or ["no error message was printed"])
        for line in why:
            stage.log(line)
        raise child_failed(f"parts: the picked parts could not be found on the model: {why[-1].removeprefix('ValueError: ')}", process.returncode, why[-1])
    with np.load(answer) as got:
        rows = np.unpackbits(got["faces"], axis=1, count=faces).astype(bool)
    given.unlink()
    answer.unlink()
    return rows


def put_picked(model: Model, labels: np.ndarray, rows: np.ndarray, smallest: float, whole: bool) -> tuple[np.ndarray, np.ndarray]:
    """The picked parts over the labels there are; where two overlap, the later one has it. Returns the labels, and which
    of them each picked part became (-1: nothing of it is left). ``whole``: the rest is one piece, wherever its bits are."""
    first = int(labels.max()) + 1
    before = np.bincount(labels, weights=model.area, minlength=first)
    labels = labels.copy()
    for n, row in enumerate(rows):
        labels[row] = first + n
    after = np.bincount(labels, weights=model.area, minlength=first + len(rows))[:first]
    scraps = np.flatnonzero((after > 0) & (after < SCRAP * before))
    if len(scraps):
        # They join a part beside them that was not picked, where there is one.
        free = (labels[model.near.first] < first) & (labels[model.near.second] < first)
        near = pl.Neighbours(model.near.first[free], model.near.second[free], model.near.length[free])
        none = first + len(rows)
        labels = pl.claim_skipped(np.where(np.isin(labels, scraps), none, labels), none, model.middle, model.area, near, 2.0)[0]
    mine = np.arange(first, first + len(rows))
    labels = pl.join_specks(labels, model.area, model.near, smallest, scattered=(*mine.tolist(), *(range(first) if whole else ())))
    return labels, np.where(np.isin(mine, labels), mine, -1)


def linear(colour: np.ndarray) -> list[float]:
    c = np.clip(colour / 255.0, 0.0, 1.0)
    return [round(float(x), 5) for x in np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)] + [1.0]


def write_parts(model: Model, labels: np.ndarray, order: list[int], guesses: dict[int, str], given: dict[int, str], close: bool, target: Path) -> dict:
    """One object per part, in ``order``. Filled cuts are a second surface of their part, in one plain colour."""
    corner = model.weld[model.faces]
    cuts = pl.cut(model.places, corner, labels)
    places = np.vstack([model.places, cuts.extra])

    source = model.doc
    doc: dict = {"asset": {"version": "2.0", "generator": "Anazurie"}, "scene": 0, "scenes": [{"nodes": []}], "nodes": [], "meshes": [],
                 "materials": [model.material], "accessors": [], "bufferViews": []}
    out = Appender(doc, b"")
    if source.get("textures"):
        doc["textures"] = source["textures"]
        doc["images"] = [{**{k: v for k, v in image.items() if k != "bufferView"}, "bufferView": out.view(
            model.blob[source["bufferViews"][image["bufferView"]].get("byteOffset", 0):][: source["bufferViews"][image["bufferView"]]["byteLength"]])}
            for image in source["images"]]
        if source.get("samplers"):
            doc["samplers"] = source["samplers"]
    for key in ("extensionsUsed", "extensionsRequired"):
        if source.get(key):
            doc[key] = source[key]

    def surface(attributes: dict[str, np.ndarray], faces: np.ndarray, material: int) -> dict:
        kinds = {"POSITION": "VEC3", "NORMAL": "VEC3", "TANGENT": "VEC4", "TEXCOORD_0": "VEC2"}
        made = {key: out.attribute(values, kinds[key]) for key, values in attributes.items()}
        points = attributes["POSITION"].astype(np.float32)
        doc["accessors"][made["POSITION"]].update(min=[float(x) for x in points.min(axis=0)], max=[float(x) for x in points.max(axis=0)])
        index = faces.astype(np.uint32)
        doc["accessors"].append({"bufferView": out.view(index.tobytes(), 34963), "componentType": 5125, "count": int(index.size), "type": "SCALAR"})
        return {"attributes": made, "indices": len(doc["accessors"]) - 1, "material": material, "mode": 4}

    uv = model.attributes.get("TEXCOORD_0")
    report = []
    for part in order:
        name = f"part_{part + 1:02d}"
        faces = model.faces[labels == part]
        used, local = np.unique(faces, return_inverse=True)
        primitives = [surface({key: values[used] for key, values in model.attributes.items()}, local.reshape(-1, 3), 0)]
        caps = cuts.caps.get(part, []) if close else []
        whole = corner[labels == part]
        if caps:
            fill = np.vstack(caps)
            whole = np.vstack([whole, fill])
            places_used, normals, triangles, start = [], [], [], 0
            for cap in caps:  # each filled cut is shaded by itself
                mine, at = np.unique(cap, return_inverse=True)
                at = at.reshape(-1, 3)
                places_used.append(places[mine])
                normals.append(smooth_normals(places[mine], at))
                triangles.append(at + start)
                start += len(mine)
            rim = np.isin(model.weld[used], np.unique(fill))
            colour = model.colours(uv[used[rim]]).mean(axis=0) if uv is not None and rim.any() else np.full(3, 180.0)
            doc["materials"].append({"name": f"{name}_cut", "pbrMetallicRoughness": {"baseColorFactor": linear(colour), "metallicFactor": 0.0, "roughnessFactor": 0.8}})
            primitives.append(surface({"POSITION": np.vstack(places_used), "NORMAL": np.vstack(normals)}, np.vstack(triangles), len(doc["materials"]) - 1))
        extras = {key: names[part] for key, names in (("given", given), ("guess", guesses)) if names.get(part)}
        doc["meshes"].append({"name": f"{name}_mesh", "primitives": primitives})
        doc["nodes"].append({"name": name, "mesh": len(doc["meshes"]) - 1, **({"extras": extras} if extras else {})})
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]) - 1)
        still_open = pl.open_edges(whole)
        report.append({"name": name, "given": given.get(part, ""), "guess": guesses.get(part, ""), "triangles": int(len(faces)), "cut_triangles": int(sum(len(c) for c in caps)),
                       "surface": round(float(model.area[labels == part].sum() / model.area.sum()), 4), "open_edges": still_open, "closed": still_open == 0})
    write_glb(target, doc, out.blob())
    return {"parts": len(order), "closed_parts": sum(r["closed"] for r in report), "open_edges_before": pl.open_edges(corner),
            "irregular_border_edges": cuts.irregular, "bytes": target.stat().st_size, "list": report}


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    targets = {"mesh": stage.out_dir / "parts.glb", "game_mesh": stage.out_dir / "game_parts.glb"}
    for stale in targets.values():
        stale.unlink(missing_ok=True)
    if not p["enabled"]:
        stage.log("not enabled; the model stays in one piece")
        stage.finish({}, {"skipped": True})
        return
    wanted = int(p["parts"])
    if wanted == 1:
        raise SystemExit("parts: the number of parts must be 0 (let the model decide) or at least 2")
    picked = picked_parts(str(p["picked"]))
    split = p["rest"] == "split"
    if not picked and not split:
        raise SystemExit("parts: nothing was picked in the 3D view, and splitting by itself is off")
    models = models_dir()
    if split:
        check_setup(models)
    if picked:
        check_files(PICK_FILES)
    source = find_model(stage, ("bake", "texture"))
    if source is None:
        raise SystemExit("parts: there is no textured model to split yet")
    stage.require_free_gpu("partllm" if split else "geosam2", 8000 if split else 2500)

    timings: dict[str, float] = {}
    stage.progress("read", 0.0, "Reading the model")
    t = time.monotonic()
    model = Model(source)
    timings["read"] = time.monotonic() - t

    names: list[str] = []
    info: dict = {}
    labels = np.zeros(len(model.faces), np.int64)
    if picked:  # first: when a click cannot be used, that is known in seconds
        t = time.monotonic()
        stage.progress("picked", 0.01, "Finding the parts you picked")
        rows = ask_geosam2(stage, source, picked, len(model.faces))
        timings["picked"] = time.monotonic() - t
    if split:
        t = time.monotonic()
        points, scores, names = ask_partllm(stage, model, models, max(wanted, FEWEST_ASKED) if wanted else 0)
        timings["partllm"] = time.monotonic() - t
    stage.progress("borders", 0.82, "Finding clean borders")
    t = time.monotonic()
    if split:
        labels, info = detailed_labels(stage, model, points, scores, wanted)
        if wanted and len(np.unique(labels)) < wanted:
            stage.log(f"asked for about {wanted} parts; PartLLM found {len(np.unique(labels))}")
    became = np.zeros(0, np.int64)
    if picked:
        labels, became = put_picked(model, labels, rows, float(p["min_part_fraction"]), not split)
    # Numbered by size, the largest first.
    sizes = np.bincount(labels, weights=model.area)
    by_size = [int(k) for k in np.argsort(-sizes, kind="stable") if sizes[k] > 0]
    number = np.full(len(sizes), -1)
    number[by_size] = np.arange(len(by_size))
    labels = number[labels]
    guesses = {n: names[k] if k < len(names) and k not in became else "" for n, k in enumerate(by_size)}
    given = {int(number[k]): part["name"] for k, part in zip(became, picked) if k >= 0}
    gone = [part["name"] or f"picked part {n + 1}" for n, (k, part) in enumerate(zip(became, picked)) if k < 0]
    if len(by_size) < 2:
        raise SystemExit("parts: the picked parts leave nothing to separate; pick less of the model")
    timings["borders"] = time.monotonic() - t

    stage.progress("cut", 0.9, f"Cutting into {len(by_size)} parts")
    t = time.monotonic()
    close = bool(p["cap_cuts"])
    detailed = write_parts(model, labels, list(range(len(by_size))), guesses, given, close, targets["mesh"])
    outputs = {"mesh": stage.relative(targets["mesh"])}
    metrics = {"from": stage.relative(source), "asked": wanted, **info, "partllm_names": names, "picked": len(picked), **detailed}
    if gone:
        metrics["warning"] = f"Nothing was left of {', '.join(gone)}: another picked part covers it, or it is too small."
    timings["cut"] = time.monotonic() - t

    low = find_model(stage, ("lowbake",)) if p["split_game_model"] else None
    if low is not None:
        stage.progress("game", 0.96, "Splitting the game model")
        t = time.monotonic()
        game = Model(low)
        game_label = game_labels(stage, game, model, labels)
        left = sorted(int(k) for k in np.unique(game_label))
        metrics["game"] = write_parts(game, game_label, left, guesses, given, close, targets["game_mesh"])
        metrics["game"]["missing"] = [f"part_{k + 1:02d}" for k in range(len(by_size)) if k not in left]
        outputs["game_mesh"] = stage.relative(targets["game_mesh"])
        timings["game"] = time.monotonic() - t
        if metrics["game"]["missing"]:
            stage.log("too small for the game model: " + ", ".join(metrics["game"]["missing"]))

    stage.log(f"{detailed['parts']} parts, {detailed['closed_parts']} of them closed (the whole model has {detailed['open_edges_before']} open edges)")
    metrics["timings"] = {k: round(v, 1) for k, v in timings.items()}
    stage.finish(outputs, metrics)


if __name__ == "__main__":
    main()
