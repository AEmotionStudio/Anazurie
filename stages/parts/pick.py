"""Picking a part of the finished model by clicking on it, with GeoSAM2 (Apache-2.0, VAST-AI-Research).

The model is drawn from twelve sides. A click on its surface goes to the drawing that shows the spot best; GeoSAM2 marks
the part there and finds it again in the other drawings, and those marks are put back on the triangles. A click gives a
*piece*; a part is made of pieces that are added or taken away, in order. What trying it showed (docs/build-plan.md): that
works better than telling GeoSAM2 "not this"; and the drawings disagree about how far a part goes, but nearly always one
of the best five is right. So a click has several answers, its *guesses*, to go through.

    pick.py serve <model.glb> <kept>              stays, and answers one line of JSON on stdin with one on stdout:
        {"pieces": [{"at": [x, y, z], "add": true, "guess": 0}, ...]}
            ->  {"faces": <base64, one bit a triangle>, "count": n, "guesses": <answers the last click has, 0: maybe more>}
        or {"problem": "..."}. The first line it writes, once it can answer, is {"ready": true, "triangles": n}.
    pick.py write <model.glb> <kept> <parts.json> <out.npz>
        for the parts stage: parts.json is [{"pieces": [...]}, ...], out.npz has ``faces``, a row of bits for each part.

Places are in the model file's own coordinates. Pieces found are kept in the folder <kept>, so that the stage cuts out
exactly what was shown, and an old click is answered at once. Runs in the geometry stage's Python environment.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import sys
import types
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
CODE = STAGE_DIR / "vendor" / "GeoSAM2"
WEIGHTS = STAGE_DIR / "vendor" / "geosam2-bf16.pt"
sys.path[:0] = [str(STAGE_DIR), str(STAGE_DIR.parent)]
import partslib as pl  # noqa: E402
from glblib import accessor, read_glb  # noqa: E402

VERSION = 1  # of the way a click becomes a piece; another one makes the pieces kept so far useless
SIZE = 1024
VIEWS = 12
ANGLE = 2 * math.atan(18 / 50)  # how wide the authors' camera sees
FOCAL = 0.5 * SIZE / math.tan(0.5 * ANGLE)
SPECK = 0.0002  # patches with less than this share of the surface are not a piece's own
ALIKE = 0.9  # two answers that share this much are one
NOTHING = "Nothing was found there. Click somewhere else on the part."
HIDDEN = "That spot is too hidden to be recognised. Click where the part can be seen from outside."


def cameras(size: np.ndarray) -> np.ndarray:
    """Where the twelve drawings are made from, as the authors' camera-to-world matrices (z up)."""
    away = 50 / 36 * np.linalg.norm(size)
    made = []
    for k, up in enumerate([0, 25, 0, -25] * 3):
        turn, up = math.radians(-90 + 30 * k), math.radians(up)
        z = np.array([math.cos(up) * math.cos(turn), math.cos(up) * math.sin(turn), math.sin(up)])
        x = np.cross([0, 0, 1], z)
        x /= np.linalg.norm(x)
        matrix = np.eye(4)
        matrix[:3] = np.stack([x, np.cross(z, x), z, away * z], axis=1)
        made.append(matrix)
    return np.array(made)


def upright(a: np.ndarray) -> np.ndarray:
    """From the file's y up to the z up GeoSAM2 learnt from."""
    return np.stack([a[..., 0], -a[..., 2], a[..., 1]], axis=-1)


def draw(places, faces, camera):
    """Which triangle each pixel of one drawing shows (-1: none), its depth there, and the three corner weights."""
    import torch

    seen = (places - camera[:3, 3]) @ camera[:3, :3]
    depth = -seen[:, 2]
    x = FOCAL * seen[:, 0] / depth + SIZE / 2
    y = -FOCAL * seen[:, 1] / depth + SIZE / 2
    tx, ty, tz = x[faces], y[faces], 1 / depth[faces]
    # Pixel centres are at halves.
    left = (tx.amin(1) - 0.5).ceil().clamp(0, SIZE).long()
    top = (ty.amin(1) - 0.5).ceil().clamp(0, SIZE).long()
    wide = ((tx.amax(1) - 0.5).floor().clamp(-1, SIZE - 1).long() - left + 1).clamp(min=0)
    high = ((ty.amax(1) - 0.5).floor().clamp(-1, SIZE - 1).long() - top + 1).clamp(min=0)
    twice = (tx[:, 1] - tx[:, 0]) * (ty[:, 2] - ty[:, 0]) - (tx[:, 2] - tx[:, 0]) * (ty[:, 1] - ty[:, 0])
    count = torch.where(twice.abs() > 1e-12, wide * high, 0)
    nearest = torch.full((SIZE * SIZE,), 1 << 62, dtype=torch.int64, device=places.device)

    def weights(face, px, py):
        cx, cy = px + 0.5, py + 0.5
        a = (tx[face, 1] - cx) * (ty[face, 2] - cy) - (tx[face, 2] - cx) * (ty[face, 1] - cy)
        b = (tx[face, 2] - cx) * (ty[face, 0] - cy) - (tx[face, 0] - cx) * (ty[face, 2] - cy)
        return torch.stack([a, b, twice[face] - a - b], 1) / twice[face][:, None]

    todo = count.nonzero()[:, 0]
    batches = (count[todo].cumsum(0) - 1) // 20_000_000  # as many pixels at once as fit in little memory
    for batch in batches.unique().tolist():
        some = todo[batches == batch]
        face = some.repeat_interleave(count[some])
        first = count[some].cumsum(0) - count[some]
        step = torch.arange(len(face), device=places.device) - first.repeat_interleave(count[some])
        px, py = left[face] + step % wide[face], top[face] + step // wide[face]
        w = weights(face, px, py)
        inside = (w >= -1e-9).all(1)
        face, px, py, w = face[inside], px[inside], py[inside], w[inside]
        far = 1 / (w * tz[face]).sum(1)
        nearest.scatter_reduce_(0, py * SIZE + px, ((far * 2.0**26).long() << 32) | face, "amin")
    shown = torch.where(nearest < 1 << 62, nearest & 0xFFFFFFFF, -1)
    at = (shown >= 0).nonzero()[:, 0]
    w = weights(shown[at], at % SIZE, at // SIZE) * tz[shown[at]]
    far = torch.zeros(SIZE * SIZE, dtype=places.dtype, device=places.device)
    far[at] = 1 / w.sum(1)
    corner = torch.zeros((SIZE * SIZE, 3), dtype=places.dtype, device=places.device)
    corner[at] = w * far[at][:, None]
    return shown.reshape(SIZE, SIZE), far.reshape(SIZE, SIZE), corner.reshape(SIZE, SIZE, 3)


def as_learnt(picture: np.ndarray) -> np.ndarray:
    """GeoSAM2 learnt from drawings kept as WebP, which blurs colours a little. Without that it finds other parts where
    the choice is close, such as a shirt with or without the arms."""
    from PIL import Image

    file = io.BytesIO()
    Image.fromarray(picture).save(file, "WEBP", quality=100, method=0)
    drawn = Image.open(file).convert("RGBA")
    return np.asarray(Image.alpha_composite(Image.new("RGBA", drawn.size, (255, 255, 255, 255)), drawn).convert("RGB"))


def stand_ins() -> None:
    """GeoSAM2 imports two packages for things not used here: settings files (hydra) and remote files (iopath)."""
    for name in ("hydra", "hydra.core", "hydra.core.global_hydra", "iopath", "iopath.common", "iopath.common.file_io"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["hydra"].initialize_config_module = lambda *a, **k: None
    sys.modules["hydra.core.global_hydra"].GlobalHydra = types.SimpleNamespace(instance=lambda: types.SimpleNamespace(is_initialized=lambda: True))
    sys.modules["iopath.common.file_io"].g_pathmgr = None


def built(plan):
    """What a part of GeoSAM2's settings file describes: ``_target_`` names a class, the rest is what it is made with."""
    if isinstance(plan, list):
        return [built(p) for p in plan]
    if isinstance(plan, str):
        try:
            return float(plan)  # YAML 1.1 reads 1e-6 as text
        except ValueError:
            return plan
    if not isinstance(plan, dict):
        return plan
    made = {key: built(value) for key, value in plan.items() if key != "_target_"}
    if "_target_" not in plan:
        return made
    module, _, name = plan["_target_"].rpartition(".")
    return getattr(__import__(module, fromlist=[name]), name)(**made)


def network(device: str):
    import torch
    import yaml

    warnings.filterwarnings("ignore")
    stand_ins()
    if str(CODE) not in sys.path:
        sys.path.insert(1, str(CODE))
    import sam2.sam2_video_predictor_geosam2 as authors

    authors.tqdm = lambda x, **_: x

    class Predictor(authors.SAM2VideoPredictor):
        """Remembers what it saw in each drawing, so that only the first click looks at all of them."""

        def _get_image_feature(self, state, frame_idx, batch_size):
            kept = state.setdefault("all_features", {})
            if frame_idx in kept:
                state["cached_features"] = {frame_idx: kept[frame_idx]}
            answer = super()._get_image_feature(state, frame_idx, batch_size)
            kept[frame_idx] = state["cached_features"][frame_idx]
            return answer

    plan = yaml.safe_load((CODE / "sam2" / "configs" / "geosam2.yaml").read_text())["model"]
    plan.pop("_target_")
    # The authors' own choices for clicks.
    net = Predictor(**built(plan), binarize_mask_from_pts_for_mem_enc=True, sam_mask_decoder_extra_args={
        "dynamic_multimask_via_stability": True, "dynamic_multimask_stability_delta": 0.05, "dynamic_multimask_stability_thresh": 0.98})
    missing, unknown = net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model"], strict=False)
    if missing or unknown:
        raise SystemExit(f"parts: GeoSAM2's weights do not fit its code ({len(missing)} missing, {len(unknown)} unknown)")
    return net.to(device).eval()


class Surface:
    """The finished model, and which of its triangles are where."""

    def __init__(self, path: Path) -> None:
        doc, blob = read_glb(path)
        meshes = [p for mesh in doc["meshes"] for p in mesh["primitives"]]
        if len(meshes) != 1:
            raise SystemExit(f"parts: {path.name} is not a single mesh")
        self.positions = accessor(doc, blob, meshes[0]["attributes"]["POSITION"])
        self.faces = accessor(doc, blob, meshes[0]["indices"]).reshape(-1, 3).astype(np.int64)
        self.shading = accessor(doc, blob, meshes[0]["attributes"]["NORMAL"]) if "NORMAL" in meshes[0]["attributes"] else None
        self.key = hashlib.sha256(self.positions.tobytes() + self.faces.tobytes() + bytes([VERSION])).hexdigest()[:16]


class Picker:
    def __init__(self, model: Path, kept: Path) -> None:
        self.surface = Surface(model)
        self.kept = kept / self.surface.key
        self.known: dict[str, list] = {}
        self.near = self.state = None

    # ---- Clicks -------------------------------------------------------------------------------------------------

    def part(self, pieces: list[dict]) -> np.ndarray:
        """The triangles of a part: its pieces added and taken away, in order. ValueError: a sentence for the user."""
        chosen = np.zeros(len(self.surface.faces), bool)
        for piece in pieces:
            found = self.piece(piece["at"], int(piece.get("guess", 0)))[0]
            chosen = chosen | found if piece.get("add", True) else chosen & ~found
        if len(pieces) > 1 and chosen.any() and not chosen.all():
            self.measure()
            chosen = pl.join_specks(chosen.astype(np.int64), self.area, self.near, SPECK, scattered=(0, 1)).astype(bool)
        return chosen

    def piece(self, at, guess: int = 0) -> tuple[np.ndarray, int]:
        """The ``guess``-th answer to a click, and how many there are, or 0 while that is not known. Each drawing that
        shows the place gives an answer; those much like an earlier one are left out. After the last comes the first."""
        at = [round(x, 5) for x in at]
        name = hashlib.sha256(json.dumps(at).encode()).hexdigest()[:16]
        file, count = self.kept / f"{name}.npz", len(self.surface.faces)
        if name not in self.known:
            self.known[name] = [[], None]  # the answers, and the drawings still to ask (None: not looked up yet)
            if file.is_file():
                with np.load(file) as had:
                    self.known[name] = [[np.unpackbits(row, count=count).astype(bool) for row in had["faces"]], had["left"].tolist()]
        answers, left = self.known[name]
        if left is None or (left and guess >= len(answers)):
            self.open()
            left = self.seen_from(np.array(at)) if left is None else left
            while left and guess >= len(answers):
                found = self.on_surface(self.masks(*left.pop(0)))
                if found.any() and not any(self.area[found & a].sum() > ALIKE * self.area[found | a].sum() for a in answers):
                    answers.append(found)
            self.known[name] = [answers, left]
            self.kept.mkdir(parents=True, exist_ok=True)
            part = file.with_suffix(".part")
            with part.open("wb") as f:
                np.savez_compressed(f, faces=np.array([np.packbits(a) for a in answers], np.uint8).reshape(len(answers), (count + 7) // 8), left=np.array(left, np.int64).reshape(-1, 3))
            part.rename(file)
        if not answers:
            raise ValueError(NOTHING)
        return answers[guess % len(answers)], 0 if left else len(answers)

    # ---- The drawings ---------------------------------------------------------------------------------------------

    def measure(self) -> None:
        if self.near is None:
            s = self.surface
            self.weld = pl.weld_vertices(s.positions)
            self.near = pl.neighbours(s.positions, s.faces, self.weld)
            self.flat, self.area = pl.face_vectors(s.positions, s.faces)

    def open(self) -> None:
        """Draw the model and read the network, once, and only when a click needs it."""
        if self.state is not None:
            return
        import torch
        from scipy.spatial import cKDTree

        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        s = self.surface
        self.measure()
        weld, normal = self.weld, self.flat
        self.pulls = pl.pull(s.positions, s.faces, self.near)

        world = upright(s.positions.astype(np.float64))
        low, high = world.min(axis=0), world.max(axis=0)
        self.centre, self.scale = (low + high) / 2, 1 / (high - low).max()
        self.normal = upright(normal)
        cams = cameras((high - low) * self.scale)
        self.cams = cams
        shading = s.shading if s.shading is not None else self.vertex_normals(weld, normal)
        give = lambda a, kind=torch.float64: torch.as_tensor(np.ascontiguousarray(a), device="cuda", dtype=kind)  # noqa: E731
        places, faces, shade = give((world - self.centre) * self.scale), give(s.faces, torch.int64), give(upright(shading.astype(np.float64)))
        mean, spread = give([0.485, 0.456, 0.406], torch.float32), give([0.229, 0.224, 0.225], torch.float32)
        maps, pictures, points, depths = [], [], [], []
        for cam in cams:
            shown, far, corner = draw(places, faces, give(cam))
            on = shown >= 0
            n, p = torch.zeros((SIZE, SIZE, 3), device="cuda", dtype=torch.float64), torch.zeros((SIZE, SIZE, 3), device="cuda", dtype=torch.float64)
            vertex = faces[shown[on]]
            n[on] = (shade[vertex] * corner[on][..., None]).sum(1)
            p[on] = (places[vertex] * corner[on][..., None]).sum(1).clamp(-1, 1)
            n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            pictures.append(torch.cat([((n + 1) * 127.5).round().clamp(0, 255) * on[..., None], on[..., None] * 255], dim=-1).byte().cpu().numpy())
            points.append(p.float().permute(2, 0, 1))
            maps.append(shown)
            depths.append(far.float())
        self.maps = torch.stack(maps)
        self.depths = torch.stack(depths).cpu().numpy()
        self.shown = self.maps.cpu().numpy()
        count = len(s.faces)
        self.on = self.maps >= 0
        self.times = torch.bincount(self.maps[self.on], minlength=count).cpu().numpy()
        # A triangle no drawing shows goes with the nearest one that faces the same way.
        middle = s.positions[s.faces].astype(np.float64).mean(axis=1)
        there = np.concatenate([middle, normal * 0.02 / self.scale], axis=1)
        visible, unseen = np.flatnonzero(self.times), np.flatnonzero(self.times == 0)
        self.stand_in = np.arange(count)
        if len(unseen):
            self.stand_in[unseen] = visible[cKDTree(there[visible]).query(there[unseen], workers=4)[1]]

        self.net = network("cuda")
        import sam2.sam2_video_predictor_geosam2 as authors

        with ThreadPoolExecutor(4) as pool:
            pictures = give(np.stack(list(pool.map(as_learnt, pictures))), torch.float32) / 255
        pictures = ((pictures - mean) / spread).permute(0, 3, 1, 2)
        authors.load_video_frame_geosam2 = lambda **_: (pictures, torch.stack(points), pictures, SIZE, SIZE)
        self.state = self.net.init_state(video_path=None)
        torch.cuda.empty_cache()

    def vertex_normals(self, weld: np.ndarray, normal: np.ndarray) -> np.ndarray:
        s = self.surface
        total = np.zeros((int(weld.max()) + 1, 3))
        for k in range(3):
            np.add.at(total, weld[s.faces[:, k]], normal * self.area[:, None])
        return total[weld]

    def seen_from(self, at: np.ndarray) -> list[tuple[int, int, int]]:
        """The drawings that show a place of the surface, the one looking at it most squarely first, and the pixel in each."""
        place = (upright(at) - self.centre) * self.scale
        for reach in (0.004, 0.02):  # the place itself, or else one close by
            views = []
            for view, cam in enumerate(self.cams):
                x, y, z = (place - cam[:3, 3]) @ cam[:3, :3]
                px, py = int(FOCAL * x / -z + SIZE / 2), int(-FOCAL * y / -z + SIZE / 2)
                if not (0 <= px < SIZE and 0 <= py < SIZE) or self.shown[view, py, px] < 0 or abs(self.depths[view, py, px] + z) > reach:
                    continue
                back = cam[:3, 3] - place
                views.append((abs(float(self.normal[self.shown[view, py, px]] @ back)) / np.linalg.norm(back), view, px, py))
            if views:
                return [v[1:] for v in sorted(views, reverse=True)]
        raise ValueError(HIDDEN)

    def masks(self, view: int, x: int, y: int):
        """The part under a pixel, marked in all twelve drawings."""
        import torch

        # The network's own random choices (none known when it answers clicks) are the same for the same click.
        torch.manual_seed(3)
        self.net.reset_state(self.state)
        self.net.add_new_points_or_box(self.state, frame_idx=view, obj_id=1, points=np.array([[x, y]], np.float32), labels=np.array([1], np.int32))
        marked = torch.zeros((VIEWS, SIZE, SIZE), dtype=torch.bool, device="cuda")
        for k, _, mask in self.net.propagate_in_video_v2(self.state, start_frame_idx=view):
            marked[k] = mask[0, 0] > 0
        return marked

    def on_surface(self, marked) -> np.ndarray:
        """The triangles that most of the drawings showing them mark, with a smooth border."""
        import torch

        s = self.surface
        yes = torch.bincount(self.maps[self.on & marked], minlength=len(s.faces)).cpu().numpy()
        share = (yes / np.maximum(self.times, 1))[self.stand_in]
        found = pl.smooth(share[:, None], s.positions, s.faces, self.near, pulls=self.pulls)[:, 0] > 0.5
        if not found.any() or found.all():
            return found
        return pl.join_specks(found.astype(np.int64), self.area, self.near, SPECK).astype(bool)


def read(pieces) -> list[dict]:
    """The pieces as they were sent, or a ValueError."""
    try:
        made = [{"at": [float(x) for x in p["at"]], "add": bool(p.get("add", True)), "guess": int(p.get("guess", 0))} for p in pieces]
    except (TypeError, KeyError, AttributeError, ValueError) as error:
        raise ValueError("a click is three numbers") from error
    if any(len(p["at"]) != 3 or not all(math.isfinite(x) for x in p["at"]) or p["guess"] < 0 for p in made):
        raise ValueError("a click is three numbers")
    return made


def serve(model: Path, kept: Path, answers) -> None:
    def say(message: dict) -> None:
        answers.write(json.dumps(message) + "\n")
        answers.flush()

    picker = Picker(model, kept)
    picker.open()
    say({"ready": True, "triangles": len(picker.surface.faces)})
    for line in sys.stdin:
        try:
            pieces = read(json.loads(line)["pieces"])
            chosen = picker.part(pieces)
            guesses = picker.piece(pieces[-1]["at"], int(pieces[-1].get("guess", 0)))[1] if pieces else 0
            say({"faces": base64.b64encode(np.packbits(chosen)).decode(), "count": int(chosen.sum()), "guesses": guesses})
        except ValueError as why:
            say({"problem": str(why)})


def main() -> None:
    answers = os.fdopen(os.dup(1), "w")  # only answers go there; whatever else is printed goes with the errors
    os.dup2(2, 1)
    what, model, kept, *rest = sys.argv[1:]
    if what == "serve":
        serve(Path(model), Path(kept), answers)
        return
    picker = Picker(Path(model), Path(kept))
    rows = [np.packbits(picker.part(read(part["pieces"]))) for part in json.loads(Path(rest[0]).read_text())]
    np.savez(rest[1], faces=np.array(rows))


if __name__ == "__main__":
    main()
