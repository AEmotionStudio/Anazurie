"""TRELLIS.2 and Pixal3D, run by Anazurie itself: a rough shape from one picture or four views, and its colours.

Shared by the geometry stage, which takes the rough shape from them, and the texture stage, which can take TRELLIS.2's
colours. The same pictures and seed give the same shape, so the colours fit the rough shape made earlier.

The networks are in stages/native: trellis2.py, trellis2_vae.py and dinov3.py. The way from noise to shape is the one of
ComfyUI (GPL-3.0) and its templates for these models: the same noise for a seed and the same steps. First a full grid of
32 cells to a side says where the object is, then numbers for its filled cells give the shape, and once more for cells
half as large. Only the network of the moment is on the card.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import picturelib
from modelfiles import need_path
from picturelib import Report
from stagelib import Stage

TRELLIS_FILES = {
    "the TRELLIS.2 INT8 weights": ("diffusion_models", "trellis_2_int8_convrot.safetensors"),
    "the TRELLIS.2 shape decoder": ("vae", "trellis_2_shape_vae_bf16.safetensors"),
    "the DINOv3 image encoder": ("clip_vision", "dino_v3_vit_l.safetensors"),
}
PIXAL3D_FILES = {
    "the Pixal3D multi-view INT8 weights": ("diffusion_models", "pixal3d_multiview_int8_convrot.safetensors"),
    "the DINOv3 encoder with NAF": ("clip_vision", "dino_v3_L_naf_fp32.safetensors"),
    "the TRELLIS.2 shape decoder": ("vae", "trellis_2_shape_vae_bf16.safetensors"),
}
PIXAL3D_VIEWS = ("front", "left", "back", "right")
PIXAL3D_FOV = 20.0  # the turnaround stage frames its views like ComfyUI's rig renders
TRELLIS_TEXTURE_VAE = "trellis_2_texture_vae_bf16.safetensors"


def trellis_frame(path: Path, stage_name: str = "geometry", size: int = 1024):
    """The cut-out framed the way TRELLIS.2 was trained: a tight square on the subject, on black."""
    from PIL import Image, ImageOps

    with Image.open(path) as opened:
        rgba = ImageOps.exif_transpose(opened).convert("RGBA")
    alpha = rgba.getchannel("A")
    if alpha.getextrema()[0] == 255:
        raise SystemExit(f"{stage_name}: TRELLIS.2 needs the object cut out. Leave the cut-out stage on, use a photo "
                         "with a transparent background, or set the rough-shape model to VecShape.")
    left, upper, right, lower = alpha.getbbox()
    side = max(right - left, lower - upper)
    left -= (side - (right - left)) // 2
    upper -= (side - (lower - upper)) // 2
    rgba = rgba.crop((left, upper, left + side, upper + side))
    black = Image.new("RGB", rgba.size, (0, 0, 0))
    black.paste(rgba, (0, 0), rgba)
    return black.resize((size, size), Image.LANCZOS)


def turnaround_views(stage: Stage) -> dict[str, Path]:
    """The turnaround stage's framed views, front first; stops with a plain message when there are none."""
    result = stage.job_dir / "turnaround" / "result.json"
    made = json.loads(result.read_text()).get("outputs", {}) if result.is_file() else {}
    views = {view: stage.job_path(made[f"view_{view}"]) for view in PIXAL3D_VIEWS if made.get(f"view_{view}")}
    if "front" not in views or len(views) < 2 or not all(path.is_file() for path in views.values()):
        raise SystemExit(f"{stage.name}: Pixal3D builds the rough shape from four drawn views, and this job has none. "
                         "Switch Four views on, or set the rough-shape model to TRELLIS.2.")
    return views


def on_black(path: Path, size: int = 1024):
    """A framed view with transparency, laid on black as Pixal3D was trained."""
    from PIL import Image

    with Image.open(path) as opened:
        rgba = opened.convert("RGBA")
    black = Image.new("RGB", rgba.size, (0, 0, 0))
    black.paste(rgba, (0, 0), rgba)
    return black.resize((size, size), Image.LANCZOS) if black.size != (size, size) else black


FILES = {
    "TRELLIS.2": {"unet": TRELLIS_FILES["the TRELLIS.2 INT8 weights"], "vae": TRELLIS_FILES["the TRELLIS.2 shape decoder"],
                  "eye": TRELLIS_FILES["the DINOv3 image encoder"]},
    "Pixal3D": {"unet": PIXAL3D_FILES["the Pixal3D multi-view INT8 weights"], "vae": PIXAL3D_FILES["the TRELLIS.2 shape decoder"],
                "eye": PIXAL3D_FILES["the DINOv3 encoder with NAF"]},
}
AROUND = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}  # degrees
ROOM = 1.1  # the frame of a view is this much wider than the grid
COARSE, FINE, SPLIT = 32, 64, 16  # cells to a side, and how many to a side each becomes in the end
SHIFT, AWAY = 3.0, 7.5  # the schedule of the model, and how far it is pushed from what it makes of nothing
# What each kind of number is spread around, and how far.
SHAPE_MEAN = (
    0.781296, 0.018091, -0.495192, -0.558457, 1.060530, 0.093252, 1.518149, -0.933218, -0.732996, 2.604095, -0.118341, -2.143904,
    0.495076, -2.179512, -2.130751, -0.996944, 0.261421, -2.217463, 1.260067, -0.150213, 3.790713, 1.481266, -1.046058, -1.523667,
    -0.059621, 2.220780, 1.621212, 0.877230, 0.567247, -3.175944, -3.186688, 1.578665)
SHAPE_SPREAD = (
    5.972266, 4.706852, 5.445010, 5.209927, 5.320220, 4.547237, 5.020802, 5.444004, 5.226681, 5.683095, 4.831436, 5.286469,
    5.652043, 5.367606, 5.525084, 4.730578, 4.805265, 5.124013, 5.530808, 5.619001, 5.103930, 5.417670, 5.269677, 5.547194,
    5.634698, 5.235274, 6.110351, 5.511298, 6.237273, 4.879207, 5.347008, 5.405691)
COLOUR_MEAN = (
    3.501659, 2.212398, 2.226094, 0.251093, -0.026248, -0.687364, 0.439898, -0.928075, 0.029398, -0.339596, -0.869527, 1.038479,
    -0.972385, 0.126042, -1.129303, 0.455149, -1.209521, 2.069067, 0.544735, 2.569128, -0.323407, 2.293000, -1.925608, -1.217717,
    1.213905, 0.971588, -0.023631, 0.106750, 2.021786, 0.250524, -0.662387, -0.768862)
COLOUR_SPREAD = (
    2.665652, 2.743913, 2.765121, 2.595319, 3.037293, 2.291316, 2.144656, 2.911822, 2.969419, 2.501689, 2.154811, 3.163343,
    2.621215, 2.381943, 3.186697, 3.021588, 2.295916, 3.234985, 3.233086, 2.260140, 2.874801, 2.810596, 3.292720, 2.674999,
    2.680878, 2.372054, 2.451546, 2.353556, 2.995195, 2.379849, 2.786195, 2.775190)


def files(stage_name: str, pixal3d: bool = False, colours: bool = False) -> dict[str, Path]:
    name = "Pixal3D" if pixal3d else "TRELLIS.2"
    wanted = {**FILES[name], **({"paint": ("vae", TRELLIS_TEXTURE_VAE)} if colours else {})}
    return {key: need_path(stage_name, kind, file, "the TRELLIS.2 texture" if key == "paint" else name) for key, (kind, file) in wanted.items()}


@dataclass
class Way:
    """How one kind of noise becomes numbers: ``steps`` levels of noise, spread by ``even`` (evenly over a line that was
    shifted already) or taken from a table of a thousand. Below ``until`` the model is no longer pushed away from what it
    makes of nothing. Where it is, the result gets ``calm`` of the spread that it had without the push."""

    steps: int
    even: bool
    shift: float = SHIFT
    away: float = AWAY
    until: float = 0.0
    calm: float = 0.0

    def levels(self) -> list[float]:
        """How much noise is left before each step, and 0 at the end."""
        if self.even:
            least = shifted(self.shift, 0.001)
            return [shifted(self.shift, 1 + (least - 1) * i / (self.steps - 1)) for i in range(self.steps)] + [0.0]
        return [shifted(self.shift, (1000 - int(i * 1000 / self.steps)) / 1000) for i in range(self.steps)] + [0.0]


def shifted(shift: float, level: float) -> float:
    """More steps where the shape is decided."""
    return shift * level / (1 + (shift - 1) * level)


STRUCTURE = Way(12, True, shift=5.0, until=shifted(SHIFT, 1 - 0.667), calm=0.7)
SHAPE = Way(20, True, until=shifted(SHIFT, 1 - 0.769), calm=0.5)
REFINE = Way(12, False, until=shifted(SHIFT, 1 - 0.769), calm=0.5)
PAINT = Way(12, True, away=1.0)


def solve(way: Way, now, network: Callable, report: Callable[[int], None] = lambda _: None):
    """From noise, step by step the straight way. ``network(now, level, pictured)`` says which way that is, with the pictures or without."""
    levels = way.levels()
    for i, (level, following) in enumerate(zip(levels, levels[1:])):
        report(i)
        clean = now - level * network(now, level, True)
        if way.away != 1.0 and level > way.until:
            of_nothing = now - level * network(now, level, False)
            pushed = of_nothing + way.away * (clean - of_nothing)
            clean = way.calm * pushed * (clean.std() / pushed.std().clamp(min=1e-8)) + (1 - way.calm) * pushed
        now = now + (now - clean) / level * (following - level)
    return now


def noise(seed: int, *shape: int):
    """Drawn on the processor, so that a seed means the same on every card. Cells x 32 numbers; drawn number by number, as ComfyUI does."""
    import torch

    return torch.randn(32, math.prod(shape), generator=torch.Generator().manual_seed(seed)).T


def seen_at(picture, size: int, device: str):
    """The picture (PIL) at another size, as numbers from 0 to 1: 1 x 3 x size x size."""
    import numpy as np
    import torch
    from PIL import Image

    shades = np.asarray(picture.convert("RGB").resize((size, size), Image.LANCZOS)).astype(np.float32) / 255.0
    return torch.from_numpy(shades).movedim(-1, 0)[None].to(device)


@dataclass
class Shape:
    """A mesh as TRELLIS.2 makes it, a thin shell with two walls: ``points`` x 3 with y up, within half a unit from the
    middle, and ``faces`` x 3. The rest is what its colours are made from. All in the memory of the computer."""

    points: object
    faces: object
    numbers: object
    coords: object
    stayed: list


@dataclass
class Colours:
    """``coords``: the filled cells x 3 (x, y, z, with y up) of a grid of ``side`` cells to a side. ``numbers``: cells x 6 from
    0 to 1: red, green, blue, metallic, roughness and how solid."""

    coords: object
    numbers: object
    side: int


class Trellis:
    """Looks at the pictures once, then makes any number of shapes of them, and colours those. ``pictures`` is one cut-out from
    trellis_frame() for TRELLIS.2, or for Pixal3D views from on_black() by name, of which the first is the front."""

    def __init__(self, stage_name: str, pictures, where: dict[str, Path], report: Report = lambda *_: None, device: str = "cuda"):
        import torch

        from native import dinov3, packed

        self.stage_name, self.where, self.device = stage_name, where, device
        self.views = [pictures[name] for name in AROUND if name in pictures] if isinstance(pictures, dict) else []
        picturelib.start(stage_name, device)
        with picturelib.plainly(stage_name):
            report("Looking at the picture", 0.0)
            file = packed.File(stage_name, where["eye"], device, torch.float16)
            eye = file.part(dinov3.Dino).float()  # numbers of 16 bits, counted with in 32, as in ComfyUI
            read = {size: [eye(seen_at(picture, size, device)) for picture in self.views or [pictures]] for size in (512, 1024)}
            del eye
            if self.views:
                from native import trellis2

                names = [name for name in AROUND if name in pictures]
                self.angle = math.radians(PIXAL3D_FOV)
                self.cameras = trellis2.cameras([AROUND[name] - AROUND[names[0]] for name in names], ROOM * 0.5 / math.tan(self.angle / 2))
                self.patches = {size: [each[:, dinov3.FIRST:].transpose(1, 2).unflatten(2, (size // dinov3.PATCH,) * 2) for each in all_]
                                for size, all_ in read.items()}
                read = {size: [torch.stack([each[:, :dinov3.FIRST] for each in all_]).mean(0)] for size, all_ in read.items()}
                self.finer = file.part(dinov3.NAF, "naf.")
            self.read = {size: all_[0] for size, all_ in read.items()}
            del file
            packed.free()

    def _at_cells(self, coords, side: int, size: int, finer: int = 0):
        """What the views show at the cells, on average. ``size`` is that of the views as they were read. With ``finer``, what
        was read is also drawn finer, to so many points to a side, and looked up there too. One view at a time: a finer one takes up to 2 GB."""
        if not self.views:
            return None
        import torch

        from native import trellis2

        points, total = trellis2.in_world(coords[:, -3:], side), 0
        for picture, camera, patches in zip(self.views, self.cameras, self.patches[size]):
            places = trellis2.in_view(points, camera, self.angle)
            found = trellis2.looked_up(patches, places, size)
            if finer:
                drawn = self.finer(seen_at(picture, size, self.device).half(), patches.half(), finer)
                found = torch.cat([found, trellis2.looked_up(drawn, places, size)], dim=1)
                del drawn
            total = total + found
        return total / len(self.views)

    def _made(self, part: str, way: Way, seed: int, coords, side: int, size: int, finer: int, report: Callable[[int], None], beside=None):
        """Numbers for the cells from noise, by one of the networks."""
        import torch

        from native import packed, trellis2

        at_cells = self._at_cells(coords, side, size, finer)
        inside = 8 if part == "structure_model" else 32
        network = packed.closely(packed.File(self.stage_name, self.where["unet"], self.device, torch.bfloat16).part(
            lambda: trellis2.Flow(inside * (2 if beside is not None else 1), inside, None if at_cells is None else at_cells.shape[1]), f"model.{part}."))
        turn, seen = trellis2.turns(coords[:, -3:]), self.read[size]
        nothing, nowhere = torch.zeros_like(seen), None if at_cells is None else torch.zeros_like(at_cells)

        def which_way(now, level: float, pictured: bool):
            now = now[:, :inside] if beside is None else torch.cat([now, beside], dim=1)
            made = network(now, turn, level, *((seen, at_cells) if pictured else (nothing, nowhere)))
            # The first network makes 8 of the 32 numbers. The rest stay noise, which counts in the spread of all.
            return torch.nn.functional.pad(made, (0, 32 - inside))

        made = solve(way, noise(seed, len(coords)).to(self.device), which_way, report)
        del network, which_way
        packed.free()
        return made

    def shape(self, seed: int, report: Report = lambda *_: None) -> Shape:
        import torch

        from native import packed, trellis2_vae

        def steps(label: str, way: Way, since: float, until: float):
            return lambda i: report(f"{label}: step {i + 1}/{way.steps}", since + (until - since) * i / way.steps)

        with picturelib.plainly(self.stage_name):
            vae = packed.File(self.stage_name, self.where["vae"], self.device, torch.float16)
            grid = torch.cartesian_prod(*[torch.arange(16, device=self.device)] * 3)
            made = self._made("structure_model", STRUCTURE, seed, grid, 16, 512, 0, steps("Laying out the shape", STRUCTURE, 0.0, 0.24))
            filled = vae.part(trellis2_vae.Structure, "struct_dec.")(made[:, :8].T.reshape(1, 8, 16, 16, 16).half()) > 0
            filled = torch.nn.functional.max_pool3d(filled.float(), 2)[:, 0] > 0.5
            coords = filled.nonzero().int()
            if not len(coords):
                raise SystemExit(f"{self.stage_name}: the model found no object in the picture. Try another seed or another picture.")

            made = self._made("img2shape_512", SHAPE, seed, coords, COARSE, 512, 512, steps("Shaping", SHAPE, 0.24, 0.64))
            decoder = vae.part(lambda: trellis2_vae.Decoder(7, True), "shape_dec.")
            coords = coarser(decoder.cells(spread(made, SHAPE_MEAN, SHAPE_SPREAD).half(), coords), bool(self.views))
            del decoder
            packed.free()

            made = self._made("img2shape", REFINE, seed, coords, FINE, 1024, 512, steps("Refining the shape", REFINE, 0.64, 0.92))
            report("Building the mesh", 0.92)
            decoder = vae.part(lambda: trellis2_vae.Decoder(7, True), "shape_dec.")
            numbers, cells, stayed = decoder(spread(made, SHAPE_MEAN, SHAPE_SPREAD).half(), coords)
            del decoder
            points, faces = trellis2_vae.mesh(numbers, cells, FINE * SPLIT)
            if not self.views:  # TRELLIS.2 has z up, Pixal3D y
                points = torch.stack([points[:, 0], points[:, 2], -points[:, 1]], dim=1)
            shape = Shape(points.cpu(), faces.cpu(), made.cpu(), coords.cpu(), [kept.cpu() for kept in stayed])
            del numbers, cells, stayed, points, faces, made
            packed.free()
            return shape

    def colours(self, shape: Shape, seed: int, report: Report = lambda *_: None) -> Colours:
        """``seed`` is that of the shape."""
        import torch

        from native import packed, trellis2_vae

        with picturelib.plainly(self.stage_name):
            coords = shape.coords.to(self.device)
            made = self._made("shape2txt", PAINT, seed + 1, coords, FINE, 1024, 1024,
                              lambda i: report(f"Painting colour: step {i + 1}/{PAINT.steps}", 0.9 * i / PAINT.steps), shape.numbers.to(self.device))
            report("Decoding colour", 0.9)
            decoder = packed.File(self.stage_name, self.where["paint"], self.device, torch.float16).part(
                lambda: trellis2_vae.Decoder(6, False), "txt_dec.")
            numbers, cells, _ = decoder(spread(made, COLOUR_MEAN, COLOUR_SPREAD).half(), coords, [kept.to(self.device) for kept in shape.stayed])
            cells, side = cells[:, 1:], FINE * SPLIT
            if not self.views:
                cells = torch.stack([cells[:, 0], cells[:, 2], side - 1 - cells[:, 1]], dim=1)
            made = Colours(cells.cpu(), (numbers * 0.5 + 0.5).cpu(), side)
            del decoder, numbers, cells
            packed.free()
            return made

    def close(self) -> None:
        """Gives the card back to whoever is next."""
        from native import packed

        self.read = self.patches = self.finer = None
        packed.free()


def spread(numbers, mean: tuple, by: tuple):
    """Numbers around 0 at the places and in the sizes that the decoder knows."""
    return numbers * numbers.new_tensor(by) + numbers.new_tensor(mean)


def coarser(cells, rounded: bool):
    """The cells of the second grid that hold any of the finest cells of the first. Pixal3D was trained with rounded places."""
    import torch

    middles = cells[:, 1:].float() + 0.5
    middles = (middles * ((FINE - 1) / (COARSE * SPLIT))).round() if rounded else middles * (FINE / (COARSE * SPLIT))
    return torch.cat([cells[:, :1], middles.int()], dim=1).unique(dim=0)
