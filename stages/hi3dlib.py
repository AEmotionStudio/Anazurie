"""Hi3D, run by Anazurie itself: a rough shape and a picture to a detailed shape.

Each pass fills the surface of the shape it gets with cells, has a network turn noise into numbers for them with the
picture in view, and builds a finer surface from those. The next pass goes on from that one. Hi3D's own code does this;
native/hi3d.py opens it. Here is what ComfyUI (GPL-3.0) did around it: the same picture for the two networks that read it,
the same noise for a seed, and only the network of the moment on the card.

The network of the steps is packed in 8 bits. Where the card can, its large products and its attention are done in 8 bits as
well, as ComfyUI does them, by the kernels that Direct3D-V3 has for that (geometry/int8_kernels.py). It saves about a third of the
time. Elsewhere PyTorch does them in 16 bits.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace

import picturelib
from modelfiles import find_model_path, need_path
from picturelib import Report
from stagelib import child_failed

PACK = Path(__file__).resolve().parent / "geometry" / "vendor" / "comfy_nodes" / "ComfyUI-Hi3D"
FILES = {
    "network": ("the Hi3D INT8 weights", "checkpoints", "hi3d_v1_int8.safetensors"),
    "dino": ("the image encoder dinov2-large.safetensors", "clip_vision", "dinov2-large.safetensors"),
    "clip": ("the image encoder clip-vit-large-patch14.safetensors", "clip_vision", "clip-vit-large-patch14.safetensors"),
}
STEPS = 25
# The side of the grid of each pass, with its measured seconds of sampling and of mesh building on a 12 GB card. Only
# their proportions are used, for progress.
PASSES = {512: (13.0, 4.0), 1024: (55.0, 11.0), 1536: (155.0, 20.0)}
DINO_SIZE, CLIP_SIZE = 756, 224
DINO_LOOK = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # what the colours of a picture are spread around, and how far
CLIP_LOOK = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def missing() -> list[str]:
    """What is not there yet."""
    return [*([] if (PACK / "nodes_hi3d.py").is_file() else ["the Hi3D code"]),
            *(what for what, kind, name in FILES.values() if find_model_path(kind, name) is None)]


def files(stage_name: str) -> dict[str, Path]:
    return {key: need_path(stage_name, kind, name, "Hi3D") for key, (_, kind, name) in FILES.items()}


@contextlib.contextmanager
def plainly(stage_name: str):
    """Work on the card. What Hi3D's code has to say about a shape is passed on."""
    import torch

    with picturelib.plainly(stage_name):
        try:
            yield
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, ValueError) as error:
            raise child_failed(f"{stage_name}: Hi3D could not work on this shape: {str(error)[:300]}", 1, str(error)) from None


def seen(stage_name: str, where: dict[str, Path], picture, device: str):
    """What the two networks read in the picture (PIL, a square on white): 1 x rows x 2048. Each row is of a piece of it, with the whole behind it."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    from native import dinov2, packed
    from trellislib import seen_at

    def spread(shades, look):
        mean, by = (shades.new_tensor(numbers).view(1, 3, 1, 1) for numbers in look)
        return ((shades - mean) / by).half()

    shades = torch.from_numpy(np.asarray(picture.convert("RGB")).astype(np.float32) / 255.0).movedim(-1, 0)[None].to(device)
    large = F.interpolate(shades, size=(DINO_SIZE, DINO_SIZE), mode="bilinear")
    pieces = packed.File(stage_name, where["dino"], device, torch.float16).part(dinov2.Dino)(spread(large, DINO_LOOK))
    whole = packed.File(stage_name, where["clip"], device, torch.float16).part(dinov2.Clip, "vision_model.")(spread(seen_at(picture, CLIP_SIZE, device), CLIP_LOOK))
    pieces, whole = F.normalize(pieces.float(), dim=-1), F.normalize(whole.float(), dim=-1)
    return torch.cat([pieces, whole[:, None].expand(-1, pieces.shape[1], -1)], dim=-1)


def quickly(pack: SimpleNamespace, network):
    """Has the network do its large products and its attention in 8 bits."""
    import int8_kernels as kernels
    import torch
    import torch.nn.functional as F
    from torch import nn

    from native import packed

    tile = kernels.TILE["TILE"]

    class Quick(nn.Module):
        """A packed layer whose sides are filled up with zeros to what the kernel needs."""

        def __init__(self, layer: packed.Packed):
            super().__init__()
            self.turn, (self.outside, self.inside) = layer.turn, layer.weight.shape
            below = (0, -self.outside % tile)
            self.weight = F.pad(layer.weight, (0, -self.inside % tile, *below)).contiguous()
            self.scale, self.bias = F.pad(layer.scale, below).contiguous(), F.pad(layer.bias.float(), below).contiguous()

        def forward(self, x):
            rows = packed.turned(x.reshape(-1, self.inside), self.turn)
            whole, top = kernels.quantised(F.pad(rows, (0, -self.inside % tile)))
            across, wide = self.weight.shape
            made = torch.empty((len(rows), across), dtype=x.dtype, device=x.device)
            kernels._build()["product"][(-(-len(rows) // tile) * (across // tile),)](
                whole, self.weight, made, top, self.scale, self.bias, len(rows), wide, across, BIAS=True, **kernels.TILE)
            return made[:, :self.outside].reshape(*x.shape[:-1], self.outside)

    for name, layer in list(network.named_modules()):
        if isinstance(layer, packed.Packed):
            network.set_submodule(name, Quick(layer))
    pack.network.dense_attention = lambda q, k, v, **_: kernels.attention(q[0], k[0], v[0])[None]


def sampled(stage_name: str, pack: SimpleNamespace, file: Path, coords, side: int, about, seed: int, steps: int, device: str, quick: bool, report):
    """Numbers for the cells, from noise: 1 x 32 x cells x 1."""
    import torch
    from torch import nn

    from native import packed

    # The first pass has a network of its own. The other one stays an empty shell.
    part = "transformer_512" if side <= 64 else "transformer_1024"
    with torch.device("meta"):
        whole = pack.network.Hi3D(operations=nn)
    ours = packed.File(stage_name, file, device, torch.float16).part(
        lambda: pack.network.SparseFlowTransformer(operations=nn), f"model.diffusion_model.{part}.")
    if quick:
        quickly(pack, ours)
    whole.set_submodule(part, ours)
    cells = {"hi3d_coords": torch.nn.functional.pad(coords, (1, 0)), "hi3d_coord_counts": [len(coords)], "hi3d_resolution": side}

    def clean(x, level, context):
        way = whole(x.half(), (level * 1000).float(), context=context.half(), **cells)
        return x - way.float() * level.view(-1, 1, 1, 1)

    guide = pack.steps.Hi3DGuider()
    guide.inner_model, guide.conds = clean, {"positive": about, "negative": torch.zeros_like(about)}
    levels, inside = pack.steps.hi3d_sigmas(steps, len(coords))
    noise = torch.randn(1, 32, len(coords), 1, generator=torch.Generator().manual_seed(seed)).to(device)
    made = pack.steps.sample_hi3d(guide.predict_noise, noise * levels[0], levels, callback=lambda at: report(at["i"] + 1), disable=True, sigma_hats=inside)
    # The steps end a little before all noise is gone. ComfyUI counts what is left as faded picture.
    return pack.numbers.Hi3DLatent().process_out(made / (1 - levels[-1]))


def refined(stage_name: str, where: dict[str, Path], picture, vertices, faces, passes: list[int], seed: int, steps: int = STEPS,
            report: Report = lambda *_: None, device: str = "cuda"):
    """``vertices`` x 3 and ``faces`` x 3 (tensors) of the rough shape to those of the detailed one, in the same place. In the memory of the computer."""
    import torch

    from native import hi3d, packed

    pack = hi3d.opened(stage_name, PACK)
    picturelib.start(stage_name, device)
    costs = {res: (PASSES[res][0] * steps / STEPS, PASSES[res][1]) for res in passes}
    total, done = sum(map(sum, costs.values())) + 3.0, 3.0
    with plainly(stage_name):
        report("Reading the photo", 0.0)
        quick = False
        if device == "cuda":
            import int8_kernels

            quick = int8_kernels.ready(torch.device(device)) is None
        about = seen(stage_name, where, picture, device)
        packed.free()
        for res in passes:
            side, most = pack.steps.PASSES[str(res)]
            sampling, building = costs[res]
            report(f"Pass {res}", done / total)
            vertices = vertices.to(device, torch.float32)
            bounds = torch.stack([vertices.amin(0), vertices.amax(0)])
            coords = pack.cells.adaptive_voxelize(vertices, faces.to(device), side, most)
            packed.free()
            made = sampled(stage_name, pack, where["network"], coords, side, about, seed, steps, device, quick,
                           lambda step: report(f"Pass {res}: step {step}/{steps}", (done + sampling * step / steps) / total))
            packed.free()
            done += sampling
            report(f"Building the {res} mesh", done / total)
            vae = packed.File(stage_name, where["network"], device, torch.float16).part(pack.vae.Hi3DVae, "vae.")
            vertices, faces = vae.decode(made[0, :, :, 0].T.half(), coords, side)
            del vae, made
            vertices, faces = pack.steps._filter_components(vertices, faces)
            vertices, faces = pack.steps._fit_bounds(vertices, bounds.to(vertices)).float().cpu(), faces.int().cpu()
            packed.free()
            done += building
        return vertices, faces
