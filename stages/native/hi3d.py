"""Opens Hi3D's own code, which setup puts in stages/geometry/vendor, without ComfyUI.

The networks of Hi3D, its way from a mesh to cells and back, and its steps are under the Hi3D Open License Agreement 1.0.
That agreement limits what Hi3D may be used for and by whom, which the GPL-3.0 of Anazurie does not allow for its own parts.
So no line of them is here: they are read from the node pack ComfyUI-Hi3D, as its makers wrote them.

The pack asks for a few small things of ComfyUI by name. They are here instead, on plain PyTorch, and are lent to it
while it is being loaded. They are written after ComfyUI v0.48.2 (comfy/ops.py, comfy/samplers.py, comfy/model_sampling.py,
comfy/ldm/flux/math.py, comfy/ldm/genmo/joint_model/layers.py, comfy/ldm/trellis2, all GPL-3.0). What the pack needs only
as a part of ComfyUI, such as the boxes and wires of its nodes, gets a name that stands for nothing.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from .mesh.topology import components
from .trellis2 import MultiHeadRMSNorm, attention
from .trellis2_sparse import AT_ONCE, HashMap, SparseTensor, neighbour_map

NAME = "hi3d_pack"


# --- What the pack asks for ---------------------------------------------------------------------------------------------


class Cells(SparseTensor):
    """The sparse tensor under the names the pack has for its parts."""

    def __init__(self, feats, coords, shape=None, scale=1, spatial_cache=None):
        super().__init__(feats, coords, scale, spatial_cache)
        self.shape, self.dtype, self.device = shape, feats.dtype, feats.device

    @property
    def _spatial_cache(self) -> dict:
        return self.cache

    def register_spatial_cache(self, name: str, value) -> None:
        self.cache[(self.scale, name)] = value

    def get_spatial_cache(self, name: str):
        return self.cache.get((self.scale, name))

    def replace(self, feats):
        return Cells(feats, self.coords, self.shape, self.scale, self.cache)


class Rows(HashMap):
    """Keys and their rows. The pack only ever numbers its keys one after the other."""

    def __init__(self, keys, _rows):
        super().__init__(keys)


def neighbours(table: Rows, coords, *sizes):
    """``sizes``: those of the grid, of the kernel, and of the gaps in it. The kernel is always 3 x 3 x 3, without gaps."""
    return neighbour_map(table, coords, sizes[:3])


class Level(nn.Module):
    """How much noise there is, first as 256 numbers: waves of 128 lengths."""

    def __init__(self, width: int, **_):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, level, out_dtype):
        speed = torch.exp(-math.log(10000) / 128 * torch.arange(128, dtype=torch.float32, device=level.device))
        turn = level[:, None].float() * speed
        return self.mlp(torch.cat([turn.cos(), turn.sin()], dim=-1).to(out_dtype))


class Heads(MultiHeadRMSNorm):
    def __init__(self, each: int, heads: int, **_):
        super().__init__(each, heads)


def moved(x, scale, shift, eps: float):
    """In 32 bits, as the kernel for the card has it."""
    return torch.addcmul(shift.float(), F.layer_norm(x.float(), x.shape[-1:], eps=eps), 1 + scale.float()).to(x.dtype)


def turned(q, k, turn):
    """Each two neighbouring numbers times a 2 x 2 matrix."""
    def each(x):
        x_ = x.to(turn.dtype).unflatten(-1, (-1, 1, 2))
        return (turn[..., 0] * x_[..., 0] + turn[..., 1] * x_[..., 1]).flatten(-2).to(x.dtype)
    return each(q), each(k)


def more_noise(shift: float, level):
    return shift * level / (1 + (shift - 1) * level)


def guided(network, x, level, nothing, seen, away: float, **_):
    """The clean numbers that the network sees in ``x``, pushed away from what it sees without the picture."""
    clean = network(x, level, seen)
    return clean if math.isclose(away, 1.0) else (of_nothing := network(x, level, nothing)) + (clean - of_nothing) * away


class Name(type):
    def __getattr__(cls, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return Nothing


class Nothing(metaclass=Name):
    """Stands for a part of ComfyUI that is named in the pack and never used here."""


class Lent(ModuleType):
    __path__: list = []

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return Nothing


LENT = {
    "comfy": {}, "comfy.conds": {}, "comfy.latent_formats": {}, "comfy.model_base": {}, "comfy.model_management": {}, "comfy.model_patcher": {},
    "comfy.sample": {}, "comfy.sd": {}, "comfy.storage": {}, "comfy.supported_models_base": {}, "comfy.utils": {}, "comfy.ldm": {},
    "comfy.ldm.flux": {}, "comfy.ldm.genmo": {}, "comfy.ldm.genmo.joint_model": {}, "comfy.ldm.modules": {}, "comfy.ldm.trellis2": {},
    "comfy_api": {}, "comfy_api.latest": {}, "comfy_extras": {}, "comfy_extras.mesh3d": {}, "comfy_extras.mesh3d.postprocess": {},
    "comfy_extras.nodes_save_3d": {}, "folder_paths": {}, "latent_preview": {},
    "tqdm": {}, "tqdm.auto": {"trange": lambda many, **_: range(many)}, "typing_extensions": {"override": lambda method: method},
    "comfy.ops": {"disable_weight_init": nn, "cast_to_input": lambda x, like, **_: x.to(like), "cast_to": lambda x, dtype, device: x.to(device, dtype)},
    "comfy.quant_ops": {"ck": SimpleNamespace(adaln=moved)},
    "comfy.model_prefetch": {name: lambda *_, **__: None for name in ("make_prefetch_queue", "prefetch_queue_pop", "malloc_graph_begin", "malloc_graph_end")},
    "comfy.model_sampling": {"time_snr_shift": more_noise},
    "comfy.samplers": {"CFGGuider": object, "sampling_function": guided},
    "comfy.ldm.flux.math": {"apply_rope": turned},
    "comfy.ldm.genmo.joint_model.layers": {"TimestepEmbedder": Level},
    "comfy.ldm.modules.attention": {"ComfyAttention": nn.Module},
    "comfy.ldm.trellis2.model": {"MultiHeadRMSNorm": Heads, "dense_attention": lambda q, k, v, **_: attention(q, k, v)},
    "comfy.ldm.trellis2.vae": {"SparseTensor": Cells},
    "comfy.ldm.trellis2.flexgemm": {"TorchHashMap": Rows, "build_submanifold_neighbor_map": neighbours,
                                    "get_recommended_chunk_mem": lambda _: AT_ONCE / 2**30},
    "comfy_extras.mesh3d.postprocess.qem_decimate": {"_connected_labels": components},
}


# --- Opening it ---------------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def lending():
    """Has the names of ComfyUI mean what is above for as long as this lasts."""
    before = {name: sys.modules.get(name) for name in LENT}
    for name in sorted(LENT):  # what is above comes first
        module = sys.modules[name] = Lent(name)
        vars(module).update(LENT[name])
        above, _, last = name.rpartition(".")
        if above:
            setattr(sys.modules[above], last, module)
    try:
        yield
    finally:
        for name, module in before.items():
            if module is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module


def opened(stage_name: str, folder: Path) -> SimpleNamespace:
    """The modules of the pack in ``folder``: ``steps`` (nodes_hi3d.py), ``cells`` (voxelize.py), ``network`` (model.py), ``numbers``
    (loader.py) and ``vae`` (vae.py)."""
    if NAME not in sys.modules:
        package = ModuleType(NAME)
        package.__path__ = [str(folder)]
        sys.modules[NAME] = package
        try:
            with lending():
                importlib.import_module(f"{NAME}.nodes_hi3d")
        except (ImportError, AttributeError, TypeError, SyntaxError) as error:
            for name in [name for name in sys.modules if name.partition(".")[0] == NAME]:
                del sys.modules[name]
            raise SystemExit(f"{stage_name}: Hi3D's code in {folder} could not be opened: {str(error)[:200]}. "
                             "Run `scripts/studio.sh models` to set Hi3D up again.") from None
    modules = {"steps": "nodes_hi3d", "cells": "hi3d.voxelize", "network": "hi3d.model", "numbers": "hi3d.loader", "vae": "hi3d.vae"}
    return SimpleNamespace(**{key: sys.modules[f"{NAME}.{name}"] for key, name in modules.items()})
