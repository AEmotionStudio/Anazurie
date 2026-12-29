"""The networks of TRELLIS.2 and Pixal3D that turn noise into a shape or its colours, and what Pixal3D reads off its views.

Written after ComfyUI v0.48.2 (comfy/ldm/trellis2/model.py, GPL-3.0). The networks there are from TRELLIS.2 by Microsoft
(MIT, see trellis2.LICENSE), and the views, seen from the cells of the grid, from Pixal3D by Tencent (MIT, see pixal3d.LICENSE).
Changed here:
- one model at a time. The network for the full first grid and those for filled cells are then the same thing: rows of
  numbers, and for each the place of its cell;
- packed matrices are multiplied by packed.py.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

WIDTH, HEADS, INNER, LAYERS = 1536, 12, 8192, 30
SEEN = 1024  # numbers for each piece of a picture


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Batch x rows x heads x numbers, as is what comes back."""
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], set_priority=True):
        return F.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, k, v))).transpose(1, 2)


def turns(coords: torch.Tensor, each: int = WIDTH // HEADS) -> torch.Tensor:
    """How far each pair of numbers is turned for the place (x, y, z) of its cell: rows x pairs x 2, cosines and sines."""
    many = each // 2 // 3
    speed = 1.0 / 10000.0 ** (torch.arange(many, dtype=torch.float32, device=coords.device) / many)
    angle = (coords.float()[..., None] * speed).flatten(1)
    angle = F.pad(angle, (0, each // 2 - angle.shape[1]))
    return torch.stack([angle.cos(), angle.sin()], dim=-1)


def turned(x: torch.Tensor, turn: torch.Tensor) -> torch.Tensor:
    """Batch x rows x heads x numbers, with each two neighbours turned as a pair. In 32 bits."""
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))  # to turn a pair is one product of complex numbers
    return torch.view_as_real(pairs * torch.view_as_complex(turn)[:, None]).flatten(-2).to(x.dtype)


class MultiHeadRMSNorm(nn.Module):
    def __init__(self, each: int, heads: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(heads, each))

    def forward(self, x):
        return F.rms_norm(x, x.shape[-1:]) * self.gamma.to(x.dtype)


class Attention(nn.Module):
    """Every cell looks at all others, or, given ``seen``, at the picture."""

    def __init__(self, width: int, heads: int, seen: int | None = None):
        super().__init__()
        self.heads = heads
        if seen is None:
            self.to_qkv = nn.Linear(width, 3 * width)
        else:
            self.to_q, self.to_kv = nn.Linear(width, width), nn.Linear(seen, 2 * width)
        self.q_rms_norm, self.k_rms_norm = (MultiHeadRMSNorm(width // heads, heads) for _ in range(2))
        self.to_out = nn.Linear(width, width)

    def forward(self, x, turn=None, seen=None):
        parts = [self.to_qkv(x)] if seen is None else [self.to_q(x), self.to_kv(seen)]
        q, k, v = (row for part in parts for row in part.unflatten(-1, (-1, self.heads, x.shape[-1] // self.heads)).unbind(2))
        q, k = self.q_rms_norm(q), self.k_rms_norm(k)
        if turn is not None:
            q, k = turned(q, turn), turned(k, turn)
        return self.to_out(attention(q, k, v).flatten(2))


class WithViews(nn.Module):
    """Looks at the picture as a whole, and adds what the views show at the place of each cell."""

    def __init__(self, width: int, heads: int, seen: int, at_cells: int):
        super().__init__()
        self.cross_attn_block = Attention(width, heads, seen)
        self.proj_linear = nn.Linear(at_cells, width)

    def forward(self, x, seen, at_cells):
        return self.cross_attn_block(x, seen=seen) + self.proj_linear(at_cells)


class FeedForward(nn.Module):
    def __init__(self, width: int, inner: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(width, inner), nn.GELU(approximate="tanh"), nn.Linear(inner, width))

    def forward(self, x):
        return self.mlp(x)


class Block(nn.Module):
    def __init__(self, width: int, heads: int, inner: int, seen: int, at_cells: int | None):
        super().__init__()
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.self_attn = Attention(width, heads)
        self.cross_attn = Attention(width, heads, seen) if at_cells is None else WithViews(width, heads, seen, at_cells)
        self.mlp = FeedForward(width, inner)
        self.modulation = nn.Parameter(torch.empty(6 * width))

    def forward(self, x, level, turn, seen, at_cells):
        shift, scale, gate, shift2, scale2, gate2 = (self.modulation + level)[:, None].chunk(6, dim=-1)

        def moved(x, shift, scale):
            return torch.addcmul(shift, F.layer_norm(x, x.shape[-1:], eps=1e-6), 1 + scale)

        x = torch.addcmul(x, self.self_attn(moved(x, shift, scale), turn), gate)
        about = self.norm2(x)
        x = x + (self.cross_attn(about, seen=seen) if at_cells is None else self.cross_attn(about, seen, at_cells))
        return torch.addcmul(x, self.mlp(moved(x, shift2, scale2)), gate2)


class LevelIn(nn.Module):
    """How much noise there is, first as 256 numbers: waves of 128 lengths."""

    def __init__(self, width: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, level: torch.Tensor):
        speed = torch.exp(-math.log(10000) / 128 * torch.arange(128, dtype=torch.float32, device=level.device))
        turn = level.float() * speed
        return self.mlp(torch.cat([turn.cos(), turn.sin()])[None].to(level.dtype))


class Flow(nn.Module):
    """Says which way to go from noise to numbers for each cell. ``at_cells`` is how many numbers Pixal3D's views give a cell."""

    def __init__(self, inside: int, outside: int, at_cells: int | None = None, width: int = WIDTH, heads: int = HEADS,
                 inner: int = INNER, layers: int = LAYERS, seen: int = SEEN):
        super().__init__()
        self.t_embedder = LevelIn(width)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        self.input_layer, self.out_layer = nn.Linear(inside, width), nn.Linear(width, outside)
        self.blocks = nn.ModuleList(Block(width, heads, inner, seen, at_cells) for _ in range(layers))

    def forward(self, x: torch.Tensor, turn: torch.Tensor, level: float, seen: torch.Tensor, at_cells: torch.Tensor | None = None):
        """``x`` is cells x numbers, ``turn`` turns() of the places of the cells, ``seen`` 1 x pieces of the picture x numbers."""
        dtype = self.input_layer.weight.dtype
        # The level is rounded like the rest: to a step of 4 in a thousand at the noisy end. The model is run that way everywhere.
        waves = self.adaLN_modulation(self.t_embedder(torch.tensor([1000.0 * level], device=x.device).to(dtype)))
        x, seen = self.input_layer(x[None].to(dtype)), seen.to(dtype)
        at_cells = None if at_cells is None else at_cells[None].to(dtype)
        for block in self.blocks:
            x = block(x, waves, turn, seen, at_cells)
        return self.out_layer(F.layer_norm(x, x.shape[-1:]))[0].float()


# --- What the views of Pixal3D show at the place of a cell ---------------------------------------------------------------


def cameras(degrees: list[float], distance: float) -> torch.Tensor:
    """Where the cameras stand that look at the middle from around it, at its height: views x 4 x 4, from camera to world."""
    around = torch.deg2rad(torch.tensor(degrees, dtype=torch.float32))
    zero, one = torch.zeros_like(around), torch.ones_like(around)
    back = torch.stack([around.sin(), -around.cos(), zero], dim=-1)
    right = torch.stack([around.cos(), around.sin(), zero], dim=-1)
    turn = torch.stack([right, torch.stack([zero, zero, one], dim=-1), back], dim=-1)
    return torch.cat([torch.cat([turn, back[..., None] * distance], dim=-1), torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(len(degrees), 1, 4)], dim=1)


def in_world(coords: torch.Tensor, side: int) -> torch.Tensor:
    """The middle of each cell (x, y, z) of a grid, as the cameras know it: within half a unit from the middle, z up."""
    x, y, z = (coords.float() / (side - 1) * 2 - 1).unbind(-1)
    return torch.stack([x, -z, y], dim=-1) / 2


def in_view(points: torch.Tensor, camera: torch.Tensor, view_angle: float) -> torch.Tensor:
    """Where a camera sees the points: across and down, from -1 to 1."""
    away = torch.linalg.inv(camera).to(points.device)
    x, y, z = (F.pad(points, (0, 1), value=1.0) @ away.T)[:, :3].unbind(-1)
    near = 1 / math.tan(view_angle / 2) / (1e-8 - z)
    return torch.stack([near * x, -near * y], dim=-1)


def looked_up(picture: torch.Tensor, places: torch.Tensor, side: int) -> torch.Tensor:
    """The numbers (1 x numbers x rows x columns) at in_view() places: places x numbers. ``side`` is that of the picture
    they were made from. Places beside the picture get the numbers at its edge: a cell that sees nothing leads the network astray."""
    grid = (places + 1 / side)[None, :, None].to(picture.dtype)  # half a pixel over, as the model was trained
    return F.grid_sample(picture, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, :, 0].T
