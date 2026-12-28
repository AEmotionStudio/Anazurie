"""Numbers for the filled cells of a grid only, and a convolution over them. TRELLIS.2 and Hi3D are built on these.

Written after ComfyUI v0.48.2 (comfy/ldm/trellis2/flexgemm.py and vae.py, GPL-3.0). The sparse tensor there is from
TRELLIS.2 by Microsoft (MIT, see trellis2.LICENSE), and the convolution does what FlexGEMM does on the card.
Changed here: only kernels of 3 x 3 x 3 are left, and a table of keys replaces the general map from keys to values.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

AT_ONCE = 2**29  # bytes that one piece of the work may take


class SparseTensor:
    """``feats`` is cells x numbers. ``coords`` is cells x 4: which model of the batch, then x, y, z; the cells of a model
    lie together. ``cache`` keeps what was worked out about the cells, for each scale of the grid; tensors with the same cells share it."""

    def __init__(self, feats: torch.Tensor, coords: torch.Tensor, scale=1, cache: dict | None = None):
        self.feats, self.coords, self.scale = feats, coords, scale
        self.cache = {} if cache is None else cache

    def known(self, name: str, make):
        """What the cache has under this name for this scale. ``make`` works it out the first time."""
        key = (self.scale, name)
        if key not in self.cache:
            self.cache[key] = make()
        return self.cache[key]

    @property
    def spatial_shape(self) -> tuple[int, int, int]:
        """The size of the grid. The smallest that holds all cells, unless it was put in the cache as "shape"."""
        return self.known("shape", lambda: tuple((self.coords[:, 1:].amax(0) + 1).tolist()))

    @property
    def layout(self) -> list[slice]:
        """Where the cells of each model of the batch are."""
        def make():
            ends = torch.bincount(self.coords[:, 0].long()).cumsum(0).tolist()
            return [slice(start, end) for start, end in zip([0, *ends], ends)]
        return self.known("layout", make)

    def replace(self, feats: torch.Tensor) -> SparseTensor:
        """Other numbers for the same cells."""
        return SparseTensor(feats, self.coords, self.scale, self.cache)


def keys_of(coords: torch.Tensor, shape) -> torch.Tensor:
    """One whole number for each cell (batch, x, y, z)."""
    keys = coords[..., 0].long()
    for i, size in enumerate(shape):
        keys = keys * size + coords[..., i + 1]
    return keys


class HashMap:
    """Finds the row of a key. The keys are sorted once and then searched, which plain PyTorch does on the card."""

    def __init__(self, keys: torch.Tensor):
        self.keys, self.rows = keys.sort()

    def find(self, wanted: torch.Tensor) -> torch.Tensor:
        """The row of each key, or -1."""
        found = torch.full((wanted.numel(),), -1, dtype=torch.int32, device=wanted.device)
        if len(self.keys):
            for into, part in zip(found.split(1 << 23), wanted.reshape(-1).split(1 << 23)):
                at = torch.searchsorted(self.keys, part).clamp_(max=len(self.keys) - 1)
                into.copy_(torch.where(self.keys[at] == part, self.rows[at], -1))
        return found.view(wanted.shape)


def neighbour_map(table: HashMap, coords: torch.Tensor, shape) -> torch.Tensor:
    """For each cell the rows of the 27 cells around and at it, x first and z last, or -1 where the grid is empty. ``table`` holds keys_of the grid."""
    around = torch.cartesian_prod(*[torch.arange(-1, 2, device=coords.device)] * 3).to(coords.dtype)
    size = torch.tensor(tuple(shape), device=coords.device)
    found = torch.empty((len(coords), 27), dtype=torch.int32, device=coords.device)
    step = AT_ONCE // (27 * 40)
    for into, part in zip(found.split(step), coords.split(step)):
        near = torch.cat([part[:, None, :1].expand(-1, 27, 1), part[:, None, 1:] + around], dim=-1)
        inside = ((near[..., 1:] >= 0) & (near[..., 1:] < size)).all(-1)
        into.copy_(table.find(keys_of(near, shape).masked_fill_(~inside, -1)))
    return found


class SparseConv3d(nn.Module):
    """A 3 x 3 x 3 convolution that takes empty cells as zeros and gives nothing for them. The files keep its weight as
    out x 3 x 3 x 3 x in. ``keep`` stores the neighbours for the next layer on the same cells."""

    def __init__(self, inside: int, outside: int, keep: bool = True):
        super().__init__()
        self.keep = keep
        self.weight, self.bias = nn.Parameter(torch.empty(outside, 3, 3, 3, inside)), nn.Parameter(torch.empty(outside))

    def forward(self, x: SparseTensor) -> SparseTensor:
        shape, feats = x.spatial_shape, x.feats
        table = None if x.cache.get((x.scale, "neighbours")) is not None else HashMap(keys_of(x.coords, shape))
        near = x.known("neighbours", lambda: neighbour_map(table, x.coords, shape)) if self.keep or table is None else None
        weight = self.weight.flatten(1)
        made = feats.new_empty(len(feats), len(weight))
        step = max(1, AT_ONCE // (weight.shape[1] * feats.element_size()))
        for start in range(0, len(feats), step):
            part = slice(start, start + step)
            rows = near[part] if near is not None else neighbour_map(table, x.coords[part], shape)
            gathered = feats[rows.clamp_min(0)].masked_fill_(rows[..., None] < 0, 0)
            made[part] = F.linear(gathered.flatten(1), weight)
        return x.replace(made.add_(self.bias))
