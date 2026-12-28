"""The networks of TRELLIS.2 that turn its numbers into a grid of filled cells, a mesh and colours.

Written after ComfyUI v0.48.2 (comfy/ldm/trellis2/vae.py, GPL-3.0), whose networks are from TRELLIS.2 by Microsoft (MIT,
see trellis2.LICENSE).
Changed here:
- only the ways out are left, for one model at a time;
- the finer grid is found without making the numbers for its cells first, which nothing used;
- what the shape says about the split of cells goes to the colours as yes or no, an eighth of the memory.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from native.trellis2_sparse import HashMap, SparseConv3d, SparseTensor, keys_of

WIDTHS, DEPTHS = (1024, 512, 256, 128, 64), (4, 16, 8, 4, 0)


# --- Filled cells: from a coarse grid to one 16 times as fine -------------------------------------------------------------


class Near(nn.Module):
    """Looks at the cells around."""

    def __init__(self, width: int):
        super().__init__()
        self.norm, self.conv = nn.LayerNorm(width, eps=1e-6), SparseConv3d(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.SiLU(inplace=True), nn.Linear(4 * width, width))

    def forward(self, x: SparseTensor) -> SparseTensor:
        return x.replace(self.mlp(self.norm(self.conv(x).feats)).add_(x.feats))


def split(coords: torch.Tensor, kept: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each cell in eight, of which those that are ``kept`` (cells x 8) stay: their places, and their rows among all the eighths."""
    rows = kept.flatten().nonzero()[:, 0]
    which = rows % 8
    fine = coords[rows // 8]
    fine[:, 1:] = fine[:, 1:] * 2 + torch.stack([which & 1, which >> 1 & 1, which >> 2 & 1], dim=-1)
    return fine, rows


class Finer(nn.Module):
    """Splits each cell in eight. It says itself which of them are filled, or is told."""

    def __init__(self, inside: int, outside: int, says: bool, keep: bool):
        super().__init__()
        self.norm1 = nn.LayerNorm(inside, eps=1e-6)
        self.conv1, self.conv2 = SparseConv3d(inside, 8 * outside), SparseConv3d(outside, outside, keep)
        if says:
            self.to_subdiv = nn.Linear(inside, 8)

    def filled(self, x: SparseTensor) -> torch.Tensor:
        return self.to_subdiv(x.feats) > 0

    def forward(self, x: SparseTensor, kept: torch.Tensor) -> SparseTensor:
        coords, rows = split(x.coords, kept)
        made = self.conv1(x.replace(F.silu(self.norm1(x.feats), inplace=True))).feats
        skipped = x.feats.reshape(len(kept) * 8, -1)[rows]
        made = SparseTensor(made.reshape(len(kept) * 8, -1)[rows], coords)
        made = self.conv2(made.replace(F.silu(F.layer_norm(made.feats, made.feats.shape[-1:], eps=1e-6), inplace=True)))
        made.feats.unflatten(1, (skipped.shape[1], -1)).add_(skipped[..., None])
        return made


class Decoder(nn.Module):
    """``says`` is whether it finds the filled cells itself, as the one for the shape does."""

    def __init__(self, outside: int, says: bool, inside: int = 32, widths=WIDTHS, depths=DEPTHS):
        super().__init__()
        self.from_latent, self.output_layer = nn.Linear(inside, widths[0]), nn.Linear(widths[-1], outside)
        self.blocks = nn.ModuleList(nn.ModuleList(Near(width) for _ in range(depth)) for width, depth in zip(widths, depths))
        for level, (width, finer, after) in enumerate(zip(widths, widths[1:], depths[1:])):
            self.blocks[level].append(Finer(width, finer, says, keep=after > 0))

    def forward(self, feats: torch.Tensor, coords: torch.Tensor, kept: list[torch.Tensor] | None = None):
        """The numbers for the finest cells, those cells, and which of the eight stayed at each split, for the next decoder."""
        x, stayed = SparseTensor(self.from_latent(feats), coords), []
        for level, blocks in enumerate(self.blocks):
            for block in blocks:
                if isinstance(block, Finer):
                    stayed.append(block.filled(x) if kept is None else kept[level])
                    x = block(x, stayed[-1])
                else:
                    x = block(x)
        return self.output_layer(F.layer_norm(x.feats, x.feats.shape[-1:])), x.coords, stayed

    def cells(self, feats: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Only the finest cells."""
        x = SparseTensor(self.from_latent(feats), coords)
        for level, blocks in enumerate(self.blocks):
            for block in blocks:
                if not isinstance(block, Finer):
                    x = block(x)
                elif level == len(self.blocks) - 2:
                    return split(x.coords, block.filled(x))[0]
                else:
                    x = block(x, block.filled(x))


def mesh(numbers: torch.Tensor, coords: torch.Tensor, side: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Points within half a unit from the middle, and triangles. A cell has one point, says where in it or up to half a cell
    outside, and says for three of its edges whether the surface goes through. Around such an edge lie four cells, whose
    points make two triangles, split along the diagonal that the cells want more."""
    cells = coords[:, 1:]
    points = (cells.float() + (2 * numbers[:, :3].sigmoid() - 0.5)) * (1.0 / side) - 0.5
    cell, axis = (numbers[:, 3:6] > 0).nonzero(as_tuple=True)
    around = torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
                           [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
                           [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]], dtype=coords.dtype, device=coords.device)
    grid = (side + 1,) * 3  # one more, so that a step out of the grid does not end at its other side
    near = F.pad(cells[cell][:, None] + around[axis], (1, 0))
    four = HashMap(keys_of(F.pad(cells, (1, 0)), grid)).find(keys_of(near, grid))
    four = four[(four >= 0).all(1)].long()
    want = F.softplus(numbers[:, 6])[four]
    first = (want[:, 0] * want[:, 2] > want[:, 1] * want[:, 3])[:, None]
    return points, torch.where(first, four[:, [0, 1, 2, 0, 2, 3]], four[:, [0, 1, 3, 3, 1, 2]]).reshape(-1, 3).int()


# --- The first, full grid: 16 x 16 x 16 cells of 8 numbers become 64 x 64 x 64 that are filled or not ---------------------


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class Full(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm1, self.norm2 = ChannelNorm(width), ChannelNorm(width)
        self.conv1, self.conv2 = (nn.Conv3d(width, width, 3, padding=1) for _ in range(2))

    def forward(self, x):
        return x + self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))


class FullFiner(nn.Module):
    def __init__(self, inside: int, outside: int):
        super().__init__()
        self.conv = nn.Conv3d(inside, 8 * outside, 3, padding=1)

    def forward(self, x):
        x = self.conv(x).unflatten(1, (-1, 2, 2, 2))
        return x.permute(0, 1, 5, 2, 6, 3, 7, 4).flatten(6, 7).flatten(4, 5).flatten(2, 3)


class Structure(nn.Module):
    def __init__(self, widths=(512, 128, 32), inside: int = 8):
        super().__init__()
        self.input_layer = nn.Conv3d(inside, widths[0], 3, padding=1)
        self.middle_block = nn.Sequential(Full(widths[0]), Full(widths[0]))
        self.blocks = nn.ModuleList()
        for width, finer in zip(widths, (*widths[1:], None)):
            self.blocks.extend([Full(width), Full(width), *([FullFiner(width, finer)] if finer else [])])
        self.out_layer = nn.Sequential(ChannelNorm(widths[-1]), nn.SiLU(), nn.Conv3d(widths[-1], 1, 3, padding=1))

    def forward(self, x):
        x = self.middle_block(self.input_layer(x))
        for block in self.blocks:
            x = block(x)
        return self.out_layer(x)
