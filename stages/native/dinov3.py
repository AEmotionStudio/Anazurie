"""DINOv3 ViT-L, which reads a picture for TRELLIS.2 and Pixal3D, and NAF, which draws what it read finer along the picture.

Written after ComfyUI v0.48.2 (comfy/image_encoders/dino3.py and naf.py, GPL-3.0). DINOv3 there is from transformers
(Apache-2.0), Copyright 2025 Meta AI and The HuggingFace Inc. team, all rights reserved, and NAF from valeoai/NAF
(Apache-2.0). The text of the Apache licence is in flux2.LICENSE beside this file. The numbers of DINOv3 have their own
licence, the DINOv3 License.
Changed here: only what these two models use is left, on PyTorch alone, under the names the parts have in the files.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

WIDTH, HEADS, LAYERS, PATCH = 1024, 16, 24, 16
FIRST = 5  # rows before those of the patches: one for the whole picture, four to think with
MEAN, SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def places(rows: int, columns: int, device) -> torch.Tensor:
    """The middles of the patches, down and across, from -1 to 1: patches x 2."""
    down, across = ((torch.arange(0.5, many, device=device) / many) for many in (rows, columns))
    return torch.stack(torch.meshgrid(down, across, indexing="ij"), dim=-1).flatten(0, 1) * 2 - 1


def turned(x, cos, sin):
    """Turns the first half of the numbers with the second."""
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], dim=-1) * sin


class LookAround(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj, self.v_proj, self.o_proj = (nn.Linear(width, width) for _ in range(3))
        self.k_proj = nn.Linear(width, width, bias=False)

    def forward(self, x, cos, sin):
        q, k, v = (part(x).unflatten(-1, (self.heads, -1)).transpose(1, 2) for part in (self.q_proj, self.k_proj, self.v_proj))
        q, k = (torch.cat([part[:, :, :FIRST], turned(part[:, :, FIRST:], cos, sin)], dim=2) for part in (q, k))
        return self.o_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


class Think(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.up_proj, self.down_proj = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x):
        return self.down_proj(F.gelu(self.up_proj(x)))


class Scale(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.empty(width))

    def forward(self, x):
        return x * self.lambda1


class Layer(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-5), nn.LayerNorm(width, eps=1e-5)
        self.attention, self.mlp = LookAround(width, heads), Think(width)
        self.layer_scale1, self.layer_scale2 = Scale(width), Scale(width)

    def forward(self, x, cos, sin):
        x = x + self.layer_scale1(self.attention(self.norm1(x), cos, sin))
        return x + self.layer_scale2(self.mlp(self.norm2(x)))


class Embeddings(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.cls_token, self.register_tokens = nn.Parameter(torch.empty(1, 1, width)), nn.Parameter(torch.empty(1, FIRST - 1, width))
        self.patch_embeddings = nn.Conv2d(3, width, PATCH, stride=PATCH)

    def forward(self, picture):
        return torch.cat([self.cls_token, self.register_tokens, self.patch_embeddings(picture).flatten(2).transpose(1, 2)], dim=1)


class Dino(nn.Module):
    """1 x 3 x rows x columns, from 0 to 1, becomes 1 x pieces x numbers: ``FIRST`` for the whole, then the patches."""

    def __init__(self, width: int = WIDTH, heads: int = HEADS, layers: int = LAYERS):
        super().__init__()
        self.each = width // heads
        self.embeddings, self.layer = Embeddings(width), nn.ModuleList(Layer(width, heads) for _ in range(layers))

    def forward(self, picture):
        mean, spread = (torch.tensor(x, device=picture.device)[:, None, None] for x in (MEAN, SPREAD))
        speed = 1 / 100.0 ** torch.arange(0, 1, 4 / self.each, device=picture.device)
        angle = (2 * math.pi * places(picture.shape[2] // PATCH, picture.shape[3] // PATCH, picture.device)[..., None] * speed).flatten(1).tile(2)
        x, cos, sin = self.embeddings((picture - mean) / spread), angle.cos(), angle.sin()
        for layer in self.layer:
            x = layer(x, cos, sin)
        return F.layer_norm(x, x.shape[-1:])  # without the numbers the file has for it, as TRELLIS.2 was trained


# --- NAF: each point of the finer picture takes a mix of the 9 x 9 patches around it, the more of one the more it looks alike ---


class Twice(nn.Module):
    def __init__(self, width: int, kernel: int):
        super().__init__()
        self.norm1, self.norm2 = nn.GroupNorm(8, width), nn.GroupNorm(8, width)
        self.conv1, self.conv2 = (nn.Conv2d(width, width, kernel, padding=kernel // 2, padding_mode="reflect") for _ in range(2))

    def forward(self, x):
        return self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))


class Turn(nn.Module):
    def __init__(self, many: int):
        super().__init__()
        self.register_buffer("periods", torch.empty(many))


class PictureIn(nn.Module):
    """What the points of the picture look like, and where they are."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads, half = heads, width // 2
        self.encoder, self.sem_encoder = (
            nn.Sequential(nn.Conv2d(3, half, kernel, padding=kernel // 2, padding_mode="reflect"), Twice(half, kernel), Twice(half, kernel))
            for kernel in (1, 3))
        self.rope = Turn(width // heads // 4)

    def forward(self, picture, side: int):
        x = F.adaptive_avg_pool2d(torch.cat([self.encoder(picture), self.sem_encoder(picture)], dim=1), side)
        angle = (2 * math.pi * places(side, side, x.device)[..., None] / self.rope.periods.float()).flatten(1).tile(2)
        x = x.flatten(2).unflatten(1, (self.heads, -1)).transpose(2, 3)
        return turned(x, angle.cos().to(x.dtype), angle.sin().to(x.dtype)).transpose(2, 3).flatten(1, 2).unflatten(2, (side, side))


class NAF(nn.Module):
    AROUND, AT_ONCE = 9, 2**29

    def __init__(self, width: int = 256, heads: int = 4):
        super().__init__()
        self.heads, self.image_encoder = heads, PictureIn(width, heads)

    def forward(self, picture, read, side: int):
        """``read``, 1 x numbers x rows x columns, as fine as ``side`` x ``side``, a multiple of its own."""
        points = self.image_encoder(picture, side)
        around, few, many = self.AROUND, read.shape[-1], side // read.shape[-1]
        key, value = (F.pad(x, [around // 2] * 4) for x in (F.adaptive_avg_pool2d(points, few), read))
        made = read.new_empty(1, read.shape[1], side, side)
        # All points in one patch see the same patches around it, so each patch is one small attention.
        numbers = 6 * (around**2 + many**2) * (points.shape[1] + read.shape[1]) + 10 * self.heads * many**2 * around**2  # bytes for a patch
        rows = max(1, self.AT_ONCE // (few * numbers))

        def windows(x, first: int):
            return F.unfold(x[:, :, first:first + rows + around - 1], around).unflatten(1, (self.heads, -1, around**2)).permute(0, 1, 4, 3, 2)

        for first in range(0, few, rows):
            part = points[:, :, first * many:(first + rows) * many]
            q = part.unflatten(1, (self.heads, -1)).unflatten(4, (few, many)).unflatten(3, (-1, many)).permute(0, 1, 3, 5, 4, 6, 2)
            q = q.flatten(4, 5).flatten(2, 3)
            alike = (q.float() @ windows(key, first).float().transpose(-1, -2) * q.shape[-1] ** -0.5).softmax(dim=-1)
            mixed = alike.to(value.dtype) @ windows(value, first)
            mixed = mixed.unflatten(3, (many, many)).unflatten(2, (-1, few)).permute(0, 1, 6, 2, 4, 3, 5)
            made[:, :, first * many:(first + rows) * many] = mixed.flatten(5, 6).flatten(3, 4).flatten(1, 2)
        return made
