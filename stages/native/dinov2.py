"""DINOv2-large and the picture half of CLIP ViT-L, which read a picture for Hi3D.

Written after ComfyUI v0.48.2 (comfy/image_encoders/dino2.py and comfy/clip_model.py, GPL-3.0). The networks there are from
transformers (Apache-2.0), Copyright 2023 Meta AI and The HuggingFace Inc. team, and 2021 The OpenAI Team Authors and The
HuggingFace Team, all rights reserved. The text of the licence is in flux2.LICENSE beside this file.
Changed here: only what Hi3D uses is left, under the names the parts have in the files. The networks of the transformers
package are not used: it names the parts otherwise, and it stretches the places of DINOv2's patches a little differently.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

WIDTH, HEADS, LAYERS, PATCH = 1024, 16, 24, 14


def looked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int) -> torch.Tensor:
    q, k, v = (x.unflatten(-1, (heads, -1)).transpose(1, 2) for x in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


class Think(nn.Module):
    def __init__(self, width: int, bend):
        super().__init__()
        self.fc1, self.fc2, self.bend = nn.Linear(width, 4 * width), nn.Linear(4 * width, width), bend

    def forward(self, x):
        return self.fc2(self.bend(self.fc1(x)))


class Scale(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.empty(width))


class DinoLayer(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.attention = nn.ModuleDict({"attention": nn.ModuleDict({name: nn.Linear(width, width) for name in ("query", "key", "value")}),
                                        "output": nn.ModuleDict({"dense": nn.Linear(width, width)})})
        self.mlp = Think(width, F.gelu)
        self.layer_scale1, self.layer_scale2 = Scale(width), Scale(width)

    def forward(self, x):
        y, part = self.norm1(x), self.attention["attention"]
        x = x + self.attention["output"]["dense"](looked(part["query"](y), part["key"](y), part["value"](y), self.heads)) * self.layer_scale1.lambda1
        return x + self.mlp(self.norm2(x)) * self.layer_scale2.lambda1


class Dino(nn.Module):
    """1 x 3 x size x size to 1 x (1 + patches) x width: a row for the whole picture, then one for each patch."""

    def __init__(self, width: int = WIDTH, heads: int = HEADS, layers: int = LAYERS, side: int = 37):
        super().__init__()
        self.side = side  # patches to a side in the pictures it was trained on
        self.embeddings = nn.Module()
        self.embeddings.cls_token = nn.Parameter(torch.empty(1, 1, width))
        self.embeddings.position_embeddings = nn.Parameter(torch.empty(1, side * side + 1, width))
        self.embeddings.patch_embeddings = nn.ModuleDict({"projection": nn.Conv2d(3, width, PATCH, PATCH)})
        self.encoder = nn.ModuleDict({"layer": nn.ModuleList(DinoLayer(width, heads) for _ in range(layers))})
        self.layernorm = nn.LayerNorm(width, eps=1e-6)

    def places(self, side: int) -> torch.Tensor:
        """What marks the place of each patch, for a picture with another number of patches to a side."""
        known = self.embeddings.position_embeddings
        if side == self.side:
            return known
        table = known[:, 1:].float().reshape(1, self.side, self.side, -1).permute(0, 3, 1, 2)
        # The makers of DINOv2 add a tenth of a patch, against rounding. It moves the places, so it has to stay.
        table = F.interpolate(table, scale_factor=((side + 0.1) / self.side,) * 2, mode="bicubic", antialias=False)
        return torch.cat([known[:, :1], table.permute(0, 2, 3, 1).flatten(1, 2).to(known.dtype)], dim=1)

    def forward(self, x):
        patches = self.embeddings.patch_embeddings["projection"](x)
        x = torch.cat([self.embeddings.cls_token, patches.flatten(2).transpose(1, 2)], dim=1) + self.places(patches.shape[-1])
        for layer in self.encoder["layer"]:
            x = layer(x)
        return self.layernorm(x)


class ClipLayer(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.self_attn = nn.ModuleDict({name: nn.Linear(width, width) for name in ("q_proj", "k_proj", "v_proj", "out_proj")})
        self.mlp = Think(width, lambda x: x * torch.sigmoid(1.702 * x))

    def forward(self, x):
        y, part = self.layer_norm1(x), self.self_attn
        x = x + part["out_proj"](looked(part["q_proj"](y), part["k_proj"](y), part["v_proj"](y), self.heads))
        return x + self.mlp(self.layer_norm2(x))


class Clip(nn.Module):
    """1 x 3 x size x size to 1 x width: one row for the whole picture. Its names in the file begin with "vision_model."."""

    def __init__(self, width: int = WIDTH, heads: int = HEADS, layers: int = LAYERS, side: int = 16):
        super().__init__()
        self.embeddings = nn.Module()
        self.embeddings.class_embedding = nn.Parameter(torch.empty(width))
        self.embeddings.patch_embedding = nn.Conv2d(3, width, PATCH, PATCH, bias=False)
        self.embeddings.position_embedding = nn.Embedding(side * side + 1, width)
        self.pre_layrnorm, self.post_layernorm = nn.LayerNorm(width), nn.LayerNorm(width)  # spelled as in the file
        self.encoder = nn.ModuleDict({"layers": nn.ModuleList(ClipLayer(width, heads) for _ in range(layers))})

    def forward(self, x):
        x = self.embeddings.patch_embedding(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.embeddings.class_embedding.expand(1, 1, -1), x], dim=1) + self.embeddings.position_embedding.weight
        x = self.pre_layrnorm(x)
        for layer in self.encoder["layers"]:
            x = layer(x)
        return self.post_layernorm(x[:, 0])
