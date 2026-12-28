"""The networks of Qwen-Image 2.1: the one that looks at pictures for the reader, the one that draws, and the two halves of the
VAE. The reader of the words, Qwen3 VL 8B, is made of the same layers as FLUX.2 klein's, only larger; they are in flux2.py.

Written after ComfyUI v0.48.2 (comfy/ldm/qwen_image21/model.py, comfy/ldm/wan/vae2_2.py, comfy/text_encoders/qwen3vl.py,
qwen35.py, qwen_vl.py and qwen_image21.py, GPL-3.0). The drawing network there is from diffusers (Apache-2.0): Copyright 2025
Qwen-Image Team, The InstantX Team and The HuggingFace Team. The one that looks is from transformers (Apache-2.0): Copyright
2025 The Qwen Team and The HuggingFace Inc. team. The VAE is laid out like the one of Wan 2.2 (Apache-2.0): Copyright 2024-2025
The Alibaba Wan Team Authors. All rights reserved. The text of the Apache licence is in flux2.LICENSE beside this file.
Changed here:
- only what drawing uses is left, on PyTorch alone, under the names the parts have in the files;
- the words and the pictures to redraw go through the drawing network once, and what the new picture looks up of them is
  kept: on the card as long as there is room, and then in the memory of the computer;
- the VAE has no time, and works in strips.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from native.flux2 import _turned, level_waves, linear, places, reader_places, rope, tokens_of
from native.moss import Norm

WIDTH, HEADS, INNER, BLOCKS = 4096, 32, 12288, 32
AXES, THETA = (16, 56, 56), 10000  # how many of the 128 numbers of a head turn with the order, the row and the column
READ, READ_INNER, READ_LAYERS, READ_THETA = 4096, 12288, 36, 5e6
AT_ONCE = 1024  # tokens that go through a matrix at a time
STRIP = 2**24  # numbers that a layer of the VAE makes at a time
ROOM = 2 * 2**30  # bytes that stay free on the card for the drawing itself

LOOK, LOOK_HEADS, LOOK_INNER, LOOKS, TOLD_AT = 1152, 16, 4304, 27, (8, 16, 24)  # the network that looks, and after which layers it tells
PATCH, GRID = 16, 48  # pixels of what it looks at as one, and of how many of those its places are known on each side


# --- The one that looks at pictures for the reader ---------------------------------------------------------------------


class LookAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv, self.proj = nn.Linear(LOOK, 3 * LOOK), nn.Linear(LOOK, LOOK)

    def forward(self, x, cos, sin):
        q, k, v = self.qkv(x).unflatten(-1, (3, LOOK_HEADS, -1)).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(_turned(q, cos, sin), _turned(k, cos, sin), v).transpose(1, 2).flatten(2))


class LookLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(LOOK, eps=1e-6), nn.LayerNorm(LOOK, eps=1e-6)
        self.attn = LookAttention()
        self.mlp = nn.ModuleDict({"linear_fc1": nn.Linear(LOOK, LOOK_INNER), "linear_fc2": nn.Linear(LOOK_INNER, LOOK)})

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp["linear_fc2"](F.gelu(self.mlp["linear_fc1"](self.norm2(x)), approximate="tanh"))


class Teller(nn.Module):
    """Four neighbours become one word for the reader. Evened out before they are joined, or after (``late``)."""

    def __init__(self, late: bool):
        super().__init__()
        self.norm = nn.LayerNorm(4 * LOOK if late else LOOK, eps=1e-6)
        self.linear_fc1, self.linear_fc2, self.late = nn.Linear(4 * LOOK, 4 * LOOK), nn.Linear(4 * LOOK, READ), late

    def forward(self, x):
        x = self.norm(x.unflatten(1, (-1, 4)).flatten(2)) if self.late else self.norm(x).unflatten(1, (-1, 4)).flatten(2)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


def by_fours(x: torch.Tensor) -> torch.Tensor:
    """1 x channels x rows x columns -> 1 x tokens x channels, each two by two that become one word together."""
    return F.pixel_unshuffle(x.transpose(0, 1), 2).flatten(2).permute(0, 2, 1).flatten(1).T[None]


class Looker(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed, self.pos_embed = nn.Module(), nn.Embedding(GRID**2, LOOK)
        self.patch_embed.proj = nn.Conv3d(3, LOOK, (2, PATCH, PATCH))
        self.blocks = nn.ModuleList(LookLayer() for _ in range(LOOKS))
        self.merger, self.deepstack_merger_list = Teller(False), nn.ModuleList(Teller(True) for _ in TOLD_AT)

    def forward(self, picture: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """1 x 3 x rows x columns, from -1 to 1, the sides multiples of 32 -> the words that stand for it (1 x words x READ), and
        what is added to them after each of the reader's first layers."""
        proj = self.patch_embed.proj
        # The network was made for films. A picture is two frames that are the same.
        x = F.conv2d(picture.to(proj.weight.dtype), proj.weight.sum(2), proj.bias, stride=PATCH)
        rows, columns = x.shape[2:]
        spots = self.pos_embed.weight.T.reshape(1, LOOK, GRID, GRID)
        x = by_fours(x + F.interpolate(spots, size=(rows, columns), mode="bilinear", align_corners=True))
        half = LOOK // LOOK_HEADS // 2
        speed = 1.0 / 10000 ** (torch.arange(0, half, 2, device=x.device).float() / half)
        where = torch.stack(torch.meshgrid(torch.arange(rows, device=x.device), torch.arange(columns, device=x.device), indexing="ij"))
        turn = (by_fours(where[None])[0].float()[..., None] * speed).flatten(1).repeat(1, 2)
        cos, sin = turn.cos().to(x.dtype), turn.sin().to(x.dtype)
        told = []
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin)
            if i in TOLD_AT:
                told.append(self.deepstack_merger_list[TOLD_AT.index(i)](x))
        return self.merger(x), told


def reader_turns(runs: list[int | tuple[int, int]], like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """How far the numbers of a head turn in the reader. ``runs`` is what the text is made of, in its order: a count of words,
    or the rows and columns of words that stand for a picture. Those share a place in the order, and have a row and a column."""
    where, at = [], 0
    for run in runs:
        if isinstance(run, int):
            where.append((torch.arange(run) + at).expand(3, -1))
            at += run
        else:
            where.append(torch.cartesian_prod(torch.zeros(1, dtype=torch.long), *(torch.arange(n) for n in run)).T + at)
            at += max(run)
    which = torch.arange(64) % 3  # order, row and column take turns
    which[60:] = 0
    return reader_places(torch.cat(where, dim=1)[which].T.to(like.device), READ_THETA, like)


# --- The one that draws ----------------------------------------------------------------------------------------------


def turned_by(x: torch.Tensor, pe: torch.Tensor) -> torch.Tensor:
    """``rope`` in place and a few heads at a time: turning takes eight times the memory of what is turned."""
    for heads in x.split(4, dim=1):
        heads.copy_(rope(heads, pe))
    return x


def in_parts(layer, x: torch.Tensor, width: int) -> torch.Tensor:
    """What ``layer`` makes of the tokens, ``width`` numbers of each, some at a time: a packed matrix needs several times the
    memory of what goes through it."""
    out = x.new_empty(*x.shape[:-1], width)
    for part, place in zip(x.split(AT_ONCE, dim=1), out.split(AT_ONCE, dim=1)):
        place.copy_(layer(part))
    return out


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q, self.to_k, self.to_v = (linear(WIDTH, WIDTH) for _ in range(3))
        self.to_out = nn.ModuleList([linear(WIDTH, WIDTH)])
        self.norm_q, self.norm_k = nn.RMSNorm(WIDTH // HEADS, eps=1e-6), nn.RMSNorm(WIDTH // HEADS, eps=1e-6)

    def forward(self, x, scale, pe, known, runs):
        """``known`` is what to look up in the words and pictures that came before, for the new picture. Without it these are
        they themselves, in ``runs``. Returns also what there is to look up here."""
        x = scaled(x, scale)
        q, k, v = (in_parts(part, x, WIDTH).unflatten(-1, (HEADS, -1)).transpose(1, 2) for part in (self.to_q, self.to_k, self.to_v))
        del x
        q, k = turned_by(self.norm_q(q), pe), turned_by(self.norm_k(k), pe)
        mine = k, v
        if known:
            k, v = (torch.cat(pair, dim=2) for pair in zip(known, mine))
            seen = F.scaled_dot_product_attention(q, k, v)
        else:
            seen, at = [], 0
            for count, words in runs:  # a word sees itself and what is before it, a picture also all of itself
                end = at + count
                mask = torch.ones(count, end, dtype=torch.bool, device=q.device).tril(at) if words else None
                seen.append(F.scaled_dot_product_attention(q[:, :, at:end], k[:, :, :end], v[:, :, :end], attn_mask=mask))
                at = end
            seen = torch.cat(seen, dim=2)
        del q, k, v
        return in_parts(self.to_out[0], seen.transpose(1, 2).flatten(2), WIDTH), mine


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up, self.out = linear(WIDTH, 2 * INNER), linear(INNER, WIDTH)

    def forward(self, x):
        def gated(part):
            gate, up = self.gate_up(part).chunk(2, dim=-1)
            return self.out(F.silu(gate) * up)

        return in_parts(gated, x, WIDTH)


def scaled(x, scale):
    return F.layer_norm(x, x.shape[-1:], eps=1e-6) * (1 + scale)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn, self.img_mlp = Attention(), Dense()

    def forward(self, x, mod, pe, known=None, runs=()):
        seen, mine = self.attn(x, mod[0], pe, known, runs)
        x = x + seen * mod[1]
        return x + self.img_mlp(scaled(x, mod[2])) * mod[3], mine


class Known(NamedTuple):
    """What a new picture looks up of the words and of the pictures it is drawn after."""

    kept: list  # for each block
    place: int  # where the new picture comes in the order


def put_by(mine: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    """Leaves this on the card while there is room, and else moves it to the memory of the computer."""
    device = mine[0].device
    if device.type == "cuda":
        torch.cuda.empty_cache()  # what is left between the kept pieces is too small for the next block
        if torch.cuda.mem_get_info(device)[0] < ROOM:
            return tuple(part.cpu() for part in mine)
    return mine


def picture_places(rows: int, columns: int, place: int, device, beside: tuple[int, int] | None = None) -> torch.Tensor:
    """The places of a picture's tokens, the middle at 0. One whose sides are odd where those of the new picture (``beside``) are
    even, or the other way round, is moved by half a token, so that both have the same middle."""
    along = [torch.arange(n, device=device, dtype=torch.float32) - (n - n // 2) + 0.5 * (n % 2 - other % 2)
             for n, other in zip((rows, columns), beside or (rows, columns))]
    return torch.cartesian_prod(torch.tensor([place], device=device, dtype=torch.float32), *along)


class Qwen(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        self.time_text_embed = nn.ModuleDict({"timestep_embedder": nn.ModuleDict({"linear_1": linear(256, WIDTH), "linear_2": linear(WIDTH, WIDTH)})})
        self.txt_in = nn.ModuleDict({"text_norm": Norm(READ), "in_layer": linear(READ, WIDTH), "out_layer": linear(WIDTH, WIDTH)})
        self.img_in = linear(channels, WIDTH)
        self.modulation = nn.Sequential(nn.SiLU(), linear(WIDTH, 4 * WIDTH))
        self.transformer_blocks = nn.ModuleList(Block() for _ in range(BLOCKS))
        self.norm_out, self.proj_out = nn.ModuleDict({"linear": linear(WIDTH, WIDTH)}), linear(WIDTH, channels)

    def _at(self, level: float):
        """How much noise there is, as the network takes it, and what each block is moved by for it."""
        weight = self.img_in.weight
        # Rounded as the network was trained: first the thousandths, then the level.
        level = float((torch.tensor(level * 1000).to(weight.dtype) / 1000).to(weight.dtype))
        embed = self.time_text_embed["timestep_embedder"]
        vec = embed["linear_2"](F.silu(embed["linear_1"](level_waves(level, weight.device).to(weight.dtype))))
        scale1, gate1, scale2, gate2 = self.modulation(vec)[:, None].chunk(4, dim=-1)
        return vec, (scale1, gate1.tanh(), scale2, gate2.tanh())

    def look_up(self, text: torch.Tensor, pictures: list[torch.Tensor] = (), before: list[int] = (), shape: tuple[int, int] = (0, 0)) -> Known:
        """What a new picture of this ``shape`` (rows, columns) looks up, the same for every step: of the words, and of the
        ``pictures`` it is drawn after (1 x 64 x rows x columns), each with the number of words ``before`` it."""
        device = text.device
        text = self.txt_in["text_norm"](text).to(self.img_in.weight.dtype)
        text = self.txt_in["out_layer"](F.gelu(self.txt_in["in_layer"](text), approximate="tanh"))
        parts, where, runs, place, at = [], [], [], 0, 0
        for end, picture in zip([*before, text.shape[1]], [*pictures, None]):
            if end > at:
                parts.append(text[:, at:end])
                where.append((torch.arange(end - at, device=device, dtype=torch.float32) + place)[:, None].expand(-1, 3))
                runs.append((end - at, True))
                place, at = place + end - at, end
            if picture is not None:
                rows, columns = picture.shape[2:]
                parts.append(self.img_in(tokens_of(picture).to(text.dtype)))
                where.append(picture_places(rows, columns, place, device, shape))
                runs.append((rows * columns, False))
                place += max(rows, columns)
        x, pe = torch.cat(parts, dim=1), places(torch.cat(where), THETA, AXES)
        _, mod = self._at(0.0)
        kept = []
        for block in self.transformer_blocks:
            x, mine = block(x, mod, pe, runs=runs)
            kept.append(put_by(mine))
        return Known(kept, place)

    def forward(self, now: torch.Tensor, known: Known, level: float) -> torch.Tensor:
        """Which way the picture (1 x 64 x rows x columns) goes from noise. ``level`` is how much of it is noise, from 1 to 0."""
        pe = places(picture_places(*now.shape[2:], known.place, now.device), THETA, AXES)
        x = self.img_in(tokens_of(now).to(self.img_in.weight.dtype))
        vec, mod = self._at(level)
        for block, seen in zip(self.transformer_blocks, known.kept):
            x, _ = block(x, mod, pe, tuple(part.to(x.device) for part in seen))
        x = self.proj_out(scaled(x, self.norm_out["linear"](F.silu(vec))[:, None]))
        return x.transpose(1, 2).reshape(now.shape).float()


# --- The VAE: numbers of a picture, and a picture of numbers ------------------------------------------------------------


def in_strips(layer, x: torch.Tensor, beside: int, times: int = 1) -> torch.Tensor:
    """What ``layer`` makes of ``x``, a few rows at a time, with as many rows ``beside`` them as it looks at. The result has
    ``times`` as many rows."""
    rows = x.shape[2]
    each = max(1, rows * STRIP // (x.numel() * times**2))
    if rows <= each:
        return layer(x)
    out = None
    for a in range(0, rows, each):
        b, first = min(rows, a + each), max(0, a - beside)
        made = layer(x[:, :, first:b + beside])[:, :, (a - first) * times:(b - first) * times]
        if out is None:
            out = made.new_empty(*made.shape[:2], rows * times, made.shape[3])
        out[:, :, a * times:b * times] = made
    return out


class Even(nn.Module):
    """Each spot's numbers are brought to the same length."""

    def __init__(self, width: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(width, 1, 1))

    def forward(self, x):
        return F.normalize(x, dim=1) * len(self.gamma) ** 0.5 * self.gamma


class Residual(nn.Module):
    def __init__(self, inside: int, outside: int):
        super().__init__()
        self.residual = nn.Sequential(Even(inside), nn.SiLU(), nn.Conv2d(inside, outside, 3, padding=1),
                                      Even(outside), nn.SiLU(), nn.Identity(), nn.Conv2d(outside, outside, 3, padding=1))
        self.shortcut = nn.Conv2d(inside, outside, 1) if inside != outside else nn.Identity()

    def forward(self, x):
        return in_strips(lambda part: self.residual(part) + self.shortcut(part), x, 2)


class Look(nn.Module):
    """Each spot looks at all the others."""

    def __init__(self, width: int):
        super().__init__()
        self.norm, self.to_qkv, self.proj = Even(width), nn.Conv2d(width, 3 * width, 1), nn.Conv2d(width, width, 1)

    def forward(self, x):
        q, k, v = (part.flatten(2).transpose(1, 2)[:, None] for part in self.to_qkv(self.norm(x)).chunk(3, dim=1))
        return x + self.proj(F.scaled_dot_product_attention(q, k, v)[:, 0].transpose(1, 2).reshape(x.shape))


class Larger(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.resample = nn.Sequential(nn.Upsample(scale_factor=2.0, mode="nearest-exact"), nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x):
        return in_strips(self.resample, x, 1, 2)


class Up(nn.Module):
    """Three layers, and twice the rows and columns if ``larger``. What came in is then added, its channels dealt out to the
    four spots that each becomes. The network was made for films: with ``time`` they are dealt to two frames, the second counts."""

    def __init__(self, inside: int, outside: int, larger: bool, time: bool):
        super().__init__()
        layers = [Residual(inside if i == 0 else outside, outside) for i in range(3)]
        self.upsamples = nn.Sequential(*layers, *([Larger(outside)] if larger else []))
        frames = 2 if time else 1
        self.dealt = [((channel * frames + frames - 1) * 4 + spot) * inside // (outside * frames * 4)
                      for channel in range(outside) for spot in range(4)] if larger else None

    def forward(self, x):
        made = self.upsamples(x)
        return made if self.dealt is None else made.add_(in_strips(lambda part: F.pixel_shuffle(part[:, self.dealt], 2), x, 0, 2))


class Down(nn.Module):
    """Two layers, and half the rows and columns if ``smaller``. What came in is then added, each four spots as their mean. With
    ``time`` the network counts on two frames, of which the first is empty here: it takes every other channel."""

    def __init__(self, inside: int, outside: int, smaller: bool, time: bool):
        super().__init__()
        self.downsamples = nn.Sequential(Residual(inside, outside), Residual(outside, outside))
        self.smaller, self.time = smaller, time
        if smaller:
            self.downsamples.append(nn.ModuleDict({"resample": nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(outside, outside, 3, stride=2))}))

    def forward(self, x):
        made = self.downsamples[1](self.downsamples[0](x))
        if self.smaller:
            made, x = self.downsamples[2]["resample"](made), F.avg_pool2d(x, 2)
        (made[:, 1::2] if self.time else made).add_(x)
        return made


class Half(nn.Module):
    # From what the drawing network sees to what the file holds: times the spread, plus the mean, for each channel.
    MEAN = (0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
            2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
            -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
            -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304)
    SPREAD = (3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910, 3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
              3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489, 3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
              3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
              3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959, 3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161)

    def load_safetensors(self, path: str) -> None:
        """The file has a place for time everywhere, of length 1."""
        from safetensors import safe_open

        with safe_open(path, "pt") as file:
            self.load_state_dict({name: file.get_tensor(name).reshape(wanted.shape) for name, wanted in self.state_dict().items()}, strict=True, assign=True)

    def _evened_by(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The mean and the spread of each channel."""
        return tuple(x.new_tensor(v).view(1, -1, 1, 1) for v in (self.MEAN, self.SPREAD))


class Encoder(Half):
    def __init__(self, width: int = 96):
        super().__init__()
        channels, most = 2 * len(self.MEAN), 8 * width
        self.conv1 = nn.Conv2d(channels, channels, 1)
        sizes = [width, width, 2 * width, 4 * width, most, most]
        self.encoder = nn.ModuleDict({
            "conv1": nn.Conv2d(4, width, 3, padding=1),
            "downsamples": nn.Sequential(*(Down(a, b, smaller=i < 4, time=0 < i < 4) for i, (a, b) in enumerate(zip(sizes, sizes[1:])))),
            "middle": nn.Sequential(Residual(most, most), Look(most), Residual(most, most)),
            "head": nn.Sequential(Even(most), nn.SiLU(), nn.Conv2d(most, channels, 3, padding=1))})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """1 x 3 x 16 rows x 16 columns, from -1 to 1 -> 1 x 64 x rows x columns. The fourth channel says that it is solid."""
        x = F.pad(x, (0, 0, 0, 0, 0, 1), value=1.0).to(self.conv1.weight.dtype)
        for part in self.encoder.values():
            x = part(x)
        x = self.conv1(x).chunk(2, dim=1)[0].float()  # the other half says how sure it is
        mean, spread = self._evened_by(x)
        return (x - mean) / spread


class Decoder(Half):
    def __init__(self, width: int = 144):
        super().__init__()
        channels, most = len(self.MEAN), 8 * width
        self.conv2 = nn.Conv2d(channels, channels, 1)
        sizes = [most, most, most, 4 * width, 2 * width, width]
        self.decoder = nn.ModuleDict({
            "conv1": nn.Conv2d(channels, most, 3, padding=1), "middle": nn.Sequential(Residual(most, most), Look(most), Residual(most, most)),
            "upsamples": nn.Sequential(*(Up(a, b, larger=i < 4, time=i < 3) for i, (a, b) in enumerate(zip(sizes, sizes[1:])))),
            "head": nn.Sequential(Even(width), nn.SiLU(), nn.Conv2d(width, 4, 3, padding=1))})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """1 x 64 x rows x columns -> 1 x 3 x 16 rows x 16 columns, from -1 to 1. The network also makes a fourth channel, how solid
        the picture is; it is noise around solid."""
        mean, spread = self._evened_by(x)
        x = self.conv2((x * spread + mean).to(self.conv2.weight.dtype))
        for name in ("conv1", "middle", "upsamples"):
            x = self.decoder[name](x)
        return in_strips(self.decoder["head"], x, 1)[:, :3]
