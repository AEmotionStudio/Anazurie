"""The networks of FLUX.2 klein: the reader of the words, the one that draws, and the two halves of the VAE, which make
numbers of a picture and a picture of numbers. The drawing network is made as large as the file at hand: 4B or 9B.

Written after ComfyUI v0.48.2 (comfy/ldm/flux, comfy/ldm/modules/diffusionmodules/model.py, comfy/text_encoders/flux.py
and llama.py, GPL-3.0). The drawing network and the VAE there are from Black Forest Labs
(https://github.com/black-forest-labs/flux2, Apache-2.0). The reader, Qwen3 4B, is from transformers (Apache-2.0): Copyright 2018- The Hugging Face team, and Copyright 2025 The Qwen team, Alibaba Group and the
HuggingFace Inc. team, all rights reserved. The text of the Apache licence is in flux2.LICENSE beside this file.
Changed here:
- only what klein uses is left, on PyTorch alone, under the names the parts have in the files;
- the reader ends after layer 27, the last whose thoughts are taken;
- packed matrices are unpacked when they are used (packed.py);
- the VAE can work in strips, which takes less memory.
"""

from __future__ import annotations

import math
import re
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from native import kernels

SMALLEST = torch.finfo(torch.float32).eps  # keeps a norm from dividing by nothing; what PyTorch takes when it is not told
HEAD = 128  # numbers for each head; the wider the network, the more heads
AXES, THETA = (32, 32, 32, 32), 2000  # each of the four numbers of a place turns 32 of the 128 numbers of a head
APART = 10  # how far each picture that is drawn after lies from the one before, along the first of the four
READ, READ_AT = 2560, (9, 18, 27)  # the reader's width, and after how many layers its thoughts are taken

MANY = 12288  # tokens from which on looking at a share of them is quicker than at all; ComfyUI's limit too
STRIP = 1024 * 128  # pixels that the VAE works on at a time


def linear(inside: int, outside: int) -> nn.Linear:
    return nn.Linear(inside, outside, bias=False)


# --- The reader: Qwen3 4B, without the layers that come after the last thought taken. Qwen-Image has a larger one ------


def _turned(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class ReaderAttention(nn.Module):
    def __init__(self, width: int, heads: int = 32, groups: int = 8, each: int = 128):
        super().__init__()
        self.each = each
        self.q_proj, self.o_proj = linear(width, heads * each), linear(heads * each, width)
        self.k_proj, self.v_proj = linear(width, groups * each), linear(width, groups * each)
        self.q_norm, self.k_norm = nn.RMSNorm(each, eps=1e-6), nn.RMSNorm(each, eps=1e-6)
        self.repeat = heads // groups

    def forward(self, x, cos, sin, mask):
        def split(y):
            return y.unflatten(-1, (-1, self.each))

        q, k, v = self.q_norm(split(self.q_proj(x))), self.k_norm(split(self.k_proj(x))), split(self.v_proj(x))
        q, k, v = (y.transpose(1, 2) for y in (q, k, v))
        q, k = _turned(q, cos, sin), _turned(k, cos, sin)
        k, v = (y.repeat_interleave(self.repeat, dim=1) for y in (k, v))
        return self.o_proj(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).flatten(2))


class ReaderMLP(nn.Module):
    def __init__(self, width: int, inner: int):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = linear(width, inner), linear(width, inner), linear(inner, width)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ReaderLayer(nn.Module):
    def __init__(self, width: int, inner: int):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = nn.RMSNorm(width, eps=1e-6), nn.RMSNorm(width, eps=1e-6)
        self.self_attn, self.mlp = ReaderAttention(width), ReaderMLP(width, inner)

    def forward(self, x, cos, sin, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


def reader_places(where: torch.Tensor, theta: float, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """How far the numbers of a head turn for the words at these places, as cosines and sines. A word has one place (words x 1),
    or one for each of the 64 speeds (words x 64)."""
    speed = 1.0 / theta ** (torch.arange(0, 128, 2, device=like.device).float() / 128)
    turn = (where.float() * speed).repeat(1, 2)
    return turn.cos().to(like.dtype), turn.sin().to(like.dtype)


class Reader(nn.Module):
    def __init__(self, words: int = 151936):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(words, READ)
        self.model.layers = nn.ModuleList(ReaderLayer(READ, 9728) for _ in range(READ_AT[-1]))

    def forward(self, tokens: torch.Tensor, real: int) -> torch.Tensor:
        """``tokens`` is one row of numbers, of which the first ``real`` are text and the rest fill it up."""
        length = tokens.shape[1]
        x = self.model.embed_tokens(tokens)
        turn = reader_places(torch.arange(length, device=x.device)[:, None], 1e6, x)
        mask = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
        mask[:, real:] = False
        thoughts = []
        for i, layer in enumerate(self.model.layers, 1):
            x = layer(x, *turn, mask)
            if i in READ_AT:
                thoughts.append(x)
        return torch.cat(thoughts, dim=-1)


# --- The one that draws ----------------------------------------------------------------------------------------------


class Scaled(nn.Module):
    """RMSNorm whose numbers are called ``scale``."""

    def __init__(self, size: int):
        super().__init__()
        self.scale = nn.Parameter(torch.empty(size))

    def forward(self, x):
        return F.rms_norm(x, self.scale.shape, self.scale, SMALLEST)


class QKNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_norm, self.key_norm = Scaled(HEAD), Scaled(HEAD)


class Gate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=-1)
        return F.silu(a) * b


class Modulation(nn.Module):
    def __init__(self, width: int, times: int):
        super().__init__()
        self.times, self.lin = times, linear(width, times * 3 * width)

    def forward(self, vec):
        return self.lin(F.silu(vec))[:, None].chunk(self.times * 3, dim=-1)


def moved(x, shift, scale):
    return F.layer_norm(x, x.shape[-1:], eps=1e-6) * (1 + scale) + shift


def places(ids: torch.Tensor, theta: float = THETA, axes: tuple[int, ...] = AXES) -> torch.Tensor:
    """How far the numbers of a head turn for tokens at these places (tokens x axes), as cosines and sines."""
    speeds = [1.0 / theta ** torch.linspace(0, (n - 2) / n, n // 2, dtype=torch.float64, device=ids.device) for n in axes]
    turn = torch.cat([along.double()[:, None] * speed for along, speed in zip(ids.unbind(1), speeds)], dim=1)
    return torch.stack([turn.cos(), turn.sin()]).float()


def rope(x, pe):
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))  # to turn a pair is one product of complex numbers
    return torch.view_as_real(pairs * torch.complex(*pe)).flatten(-2).type_as(x)


def qkv_of(x, norm: QKNorm):
    q, k, v = x.unflatten(-1, (3, -1, HEAD)).permute(2, 0, 3, 1, 4)
    return norm.query_norm(q), norm.key_norm(k), v


class Block(nn.Module):
    """What the two kinds of blocks share. With many tokens the widest numbers, up to nine times those of a token, are made
    ``rows`` tokens at a time."""

    rows = share = None  # see for_long()

    def each(self, work, x):
        """``work`` done on every token, a few at a time."""
        return work(x) if self.rows is None else torch.cat([work(part) for part in x.split(self.rows, dim=1)], dim=1)

    def turned_qkv(self, x, norm: QKNorm, pe):
        """What each token looks with, is looked at by and gives, the first two turned to its place."""
        rows = self.rows or x.shape[1]
        made = []
        for part, turn in zip(x.split(rows, dim=1), pe.split(rows, dim=1)):
            q, k, v = qkv_of(part, norm)
            made.append((rope(q, turn), rope(k, turn), v))
        return made[0] if len(made) == 1 else tuple(torch.cat(parts, dim=2) for parts in zip(*made))

    def seen(self, q, k, v):
        if self.share and q.shape[2] >= MANY and kernels.ready(q.device):
            return kernels.picked_attention(q, k, v, self.share).transpose(1, 2).flatten(2)
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


def for_long(network: Klein, rows: int, share: float | None = None) -> Klein:
    """Has the network spare memory where it draws with many tokens. With a ``share``, and MANY tokens, it also spares time: a
    token looks closely only at that share of the others (kernels.picked_attention)."""
    for block in [*network.double_blocks, *network.single_blocks]:
        block.rows, block.share = rows, share
    return network


class StreamAttention(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.qkv, self.proj, self.norm = linear(width, width * 3), linear(width, width), QKNorm()


class DoubleBlock(Block):
    """Words and picture each have their own numbers here, and look at each other."""

    def __init__(self, width: int):
        super().__init__()
        self.img_attn, self.txt_attn = StreamAttention(width), StreamAttention(width)
        self.img_mlp, self.txt_mlp = (nn.Sequential(linear(width, width * 6), Gate(), linear(width * 3, width)) for _ in range(2))

    def forward(self, img, txt, img_mod, txt_mod, pe):
        turns = pe.split([txt.shape[1], img.shape[1]], dim=1)
        of_txt, of_img = (self.turned_qkv(self.each(lambda part: attn.qkv(moved(part, *mod[:2])), x), attn.norm, turn)
                          for x, mod, attn, turn in zip((txt, img), (txt_mod, img_mod), (self.txt_attn, self.img_attn), turns))
        seen = self.seen(*(torch.cat(pair, dim=2) for pair in zip(of_txt, of_img)))
        del of_txt, of_img
        seen_txt, seen_img = seen.split([txt.shape[1], img.shape[1]], dim=1)
        img = img + self.img_attn.proj(seen_img) * img_mod[2]
        img = img + self.each(lambda part: self.img_mlp(moved(part, *img_mod[3:5])), img) * img_mod[5]
        txt = txt + self.txt_attn.proj(seen_txt) * txt_mod[2]
        txt = txt + self.txt_mlp(moved(txt, *txt_mod[3:5])) * txt_mod[5]
        return img, txt


class SingleBlock(Block):
    def __init__(self, width: int):
        super().__init__()
        self.width = width
        self.linear1, self.linear2, self.norm, self.act = linear(width, width * 9), linear(width * 4, width), QKNorm(), Gate()

    def forward(self, x, mod, pe):
        inner = []

        def first(part):
            qkv, wide = self.linear1(moved(part, *mod[:2])).split([self.width * 3, self.width * 6], dim=-1)
            inner.append(self.act(wide))
            return qkv.clone() if self.rows else qkv  # a copy lets go of the rest

        seen = self.seen(*self.turned_qkv(self.each(first, x), self.norm, pe))
        return x + torch.cat([self.linear2(torch.cat([part, inner.pop(0)], dim=-1)) for part in seen.split(self.rows or seen.shape[1], dim=1)], dim=1) * mod[2]


class LastLayer(nn.Module):
    def __init__(self, width: int, channels: int):
        super().__init__()
        self.linear, self.adaLN_modulation = linear(width, channels), nn.Sequential(nn.SiLU(), linear(width, 2 * width))

    def forward(self, x, vec):
        return self.linear(moved(x, *self.adaLN_modulation(vec)[:, None].chunk(2, dim=-1)))


def level_waves(level: float, device) -> torch.Tensor:
    """How much noise there is, as 256 numbers: waves of 128 lengths."""
    speed = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32, device=device) / 128)
    turn = 1000.0 * level * speed
    return torch.cat([turn.cos(), turn.sin()])[None]


class TimeIn(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.in_layer, self.out_layer = linear(256, width), linear(width, width)

    def forward(self, level: float, like: torch.Tensor):
        return self.out_layer(F.silu(self.in_layer(level_waves(level, like.device).to(like.dtype))))


def sizes(path) -> dict[str, int]:
    """How large the drawing network in a file is, as what ``Klein`` takes."""
    from safetensors import safe_open

    with safe_open(str(path), "pt") as file:
        width, channels = file.get_slice("img_in.weight").get_shape()
        blocks = {tuple(name.split(".")[:2]) for name in file.keys()}
        return {"channels": channels, "width": width, "text": file.get_slice("txt_in.weight").get_shape()[1],
                "doubles": sum(kind == "double_blocks" for kind, _ in blocks), "singles": sum(kind == "single_blocks" for kind, _ in blocks)}


def picture_places(rows: int, columns: int, device, order: int = 0, down: int = 0, right: int = 0) -> torch.Tensor:
    """The places of a picture's tokens, row by row. ``order`` counts the pictures; the one being drawn is 0."""
    along = [torch.tensor([APART * order], device=device), torch.arange(rows, device=device) + down,
             torch.arange(columns, device=device) + right, torch.zeros(1, dtype=torch.long, device=device)]
    return torch.cartesian_prod(*along)


def tokens_of(picture: torch.Tensor) -> torch.Tensor:
    """1 x channels x rows x columns -> 1 x (rows x columns) x channels."""
    return picture.flatten(2).transpose(1, 2)


class Klein(nn.Module):
    """The sizes are those of 4B; ``sizes`` reads another file's."""

    def __init__(self, channels: int = 128, doubles: int = 5, singles: int = 20, width: int = 3072, text: int = READ * len(READ_AT)):
        super().__init__()
        self.img_in, self.txt_in, self.time_in = linear(channels, width), linear(text, width), TimeIn(width)
        self.double_stream_modulation_img, self.double_stream_modulation_txt = Modulation(width, 2), Modulation(width, 2)
        self.single_stream_modulation = Modulation(width, 1)
        self.double_blocks = nn.ModuleList(DoubleBlock(width) for _ in range(doubles))
        self.single_blocks = nn.ModuleList(SingleBlock(width) for _ in range(singles))
        self.final_layer = LastLayer(width, channels)

    def forward(self, pictures: list[torch.Tensor], text: torch.Tensor, level: float) -> torch.Tensor:
        """Which way the first of ``pictures`` (1 x 128 x rows x columns) goes from noise; the others are what it is drawn
        after. ``level`` is how much of it is noise, from 1 to 0."""
        first = pictures[0]
        where = torch.cat([picture_places(*picture.shape[2:], text.device, order) for order, picture in enumerate(pictures)])
        way = self.tokens(torch.cat([tokens_of(picture) for picture in pictures], dim=1), where, text, level, first.shape[2] * first.shape[3])
        return way.transpose(1, 2).reshape(first.shape).float()

    def tokens(self, seen: torch.Tensor, where: torch.Tensor, text: torch.Tensor, level: float, drawn: int) -> torch.Tensor:
        """The same for tokens (1 x tokens x channels) that lie at any places (tokens x 4). The first ``drawn`` are what is
        drawn."""
        dtype, device = self.img_in.weight.dtype, text.device
        words = torch.cartesian_prod(*(torch.arange(n, device=device) for n in (1, 1, 1, text.shape[1])))
        pe = places(torch.cat([words, where]))
        img = self.img_in(seen.to(dtype))
        txt, vec = self.txt_in(text.to(dtype)), self.time_in(level, img)
        img_mod, txt_mod = self.double_stream_modulation_img(vec), self.double_stream_modulation_txt(vec)
        for block in self.double_blocks:
            img, txt = block(img, txt, img_mod, txt_mod, pe)
        x, mod, before = torch.cat([txt, img], dim=1), self.single_stream_modulation(vec), txt.shape[1]
        for block in self.single_blocks:
            x = block(x, mod, pe)
        return self.final_layer(x[:, before:before + drawn], vec)


# --- The VAE: numbers of a picture, and a picture of numbers. Its parts have the names that diffusers gives them ------


class Residual(nn.Module):
    def __init__(self, inside: int, outside: int):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(32, inside, eps=1e-6), nn.Conv2d(inside, outside, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(32, outside, eps=1e-6), nn.Conv2d(outside, outside, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(inside, outside, 1) if inside != outside else None

    def forward(self, x):
        made = self.conv1(F.silu(self.norm1(x), inplace=True))
        made = self.conv2(F.silu(self.norm2(made), inplace=True))
        return made + (x if self.conv_shortcut is None else self.conv_shortcut(x))


class Look(nn.Module):
    """Each spot looks at all the others."""

    def __init__(self, width: int):
        super().__init__()
        self.group_norm = nn.GroupNorm(32, width, eps=1e-6)
        self.to_q, self.to_k, self.to_v = (nn.Linear(width, width) for _ in range(3))
        self.to_out = nn.ModuleList([nn.Linear(width, width)])

    def forward(self, x):
        spots = self.group_norm(x).flatten(2).transpose(1, 2)
        seen = F.scaled_dot_product_attention(*(part(spots)[:, None] for part in (self.to_q, self.to_k, self.to_v)))[:, 0]
        return x + self.to_out[0](seen).transpose(1, 2).reshape(x.shape)


class Middle(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.resnets = nn.ModuleList(Residual(width, width) for _ in range(2))
        self.attentions = nn.ModuleList([Look(width)])

    def forward(self, x):
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Down(nn.Module):
    def __init__(self, inside: int, outside: int, smaller: bool):
        super().__init__()
        self.resnets = nn.ModuleList(Residual(inside if i == 0 else outside, outside) for i in range(2))
        self.downsamplers = nn.ModuleList()
        if smaller:
            self.downsamplers.append(nn.Module())
            self.downsamplers[0].conv = nn.Conv2d(outside, outside, 3, stride=2)

    def forward(self, x):
        for block in self.resnets:
            x = block(x)
        for down in self.downsamplers:
            x = down.conv(F.pad(x, (0, 1, 0, 1)))
        return x


class Up(nn.Module):
    def __init__(self, inside: int, outside: int, larger: bool):
        super().__init__()
        self.resnets = nn.ModuleList(Residual(inside if i == 0 else outside, outside) for i in range(3))
        self.upsamplers = nn.ModuleList()
        if larger:
            self.upsamplers.append(nn.Module())
            self.upsamplers[0].conv = nn.Conv2d(outside, outside, 3, 1, 1)

    def forward(self, x):
        for block in self.resnets:
            x = block(x)
        for up in self.upsamplers:
            x = up.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))
        return x


def in_strips(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """A 3 x 3 convolution a few rows at a time, with the row next to them on both sides: the same result, but the card
    needs no room to work on the whole picture at once."""
    rows, each = x.shape[2], max(1, STRIP // x.shape[3])
    if rows <= each:
        return F.conv2d(x, conv.weight, conv.bias, padding=1)
    out = x.new_empty(x.shape[0], conv.out_channels, rows, x.shape[3])
    for a in range(0, rows, each):
        b = min(rows, a + each)
        strip = F.pad(x[:, :, max(0, a - 1):b + 1], (0, 0, int(a == 0), int(b == rows)))
        out[:, :, a:b] = F.conv2d(strip, conv.weight, conv.bias, padding=(0, 1))
    return out


def sparing(network: nn.Module) -> nn.Module:
    """The network with every convolution that keeps the size of the picture done in strips."""
    for part in network.modules():
        if isinstance(part, nn.Conv2d) and (part.kernel_size, part.stride, part.padding) == ((3, 3), (1, 1), (1, 1)):
            part.forward = partial(in_strips, part)
    return network


def diffusers_name(name: str, value: torch.Tensor) -> tuple[str, torch.Tensor]:
    """The name and shape that a number of the VAE has in diffusers' files, when it comes from Black Forest Labs' or ComfyUI's."""
    if m := re.match(r"(encoder|decoder)\.(down|up)\.(\d+)\.(block|downsample|upsample)\.(.+)", name):
        half, way, level, part, rest = m.groups()
        block = f"{half}.{way}_blocks.{3 - int(level) if way == 'up' else level}"  # theirs counts the way up from the end
        return f"{block}.resnets.{rest.replace('nin_shortcut', 'conv_shortcut')}" if part == "block" else f"{block}.{part}rs.0.{rest}", value
    if m := re.match(r"(encoder|decoder)\.mid\.block_([12])\.(.+)", name):
        return f"{m[1]}.mid_block.resnets.{int(m[2]) - 1}.{m[3]}", value
    if m := re.match(r"(encoder|decoder)\.mid\.attn_1\.(norm|q|k|v|proj_out)\.(weight|bias)", name):
        part = {"norm": "group_norm", "q": "to_q", "k": "to_k", "v": "to_v", "proj_out": "to_out.0"}[m[2]]
        return f"{m[1]}.mid_block.attentions.0.{part}.{m[3]}", value.flatten(1) if value.dim() == 4 else value
    name = re.sub(r"^(encoder|decoder)\.norm_out\.", r"\1.conv_norm_out.", name)
    return re.sub(r"^(?:encoder|decoder)\.((?:post_)?quant_conv\.)", r"\1", name), value


class Half(nn.Module):
    """What the two halves share: how they are read from a file, and what the numbers are evened out by."""

    LEFT_OUT = ""  # the names of the other half

    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(128, eps=1e-4, affine=False)

    def load_safetensors(self, path: str) -> None:
        from safetensors import safe_open

        with safe_open(path, "pt") as file:
            named = dict(diffusers_name(name, file.get_tensor(name)) for name in file.keys() if not re.match(self.LEFT_OUT, name))
        self.load_state_dict(named, strict=True, assign=True)

    def _evened_by(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The mean and the spread of each channel."""
        return tuple(v.view(1, -1, 1, 1).to(x) for v in (self.bn.running_mean, torch.sqrt(self.bn.running_var + self.bn.eps)))


class Encoder(Half):
    LEFT_OUT = r"decoder\.|post_quant_conv\."

    def __init__(self):
        super().__init__()
        self.quant_conv = nn.Conv2d(64, 64, 1)
        self.encoder = nn.Module()
        self.encoder.conv_in = nn.Conv2d(3, 128, 3, padding=1)
        self.encoder.down_blocks = nn.ModuleList([Down(128, 128, True), Down(128, 256, True), Down(256, 512, True), Down(512, 512, False)])
        self.encoder.mid_block = Middle(512)
        self.encoder.conv_norm_out, self.encoder.conv_out = nn.GroupNorm(32, 512, eps=1e-6), nn.Conv2d(512, 64, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """1 x 3 x 16 rows x 16 columns, from -1 to 1 -> 1 x 128 x rows x columns."""
        net = self.encoder
        x = net.conv_in(x.to(self.quant_conv.weight.dtype))
        for block in net.down_blocks:
            x = block(x)
        x = self.quant_conv(net.conv_out(F.silu(net.conv_norm_out(net.mid_block(x)))))
        x = F.pixel_unshuffle(x.chunk(2, dim=1)[0].float(), 2)  # the other half says how sure it is
        mean, spread = self._evened_by(x)
        return (x - mean) / spread


class Decoder(Half):
    LEFT_OUT = r"encoder\.|quant_conv\."

    def __init__(self):
        super().__init__()
        self.post_quant_conv = nn.Conv2d(32, 32, 1)
        self.decoder = nn.Module()
        self.decoder.conv_in = nn.Conv2d(32, 512, 3, padding=1)
        self.decoder.mid_block = Middle(512)
        self.decoder.up_blocks = nn.ModuleList([Up(512, 512, True), Up(512, 512, True), Up(512, 256, True), Up(256, 128, False)])
        self.decoder.conv_norm_out, self.decoder.conv_out = nn.GroupNorm(32, 128, eps=1e-6), nn.Conv2d(128, 3, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """1 x 128 x rows x columns -> 1 x 3 x 16 rows x 16 columns, from -1 to 1."""
        mean, spread = self._evened_by(x)
        x = F.pixel_shuffle(x * spread + mean, 2)
        net = self.decoder
        x = net.mid_block(net.conv_in(self.post_quant_conv(x.to(self.post_quant_conv.weight.dtype))))
        for block in net.up_blocks:
            x = block(x)
        return net.conv_out(F.silu(net.conv_norm_out(x)))
