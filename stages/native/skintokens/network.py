"""The networks of SkinTokens: two that look at the mesh, the one that writes, and the one that turns its numbers into weights."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from native.skintokens import tokens

WIDTH, LAYERS, HEADS, GROUPS, EACH = 896, 28, 16, 8, 128  # the writer
POINT = 54  # numbers for a point: its place, 8 frequencies of it both ways, its normal
WIDEST = 512 << 20  # bytes of the widest layer while the weights are made
ORDER = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """All are rows x heads x tokens x numbers. Small ones go the way PyTorch chooses. The ways round differently."""
    alike = {"attn_mask": mask, "enable_gqa": q.shape[1] != k.shape[1]}
    if q.numel() < 1 << 17 or q.device.type != "cuda":
        return F.scaled_dot_product_attention(q, k, v, **alike)
    with sdpa_kernel(ORDER, set_priority=True):
        return F.scaled_dot_product_attention(q, k, v, **alike)


def waves(x: torch.Tensor) -> torch.Tensor:
    turns = (x[..., None] * 2.0 ** torch.arange(8, device=x.device)).flatten(-2)
    return torch.cat((x, turns.sin(), turns.cos()), dim=-1)


def shifted_waves(x: torch.Tensor) -> torch.Tensor:
    """The same with a second wave in each, as the skin's network has it. It learnt with these numbers rounded to bfloat16."""
    i = torch.arange(1, 9, dtype=torch.float32)
    often = (2.0 ** torch.arange(8, dtype=torch.float32) * torch.pi).bfloat16().float().to(x.device)
    phase = ((8 ** (1.0 - i / 8) + i / 8) * torch.pi * 2).bfloat16().float().to(x.device)
    turns = (x[..., None] * often).flatten(-2)
    more = (x[..., None] * (torch.pi * 0.5) + phase).flatten(-2)
    return torch.cat((x, turns.sin() + more.sin(), turns.cos() + more.cos()), dim=-1)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, cross: bool):
        super().__init__()
        self.heads = heads
        if cross:
            self.to_q, self.to_kv = nn.Linear(width, width, bias=False), nn.Linear(width, width * 2, bias=False)
        else:
            self.to_qkv = nn.Linear(width, width * 3, bias=False)
        self.to_out = nn.Linear(width, width)

    def forward(self, x, seen=None):
        q, k, v = self.to_qkv(x).chunk(3, dim=-1) if seen is None else (self.to_q(x), *self.to_kv(seen).chunk(2, dim=-1))
        q, k, v = (y.unflatten(-1, (self.heads, -1)).transpose(1, 2) for y in (q, k, v))
        return self.to_out(attention(q, k, v).transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, width: int, heads: int, cross: bool = False):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.norm_context = nn.LayerNorm(width) if cross else None
        self.attn = Attention(width, heads, cross)
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))

    def forward(self, x, seen=None):
        x = x + self.attn(self.norm1(x), None if seen is None else self.norm_context(seen))
        return x + self.mlp(self.norm2(x))


class Looker(nn.Module):
    """Some of the points look at all of them, and then at each other."""

    def __init__(self, width: int, heads: int, depth: int):
        super().__init__()
        self.proj_in = nn.Linear(POINT, width)
        self.cross = Block(width, heads, cross=True)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm_out = nn.LayerNorm(width)

    def forward(self, points, chosen):
        points = self.proj_in(points)
        x = self.cross(points[:, chosen], points)
        for block in self.blocks:
            x = block(x)
        return self.norm_out(x)


class Skin(nn.Module):
    """From a bone's four numbers and what was seen of the shape to the bone's weight at any point."""

    def __init__(self):
        super().__init__()
        self.cond_encoder, self.cond_quant = Looker(768, 12, 2), nn.Linear(768, 512)
        self.fsq_out, self.post_quant = nn.Linear(5, 512), nn.Linear(512, 768)
        self.blocks = nn.ModuleList(Block(768, 12) for _ in range(10))
        self.cross = Block(768, 12, cross=True)
        self.proj_query, self.norm_out, self.proj_out = nn.Linear(POINT, 768), nn.LayerNorm(768), nn.Linear(768, 1)

    def forward(self, numbers, shape, points, wanted):
        """``numbers`` bones x 4, ``shape`` from Networks.look, ``wanted`` for each bone the points to work out. Points x bones, 0 elsewhere."""
        digits = numbers[..., None] // 8 ** torch.arange(5, device=numbers.device) % 8
        x = self.fsq_out(((digits - 4) / 4).to(shape.dtype))
        x = self.post_quant(torch.cat([x, shape.expand(len(x), -1, -1)], dim=1))
        for block in self.blocks:
            x = block(x)
        out = torch.zeros((points.shape[1], len(x)), device=points.device)
        for bone, these in enumerate(wanted):
            for some in these.split(WIDEST // (4 * x.shape[-1] * x.element_size())) if len(these) else ():
                seen = self.cross(self.proj_query(points[:, some]), x[bone:bone + 1])
                out[some, bone] = self.proj_out(self.norm_out(seen))[0, :, 0].float().sigmoid()
        return out


def turning(length: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """The cosine and sine that mark each place in the row, from numbers rounded to bfloat16 as the writer learnt with."""
    often = (1.0 / (1e6 ** (torch.arange(0, EACH, 2, device=device).float() / EACH))).bfloat16().float()
    angles = torch.arange(length, device=device).float()[:, None] * often
    return angles.cos(), angles.sin()


def turned(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((torch.addcmul(-b * sin, a, cos), torch.addcmul(b * cos, a, sin)), dim=-1).to(x.dtype)  # rounded once, as ComfyUI does


def looked_up(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Attention for one number of each row. The two heads that share a group go as two numbers."""
    return F.scaled_dot_product_attention(q.reshape(len(q), GROUPS, HEADS // GROUPS, EACH), k, v, attn_mask=mask)


class WriterAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.o_proj = nn.Linear(WIDTH, HEADS * EACH, bias=False), nn.Linear(HEADS * EACH, WIDTH, bias=False)
        self.k_proj, self.v_proj = nn.Linear(WIDTH, GROUPS * EACH, bias=False), nn.Linear(WIDTH, GROUPS * EACH, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(EACH, eps=1e-6), nn.RMSNorm(EACH, eps=1e-6)

    def forward(self, x, place, memory, at, mask):
        q, k, v = (y.unflatten(-1, (-1, EACH)).transpose(1, 2) for y in (self.q_proj(x), self.k_proj(x), self.v_proj(x)))
        q, k = turned(self.q_norm(q), *place), turned(self.k_norm(k), *place)
        for kept, new in zip(memory, (k, v)):
            kept.index_copy_(2, at, new)
        if x.shape[1] > 1:
            return self.o_proj(attention(q, k, v, mask).transpose(1, 2).flatten(2))
        return self.o_proj(looked_up(q, *memory, mask).flatten(1)[:, None])


class WriterMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(WIDTH, 3072, bias=False), nn.Linear(WIDTH, 3072, bias=False)
        self.down_proj = nn.Linear(3072, WIDTH, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class WriterLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn, self.mlp = WriterAttention(), WriterMLP()
        self.input_layernorm, self.post_attention_layernorm = nn.RMSNorm(WIDTH, eps=1e-6), nn.RMSNorm(WIDTH, eps=1e-6)

    def forward(self, x, *more):
        x = x + self.self_attn(self.input_layernorm(x), *more)
        return x + self.mlp(self.post_attention_layernorm(x))


class Writer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(tokens.VOCABULARY, WIDTH)
        self.layers = nn.ModuleList(WriterLayer() for _ in range(LAYERS))
        self.norm = nn.RMSNorm(WIDTH, eps=1e-6)

    def forward(self, x, place, memory, at):
        """How likely each number is to come next. ``place`` is the turning at the places of x, ``memory`` what was read so far, 2 x
        layers x rows x groups x places x numbers, and ``at`` where x belongs in it: all of a beginning, or one number for each row."""
        if len(at) > 1:
            mask = x.new_full((len(at), len(at)), torch.finfo(x.dtype).min / 4).triu_(1)[None, None]
        else:
            mask = (torch.arange(memory.shape[4], device=x.device) <= at)[None, None, None]
        for i, layer in enumerate(self.layers):
            x = layer(x, place, memory[:, i], at, mask)
        return F.linear(self.norm(x)[:, -1], self.embed_tokens.weight).float()


class Networks(nn.Module):
    def __init__(self):
        super().__init__()
        self.mesh_encoder, self.mesh_proj = Looker(512, 8, 8), nn.Linear(512, WIDTH)
        self.mesh_norm = nn.RMSNorm(WIDTH, eps=torch.finfo(torch.float32).eps)
        self.llm = nn.ModuleDict({"model": Writer()})
        self.vae = Skin()

    def look(self, points, normals, for_writer, for_skin):
        """What the writer reads first, and what the skin's network needs, from points on the surface and which of them to ask."""
        dtype = self.mesh_proj.weight.dtype
        first = self.mesh_encoder(torch.cat([waves(points), normals], dim=-1).to(dtype), for_writer)
        shape = self.vae.cond_encoder(torch.cat([shifted_waves(points), normals], dim=-1).to(dtype), for_skin)
        return self.mesh_norm(self.mesh_proj(first)), self.vae.cond_quant(shape)

    def weights(self, numbers, shape, points, normals, wanted):
        return self.vae(numbers, shape, torch.cat([shifted_waves(points), normals], dim=-1).to(shape.dtype), wanted)
