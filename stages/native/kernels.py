"""Small programs of our own for the card, written in Triton: products of 8-bit whole numbers, and attention that skips what
hardly counts. Without Triton, or on a card that they do not suit, ``ready`` says no and PyTorch does the work.

Triton compiles a kernel when it is first used and keeps it on the disk (~/.triton/cache), so that costs time only once.
"""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F

TURN = 256  # numbers that are turned together, see packed.turned
WIDTHS = 128  # what the width of a matrix has to be a multiple of
# With 4 warps the products ran about 6 times slower on an RTX 4070 (Triton 3.8).
TILE = {"TILE": 128, "TOGETHER": 8, "num_warps": 8, "num_stages": 4}
BLOCK = 64  # tokens that are picked or left out together
SINGLES = 256  # tokens that are picked one by one
HEAD, HEADS = 128, 8  # numbers of a head, and heads worked on at a time


@functools.cache
def compiled() -> dict:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def turned(x, ROWS: tl.constexpr):
        """packed.turned for 256 numbers: four times, half the sum of each four neighbours less the opposite one of them."""
        for _ in tl.static_range(4):
            fours = tl.reshape(x, [ROWS, 64, 4])
            fours = tl.sum(fours, axis=2)[:, :, None] * 0.5 - tl.flip(fours, 2)
            x = tl.reshape(tl.permute(fours, (0, 2, 1)), [ROWS, 256])
        return x

    @triton.jit(do_not_specialize=["rows"])
    def rounded(source, codes, scales, rows, width, TURNED: tl.constexpr, STEP: tl.constexpr, ROWS: tl.constexpr):
        """Each row in 8 bits, its largest number as 127, rounded where ComfyUI's kernel rounds: a number is divided in bfloat16."""
        r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        inside = r < rows
        at = r[:, None].to(tl.int64) * width + tl.arange(0, STEP)[None, :]
        largest = tl.zeros([ROWS], dtype=tl.float32)
        for start in range(0, width, STEP):
            x = tl.load(source + at + start, mask=inside[:, None], other=0.0).to(tl.float32)
            if TURNED:
                x = turned(x, ROWS)
            largest = tl.maximum(largest, tl.max(tl.abs(x), axis=1))
        scale = tl.maximum(tl.math.div_rn(largest, 127.0), 1e-30)
        divisor = scale.to(tl.bfloat16).to(tl.float32)[:, None]
        for start in range(0, width, STEP):
            x = tl.load(source + at + start, mask=inside[:, None], other=0.0).to(tl.float32)
            if TURNED:
                x = turned(x, ROWS)
            x = tl.math.div_rn(x.to(tl.bfloat16).to(tl.float32), tl.broadcast_to(divisor, x.shape)).to(tl.bfloat16).to(tl.float32)
            tl.store(codes + at + start, tl.clamp(libdevice.rint(x), -128.0, 127.0).to(tl.int8), mask=inside[:, None])
        tl.store(scales + r, scale, mask=inside)

    @triton.jit(do_not_specialize=["rows"])
    def product(x, w, out, x_scale, w_scale, bias, rows, width, columns, BIAS: tl.constexpr, TILE: tl.constexpr, TOGETHER: tl.constexpr):
        """x [rows, width] times w [columns, width] transposed, scaled back, plus the bias. TOGETHER tiles below each other are
        worked on at the same time, so that a part of w that has come to the card's cache is used that often."""
        across, down = (columns + TILE - 1) // TILE, (rows + TILE - 1) // TILE
        program = tl.program_id(0)
        first = program // (TOGETHER * across) * TOGETHER
        high = tl.minimum(down - first, TOGETHER)
        program = program % (TOGETHER * across)
        r = (first + program % high) * TILE + tl.arange(0, TILE)
        c = program // high * TILE + tl.arange(0, TILE)
        inside = (r < rows)[:, None] & (c < columns)[None, :]
        r_in, c_in = r % rows, c % columns  # past the end: any row, thrown away below
        k = tl.arange(0, TILE)
        x_at = x + r_in[:, None].to(tl.int64) * width + k[None, :]
        w_at = w + c_in[None, :].to(tl.int64) * width + k[:, None]
        total = tl.zeros([TILE, TILE], dtype=tl.int32)
        for _ in range(0, width, TILE):
            total = tl.dot(tl.load(x_at), tl.load(w_at), total, out_dtype=tl.int32)
            x_at += TILE
            w_at += TILE
        y = total.to(tl.float32) * (tl.load(x_scale + r_in)[:, None] * tl.load(w_scale + c_in)[None, :])
        if BIAS:
            y += tl.load(bias + c_in)[None, :]
        tl.store(out + r[:, None].to(tl.int64) * columns + c[None, :], y.to(out.dtype.element_ty), mask=inside)

    @triton.jit(do_not_specialize=["tokens"])
    def best(means, k, scores, places, tokens, blocks, scale, k_row, k_head, BLOCK: tl.constexpr, HEAD: tl.constexpr, MEANS: tl.constexpr):
        """For the mean of each block of questions: which token of each block suits it best, and how well."""
        head = tl.program_id(1)
        m = tl.program_id(0) * MEANS + tl.arange(0, MEANS)
        n = tl.arange(0, HEAD)
        ours = tl.load(means + (head.to(tl.int64) * blocks + m)[:, None] * HEAD + n[None, :], mask=(m < blocks)[:, None], other=0.0)
        for block in range(0, blocks):
            s = block * BLOCK + tl.arange(0, BLOCK)
            keys = tl.load(k + s[None, :].to(tl.int64) * k_row + head * k_head + n[:, None], mask=(s < tokens)[None, :], other=0.0)
            fit = tl.where((s < tokens)[None, :], tl.dot(ours, keys, out_dtype=tl.float32) * scale, float("-inf"))
            highest, which = tl.max(fit, axis=1, return_indices=True)
            at = (head.to(tl.int64) * blocks + m) * blocks + block
            tl.store(scores + at, highest, mask=m < blocks)
            tl.store(places + at, block * BLOCK + which, mask=m < blocks)

    @triton.jit(do_not_specialize=["tokens", "many", "singles"])
    def attend(q, q_scale, k, k_scale, v, out, picks, single, single_weight, rest_top, rest_weight, rest_sum, tokens, many, singles, blocks, scale,
               v_row, v_head, BLOCK: tl.constexpr, HEAD: tl.constexpr):
        """One head of BLOCK tokens looks at the ``many`` tokens in the blocks picked for it, and at ``singles`` more, BLOCK at a time.
        A single token below 0 is none. q and k are in 8 bits. It starts from what the rest adds up to. In that sum the values of the single
        tokens are still counted, with ``single_weight``, and taken out here."""
        block, head = tl.program_id(0), tl.program_id(1)
        r = block * BLOCK + tl.arange(0, BLOCK)
        n = tl.arange(0, HEAD)
        inside = r < tokens
        mine = head.to(tl.int64) * blocks + block
        row = head.to(tl.int64) * tokens
        ours = tl.load(q + (row + r)[:, None] * HEAD + n[None, :], mask=inside[:, None], other=0)
        to_logit = tl.load(q_scale + row + r, mask=inside, other=0.0) * scale
        before = tl.load(rest_top + mine)
        top = tl.zeros([BLOCK], dtype=tl.float32) + before
        weight = tl.zeros([BLOCK], dtype=tl.float32) + tl.load(rest_weight + mine)
        total = tl.zeros([BLOCK, HEAD], dtype=tl.float32) + tl.load(rest_sum + mine * HEAD + n)[None, :]
        i = tl.arange(0, BLOCK)
        for step in range(0, many + singles, BLOCK):
            if step < many:
                s = tl.load(picks + (mine * many + step) // BLOCK) * BLOCK + i
                there = s < tokens
                counted = tl.zeros([BLOCK], dtype=tl.float32)
            else:
                at = mine * singles + step - many + i
                s = tl.load(single + at)
                there = s >= 0
                counted = tl.load(single_weight + at)
            keys = tl.load(k + (row + s)[None, :] * HEAD + n[:, None], mask=there[None, :], other=0)
            worth = tl.load(k_scale + row + s, mask=there, other=0.0)
            logit = tl.dot(ours, keys, out_dtype=tl.int32).to(tl.float32) * worth[None, :] * to_logit[:, None]
            logit = tl.where(there[None, :], logit, float("-inf"))
            highest = tl.maximum(top, tl.max(logit, axis=1))
            share = tl.math.exp2(logit - highest[:, None])
            keep = tl.math.exp2(top - highest)
            top = highest
            weight = weight * keep + tl.sum(share, axis=1)
            share = share - counted[None, :] * tl.math.exp2(before - highest)[:, None]
            values = tl.load(v + s[:, None].to(tl.int64) * v_row + head * v_head + n[None, :], mask=there[:, None], other=0.0)
            total = tl.dot(share.to(tl.bfloat16), values, total * keep[:, None], out_dtype=tl.float32)
        made = total / weight[:, None]
        tl.store(out + (row + r[:, None]) * HEAD + n[None, :], made.to(out.dtype.element_ty), mask=inside[:, None])

    return {"rounded": rounded, "product": product, "best": best, "attend": attend}


@functools.cache
def ready(device: torch.device) -> bool:
    """Whether the kernels work on this card, and give the right answers."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:  # older ones than the RTX 30 series
        return False

    def some(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device=device, generator=dice)

    def close(got: torch.Tensor, wanted: torch.Tensor) -> bool:
        return float((got.float() - wanted).norm() / wanted.norm()) < 0.03  # what is not a number is not close either

    try:
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            dice = torch.Generator(device).manual_seed(0)
            x, bias = some(203, 2 * TURN), some(200)  # a part of a tile is left over on both sides
            weight = torch.randint(-127, 128, (200, 2 * TURN), dtype=torch.int8, device=device, generator=dice)
            scale = torch.full((200,), 0.01, device=device)
            q, k, v = (some(1, 2, 5 * BLOCK + 9, HEAD) for _ in range(3))
            return (close(multiplied(x.bfloat16(), weight, scale, bias, False), x @ weight.float().T * scale + bias)
                    and close(picked_attention(*(y.bfloat16() for y in (q, k, v)), 1.0), F.scaled_dot_product_attention(q, k, v)))
    except torch.OutOfMemoryError:
        raise
    except Exception:  # noqa: BLE001 - no Triton, no compiler, a driver it does not know: PyTorch does the work
        return False


def in_8_bits(x: torch.Tensor, turn: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """x [rows, width] in 8-bit whole numbers, and what one is worth in each row."""
    rows, width = x.shape
    x = x.contiguous()
    codes, scales = torch.empty_like(x, dtype=torch.int8), x.new_empty(rows, dtype=torch.float32)
    step, together = (TURN, 4) if width % TURN == 0 else (WIDTHS, 32)
    compiled()["rounded"][(-(-rows // together),)](x, codes, scales, rows, width, TURNED=turn, STEP=step, ROWS=together, num_warps=4)
    return codes, scales


def multiplied(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None, turn: bool) -> torch.Tensor:
    """x [rows, width] in 8 bits times a matrix [columns, width] that is stored so, with a scale for each of its rows."""
    (rows, width), columns = x.shape, len(weight)
    codes, scales = in_8_bits(x, turn)
    out = x.new_empty(rows, columns)
    tiles = -(-rows // TILE["TILE"]) * -(-columns // TILE["TILE"])
    compiled()["product"][(tiles,)](codes, weight, out, scales, scale, scale if bias is None else bias, rows, width, columns, BIAS=bias is not None, **TILE)
    return out


def picked_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, share: float) -> torch.Tensor:
    """Attention, 1 x heads x tokens x 128, for long rows of tokens. Every 64 tokens look closely at the ``share`` of all blocks of
    64 that suits them best on average, at themselves and their neighbours, and at the best token of up to SINGLES other blocks.
    What is left of a block counts as one token, the mean of its keys, with the weight of all of its values. This is the top-k
    form of Sol-Attn (arXiv 2607.24027); ComfyUI's kernel picks the single tokens from all, wherever they are."""
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    for part in zip(*(x.split(HEADS, dim=1) for x in (q, k, v, out))):  # a few heads at a time, which takes less memory
        _picked_attention(*part, share)
    return out


def _picked_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, share: float) -> None:
    heads, tokens = q.shape[1:3]
    blocks = -(-tokens // BLOCK)
    length = torch.full((blocks,), float(BLOCK), device=q.device)
    length[-1] = tokens - (blocks - 1) * BLOCK

    def summed(x):
        whole = x[0, :, :tokens // BLOCK * BLOCK].unflatten(1, (-1, BLOCK)).sum(2, dtype=torch.float32)
        return whole if whole.shape[1] == blocks else torch.cat([whole, x[0, :, whole.shape[1] * BLOCK:].sum(1, keepdim=True, dtype=torch.float32)], 1)

    scale = math.log2(math.e) / math.sqrt(HEAD)
    kernel, sizes = compiled(), {"BLOCK": BLOCK, "HEAD": HEAD}
    means = summed(q) / length[:, None]
    fit = torch.bmm(means, (summed(k) / length[:, None]).transpose(1, 2)) * scale
    near = torch.ones(blocks, blocks, dtype=torch.bool, device=q.device).tril(1).triu(-1)
    many = min(blocks, max(1, round(share * blocks)) + 3)
    picks = fit.masked_fill(near, math.inf).topk(many, dim=-1, sorted=False).indices

    scores, places = torch.empty_like(fit), torch.empty_like(fit, dtype=torch.int32)
    kernel["best"][(-(-blocks // 64), heads)](means.to(k.dtype), k, scores, places, tokens, blocks, scale, k.stride(2), k.stride(1), MEANS=64, num_warps=4, **sizes)
    scores.scatter_(2, picks, -math.inf)
    singles = min(SINGLES, blocks)
    chosen = scores.topk(singles, dim=-1, sorted=False)
    single = places.gather(2, chosen.indices).masked_fill_(chosen.values == -math.inf, -1)
    # Without the token taken out, the rest of its block has another mean, and one token less.
    left = length.expand_as(fit).scatter_add(2, chosen.indices, -(single >= 0).float())
    fit = (fit * length).scatter_add_(2, chosen.indices, -chosen.values.clamp_(min=-1e30).masked_fill_(single < 0, 0.0)) / left.clamp(min=1)
    fit.masked_fill_(left < 1, -math.inf).scatter_(2, picks, -math.inf)

    top = fit.amax(-1, keepdim=True).clamp_(min=-1e30)
    weight = torch.exp2(fit - top)
    rest = torch.bmm(weight, summed(v))
    full = (0, -singles % BLOCK)
    single, counted = F.pad(single, full, value=-1).contiguous(), F.pad(weight.gather(2, chosen.indices), full).contiguous()
    kernel["attend"][(blocks, heads)](*in_8_bits(q.reshape(-1, HEAD)), *in_8_bits(k.reshape(-1, HEAD)), v, out, picks.int(), single, counted, top.contiguous(),
                                      (weight * left).sum(-1), rest, tokens, many * BLOCK, single.shape[-1], blocks, scale,
                                      v.stride(2), v.stride(1), num_warps=4, num_stages=1, **sizes)
