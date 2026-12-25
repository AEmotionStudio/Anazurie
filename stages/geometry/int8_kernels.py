"""INT8 arithmetic for Direct3D-V3's big matrix products and its attention, as Triton kernels.

Most of a sampling step is matrix products over the tokens. Done as INT8 x INT8 summed in INT32 they run about 2.5 times as
fast on an RTX 40-series card as in bf16. The model's answer moves by about 0.5 % a pass. That is less than another seed moves
the mesh, but it shows on smooth surfaces, as faint terraces and grain, so INT8 is a choice and not the default
(docs/build-plan.md). Every row of the input and every output channel of a weight gets one scale; nothing is calibrated, and
the usual weights are used. The activations stay bf16, which release 1.1 needs: in fp16 it overflows.

    ready(device)              None when the kernels work on this card, otherwise why not (compiles what it checks)
    Int8Linear(linear, device) an nn.Linear's work
    attention(q, k, v)         softmax(q k^T / sqrt(96)) v for one sequence, 16-bit in and out

The idea of running this model so comes from spellcast3d by Igor Aherne; the attention follows the published recipe of
SageAttention (INT8 for q k^T, 16 bits for the product with v).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

OLD_CARD = "it needs an RTX 30-series card or newer"
HEAD_WIDTH = 96
FEWEST_ROWS = 64  # smaller attention windows are left to PyTorch
CHUNK = 256  # inputs quantised at a time; the widths have to divide by it
# The products' tile: 128 x 128, and 8 warps. With 4 warps they ran about 6 times slower on an RTX 4070 (Triton 3.8).
TILE = {"TILE": 128, "num_warps": 8, "num_stages": 4}

_kernels: dict = {}


def suits(rows_out: int, columns_in: int) -> bool:
    """Whether a weight of this shape can be used here."""
    return rows_out % TILE["TILE"] == 0 and columns_in % CHUNK == 0


def _build() -> dict:
    if _kernels:
        return _kernels
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["rows"])
    def quantise(source, codes, scales, rows, width, factor, STEP: tl.constexpr, ROWS: tl.constexpr):
        """Each row to INT8 with one scale: its largest value becomes 127."""
        r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        inside = r < rows
        at = r[:, None].to(tl.int64) * width + tl.arange(0, STEP)[None, :]
        largest = tl.zeros([ROWS], dtype=tl.float32) + 1e-30
        for start in range(0, width, STEP):
            x = tl.load(source + at + start, mask=inside[:, None], other=0.0).to(tl.float32)
            largest = tl.maximum(largest, tl.max(tl.abs(x), axis=1))
        up = 127.0 / largest
        for start in range(0, width, STEP):
            x = tl.load(source + at + start, mask=inside[:, None], other=0.0).to(tl.float32) * up[:, None]
            tl.store(codes + at + start, tl.floor(x + 0.5).to(tl.int8), mask=inside[:, None])
        tl.store(scales + r, largest * factor / 127.0, mask=inside)

    @triton.jit(do_not_specialize=["rows"])
    def product(x, w, out, x_scale, w_scale, bias, rows, width, columns, BIAS: tl.constexpr, TILE: tl.constexpr):
        """x [rows, width] times w [columns, width] transposed, scaled back, plus the bias."""
        across = columns // TILE
        r = (tl.program_id(0) // across) * TILE + tl.arange(0, TILE)
        c = (tl.program_id(0) % across) * TILE + tl.arange(0, TILE)
        inside = r < rows
        k = tl.arange(0, TILE)
        x_at = x + (r % rows)[:, None].to(tl.int64) * width + k[None, :]  # past the end: any row, thrown away below
        w_at = w + c[None, :].to(tl.int64) * width + k[:, None]
        total = tl.zeros([TILE, TILE], dtype=tl.int32)
        for _ in range(0, width, TILE):
            total = tl.dot(tl.load(x_at), tl.load(w_at), total, out_dtype=tl.int32)
            x_at += TILE
            w_at += TILE
        y = total.to(tl.float32) * tl.load(x_scale + r % rows)[:, None] * tl.load(w_scale + c)[None, :]
        if BIAS:
            y += tl.load(bias + c)[None, :]
        tl.store(out + r[:, None].to(tl.int64) * columns + c[None, :], y.to(out.dtype.element_ty), mask=inside[:, None])

    @triton.jit(do_not_specialize=["queries", "keys"])
    def attend(q, q_scale, k, k_scale, v, v_scale, out, queries, keys, heads, v_row, v_head, ROWS: tl.constexpr, KEYS: tl.constexpr):
        """Softmax attention for ROWS queries of one head, the keys KEYS at a time. The weights are kept relative to the
        largest logit so far. Each block of keys is summed in fp16, which the card does fastest, and the blocks in fp32; v comes
        scaled so that no block can overflow. A head is 96 wide and tiles are powers of two, so it is worked as 64 and 32."""
        head = tl.program_id(1)
        r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        inside = r < queries
        wide, narrow = tl.arange(0, 64), 64 + tl.arange(0, 32)
        q_at = (r[:, None].to(tl.int64) * heads + head) * 96
        q_wide = tl.load(q + q_at + wide[None, :], mask=inside[:, None], other=0)
        q_narrow = tl.load(q + q_at + narrow[None, :], mask=inside[:, None], other=0)
        to_logit = tl.load(q_scale + r.to(tl.int64) * heads + head, mask=inside, other=0.0)
        top = tl.zeros([ROWS], dtype=tl.float32) - float("inf")
        weight = tl.zeros([ROWS], dtype=tl.float32)
        sum_wide = tl.zeros([ROWS, 64], dtype=tl.float32)
        sum_narrow = tl.zeros([ROWS, 32], dtype=tl.float32)
        for start in range(0, keys, KEYS):
            n = start + tl.arange(0, KEYS)
            there = n < keys
            k_at = (n[None, :].to(tl.int64) * heads + head) * 96
            match = tl.dot(q_wide, tl.load(k + k_at + wide[:, None], mask=there[None, :], other=0), out_dtype=tl.int32)
            match = tl.dot(q_narrow, tl.load(k + k_at + narrow[:, None], mask=there[None, :], other=0), match, out_dtype=tl.int32)
            scale = tl.load(k_scale + n.to(tl.int64) * heads + head, mask=there, other=0.0)
            logit = tl.where(there[None, :], match.to(tl.float32) * scale[None, :] * to_logit[:, None], float("-inf"))
            highest = tl.maximum(top, tl.max(logit, axis=1))
            share = tl.math.exp2(logit - highest[:, None])
            keep = tl.math.exp2(top - highest)
            top = highest
            weight = weight * keep + tl.sum(share, axis=1)
            v_at = v + n[:, None].to(tl.int64) * v_row + head * v_head
            share16 = share.to(tl.float16)
            block = tl.dot(share16, tl.load(v_at + wide[None, :], mask=there[:, None], other=0.0), out_dtype=tl.float16)
            sum_wide = sum_wide * keep[:, None] + block.to(tl.float32)
            block = tl.dot(share16, tl.load(v_at + narrow[None, :], mask=there[:, None], other=0.0), out_dtype=tl.float16)
            sum_narrow = sum_narrow * keep[:, None] + block.to(tl.float32)
        o = out + q_at
        back = v_scale / weight[:, None]
        tl.store(o + wide[None, :], (sum_wide * back).to(out.dtype.element_ty), mask=inside[:, None])
        tl.store(o + narrow[None, :], (sum_narrow * back).to(out.dtype.element_ty), mask=inside[:, None])

    _kernels.update(quantise=quantise, product=product, attend=attend)
    return _kernels


def quantised(x: torch.Tensor, factor: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """x [rows, width] as INT8, and what one step of each row is worth (times `factor`)."""
    rows, width = x.shape
    x = x.contiguous()
    codes = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty(rows, dtype=torch.float32, device=x.device)
    step, together = (CHUNK, 4) if width % CHUNK == 0 else (32, 32)
    _build()["quantise"][(-(-rows // together),)](x, codes, scales, rows, width, factor, STEP=step, ROWS=together, num_warps=4)
    return codes, scales


class Int8Linear(torch.nn.Module):
    """The work of an nn.Linear on `device`, from its usual weights."""

    def __init__(self, linear: torch.nn.Linear, device: torch.device) -> None:
        super().__init__()
        self.out_features, self.in_features = linear.weight.shape
        if not suits(self.out_features, self.in_features):
            raise ValueError(f"no INT8 kernel for a {self.out_features} x {self.in_features} weight")
        self.codes, self.scales = quantised(linear.weight.detach().to(device))
        self.bias = None if linear.bias is None else linear.bias.detach().to(device, torch.float32).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, self.in_features)
        out = torch.empty((len(rows), self.out_features), dtype=torch.bfloat16, device=x.device)
        if len(rows):
            codes, scales = quantised(rows)
            tiles = -(-len(rows) // TILE["TILE"]) * (self.out_features // TILE["TILE"])
            _build()["product"][(tiles,)](codes, self.codes, out, scales, self.scales, self.scales if self.bias is None else self.bias,
                                          len(rows), self.in_features, self.out_features, BIAS=self.bias is not None, **TILE)
        return out.view(*x.shape[:-1], self.out_features)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q [queries, heads, 96], k and v [keys, heads, 96] -> [queries, heads, 96]."""
    queries, heads, width = q.shape
    if width != HEAD_WIDTH:
        raise ValueError(f"the attention kernel is made for heads of {HEAD_WIDTH}, not {width}")
    q_codes, q_scales = quantised(q.reshape(-1, width), math.log2(math.e) / math.sqrt(width))
    k_codes, k_scales = quantised(k.reshape(-1, width))
    # A power of two, so that dividing by it loses nothing; 64 keys of at most 64 stay far below fp16's 65504.
    v_scale = 2.0 ** math.ceil(math.log2(max(float(v.abs().max()), 1e-6) / 64))
    v = (v.float() / v_scale).half()
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    _build()["attend"][(-(-queries // 128), heads)](q_codes, q_scales, k_codes, k_scales, v, v_scale, out, queries, len(k), heads,
                                                    v.stride(0), v.stride(1), ROWS=128, KEYS=64, num_warps=4, num_stages=3)
    return out


def torch_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The same by PyTorch, in the numbers' own type."""
    return F.scaled_dot_product_attention(*(x.transpose(0, 1)[None] for x in (q, k, v)))[0].transpose(0, 1)


def ready(device: torch.device) -> str | None:
    """None when the kernels give the right answers on this card, otherwise the reason to do without them."""
    major, minor = torch.cuda.get_device_capability(device)
    if major < 8:
        return OLD_CARD
    try:
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            random = torch.Generator(device).manual_seed(0)

            def some(*shape: int) -> torch.Tensor:
                return torch.randn(shape, device=device, generator=random).bfloat16()

            def off(got: torch.Tensor, wanted: torch.Tensor) -> float:
                return float((got.float() - wanted.float()).norm() / wanted.float().norm())

            errors = {}
            for width, columns in ((1536, 1536), (1536, 6144), (6144, 1536)):  # row counts that leave a part of a tile over
                linear = torch.nn.Linear(width, columns, device=device)
                x = some(1003, width)
                errors[f"{width} to {columns}"] = off(Int8Linear(linear, device)(x), linear(x.float()))
            q, k, v = some(1003, 3, 8, HEAD_WIDTH).unbind(1)
            errors["attention"] = off(attention(q, k, v), torch_attention(q.float(), k.float(), v.float()))
            k, v = some(333, 2, 8, HEAD_WIDTH).unbind(1)
            errors["attention to the picture"] = off(attention(q, k, v), torch_attention(q.float(), k.float(), v.float()))
    except torch.OutOfMemoryError:
        raise
    except Exception as error:  # noqa: BLE001 - no Triton, no compiler, a driver it does not know: PyTorch does the work
        return f"{type(error).__name__}: {str(error).strip().splitlines()[0][:200] if str(error).strip() else 'no message'}"
    wrong = [f"{name} is {error:.1%} off" for name, error in errors.items() if not error < 0.03]  # NaN is wrong too
    return "; ".join(wrong) or None
