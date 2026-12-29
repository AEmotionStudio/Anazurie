"""Matrices stored in 8 or 4 bits a number, unpacked only for the moment they are used.

A network keeps the small numbers of its file in the memory of the card, about a quarter or an eighth of what they
would take as 32 bits. No card needs to know these formats for that.
The formats are NVIDIA's, in the way ComfyUI writes them to its files:
- float8_e4m3fn: 8 bits a number, and one scale for the matrix;
- float8_blocks: the same with a scale for every block of 128 by 128 numbers, as the reader of HY-Motion has it;
- int8_tensorwise: 8 bits a number, and a scale for each row. With "convrot", every 256 numbers of a row were turned by a
  fixed matrix before they were packed, which spreads the large ones out. That matrix undoes itself, so what comes in is
  turned the same way instead;
- nvfp4: 4 bits a number, two in a byte with the first in the high half, a scale of 8 bits for every 16 numbers of a
  row, and one for the matrix. The scales of the sixteens lie in the order that cuBLAS wants: in tiles of 128 rows by 4,
  and in a tile 32 rows by 4 groups of rows.

In 32 bits, which the networks that read words use, a matrix is multiplied exactly. In bfloat16, which those that draw
pictures use, 8-bit whole numbers are multiplied as they are, with what comes in rounded to 8 bits as well. That is quicker,
and more so with the kernels of kernels.py, where the card can run them.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from native import kernels

FP8, NVFP4, INT8 = "float8_e4m3fn", "nvfp4", "int8_tensorwise"
BLOCKS = "float8_blocks"
GROUP = 256
FOUR_BITS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


@functools.cache  # one for each, on the card: work recorded to be played again cannot fetch it from system memory
def _turning(group: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    small = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=dtype, device=device) / 2
    whole = small
    while whole.shape[0] < group:
        whole = torch.kron(whole, small)
    return whole


def turned(x: torch.Tensor, group: int = GROUP) -> torch.Tensor:
    """Every 256 numbers times the matrix of "convrot": four times the same small one, inside itself. SkinTokens has 64, and three."""
    return (x.unflatten(-1, (-1, group)) @ _turning(group, x.dtype, x.device)).flatten(-2)


class Packed(nn.Module):
    """Takes the place of nn.Linear."""

    close = False  # see closely()

    def __init__(self, kind: str, weight: torch.Tensor, scale: torch.Tensor, sixteens: torch.Tensor | None = None, turn: int = 0,
                 bias: torch.Tensor | None = None):
        super().__init__()
        self.kind, self.turn = kind, turn
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale.float() if kind == BLOCKS or not scale.dim() else scale.float().flatten())
        self.register_buffer("sixteens", sixteens)
        self.register_buffer("bias", bias)

    def unpacked(self, dtype: torch.dtype) -> torch.Tensor:
        """The matrix before its scale. Exact, also in bfloat16, which has room for the eight bits. Blocks have theirs already."""
        if self.kind == BLOCKS:
            down, across = self.scale.shape
            apart = self.weight.to(dtype).reshape(down, self.weight.shape[0] // down, across, self.weight.shape[1] // across)
            return (apart * self.scale.to(dtype)[:, None, :, None]).reshape(self.weight.shape)
        if self.kind != NVFP4:
            return self.weight.to(dtype)
        rows, half = self.weight.shape
        across = half // 8
        table = torch.tensor(FOUR_BITS + [-v for v in FOUR_BITS], dtype=dtype, device=self.weight.device)
        numbers = torch.stack([table[(self.weight >> 4).int()], table[(self.weight & 15).int()]], dim=-1)
        scales = self.sixteens.reshape(rows // 128, across // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(rows, across, 1)
        return (numbers.reshape(rows, across, 16) * scales.to(dtype)).reshape(rows, half * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == INT8 and x.dtype == torch.bfloat16:
            if self.turn in (0, kernels.TURN) and x.shape[-1] % kernels.WIDTHS == 0 and kernels.ready(x.device):
                bias = None if self.bias is None else self.bias.float()
                return kernels.multiplied(x.reshape(-1, x.shape[-1]), self.weight, self.scale, bias, bool(self.turn)).view(*x.shape[:-1], -1)
            if self.close:
                return self._as_comfyui(x)
        made = self._multiplied(turned(x, self.turn) if self.turn else x)
        return made if self.bias is None else made.add_(self.bias.to(made.dtype))

    def _multiplied(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == BLOCKS:
            return F.linear(x, self.unpacked(x.dtype))
        if x.dtype == torch.float16:  # which has no room for the sums before they are scaled
            exact = lambda: F.linear(x, (self.unpacked(x.dtype).T * self.scale.to(x.dtype)).T)
        else:
            exact = lambda: F.linear(x, self.unpacked(x.dtype)) * self.scale.to(x.dtype)
        if self.kind != INT8 or x.dtype != torch.bfloat16:
            return exact()
        # In bfloat16, where speed counts, the input is rounded to eight bits as well, each row by its largest number, and whole
        # numbers are multiplied: a third faster in all, and what "convrot" is made for. ComfyUI does the same where it draws,
        # and not where it reads: there single numbers are so large that some words would lose their meaning. Reading is done
        # in 32 bits here. 126 leaves room for the rounding of bfloat16.
        rows = x.reshape(-1, x.shape[-1])
        top = (torch.linalg.vector_norm(rows, float("inf"), dim=-1, keepdim=True) / 126).clamp_(min=1e-30)
        whole = F.pad((rows / top).round_().to(torch.int8), (0, 0, 0, -len(rows) % 32))  # cards want 32 rows at a time
        made = (torch._int_mm(whole, self.weight.T)[:len(rows)] * top).mul_(self.scale.to(x.dtype))
        return made.reshape(*x.shape[:-1], -1)


    def _as_comfyui(self, x: torch.Tensor) -> torch.Tensor:
        """Rounds where the kernel for the card that ComfyUI uses does: all but a few in ten thousand numbers are the same to the last bit."""
        rows = x.reshape(-1, x.shape[-1])
        made = x.new_empty(len(rows), len(self.weight))
        for into, part in zip(made.split(8192), rows.split(8192)):
            part = turned(part.float(), self.turn) if self.turn else part.float()
            top = (torch.linalg.vector_norm(part, float("inf"), dim=-1, keepdim=True) / 127).clamp_(min=1e-30)
            whole = (part.to(x.dtype) / top.to(x.dtype)).round_().clamp_(-128, 127).to(torch.int8)
            part = torch._int_mm(F.pad(whole, (0, 0, 0, -len(whole) % 32)), self.weight.T)[:len(whole)] * (top * self.scale)
            into.copy_(part if self.bias is None else part.add_(self.bias.float()))
        return made.reshape(*x.shape[:-1], -1)


def closely(network: nn.Module) -> nn.Module:
    """Has a network round as ComfyUI does also without the kernels, which always do. It is slower then. For models where a small
    difference grows: in TRELLIS.2 one cell more or less in the first grid gives all others different noise."""
    for layer in network.modules():
        if isinstance(layer, Packed):
            layer.close = True
    return network


def _formats(file) -> dict[str, dict]:
    """The packed layers of a file, and how each is packed. It says so in its header or beside each layer."""
    listed = json.loads((file.metadata() or {}).get("_quantization_metadata", "{}")).get("layers", {})
    beside = {name.removesuffix(".comfy_quant"): json.loads(bytes(file.get_tensor(name).tolist()))
              for name in file.keys() if name.endswith(".comfy_quant")}
    older = {name.removesuffix(".scale_weight"): {"format": FP8, "scale": "scale_weight"} for name in file.keys() if name.endswith(".scale_weight")}
    blocks = {name.removesuffix(".weight_scale_inv"): {"format": BLOCKS, "scale": "weight_scale_inv"}
              for name in file.keys() if name.endswith(".weight_scale_inv")}
    return {**listed, **beside, **older, **blocks}


class File:
    """A file of a model, from which a network is loaded whole or in parts."""

    def __init__(self, stage_name: str, path: Path, device: str, dtype: torch.dtype):
        from safetensors import safe_open

        self.stage_name, self.path, self.device, self.dtype = stage_name, path, device, dtype
        with self.named():
            self.file = safe_open(str(path), framework="pt", device=device)
            self.formats = _formats(self.file)

    @contextlib.contextmanager
    def named(self):
        """Says which file it was when something in it does not fit."""
        from safetensors import SafetensorError

        try:
            yield
        except torch.cuda.OutOfMemoryError:
            raise
        except (KeyError, RuntimeError, ValueError, OSError, SafetensorError) as error:
            raise SystemExit(f"{self.stage_name}: {self.path} is not the file this model needs: {str(error)[:200]}") from None

    def _packed(self, name: str, inside: int, outside: int, bias: bool) -> Packed:
        about = self.formats[name]
        kind = about["format"]
        if kind not in (FP8, BLOCKS, NVFP4, INT8) or about.get("convrot_groupsize", GROUP) not in (64, GROUP):
            raise KeyError(f"{name} is packed as {kind}")
        weight, four = self.file.get_tensor(f"{name}.weight"), kind == NVFP4
        if (weight.shape[0], weight.shape[1] * (1 + four)) != (outside, inside):
            raise KeyError(f"{name} has the shape {tuple(weight.shape)}")
        scale = self.file.get_tensor(f"{name}.weight_scale_2" if four else f"{name}.{about.get('scale', 'weight_scale')}")
        return Packed(kind, weight, scale, self.file.get_tensor(f"{name}.weight_scale") if four else None, about.get("convrot_groupsize", GROUP) if about.get("convrot") else 0,
                      self.file.get_tensor(f"{name}.bias").to(self.dtype) if bias else None)

    def part(self, build, prefix: str = "") -> nn.Module:
        """The network that ``build`` makes, with the numbers under the same names after ``prefix``. What is packed stays
        packed, the rest gets the dtype asked for. Numbers without a place in it are left out; a missing one is an error."""
        with torch.device("meta"):
            network = build()
        with self.named():
            for name, layer in list(network.named_modules()):
                if isinstance(layer, nn.Linear) and prefix + name in self.formats:
                    network.set_submodule(name, self._packed(prefix + name, layer.in_features, layer.out_features, layer.bias is not None))
            plain = [name for name, value in network.state_dict().items() if value.is_meta]
            network.load_state_dict({name: self.file.get_tensor(prefix + name).to(self.dtype) for name in plain}, strict=False, assign=True)
        return network.eval().requires_grad_(False)

    def rows(self, name: str, wanted: list[int]) -> torch.Tensor:
        """Some rows of a large table, unpacked; the rest of it stays on the disk."""
        with self.named():
            def picked(key: str) -> torch.Tensor:
                table = self.file.get_slice(key)
                return torch.cat([table[i:i + 1] for i in wanted])

            rows = picked(f"{name}.weight").to(self.dtype)
            if about := self.formats.get(name):
                if about["format"] != INT8:
                    raise KeyError(f"{name} is packed as {about['format']}")
                rows = rows * picked(f"{name}.weight_scale").to(self.dtype)
                if about.get("convrot"):
                    rows = turned(rows, about.get("convrot_groupsize", GROUP))
            return rows


def load(stage_name: str, build, path: Path, device: str, dtype: torch.dtype) -> nn.Module:
    return File(stage_name, path, device, dtype).part(build)


def free() -> None:
    """Gives the memory of what was deleted back to the card."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
