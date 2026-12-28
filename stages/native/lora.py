"""LoRAs: small matrices that change a network's large ones, so that a file of a tenth of the size teaches it something new.

The names are the ones ComfyUI v0.48.2 (comfy/lora.py and weight_adapter/lora.py, GPL-3.0) knows. As there, a packed matrix
is unpacked, changed and packed again, so the network takes no more memory and is no slower than before.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from torch import nn

from native.packed import INT8, Packed, turned

BEFORE = re.compile(r"^(diffusion_model|base_model\.model)\.")
UP = {".lora_up.weight": ".lora_down.weight", ".lora_B.default.weight": ".lora_A.default.weight"}


def repacked(layer: Packed, changes: list[tuple[torch.Tensor, torch.Tensor, float]]) -> None:
    """Adds up x down x strength of each change to a matrix of 8-bit whole numbers. The largest number of each row becomes 127,
    as when it was made. Works where the changes are, and leaves the matrix where it was."""
    if layer.kind != INT8:
        raise KeyError(f"a matrix packed as {layer.kind} cannot be changed")
    home = layer.weight.device
    whole = layer.weight.to(changes[0][0].device).float().mul_(layer.scale.to(changes[0][0].device).reshape(-1, 1))
    for up, down, strength in changes:
        whole.addmm_(up, turned(down, layer.turn) if layer.turn else down, alpha=strength)
    scale = (torch.linalg.vector_norm(whole, float("inf"), dim=1, keepdim=True) / 127).clamp_(min=1e-30)
    layer.weight = whole.div_(scale).round_().clamp_(-128, 127).to(torch.int8).to(home)
    layer.scale = scale.flatten().to(home)


class Lora:
    """An open file with changes for the layers of a network."""

    def __init__(self, path: Path, strength: float, device):
        from safetensors import safe_open

        self.path, self.strength, self.device = path, strength, device
        self.file = safe_open(str(path), framework="pt", device="cpu")
        self.names = set(self.file.keys())  # that have not been taken yet
        self.layers: dict[str, dict[str, str]] = {}  # by layer: what is changed, and the name it has here
        for name in sorted(self.names):
            ending = next((ending for ending in UP if name.endswith(ending)), None)
            layer, what = (name.removesuffix(ending), "up") if ending else name.rpartition(".")[::2]
            if what in ("up", "diff", "diff_b"):
                self.layers.setdefault(BEFORE.sub("", layer), {})[what] = name

    def _taken(self, name: str) -> torch.Tensor:
        self.names.remove(name)
        return self.file.get_tensor(name).to(self.device).float()

    def product(self, layer: str) -> tuple[torch.Tensor, torch.Tensor, float] | None:
        """What is added to the matrix of a layer: two small matrices, and how much of their product."""
        name = self.layers.get(layer, {}).get("up")
        if name is None:
            return None
        ending = next(ending for ending in UP if name.endswith(ending))
        up, down, size = self._taken(name), self._taken(name.replace(ending, UP[ending])), name.replace(ending, ".alpha")
        return up, down, self.strength * (self._taken(size).item() / down.shape[0] if size in self.names else 1.0)

    def add_plain(self, layer: str, part: nn.Module) -> None:
        """Adds what the file gives in full: a small matrix, a bias or the numbers of a norm."""
        for what, name in self.layers.get(layer, {}).items():
            if what != "up":
                kept = part.bias if what == "diff_b" else part.weight if hasattr(part, "weight") else part.scale
                kept.copy_(kept.to(self.device).float() + self.strength * self._taken(name))


def put_on(stage_name: str, network: nn.Module, loras: list[tuple[Path, float]], device=None) -> nn.Module:
    """The network wearing the LoRAs in these files, each with its strength. A name in them that the network does not have is
    an error. The sums are done on ``device``, a layer at a time, so the network itself may lie elsewhere."""
    from safetensors import SafetensorError

    device = device or next(iter(network.state_dict().values())).device
    path = None
    try:
        files = []
        for path, strength in loras:
            files.append(Lora(path, strength, device))
        for name in dict.fromkeys(name for file in files for name in file.layers):
            path = next(file.path for file in files if name in file.layers)
            layer = network.get_submodule(name)
            changes = [change for file in files if (change := file.product(name)) is not None]
            if changes and isinstance(layer, Packed):
                repacked(layer, changes)
            elif changes:
                whole = layer.weight.to(device).float()
                for up, down, strength in changes:
                    whole.addmm_(up, down, alpha=strength)
                layer.weight.copy_(whole)
            for file in files:
                file.add_plain(name, layer)
        for file in files:
            path = file.path
            if file.names:
                raise KeyError(f"nothing is known of {sorted(file.names)[0]}")
    except torch.cuda.OutOfMemoryError:
        raise
    except (KeyError, AttributeError, RuntimeError, OSError, SafetensorError) as error:
        raise SystemExit(f"{stage_name}: {path} is not the file this model needs: {str(error)[:200]}") from None
    return network
