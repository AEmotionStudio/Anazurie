"""Networks that are larger than the card has room for: some of their blocks wait in the memory of the computer."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def numbers(block: nn.Module) -> list[torch.Tensor]:
    return [*block.parameters(), *block.buffers()]


def settle(blocks: Sequence[nn.Module], device: str, room: int) -> list[nn.Module]:
    """Moves blocks to the card as long as ``room`` bytes of it stay free. Returns those that have to wait outside."""
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated() - room
    waiting = []
    for block in blocks:
        free -= sum(value.nbytes for value in numbers(block))
        if free > 0:
            block.to(device)
        else:
            waiting.append(block)
    return waiting


def visit(blocks: Sequence[nn.Module], device: str) -> None:
    """Has each of the blocks come to the card only for the moment it works."""
    for block in blocks:
        home = [(value, value.data.pin_memory() if device == "cuda" else value.data) for value in numbers(block)]

        def come(*_, home=home):
            for value, kept in home:
                value.data = kept.to(device, non_blocking=True)

        def go(*_, home=home):
            for value, kept in home:
                value.data = kept

        go()
        block.register_forward_pre_hook(come)
        block.register_forward_hook(go)


def leave() -> None:
    """Gives back the memory of the computer that blocks waited in, once their network is gone; PyTorch would keep it."""
    if torch.cuda.is_initialized():
        torch._C._host_emptyCache()
