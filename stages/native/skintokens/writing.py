"""How SkinTokens' row of numbers is drawn: ten attempts are written side by side, and at each step twenty ways to go on are
drawn from all of them and the best ten kept. This is the "beam sampling" of transformers (Apache-2.0), step for step."""

from __future__ import annotations

from typing import Callable

import torch

from native.skintokens import tokens
from native.skintokens.network import EACH, GROUPS, Networks, Writer, turning

LONGEST = 2048  # the row, with what was seen of the mesh before it
ATTEMPTS, TOP, SHARE, AGAIN = 10, 5, 0.95, 2.0  # rows; the likeliest numbers and the share of them; the penalty for a number used before
OUT = -1e9
ROOM = 256  # numbers that the memory grows by


def narrowed(scores: torch.Tensor, used: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Leaves for each row the few numbers that are likely and allowed; those it has used count half."""
    scores = torch.where(used, torch.where(scores < 0, scores * AGAIN, scores / AGAIN), scores) + mask
    scores = scores.masked_fill(scores < torch.topk(scores, TOP)[0][..., -1, None], float("-inf"))
    left = torch.nonzero((scores > float("-inf")).any(dim=0))[:, 0]  # sorting these alone is much quicker
    rising, order = torch.sort(scores[:, left], stable=True)
    unlikely = rising.softmax(dim=-1).cumsum(dim=-1) <= 1 - SHARE
    unlikely[..., -2:] = False
    scores[:, left] = scores[:, left].masked_fill(unlikely.scatter(1, order, unlikely), float("-inf"))
    return scores


def drawn(following: Callable, begun: list[int], most: int, chance: torch.Generator, report: Callable[[float], None] = lambda _: None) -> list[int]:
    """The numbers after ``begun``. ``following(None, None)`` gives how likely each first number is; after that, ``following(last
    numbers, rows they go on from)`` does so for each row. Raises RuntimeError when no row ends within ``most`` numbers."""
    likely = following(None, None).expand(ATTEMPTS, -1)
    device = likely.device
    masks = tokens.masks(device)
    place = tokens.Place()
    for token in begun:
        place = place.after(token)
    rows, places = [[]] * ATTEMPTS, [place] * ATTEMPTS
    scores = torch.full((ATTEMPTS,), OUT, device=device)
    scores[0] = 0.0  # they start alike, so only one may go on at first
    used = torch.zeros((ATTEMPTS, tokens.VOCABULARY), dtype=torch.bool, device=device)
    ended: list[list[int]] = [[]] * ATTEMPTS
    end_scores = torch.full((ATTEMPTS,), OUT, device=device)
    has_ended = torch.zeros(ATTEMPTS, dtype=torch.bool, device=device)
    first = torch.arange(2 * ATTEMPTS, device=device) < ATTEMPTS
    for step in range(1, most + 1):
        mask = masks[torch.tensor([p.state for p in places], device=device)]
        every = (narrowed(likely.log_softmax(dim=-1), used, mask) + scores[:, None]).reshape(1, -1)
        pick = torch.multinomial(every.softmax(dim=-1), 2 * ATTEMPTS, generator=chance)
        found, order = every.gather(1, pick).sort(dim=-1, descending=True)
        found, pick = found[0], pick.gather(1, order)[0]
        origin, token = pick // tokens.VOCABULARY, pick % tokens.VOCABULARY
        ends = (token == tokens.LAST) | (step >= most)
        going = found + ends.float() * OUT
        keep = torch.topk(going, ATTEMPTS)[1]
        # Of those that end, the ones among the best ten count, by their mean score.
        just = ends & first
        candidates = torch.cat([end_scores, found / step + (~just).float() * OUT])
        best = torch.topk(candidates, ATTEMPTS)[1]
        end_scores, has_ended = candidates[best], torch.cat([has_ended, just])[best]
        origins, numbers, kept = origin.tolist(), token.tolist(), keep.tolist()
        ended = [ended[i] if i < ATTEMPTS else [*rows[origins[i - ATTEMPTS]], numbers[i - ATTEMPTS]] for i in best.tolist()]
        rows, places = [[*rows[origins[i]], numbers[i]] for i in kept], [places[origins[i]].after(numbers[i]) for i in kept]
        origin, token, scores = origin[keep], token[keep], going[keep]
        used = used[origin]
        used[torch.arange(ATTEMPTS, device=device), token] = True
        report(step / most)
        # Over when no row can still beat the worst of those that ended.
        worst = torch.where(has_ended, end_scores.min(), torch.full_like(end_scores, OUT))
        if bool(ends.all()) or not bool((scores[0] / step > worst).any()):
            break
        likely = following(token, origin)
    if not bool(has_ended[0]):
        raise RuntimeError("SkinTokens did not finish the skeleton within the length it has room for")
    return ended[0]


class Following:
    """How likely each number is to come next in each row, from the writer, which remembers what it has read."""

    def __init__(self, writer: Writer, start: torch.Tensor):
        self.writer, self.start, self.length = writer, start, start.shape[1]
        self.turning = turning(LONGEST, start.device)
        self.memory, self.filled = self._empty(1, self.length), 0
        self.last = torch.zeros(ATTEMPTS, dtype=torch.long, device=start.device)
        self.at = torch.zeros(1, dtype=torch.long, device=start.device)
        self.step = None

    def _empty(self, rows: int, room: int) -> torch.Tensor:
        return self.start.new_zeros((2, len(self.writer.layers), rows, GROUPS, room, EACH))

    def _one(self) -> torch.Tensor:
        return self.writer(self.writer.embed_tokens(self.last)[:, None], [y[self.at] for y in self.turning], self.memory, self.at)

    def _grow(self) -> None:
        # What was read waits in system memory, as the card may not have room for the old and the longer memory together.
        read = self.memory[..., :self.filled, :].cpu()
        self.memory = self.step = None
        if self.start.device.type == "cuda":
            torch.cuda.empty_cache()
        self.memory = self._empty(ATTEMPTS, self.filled // 128 * 128 + 128 + ROOM)
        for longer, layer in zip(self.memory.unbind(1), read.unbind(1)):
            longer[..., :self.filled, :] = layer
        self.step = self._one
        if self.start.device.type == "cuda":
            # Recorded once and played again for each number, which takes half the time of giving every order anew.
            self._one()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                made = self._one()
            self.step = lambda: graph.replay() or made

    def __call__(self, last: torch.Tensor | None, origin: torch.Tensor | None) -> torch.Tensor:
        if last is None:
            self.filled = self.length
            return self.writer(self.start, [y[:self.length] for y in self.turning], self.memory, torch.arange(self.length, device=self.start.device))
        self.last.copy_(last)
        self.at.fill_(self.filled)
        if self.filled == self.memory.shape[4]:
            self._grow()
        if self.filled > self.length:  # up to there all rows are the same
            # Layer by layer and in whole blocks, as copies that are large and a little longer each time would fill the card.
            until = (self.filled + 127) // 128 * 128
            for layer in self.memory.unbind(1):
                layer[..., self.length:until, :] = layer[:, origin, :, self.length:until]
        self.filled += 1
        return self.step()


def write(networks: Networks, seen: torch.Tensor, begun: list[int], seed: int, report: Callable[[float], None] = lambda _: None) -> list[int]:
    """The whole row, with what it began with. ``seen`` is what Networks.look gives for the writer."""
    writer = networks.llm["model"]
    start = torch.cat([seen, writer.embed_tokens(torch.tensor([begun], device=seen.device))], dim=1)
    chance = torch.Generator(device=seen.device).manual_seed(seed)
    return begun + drawn(Following(writer, start), begun, LONGEST - start.shape[1], chance, report)
