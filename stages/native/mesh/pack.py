"""Packing charts into one square texture.

Written after ComfyUI v0.48.2 (comfy_extras/mesh3d/uv_unwrap/pack.py, GPL-3.0), its way without numba, which is the one
that ran here. Every chart is drawn as a small bitmap with room around it. The largest goes first; each next one goes where
the packed area grows least, among places on top of what is there, along its edges and a few by chance.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

ANGLES = 36  # ways each chart is turned, over a quarter turn, to find its smallest box
CORNERS = 1 << 23  # vertices times angles at once
PIXELS = 1 << 22  # pixels tried at once
FACES = 1 << 17
BY_CHANCE = 512  # places per chart and way round


@dataclass
class Packed:
    """Where each chart goes, all counted in pixels of a square with sides of `size`."""

    x: np.ndarray
    y: np.ndarray
    turned: np.ndarray  # by a quarter turn more
    angle: np.ndarray
    scale: np.ndarray
    height: np.ndarray  # of its bitmap before that quarter turn
    size: int


def _fitted(uvs: torch.Tensor, starts: np.ndarray, areas: torch.Tensor, flat_areas: torch.Tensor, density: float, padding: int):
    """The charts turned and scaled to their size in the texture, each from 0, with their angles, scales and bitmap sizes."""
    device, count = uvs.device, len(starts) - 1
    turns = torch.linspace(0.0, math.pi / 2.0, ANGLES + 1, device=device)[:-1]
    cos, sin = turns.cos(), turns.sin()
    sizes = np.diff(starts)
    out = torch.empty_like(uvs)
    angle = torch.empty(count, dtype=torch.long, device=device)
    scale = torch.empty(count, device=device)
    box = torch.empty((count, 2), dtype=torch.long, device=device)
    first = 0
    while first < count:
        last, most = first, 0
        while last < count and (last == first or (last - first + 1) * max(most, sizes[last]) * ANGLES <= CORNERS):
            most = max(most, int(sizes[last]))
            last += 1
        chart = torch.arange(last - first, device=device).repeat_interleave(torch.from_numpy(sizes[first:last]).to(device))
        part = uvs[starts[first]:starts[last]]
        low = torch.full((last - first, ANGLES, 2), float("inf"), device=device)
        high = -low
        turned = torch.stack([torch.addcmul(part[:, :1] * cos, part[:, 1:], sin, value=-1), torch.addcmul(part[:, :1] * sin, part[:, 1:], cos)], -1)
        everywhere = chart[:, None, None].expand_as(turned)
        low.scatter_reduce_(0, everywhere, turned, "amin")
        high.scatter_reduce_(0, everywhere, turned, "amax")
        best = (high - low).prod(-1).argmin(1)
        rows = torch.arange(last - first, device=device)
        low, high = low[rows, best], high[rows, best]
        wide = (high - low).amax(1).clamp_min(1e-12)
        area = areas[first:last]
        s = (area / flat_areas[first:last]).sqrt() * density
        s = torch.minimum(s, (4.0 * area.sqrt() * density).clamp_min(8.0) / wide)  # a long thin one must not fill the texture
        out[starts[first]:starts[last]] = (turned[torch.arange(len(part), device=device), best[chart]] - low[chart]) * s[chart, None]
        angle[first:last], scale[first:last] = best, s
        box[first:last] = ((high - low) * s[:, None]).ceil().long() + padding + 1
        first = last
    return out, turns[angle], scale, box


def _drawn(uvs: torch.Tensor, starts: torch.Tensor, faces: torch.Tensor, chart: torch.Tensor, box: torch.Tensor, padding: int) -> tuple[torch.Tensor, torch.Tensor]:
    """All bitmaps in one row: a flag for each pixel, and where each chart begins."""
    device = uvs.device
    begins = torch.cat([torch.zeros(1, dtype=torch.long, device=device), box.prod(1).cumsum(0)])
    pixels = torch.zeros(int(begins[-1]), dtype=torch.bool, device=device)
    for s in range(0, len(faces), FACES):
        whose = chart[s:s + FACES]
        tri = uvs[faces[s:s + FACES] + starts[whose, None]]
        low = (tri.amin(1).floor().long() - padding).clamp_min(0)
        size = tri.amax(1).ceil().long() + padding - low + 1
        side = 2 ** torch.ceil(torch.log2(size.amax(1).clamp_min(1).float())).long()
        a = tri[:, 0]
        v0, v1 = tri[:, 1] - a, tri[:, 2] - a
        d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
        whole = (d00 * d11 - d01 * d01).clamp(min=1e-20).reciprocal()
        for g in torch.unique(side).tolist():
            steps = torch.arange(g, device=device)
            for n in (side == g).nonzero()[:, 0].split(max(1, PIXELS // (g * g))):
                def each(values: torch.Tensor) -> torch.Tensor:
                    return values[n].view(-1, 1, 1)

                x, y = each(low[:, 0]) + steps.view(1, 1, g), each(low[:, 1]) + steps.view(1, g, 1)
                px, py = x.float() + 0.5 - each(a[:, 0]), y.float() + 0.5 - each(a[:, 1])
                d20 = px * each(v0[:, 0]) + py * each(v0[:, 1])
                d21 = px * each(v1[:, 0]) + py * each(v1[:, 1])
                v = torch.addcmul(each(d11) * d20, each(d01), d21, value=-1) * each(whole)
                w = torch.addcmul(each(d00) * d21, each(d01), d20, value=-1) * each(whole)
                inside = (1.0 - v - w >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
                for _ in range(padding):
                    grown = inside.clone()
                    grown[:, 1:] |= inside[:, :-1]
                    grown[:, :-1] |= inside[:, 1:]
                    grown[:, :, 1:] |= inside[:, :, :-1]
                    grown[:, :, :-1] |= inside[:, :, 1:]
                    inside = grown
                width, height = each(box[whose, 0]), each(box[whose, 1])
                pixels[(each(begins[whose]) + y * width + x)[inside & (x < width) & (y < height)]] = True
    return pixels, begins


def _places(skyline: torch.Tensor, wide: int, high: int, widths: tuple[int, int], step: int, chance: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Places (2, P, 2) to try, for both ways round. The first of them, as many as also returned, are free for certain: they
    lie on top of everything below them."""
    device = skyline.device
    xs, ys = torch.arange(0, max(wide, 1) + 1, step, device=device), torch.arange(0, max(high, 1) + 1, step, device=device)
    n = len(xs)
    on_top = []
    for width in widths:
        span = skyline[:(n - 1) * step + width].view(1, 1, -1).float()
        on_top.append(torch.stack([xs, torch.nn.functional.max_pool1d(span, width, stride=step).view(-1).long()], 1))
    x0, y0 = torch.zeros_like(xs), torch.zeros_like(ys)
    edges = torch.cat([torch.stack([xs, x0], 1), torch.stack([xs, x0 + high], 1), torch.stack([y0, ys], 1), torch.stack([y0 + wide, ys], 1)])
    limit = torch.tensor([max(wide, 1) + 1, max(high, 1) + 1], dtype=chance.dtype, device=device)
    return torch.cat([torch.stack(on_top), edges.expand(2, -1, -1), (chance * limit).long()], 1), n


def _best(atlas: torch.Tensor, pixels: torch.Tensor, box: tuple[int, int], places: torch.Tensor, certain: int, wide: int, high: int) -> tuple[int, int, int]:
    """The free place (x, y, turned) that makes the packed area grow least. `pixels` are the rows and columns of the chart, for
    both ways round (2, K, 2); `box` is its width and height."""
    count = places.shape[1]
    sizes = torch.tensor([box, box[::-1]], device=atlas.device)
    width = (places[..., 0] + sizes[:, :1]).clamp(min=wide)
    height = (places[..., 1] + sizes[:, 1:]).clamp(min=high)
    grown = torch.maximum(width, height) ** 2 + width * height
    sure = grown[:, :certain].reshape(-1)
    fallback = int(sure.argmin())
    grown, places = grown.reshape(-1), places.reshape(-1, 2)

    def chosen(i: int) -> tuple[int, int, int]:
        return (*places[i].tolist(), i // count)

    better = (grown < sure[fallback]).nonzero()[:, 0]
    better = better[torch.argsort(grown[better], stable=True)]
    k = pixels.shape[1]
    if len(better) and k == 0:
        return chosen(int(better[0]))
    row = atlas.shape[1]
    flat = atlas.view(-1)
    offsets = pixels[..., 0] * row + pixels[..., 1]
    begin = places[better, 1] * row + places[better, 0]
    way = better // count
    # most places are ruled out by a few of the chart's pixels already
    left = (~flat[begin[:, None] + offsets[:, ::(k + 127) // 128][way]].any(1)).nonzero()[:, 0] if len(better) else better
    chunk = PIXELS
    while len(left):
        now, left = left[:max(1, chunk // k)], left[max(1, chunk // k):]
        free = ~flat[begin[now][:, None] + offsets[way[now]]].any(1)
        if bool(free.any()):
            return chosen(int(better[now[int(free.long().argmax())]]))
        chunk = min(chunk * 4, 1 << 25)
    n = fallback % certain
    return chosen(fallback // certain * count + n)


def packed(uvs: np.ndarray, starts: np.ndarray, faces: np.ndarray, chart: np.ndarray, areas: np.ndarray, flat_areas: np.ndarray,
           density: float, padding: int, device: torch.device, report: Callable[[float], None] = lambda done: None) -> Packed:
    """Packs charts whose UVs and faces lie one after another. `starts` is the first vertex of each chart, and the end; faces
    count from there. `areas` are the charts' true sizes and `flat_areas` those of their UVs; `density` is in pixels per
    length of the mesh, and `padding` the pixels kept free around each chart."""
    count = len(starts) - 1
    begin = torch.from_numpy(starts).to(device)
    whose = torch.from_numpy(chart).to(device)
    true, flat = (torch.from_numpy(a.clip(min=1e-12)).float().to(device) for a in (areas, flat_areas))
    fitted, angle, scale, box = _fitted(torch.from_numpy(uvs).to(device), starts, true, flat, density, padding)
    drawn, begins = _drawn(fitted, begin, torch.from_numpy(faces).to(device), whose, box, padding)
    at = drawn.nonzero()[:, 0]
    del drawn, fitted
    owner = torch.searchsorted(begins, at, right=True) - 1
    at -= begins[owner]
    y, x = at // box[owner, 0], at % box[owner, 0]
    lowest = torch.full((count, 2), -1, device=device)
    lowest.scatter_reduce_(0, owner[:, None].expand(-1, 2), torch.stack([x, y], 1), "amax")
    pixels = torch.stack([torch.stack([y, x], 1), torch.stack([x, lowest[owner, 1] - y], 1)])
    ends = torch.bincount(owner, minlength=count).cumsum(0).tolist()
    boxes = (lowest + 1).clamp_min(1).tolist()
    del at, owner, x, y

    largest = max(max(b) for b in boxes) + 8
    room = int(math.sqrt(sum(w * h for w, h in boxes)) * 2) + 16 + largest
    atlas = torch.zeros((room, room), dtype=torch.bool, device=device)
    skyline = torch.zeros(room, dtype=torch.long, device=device)  # how far down each column is taken
    chance = torch.rand((count, 2, BY_CHANCE, 2), generator=torch.Generator(device=device).manual_seed(0), device=device)
    spots = np.zeros((count, 3), dtype=np.int64)
    wide = high = 0
    for i, c in enumerate(sorted(range(count), key=lambda c: -(boxes[c][0] * boxes[c][1]))):
        if i % 256 == 0:
            report(i / count)
        if max(wide, high) + largest > len(atlas):
            old, room = atlas, max(wide, high) + largest
            atlas = torch.zeros((room, room), dtype=torch.bool, device=device)
            atlas[:len(old), :len(old)] = old
            skyline = torch.cat([skyline, torch.zeros(room - len(old), dtype=torch.long, device=device)])
        w, h = boxes[c]
        mine = pixels[:, (ends[c - 1] if c else 0):ends[c]]
        places, certain = _places(skyline, wide, high, (w, h), max(1, min(w, h) // 8), chance[i])
        x, y, turned = _best(atlas, mine, (w, h), places, certain, wide, high)
        w, h = (h, w) if turned else (w, h)
        rows, columns = mine[turned].unbind(1)
        atlas[y + rows, x + columns] = True
        wide, high = max(wide, x + w), max(high, y + h)
        skyline.scatter_reduce_(0, x + columns, y + rows + 1, "amax")
        spots[c] = x, y, turned
    return Packed(spots[:, 0], spots[:, 1], spots[:, 2].astype(bool), angle.cpu().numpy().astype(np.float64),
                  scale.cpu().numpy().astype(np.float64), np.array([h for _, h in boxes]), max(wide, high, 1))


def placed(uvs: np.ndarray, chart: np.ndarray, where: Packed) -> np.ndarray:
    """The UVs of all charts in the texture, from 0 to 1. `chart` is that of each vertex."""
    u, v = uvs.astype(np.float64).T
    cos, sin = np.cos(where.angle)[chart], np.sin(where.angle)[chart]
    turned = np.stack([u * cos - v * sin, u * sin + v * cos], axis=1)
    low = np.full((len(where.x), 2), np.inf)
    np.minimum.at(low, chart, turned)
    u, v = ((turned - low[chart]) * where.scale[chart, None]).T
    more = where.turned[chart]
    out = np.stack([np.where(more, where.height[chart] - v, u) + where.x[chart], np.where(more, u, v) + where.y[chart]], axis=1)
    return np.clip(out / where.size, 0.0, 1.0).astype(np.float32)
