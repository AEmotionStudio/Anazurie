"""The nearest place on a mesh, for many points at once, on plain PyTorch.

Stands for the search trees of ComfyUI v0.48.2 (comfy-kitchen's compiled mesh_bvh and closest_point_on_mesh, and their
PyTorch stand-ins in comfy_extras/nodes_mesh_postprocess.py, GPL-3.0). The answers are the same: both are exact. The
triangles are sorted along a Morton curve and each has a box; each WIDTH neighbours share a larger one, and so on. Very
many points go down this tree together, a level at a time, which takes few and large steps on a graphics card.
"""

from __future__ import annotations

import torch

WIDTH = 4  # boxes, or triangles, under each box
BESIDE = 4  # triangles before and after a point on the curve that are tried first
CHUNK = 1 << 20  # points at once
PAIRS = 1 << 22  # pairs of a point and a box at once


def point_triangle(points: torch.Tensor, triangles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The nearest place on each triangle (N, 3, 3) to its own point (N, 3), and the squared distance (Ericson's regions)."""
    a, b, c = triangles.unbind(1)
    ab, ac = b - a, c - a
    ap, bp, cp = points - a, points - b, points - c
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    whole = va + vb + vc + 1e-20
    nearest = a + (vb / whole)[:, None] * ab + (vc / whole)[:, None] * ac
    regions = (  # later ones win
        ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), b + ((d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-20))[:, None] * (c - b)),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + (d2 / (d2 - d6 + 1e-20))[:, None] * ac),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + (d1 / (d1 - d3 + 1e-20))[:, None] * ab),
        ((d6 >= 0) & (d5 <= d6), c), ((d3 >= 0) & (d4 <= d3), b), ((d1 <= 0) & (d2 <= 0), a))
    for inside, place in regions:
        nearest = torch.where(inside[:, None], place, nearest)
    return nearest, (points - nearest).square().sum(-1)


def _spread(v: torch.Tensor) -> torch.Tensor:
    """The low 21 bits of v, each followed by two zeros."""
    for shift, mask in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
        v = (v | (v << shift)) & mask
    return v


class Tree:
    """Triangles (F, 3, 3), ready to be asked for the nearest one."""

    def __init__(self, triangles: torch.Tensor) -> None:
        low, high = triangles.amin(1), triangles.amax(1)
        middle = (low + high) * 0.5
        self.low = middle.amin(0)
        self.span = (middle.amax(0) - self.low).clamp_min(1e-12)
        self.codes, self.order = self._codes(middle).sort()
        self.triangles = triangles[self.order]
        boxes = torch.stack([low, -high], 1)[self.order]  # both halves are smallest values this way
        self.levels = [boxes]  # from one box for each triangle to few large ones
        while len(boxes) > WIDTH:
            count = -(-len(boxes) // WIDTH)
            boxes = torch.cat([boxes, boxes[-1:].expand(count * WIDTH - len(boxes), -1, -1)]).view(count, WIDTH, 2, 3).amin(1)
            self.levels.append(boxes)

    def _codes(self, points: torch.Tensor) -> torch.Tensor:
        q = (((points - self.low) / self.span).clamp(0, 1) * ((1 << 21) - 1)).long()
        return _spread(q[:, 0]) << 2 | _spread(q[:, 1]) << 1 | _spread(q[:, 2])

    def nearest(self, points: torch.Tensor, within: float = float("inf")) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per point the distance to the mesh, the nearest place on it and the number of its triangle. Where nothing lies
        `within` that distance: infinity, the point itself and -1."""
        distance = torch.empty(len(points), dtype=points.dtype, device=points.device)
        place = torch.empty_like(points)
        triangle = torch.empty(len(points), dtype=torch.long, device=points.device)
        for part in self._codes(points).argsort().split(CHUNK):  # neighbours together, which reads memory in order
            distance[part], place[part], triangle[part] = self._search(points[part], within)
        return distance, place, triangle

    def touches(self, points: torch.Tensor, reach: float) -> torch.Tensor:
        """Whether the mesh comes closer to each point than `reach`. Quicker than asking how close."""
        out = torch.cat([self._first_try(p)[2] < reach * reach for p in points.split(CHUNK)])
        rest = (~out).nonzero()[:, 0]
        out[rest] = self.nearest(points[rest], within=reach)[0] < reach
        return out

    def _first_try(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The nearest of a few triangles beside each point on the curve, which is near if not the nearest of all: its number, the
        place on it and the squared distance."""
        middle = torch.searchsorted(self.codes, self._codes(points))
        triangle = middle.clamp(max=len(self.codes) - 1)
        place, best = point_triangle(points, self.triangles[triangle])
        for step in (*range(-BESIDE, 0), *range(1, BESIDE + 1)):
            other = (middle + step).clamp(0, len(self.codes) - 1)
            spot, squared = point_triangle(points, self.triangles[other])
            nearer = squared < best
            triangle, best = torch.where(nearer, other, triangle), torch.where(nearer, squared, best)
            place = torch.where(nearer[:, None], spot, place)
        return triangle, place, best

    @staticmethod
    def _gaps(box: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """The squared distance from points to boxes: nothing in a box is nearer."""
        return ((box[:, 0] - points).clamp_min(0) + (points + box[:, 1]).clamp_min(0)).square().sum(-1)

    @staticmethod
    def _reach(box: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """A squared distance within which each box surely has something: every side of a box is touched from within."""
        first, second = (points - box[:, 0]).square(), (points + box[:, 1]).square()
        far = torch.maximum(first, second)
        return (far.sum(-1, keepdim=True) - far + torch.minimum(first, second)).amin(-1) * (1 + 1e-5) + 1e-12  # rounding must not rule out the right one

    def _search(self, points: torch.Tensor, within: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n, total, top, device = len(points), len(self.triangles), len(self.levels[-1]), points.device
        triangle, place, best = self._first_try(points)
        far = best > within * within
        best[far], triangle[far], place[far] = within * within, total, points[far]
        bound = best.clone()
        below = torch.arange(WIDTH, dtype=torch.int32, device=device)
        everyone = torch.arange(n, dtype=torch.int32, device=device).repeat_interleave(top)
        boxes = torch.arange(top, dtype=torch.int32, device=device).repeat(n)
        waiting = [(len(self.levels) - 1, who, node) for who, node in zip(everyone.split(PAIRS), boxes.split(PAIRS))]
        while waiting:
            level, who, node = waiting.pop()
            box, p = self.levels[level][node], points[who]
            gap = self._gaps(box, p)
            near = (gap <= bound[who]).nonzero()[:, 0]
            who, node = who[near], node[near]
            if level:
                bound.scatter_reduce_(0, who.long(), self._reach(box[near], p[near]), "amin")
                near = (gap[near] <= bound[who]).nonzero()[:, 0]
                node = (node[near, None] * WIDTH + below).reshape(-1)
                real = (node < len(self.levels[level - 1])).nonzero()[:, 0]
                who = who[near].repeat_interleave(WIDTH)[real]
                waiting += [(level - 1, w, k) for w, k in zip(who.split(PAIRS), node[real].split(PAIRS))]
                continue
            who, node = who.long(), node.long()
            spot, squared = point_triangle(p[near], self.triangles[node])
            before = best.clone()
            best.scatter_reduce_(0, who, squared, "amin")
            triangle[best < before] = total
            won = (squared == best[who]).nonzero()[:, 0]
            who, node, spot = who[won], node[won], spot[won]
            triangle.scatter_reduce_(0, who, node, "amin")  # of several as near, always the same
            won = node == triangle[who]
            place[who[won]] = spot[won]
            bound = torch.minimum(bound, best)
        hit = triangle < total
        return torch.where(hit, best.sqrt(), float("inf")), place, torch.where(hit, self.order[triangle.clamp(max=total - 1)], -1)
