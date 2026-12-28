"""Dividing a surface into charts, pieces flat enough to be laid out in a texture.

Written after ComfyUI v0.48.2 (comfy_extras/mesh3d/uv_unwrap/mesh.py and segment.py, GPL-3.0), its segmenter "pec": every
face starts as a chart, and neighbours that face nearly the same way join, all over the mesh at once.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

WIDEST = 1.0  # radians: half the angle that the normals of one chart may span
SMALL = 8  # charts of fewer faces join a neighbour even if they then span up to twice that
NEVER = 1 << 62


@dataclass
class Surface:
    vertices: torch.Tensor  # (V, 3)
    faces: torch.Tensor  # (F, 3)
    beside: torch.Tensor  # (F, 3): the face across the edge from corner i to the next, or -1
    normals: torch.Tensor  # (F, 3), 0 for a face without area
    areas: torch.Tensor  # (F,)


def surface(vertices: torch.Tensor, faces: torch.Tensor) -> Surface:
    """The mesh and which faces lie side by side. An edge of three or more faces joins none of them."""
    first, second = faces.flatten(), faces.roll(-1, 1).flatten()
    key = torch.minimum(first, second) * (len(vertices) + 1) + torch.maximum(first, second)
    _, which, count = torch.unique(key, return_inverse=True, return_counts=True)
    order = torch.argsort(key, stable=True)
    a, b = order[count[which][order] == 2].view(-1, 2).unbind(1)
    beside = torch.full((len(key),), -1, device=faces.device)
    beside[a], beside[b] = b // 3, a // 3
    p, q, r = vertices[faces].unbind(1)
    normal = torch.linalg.cross(q - p, r - p)
    return Surface(vertices, faces, beside.view(-1, 3), normal / normal.norm(dim=1, keepdim=True).clamp_min(1e-20), 0.5 * normal.norm(dim=1))


def _joined(axis_a: torch.Tensor, half_a: torch.Tensor, axis_b: torch.Tensor, half_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The cone that holds two cones of normals: its axis and half its angle."""
    cos = (axis_a * axis_b).sum(-1).clamp(-1.0, 1.0)
    angle = torch.acos(cos)
    low, high = torch.minimum(-half_a, angle - half_b), torch.maximum(half_a, angle + half_b)
    turn = (high + low) * 0.5
    side = axis_b - axis_a * cos[:, None]
    side = side / side.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    axis = axis_a * torch.cos(turn)[:, None] + side * torch.sin(turn)[:, None]
    return axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12), (high - low) * 0.5


def _borders(beside: torch.Tensor, chart: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Every two charts that share an edge, once each, the smaller number first."""
    face = torch.arange(len(beside), device=beside.device).repeat_interleave(3)
    other = beside.flatten()
    there = other >= 0
    a, b = chart[face[there]], chart[other[there]]
    apart = a != b
    a, b = a[apart], b[apart]
    if not len(a):
        return a, b
    count = int(chart.max()) + 1
    key = torch.unique(torch.minimum(a, b) * count + torch.maximum(a, b))
    return key // count, key % count


def _ranked(cost: torch.Tensor) -> torch.Tensor:
    """The costs as whole numbers that differ even for equal ones, by their order."""
    return (torch.clamp(cost * 1e6, max=2e9).long() << 32) | torch.arange(len(cost), device=cost.device)


def _without_small(chart: torch.Tensor, mesh: Surface) -> torch.Tensor:
    device = chart.device
    for _ in range(16):
        count = int(chart.max()) + 1
        sizes = torch.bincount(chart, minlength=count)
        axis = torch.zeros((count, 3), device=device).index_add_(0, chart, mesh.normals * mesh.areas[:, None])
        axis = axis / axis.norm(dim=1, keepdim=True).clamp_min(1e-12)
        half = torch.zeros(count, device=device)
        half.scatter_reduce_(0, chart, torch.acos((mesh.normals * axis[chart]).sum(1).clamp(-1.0, 1.0)), "amax")
        a, b = _borders(mesh.beside, chart)
        if not len(a):
            return chart
        cost = _joined(axis[a], half[a], axis[b], half[b])[1]
        rank = _ranked(cost)
        best = torch.full((count,), NEVER, device=device)
        for end in (a, b):
            asks = (sizes[end] < SMALL) & (cost <= 2.0 * WIDEST)
            best.scatter_reduce_(0, end[asks], rank[asks], "amin")
        small = (best < NEVER).nonzero()[:, 0]
        if not len(small):
            return chart
        edge = best[small] & 0xFFFFFFFF
        into = torch.where(a[edge] == small, b[edge], a[edge])
        wish = torch.arange(count, device=device)
        goes = wish.clone()
        wish[small] = into
        keep = (wish[into] == into) | (small > into)  # so that no two go round in a circle
        goes[small[keep]] = into[keep]
        while not torch.equal(goes[goes], goes):
            goes = goes[goes]
        chart = torch.unique(goes[chart], return_inverse=True)[1]
    return chart


def charts(mesh: Surface, report: Callable[[float], None] = lambda done: None) -> torch.Tensor:
    """The chart of each face, numbered from 0. In every round each chart joins the neighbour that widens its cone of normals
    least, if that one wants the same."""
    count, device = len(mesh.faces), mesh.faces.device
    chart = torch.arange(count, device=device)
    axis, half = mesh.normals.clone(), torch.zeros(count, device=device)
    left = count
    while True:
        a, b = _borders(mesh.beside, chart)
        if not len(a):
            break
        joined, cost = _joined(axis[a], half[a], axis[b], half[b])
        rank = _ranked(cost)
        best = torch.full((count,), NEVER, device=device).scatter_reduce_(0, a, rank, "amin").scatter_reduce_(0, b, rank, "amin")
        join = (best[a] == rank) & (best[b] == rank) & (cost <= WIDEST)
        a, b = a[join], b[join]
        if not len(a):
            break
        axis[a], half[a] = joined[join], cost[join]
        goes = torch.arange(count, device=device)
        goes[b] = a
        chart = goes[chart]
        left -= len(a)
        report(1.0 - left / count)
    if count:
        chart = _without_small(chart, mesh)
    return torch.unique(chart, return_inverse=True)[1]
