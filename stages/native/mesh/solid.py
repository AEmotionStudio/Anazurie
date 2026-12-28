"""Inside and outside of a surface that has holes, double walls and loose sheets.

Written after ComfyUI v0.48.2 (comfy_extras/mesh3d/postprocess/remesh.py, GPL-3.0), which follows CelloCut
(arXiv 2605.17853). The space around the surface is filled with tetrahedra. Those at the surface are solid and all space
beyond the last ones is outside; the rest go to one or the other so that the border between the two has the smallest area,
where following the surface is much cheaper than crossing open space.

ComfyUI builds the tetrahedra and finds the border with the compiled comfy-kitchen. Here scipy's Delaunay builds them, on the
CPU, and `smallest_cut` finds the border in PyTorch. ComfyUI's tetrahedra also reach out to four far corners; here
everything past the last ones is one single outside, which comes to the same.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from scipy.spatial import Delaunay

from .nearest import Tree

TETS = 1 << 21  # at once
FACES = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))  # each lies across from the corner of the same number


@dataclass
class Tets:
    points: torch.Tensor  # (P, 3), 64-bit: with 32 bits, flat tetrahedra seem to hold points far away from them
    corners: torch.Tensor  # (T, 4)
    beside: torch.Tensor  # (T, 4), the one behind each face, or -1


def smallest_cut(beside: torch.Tensor, pipes: torch.Tensor, solid: torch.Tensor, outside: torch.Tensor, relabel: int = 64) -> torch.Tensor:
    """Which nodes stay with "solid" when it is cut from "outside" at the least cost (push-relabel, all nodes at once).

    `beside` (N, 4) are the neighbours of each node, -1 for none, and `pipes` (N, 4) what it costs to part from each, the
    same from both sides. `solid` and `outside` (N,) are the costs of parting a node from those two."""
    n = len(beside)
    device = beside.device
    top = n + 2
    there = beside >= 0
    other = beside.clamp(min=0)
    back = (beside[other] == torch.arange(n, device=device)[:, None, None]).int().argmax(-1)  # which neighbour of the other this is
    least = 1e-12 * float(pipes.max()) if pipes.numel() else 0.0
    room = torch.where(there, pipes, 0.0)
    drain, excess = outside.clone(), solid.clone()

    def heights() -> torch.Tensor:
        """How many steps each node is from where it can still drain to; `top` if it cannot."""
        height = torch.full((n,), top, device=device)
        front = drain > least
        height[front] = 1
        step = 1
        while bool(front.any()):
            step += 1
            front = ((room > least) & front[other]).any(1) & (height == top)
            height[front] = step
        return height

    height = heights()
    rounds = 0
    while bool(((excess > least) & (height < top)).any()):
        amount = torch.where((excess > least) & (height == 1) & (drain > least), torch.minimum(excess, drain), 0.0)
        excess, drain = excess - amount, drain - amount
        for k in range(4):
            to = other[:, k]
            go = ((excess > least) & (height < top) & (room[:, k] > least) & (height == height[to] + 1)).nonzero()[:, 0]
            amount = torch.minimum(excess[go], room[go, k])
            excess[go] -= amount
            room[go, k] -= amount
            room[to[go], back[go, k]] += amount
            excess.index_add_(0, to[go], amount)
        stuck = (excess > least) & (height < top)
        lowest = torch.where(room > least, height[other], top).amin(1)
        lowest = torch.where(drain > least, 0, lowest)
        height = torch.where(stuck, torch.maximum(height, (lowest + 1).clamp(max=top)), height)
        rounds += 1
        if rounds % relabel == 0:
            height = heights()
    return heights() >= top


def tet_finder(tets: Tets, longest: int = 1024) -> Callable[[torch.Tensor], torch.Tensor]:
    """A function that says which tetrahedron holds each point, or -1. It walks there from the nearest corner, leaving each
    tetrahedron through a face that the point is beyond, picked by chance so that it cannot go round in circles."""
    points, corners, beside = tets.points, tets.corners, tets.beside
    device, count = points.device, len(corners)
    faces = torch.tensor(FACES, device=device)
    normal = torch.empty((count, 4, 3), dtype=points.dtype, device=device)
    offset, across = torch.empty((2, count, 4), dtype=points.dtype, device=device)
    for s in range(0, count, TETS):
        part = corners[s:s + TETS]
        face = part[:, faces].sort(-1).values  # sorted, so that both sides of a face get the very same plane
        a = points[face[..., 0]]
        n = torch.cross(points[face[..., 1]] - a, points[face[..., 2]] - a, dim=-1)
        d = (n * a).sum(-1)
        normal[s:s + TETS], offset[s:s + TETS] = n, d
        across[s:s + TETS] = (n * points[part]).sum(-1) - d
    for s in range(0, count, TETS):
        near = beside[s:s + TETS]
        other = near.clamp(min=0)
        back = (beside[other] == torch.arange(s, s + len(near), device=device)[:, None, None]).int().argmax(-1)
        theirs, ours = across[other, back], across[s:s + TETS]
        # inwards is where the corner across lies; of the two sides the one with the farther corner is surer of it
        inward = torch.where((near >= 0) & (theirs.abs() > ours.abs()), torch.where(theirs > 0, -1.0, 1.0), torch.where(ours >= 0, 1.0, -1.0))
        normal[s:s + TETS] *= inward[..., None]
        offset[s:s + TETS] *= inward
    del across
    tet_at = torch.full((len(points),), -1, device=device)
    tet_at[corners.reshape(-1)] = torch.arange(count, device=device).repeat_interleave(4)
    used = (tet_at >= 0).nonzero()[:, 0]
    tree = Tree(points[used].float()[:, None].expand(-1, 3, -1))
    chance = torch.Generator(device=device).manual_seed(0)

    def find(wanted: torch.Tensor) -> torch.Tensor:
        at = tet_at[used[tree.nearest(wanted)[2]]]
        wanted = wanted.to(points.dtype)
        found = torch.full((len(wanted),), -1, device=device)
        walking = torch.arange(len(wanted), device=device)
        for _ in range(longest):
            if not len(walking):
                break
            tet = at[walking]
            beyond = (normal[tet] * wanted[walking][:, None]).sum(-1) < offset[tet]
            here = ~beyond.any(1)
            found[walking[here]] = tet[here]
            way = torch.where(beyond, torch.rand(beyond.shape, device=device, generator=chance), -1.0).argmax(1)
            step = beside[tet, way]
            goes_on = ~here & (step >= 0)
            walking = walking[goes_on]
            at[walking] = step[goes_on]
        return found

    return find


def _sites(shell: torch.Tensor, tree: Tree, reach: float) -> torch.Tensor:
    """A few of the shell's vertices: one for each block of 4 cells and each way the shell faces there, so that both sides of a
    thin sheet keep theirs. Moved a little by chance, since points on one plane are hard to build tetrahedra from."""
    device = shell.device
    away = shell - tree.nearest(shell)[1]
    axis = away.abs().argmax(1)
    facing = axis * 2 + (away.gather(1, axis[:, None])[:, 0] < 0).long()
    block = torch.floor(shell / (4 * reach)).long()
    block -= block.amin(0)
    span = block.amax(0) + 1
    group = torch.unique(((block[:, 0] * span[1] + block[:, 1]) * span[2] + block[:, 2]) * 6 + facing, return_inverse=True)[1]
    first = torch.full((int(group.max()) + 1,), len(shell), device=device)
    sites = shell[first.scatter_reduce(0, group, torch.arange(len(shell), device=device), "amin")]
    chance = torch.Generator(device=device).manual_seed(0)
    return sites + (torch.rand(sites.shape, generator=chance, device=device, dtype=sites.dtype) * 2 - 1) * (1e-3 * reach)


def partition(shell: torch.Tensor, tree: Tree, reach: float, fill: float) -> tuple[Tets, torch.Tensor, torch.Tensor]:
    """The space around the shell in tetrahedra, whether each is solid, and the border between solid and not as triangles
    (B, 3, 3) that face outwards. `tree` holds the surface that the shell lies `reach` away from."""
    device = shell.device
    built = Delaunay(_sites(shell, tree, reach).cpu().double().numpy(), qhull_options="Qbb Qc Qz Q12 Qt Q5")
    tets = Tets(*(torch.from_numpy(a).to(device) for a in (built.points, built.simplices.astype("int64"), built.neighbors.astype("int64"))))
    count = len(tets.corners)
    faces = torch.tensor(FACES, device=device)
    area = torch.empty((count, 4), dtype=tets.points.dtype, device=device)
    at_surface = torch.empty(count, dtype=torch.bool, device=device)
    for s in range(0, count, TETS):
        part = tets.corners[s:s + TETS]
        a, b, c = tets.points[part[:, faces]].unbind(2)
        area[s:s + TETS] = 0.5 * torch.cross(b - a, c - a, dim=-1).norm(dim=-1)
        at_surface[s:s + TETS] = tree.touches(tets.points[part].mean(1).to(shell.dtype), 0.95 * reach)
    beside = tets.beside
    alike = torch.where(beside >= 0, at_surface[:, None] == at_surface[beside.clamp(min=0)], ~at_surface[:, None])  # behind the last ones is open space
    cost = area * torch.where(alike, 1.0 + fill, 1.0)
    free = ~at_surface
    number = torch.full((count,), -1, device=device)
    number[free] = torch.arange(int(free.sum()), device=device)
    near, cost = beside[free], cost[free]
    other = near.clamp(min=0)
    to_free = (near >= 0) & free[other]
    solid = at_surface.clone()
    solid[free] = smallest_cut(torch.where(to_free, number[other], -1), torch.where(to_free, cost, 0.0).float(),
                               torch.where((near >= 0) & at_surface[other], cost, 0.0).sum(1).float(),
                               torch.where(near < 0, cost, 0.0).sum(1).float())
    tet, face = (solid[:, None] & ((beside < 0) | ~solid[beside.clamp(min=0)])).nonzero(as_tuple=True)
    border = tets.points[tets.corners[tet].gather(1, faces[face])]
    a, b, c = border.unbind(1)
    inwards = (torch.cross(b - a, c - a, dim=-1) * (tets.points[tets.corners[tet, face]] - a)).sum(-1) > 0
    border = torch.where(inwards[:, None, None], border[:, [0, 2, 1]], border)
    return tets, solid, border.to(shell.dtype)
