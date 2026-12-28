"""One closed surface from a messy one.

Written after the node RemeshMesh of ComfyUI v0.48.2 (comfy_extras/nodes_mesh_postprocess.py and
mesh3d/postprocess/remesh.py, GPL-3.0) with its sign mode "solid" and vertices in the middle of their crossings; `remesh`
stands for it. The method is narrow-band dual contouring as in CuMesh, on a distance whose sign comes from solid.py.

A grid of `resolution` cells a side lies over the cube from -0.5 to 0.5. Only cells near the surface are kept (the band), as
sorted keys. Each corner of theirs gets its distance to the surface, negative inside, and wherever the sign changes along
an edge of the grid, the four cells around that edge give two triangles.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from .files import Mesh
from .nearest import Tree
from .solid import partition, tet_finder
from .topology import edge_keys, large_parts, split_sheets, used_only

Report = Callable[[float], None]  # told how much is done, from 0 to 1

CELLS = 1 << 21  # cells at once, where all eight corners of each are looked up
POINTS = 1 << 21  # points at once
CORNERS = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1))
EDGES = ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7))  # four along x, y and z each
OWN_EDGES = (0, 4, 8)  # the three edges at a cell's first corner
AROUND = (((0, 0, 0), (0, -1, 0), (0, -1, -1), (0, 0, -1)),  # the four cells around an edge along x, y and z, all wound alike
          ((0, 0, 0), (0, 0, -1), (-1, 0, -1), (-1, 0, 0)),
          ((0, 0, 0), (-1, 0, 0), (-1, -1, 0), (0, -1, 0)))


@dataclass
class Grid:
    """Cells and corners by number: x, y and z on the lattice of corners, counted row by row."""

    resolution: int
    scale: float  # its side in the mesh's numbers
    centre: torch.Tensor

    def __post_init__(self) -> None:
        device = self.centre.device
        self.corners = torch.tensor(CORNERS, device=device)
        self.edges = torch.tensor(EDGES, device=device)
        self.around = torch.tensor(AROUND, device=device)
        self.corner_keys = self.key(self.corners)

    def key(self, at: torch.Tensor) -> torch.Tensor:
        row = self.resolution + 1
        return (at[..., 0] * row + at[..., 1]) * row + at[..., 2]

    def at(self, keys: torch.Tensor) -> torch.Tensor:
        row = self.resolution + 1
        return torch.stack([keys // (row * row), keys // row % row, keys % row], dim=1)

    def place(self, at: torch.Tensor) -> torch.Tensor:
        return (at.float() / self.resolution - 0.5) * self.scale + self.centre


def cut_long(triangles: torch.Tensor, longest: float) -> torch.Tensor:
    """The triangles (F, 3, 3), halved across their longest edge until none is longer."""
    while True:
        lengths = (triangles.roll(-1, 1) - triangles).norm(dim=-1)
        long = lengths.amax(1) > longest
        if not bool(long.any()):
            return triangles
        first = lengths[long].argmax(1)
        turn = (torch.arange(3, device=first.device)[None] + first[:, None]) % 3
        a, b, c = torch.gather(triangles[long], 1, turn[..., None].expand(-1, -1, 3)).unbind(1)
        middle = 0.5 * (a + b)
        triangles = torch.cat([triangles[~long], torch.stack([a, middle, c], 1), torch.stack([middle, b, c], 1)])


def cells_near(tree: Tree, grid: Grid, reach: float) -> torch.Tensor:
    """The sorted keys of all cells that come within `reach` of the surface, found from coarse to fine."""
    size = grid.resolution
    while size > 32 and size % 2 == 0:
        size //= 2
    steps = torch.arange(size, device=grid.centre.device)
    cells = torch.stack(torch.meshgrid(steps, steps, steps, indexing="ij"), dim=-1).reshape(-1, 3)
    while True:
        limit = 0.87 * grid.scale / size + reach
        middles = ((cells.float() + 0.5) / size - 0.5) * grid.scale + grid.centre
        cells = cells[tree.touches(middles, limit)]
        if size >= grid.resolution:
            return grid.key(cells).sort().values
        size *= 2
        cells = (cells[:, None] * 2 + grid.corners).reshape(-1, 3)


def missing(keys: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
    """Those of the wanted keys that the sorted keys lack."""
    place = torch.searchsorted(keys, wanted).clamp(max=len(keys) - 1)
    return wanted[keys[place] != wanted]


def merged(keys: torch.Tensor, new_keys: torch.Tensor, *columns: tuple[torch.Tensor, torch.Tensor]) -> list[torch.Tensor]:
    """Two sorted lists of keys, with none in both, as one; each column (old, new) follows its keys. Not sorting them again
    saves much memory."""
    columns = ((keys, new_keys), *columns)
    count = len(keys) + len(new_keys)
    out = [torch.empty((count, *old.shape[1:]), dtype=old.dtype, device=old.device) for old, _ in columns]
    place = torch.searchsorted(keys, new_keys) + torch.arange(len(new_keys), device=keys.device)
    for whole, (_, new) in zip(out, columns):
        whole[place] = new
    for s in range(0, len(keys), POINTS):
        part = keys[s:s + POINTS]
        place = torch.searchsorted(new_keys, part) + torch.arange(s, s + len(part), device=keys.device)
        for whole, (old, _) in zip(out, columns):
            whole[place] = old[s:s + POINTS]
    return out


def corners_of(cells: torch.Tensor, grid: Grid) -> torch.Tensor:
    return torch.unique(torch.cat([torch.unique(cells[s:s + CELLS, None] + grid.corner_keys) for s in range(0, len(cells), CELLS)]))


def contour(cells: torch.Tensor, corners: torch.Tensor, values: torch.Tensor, grid: Grid, faces: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """The surface where the values at the corners change sign: a vertex for each cell it passes through, in the middle of
    where it crosses the cell's edges, and the faces, which look to the positive side. The band holds every corner of its cells."""
    device = cells.device

    def crossed(part: torch.Tensor):
        value = values[torch.searchsorted(corners, part[:, None] + grid.corner_keys)]
        first, second = value[:, grid.edges[:, 0]], value[:, grid.edges[:, 1]]
        return first, second, first * second < 0

    cells = cells[torch.cat([crossed(cells[s:s + CELLS])[2].any(1) for s in range(0, len(cells), CELLS)])]
    vertices = torch.empty((len(cells), 3), device=device)
    owners, axes, flips = [], [], []
    for s in range(0, len(cells), CELLS):
        part = cells[s:s + CELLS]
        first, second, crosses = crossed(part)
        share = (first / (first - second + 1e-20)).clamp(0.0, 1.0)
        at = grid.at(part)
        total = torch.zeros((len(part), 3), device=device)
        for e, (a, b) in enumerate(EDGES):
            spot = torch.lerp(grid.place(at + grid.corners[a]), grid.place(at + grid.corners[b]), share[:, e:e + 1])
            total += spot * crosses[:, e:e + 1]
        vertices[s:s + CELLS] = total / crosses.sum(1, keepdim=True)
        cell, axis = crosses[:, OWN_EDGES].nonzero(as_tuple=True)
        owners.append(cell + s)
        axes.append(axis)
        flips.append(first[:, OWN_EDGES][cell, axis] > 0)
    if not faces or not len(cells):
        return vertices, torch.empty((0, 3), dtype=torch.long, device=device)
    owners, axes, flips = torch.cat(owners), torch.cat(axes), torch.cat(flips)
    offsets = grid.key(grid.around)
    out = []
    for axis in range(3):
        mine = axes == axis
        firsts, seconds = [], []
        for owner, flip in zip(owners[mine].split(CELLS), flips[mine].split(CELLS)):
            wanted = cells[owner, None] + offsets[axis]
            quad = torch.searchsorted(cells, wanted).clamp(max=len(cells) - 1)
            whole = (cells[quad] == wanted).all(1)
            quad, flip = quad[whole], flip[whole]
            p = vertices[quad]
            turn = (p[:, 1] - p[:, 3]).norm(dim=-1) < (p[:, 0] - p[:, 2]).norm(dim=-1)  # cut along the shorter diagonal
            quad = torch.where(turn[:, None], quad.roll(-1, dims=1), quad)
            flip = flip[:, None]
            firsts.append(torch.where(flip, quad[:, [0, 2, 1]], quad[:, [0, 1, 2]]))
            seconds.append(torch.where(flip, quad[:, [0, 3, 2]], quad[:, [0, 2, 3]]))
        out += firsts + seconds
    return vertices, torch.cat(out)


def close_band(cells: torch.Tensor, corners: torch.Tensor, values: torch.Tensor, field: Callable[[torch.Tensor], torch.Tensor],
               grid: Grid) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Adds every missing cell around an edge where the sign changes, so that the surface has no holes. `field` gives the
    values of new corners."""
    axis_of = torch.arange(3, device=cells.device).repeat_interleave(4)
    while True:
        found = []
        for s in range(0, len(cells), CELLS):
            part = cells[s:s + CELLS]
            inside = values[torch.searchsorted(corners, part[:, None] + grid.corner_keys)] < 0
            cell, edge = (inside[:, grid.edges[:, 0]] != inside[:, grid.edges[:, 1]]).nonzero(as_tuple=True)
            beside = ((grid.at(part)[cell] + grid.corners[grid.edges[edge, 0]])[:, None] + grid.around[axis_of[edge]]).reshape(-1, 3)
            beside = beside[((beside >= 0) & (beside < grid.resolution)).all(1)]
            found.append(missing(cells, torch.unique(grid.key(beside))))
        new = torch.unique(torch.cat(found))
        if not len(new):
            return cells, corners, values
        cells = merged(cells, new)[0]
        new = missing(corners, corners_of(new, grid))
        if len(new):
            corners, values = merged(corners, new, (values, by_parts(field, new, grid)))


def by_parts(field: Callable[..., torch.Tensor], corners: torch.Tensor, grid: Grid, *more: torch.Tensor) -> torch.Tensor:
    return torch.cat([field(grid.place(grid.at(corners[s:s + POINTS])), *(m[s:s + POINTS] for m in more)) for s in range(0, len(corners), POINTS)])


def smoothed(vertices: torch.Tensor, faces: torch.Tensor, rounds: int) -> torch.Tensor:
    """Taubin's smoothing: each round pulls every vertex to the middle of its neighbours and then a little more back out,
    which takes the steps of the grid away and leaves the size."""
    count = len(vertices)
    keys = torch.unique_consecutive(edge_keys(faces, count))
    a, b = keys // (count + 1), keys % (count + 1)
    neighbours = torch.bincount(torch.cat([a, b]), minlength=count).to(vertices.dtype)[:, None]
    for _ in range(rounds):
        for strength in (0.5, -0.53):
            total = torch.zeros_like(vertices).index_add_(0, a, vertices[b]).index_add_(0, b, vertices[a])
            vertices = vertices + strength * (total / neighbours.clamp_min(1.0) - vertices) * (neighbours > 0)
    return vertices


def _solid_surface(triangles: torch.Tensor, grid: Grid, reach: float, fill: float, report: Report) -> tuple[torch.Tensor, torch.Tensor]:
    cell = grid.scale / grid.resolution
    tree = Tree(triangles)
    cells = cells_near(tree, grid, reach)
    corners = corners_of(cells, grid)
    report(0.2)
    # the surface `reach` away from the mesh, on both of its sides, is what gets divided into inside and outside
    away = by_parts(lambda p: tree.nearest(p)[0], corners, grid)
    shell = contour(cells, corners, away - reach, grid, faces=False)[0]
    del away
    if not len(shell):
        return shell, torch.empty((0, 3), dtype=torch.long, device=shell.device)
    tets, solid, boundary = partition(shell, tree, reach, fill)
    find = tet_finder(tets)
    del shell, tets
    report(0.5)
    # where the solid closes an opening, its boundary crosses open space: the band has to go there as well
    boundary_tree = Tree(cut_long(boundary, 4.0 * cell))
    cells = merged(cells, missing(cells, cells_near(boundary_tree, grid, reach)))[0]
    corners = corners_of(cells, grid)

    def dilated(points: torch.Tensor) -> torch.Tensor:
        """The distance to the solid made `reach` larger. Only its sign is exact everywhere."""
        distance, nearest, _ = tree.nearest(points)
        inside = distance < reach
        out = ~inside
        p, d = points[out], distance[out]
        # the tets only follow the shell roughly, so close to it they are asked one `reach` further out
        probe = torch.where((d < 2 * reach)[:, None], p + reach * torch.nn.functional.normalize(p - nearest[out], dim=-1), p)
        tet = find(probe)
        inside[out] = (tet >= 0) & solid[tet.clamp(min=0)]
        at = ((points - grid.centre) / grid.scale + 0.5) * grid.resolution
        inside &= ((at > 0.5) & (at < grid.resolution - 0.5)).all(1)  # there are no cells past the end of the grid
        size = (distance - reach).abs()
        far = distance >= 2 * reach
        size[far] = boundary_tree.nearest(points[far])[0]
        return torch.where(inside, -1.0, 1.0) * size.clamp(min=1e-6 * cell)

    values = by_parts(dilated, corners, grid)
    cells, corners, values = close_band(cells, corners, values, dilated, grid)
    report(0.7)
    shrink = reach - 0.5 * cell
    if shrink > 0:  # back to half a cell from the mesh; what has grown together meanwhile, creases and cracks, stays closed
        vertices, faces = contour(cells, corners, values, grid)
        larger = Tree(vertices[faces])
        del vertices, faces

        def eroded(points: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
            value = torch.where(sign < 0, -1.0, 1.0) * larger.nearest(points)[0] + shrink
            return value.masked_fill(value == 0, 1e-6 * cell)  # 0 has no sign

        values = by_parts(eroded, corners, grid, values)
        cells, corners, values = close_band(cells, corners, values, lambda p: eroded(p, dilated(p)), grid)
    report(0.9)
    return contour(cells, corners, values, grid)


def remesh(mesh: Mesh, resolution: int = 768, fill: float = 20.0, band: float = 1.0, smooth: int = 20, smallest: float = 0.01,
           device: str | torch.device = "cuda", report: Report = lambda done: None) -> Mesh:
    """One watertight surface around the mesh, without double walls, inner faces and small holes; only its form is kept.

    `resolution`: cells along a side of the grid. `fill`: what it costs to close an opening, against following the surface; 0
    puts a lid on a cup. `band`: in cells, how wide the gaps are that get bridged. `smooth`: rounds of smoothing.
    `smallest`: parts with fewer faces than this share of the largest part's are dropped. The mesh lies in the cube from -0.5
    to 0.5 or is fitted into it for the time; the result is where the mesh was, on the CPU, half a cell larger."""
    device = torch.device(device)
    vertices, faces = mesh.vertices.to(device).float(), mesh.faces.to(device).long()
    broken = ~(vertices.abs() < 1e38).all(1)
    vertices, faces = used_only(vertices, faces[~broken[faces].any(1)])
    if not len(faces):
        return Mesh(vertices.cpu(), faces.int().cpu())
    scale = (resolution + 3.0 * band) / resolution
    centre = torch.zeros(3, device=device)
    low, high = vertices.amin(0), vertices.amax(0)
    size = float((high - low).max())
    fitted = size > 0 and (float(torch.maximum(-low, high).max()) > 0.51 or size < 0.5)
    if fitted:
        middle, cell = 0.5 * (low + high), scale / resolution
        span = (resolution - 2 * (math.ceil(band) + 1)) * cell
        vertices = (vertices - middle) / size * span
        centre = centre + ((resolution / 2 - 0.25) % 1) * cell  # a flat side on a plane of the grid would cross nothing
    grid = Grid(resolution, scale, centre)
    triangles = cut_long(vertices[faces], 4.0 * scale / resolution)
    vertices, faces = _solid_surface(triangles, grid, band * scale / resolution, fill, report)
    if len(faces):
        faces, source = split_sheets(vertices, faces)
        vertices = vertices[source]
        if smallest > 0:
            faces = large_parts(faces, len(vertices), smallest)
        if smooth:
            vertices = smoothed(vertices, faces, smooth)
        vertices, faces = used_only(vertices, faces)
    if fitted:
        vertices = vertices / span * size + middle
    report(1.0)
    return Mesh(vertices.cpu(), faces.int().cpu())
