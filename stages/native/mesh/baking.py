"""Putting colours into the texture of a mesh.

Written after ComfyUI v0.48.2 (comfy_extras/nodes_mesh_postprocess.py, GPL-3.0). `bake_from_voxels` stands for the node
BakeTextureFromVoxel, `bake_from_views` for BakeTextureFromViews and `apply_textures` for ApplyTextureToMesh.

One thing differs from ComfyUI on purpose, in `_gaps`: ComfyUI also drops paint in the background's colour next to every
step in depth. White paint beside an eyelid is an eye, though, so here it is dropped along the outer outline only.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from scipy import ndimage

from .camera import Camera
from .files import Mesh
from .nearest import Tree
from .raster import laid_out, seen_from
from .rendering import at_uvs
from .uvs import within_square

Report = Callable[[float], None]  # told how much is done, from 0 to 1

CHUNK = 1 << 22  # texels at once
ROWS = 512  # rows of a texture at once
FINEST = 2048  # views are asked at most this finely which places they show; larger ones add colour, not form
FROM_SURFACE = 1024  # and the texture at most this finely how far the mesh is off the shape it was made from
FADE = 12  # pixels from an outline over which a view gains its full weight


def spread(picture: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """The picture (H, W, C) with each unknown pixel taking the colour of the nearest known one (jump flooding).
    The picture itself is changed."""
    if not bool(known.any()):
        return picture
    height, width = known.shape
    ys, xs = torch.meshgrid(torch.arange(height, dtype=torch.int32, device=known.device),
                            torch.arange(width, dtype=torch.int32, device=known.device), indexing="ij")
    from_y, from_x = torch.where(known, ys, -1), torch.where(known, xs, -1)
    step = 1 << ((max(height, width) - 1).bit_length() - 1)
    while step:
        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                if dy == dx == 0:
                    continue
                ny, nx = (ys + dy).clamp(0, height - 1), (xs + dx).clamp(0, width - 1)
                other_y, other_x = from_y[ny, nx], from_x[ny, nx]
                theirs = torch.where(other_y >= 0, (ys - other_y) ** 2 + (xs - other_x) ** 2, 1 << 30)
                ours = torch.where(from_y >= 0, (ys - from_y) ** 2 + (xs - from_x) ** 2, 1 << 30)
                nearer = theirs < ours
                from_y, from_x = torch.where(nearer, other_y, from_y), torch.where(nearer, other_x, from_x)
        step //= 2
    del ys, xs, ny, nx, other_y, other_x, theirs, ours, nearer
    for picture_part, y, x in zip(picture.split(ROWS), from_y.split(ROWS), from_x.split(ROWS)):
        picture_part[:] = picture[y.long(), x.long()]  # a known pixel keeps its colour, so nothing is read after it changed
    return picture


# -- from voxels ------------------------------------------------------------------


class _Voxels:
    """Colours (M, C) at occupied cells (M, 3) of a grid over the cube from -0.5 to 0.5."""

    def __init__(self, cells: torch.Tensor, colours: torch.Tensor, resolution: int) -> None:
        self.cells, self.colours, self.resolution = cells.long(), colours.float(), resolution
        self.keys, self.order = self._key(self.cells).sort()

    def _key(self, cells: torch.Tensor) -> torch.Tensor:
        return (cells[:, 0] * self.resolution + cells[:, 1]) * self.resolution + cells[:, 2]

    def _find(self, cells: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Which voxel each cell is, and whether it is one."""
        key = self._key(cells)
        place = torch.searchsorted(self.keys, key).clamp(max=len(self.keys) - 1)
        return self.order[place], ((cells >= 0) & (cells < self.resolution)).all(1) & (self.keys[place] == key)

    def blended(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The colour at each point, blended from those of the 8 cells around it that are occupied, and whether any is."""
        at = (points + 0.5) / (1.0 / self.resolution) - 0.5
        base = at.floor()
        part, base = at - base, base.long()
        total = torch.zeros((len(points), self.colours.shape[1]), device=points.device)
        weights = torch.zeros((len(points), 1), device=points.device)
        for step in ((x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)):
            voxel, there = self._find(base + torch.tensor(step, device=points.device))
            wx, wy, wz = (part[:, i] if step[i] else 1.0 - part[:, i] for i in range(3))
            weight = torch.where(there, wx * wy * wz, 0.0)[:, None]
            total += weight * self.colours[voxel]
            weights += weight
        return total / weights.clamp_min(1e-8), weights[:, 0] > 1e-8

    def nearest(self, points: torch.Tensor) -> torch.Tensor:
        """The colour of an occupied cell near each point: the nearest one up to 1 cell away along each axis, else up to 4, and
        only where there is none either the nearest of all."""
        device = points.device
        best = torch.full((len(points),), -1, device=device)
        for radius in (1, 4):
            rest = (best < 0).nonzero()[:, 0]
            p = points[rest]
            base = ((p + 0.5) * self.resolution - 0.5).round().long()
            found, least = best[rest], torch.full((len(rest),), float("inf"), device=device)
            steps = torch.arange(-radius, radius + 1, device=device)
            for step in torch.cartesian_prod(steps, steps, steps):
                voxel, there = self._find(base + step)
                distance = (self._middle(base + step) - p).square().sum(1)
                nearer = there & (distance < least)
                found, least = torch.where(nearer, voxel, found), torch.where(nearer, distance, least)
            best[rest] = found
        rest = (best < 0).nonzero()[:, 0]
        if len(rest):
            best[rest] = Tree(self._middle(self.cells)[:, None].expand(-1, 3, -1)).nearest(points[rest])[2]
        return self.colours[best]

    def _middle(self, cells: torch.Tensor) -> torch.Tensor:
        return (cells.float() + 0.5) / self.resolution - 0.5


def _onto(surface: Mesh, places: torch.Tensor, covered: torch.Tensor) -> torch.Tensor:
    """The place of each covered texel, moved onto the surface nearest to it. In a large texture the move is found for every
    few texels and blended between them."""
    device = places.device
    tree = Tree(surface.vertices.to(device).float()[surface.faces.to(device).long()])
    step = max(1, math.ceil(max(covered.shape) / FROM_SURFACE))
    few = covered[::step, ::step]
    if step == 1 or not bool(few.any()):
        places[covered] = tree.nearest(places[covered])[1]
        return places
    coarse = places[::step, ::step]
    move = torch.zeros_like(coarse)
    move[few] = tree.nearest(coarse[few])[1] - coarse[few]
    nearest = ndimage.distance_transform_edt(~few.cpu().numpy(), return_distances=False, return_indices=True)
    move = move[tuple(torch.from_numpy(i).long().to(device) for i in nearest)]
    move = F.interpolate(move.permute(2, 0, 1)[None], size=covered.shape, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    places[covered] += move[covered]
    return places


def bake_from_voxels(mesh: Mesh, cells: torch.Tensor, colours: torch.Tensor, resolution: int, size: int, surface: Mesh | None = None,
                     device: str | torch.device = "cuda", report: Report = lambda done: None) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """The colours of voxels, as TRELLIS.2 makes them, in the texture of a mesh with UVs that lies over them.

    `cells` (M, 3) are whole numbers below `resolution`, `colours` (M, C) run from 0 to 1: red, green, blue, metal, roughness
    and more that is not read. `surface` is the shape the voxels were made with: colours are read where it is, not where the
    coarser mesh cuts its corners. Returns the base colour (size, size, 3), metal and roughness, both (size, size), on the
    CPU; the last two are None if there are only three colours."""
    if mesh.uvs is None:
        raise ValueError("the mesh has no UVs to paint on")
    device = torch.device(device)
    vertices, faces = mesh.vertices.to(device).float(), mesh.faces.to(device).long()
    face, parts, covered = laid_out(within_square(mesh.uvs).to(device), faces, size)
    places = torch.zeros((size, size, 3), device=device)
    places[covered] = (parts[covered][:, :, None] * vertices[faces[face[covered]]]).sum(1)
    del face, parts
    report(0.2)
    if surface is not None:
        places = _onto(surface, places, covered)
    report(0.5)
    voxels = _Voxels(cells.to(device), colours.to(device), resolution)
    points = places[covered]
    del places
    values = torch.empty((len(points), colours.shape[1]), device=device)
    for s in range(0, len(points), CHUNK):
        found, known = voxels.blended(points[s:s + CHUNK])
        if not bool(known.all()):
            found[~known] = voxels.nearest(points[s:s + CHUNK][~known])
        values[s:s + CHUNK] = found.clamp(0.0, 1.0)
    report(0.8)
    del points, voxels
    picture = torch.zeros((size, size, 5 if colours.shape[1] >= 5 else 3), device=device)
    picture[covered] = values[:, :picture.shape[2]]
    picture = spread(picture, covered).cpu()
    report(1.0)
    return (picture[..., :3], picture[..., 3], picture[..., 4]) if picture.shape[2] == 5 else (picture, None, None)


# -- from views -------------------------------------------------------------------


def smooth_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Vertex normals, larger faces counting more. Vertices at the same place, as along the seams of a texture, share one."""
    a, b, c = vertices[faces].unbind(1)
    normal = torch.cross(b - a, c - a, dim=-1)
    place = _places(vertices)
    total = torch.zeros((int(place.max()) + 1, 3), device=vertices.device)
    for corner in range(3):
        total.index_add_(0, place[faces[:, corner]], normal)
    return F.normalize(total[place], dim=-1, eps=1e-6)


def _places(vertices: torch.Tensor) -> torch.Tensor:
    """A number for each vertex, the same for all at one place."""
    low = vertices.amin(0)
    grain = float((vertices.amax(0) - low).max().clamp_min(1e-9)) * 1e-5
    return torch.unique(((vertices - low) * (1.0 / grain)).round().long(), dim=0, return_inverse=True)[1]


def _outlines(depth: torch.Tensor, pixel: torch.Tensor) -> torch.Tensor:
    """Per view the background and both sides of every step in depth. `pixel` is the size of a pixel at each depth."""
    edge = ~torch.isfinite(depth)
    for axis in (1, 2):
        n = depth.shape[axis] - 1
        ahead, back = (slice(None),) * axis + (slice(1, None),), (slice(None),) * axis + (slice(0, n),)
        step = (depth[ahead] - depth[back]).abs() > 8.0 * torch.maximum(pixel[ahead], pixel[back])
        edge[ahead] |= step
        edge[back] |= step
    return edge


def _fade(edge: torch.Tensor) -> torch.Tensor:
    """0 on the outlines, rising to 1 over FADE pixels: that close, painted views may not line up with the mesh."""
    grown = edge[:, None].float()
    away = torch.zeros_like(grown)
    for _ in range(FADE):
        grown = F.max_pool2d(grown, 3, stride=1, padding=1)
        away += 1.0 - grown
    away = away[:, 0] / FADE
    return away * away * (3.0 - 2.0 * away)


def _gaps(view: torch.Tensor, outside: torch.Tensor, rim: float = 0.012) -> torch.Tensor | None:
    """Where a view (H, W, 3) shows its background inside the outline of the mesh: models often paint a figure a little too
    thin. `rim` is how far inside that is looked for, as a share of the height. None if the background has no one colour."""
    height, width, _ = view.shape
    if not bool(outside.any()) or bool(outside.all()):
        return None
    k = 2 * max(1, round(rim * outside.shape[0])) + 1

    def around(mask: torch.Tensor) -> torch.Tensor:
        grown = F.max_pool2d(mask[None, None].float(), (k, 1), stride=1, padding=(k // 2, 0))
        return F.max_pool2d(grown, (1, k), stride=1, padding=(0, k // 2))

    def full(mask: torch.Tensor) -> torch.Tensor:
        return F.interpolate(mask, size=(height, width), mode="nearest")[0, 0] > 0

    beyond = full(outside[None, None].float())
    ring = view[full(around(~outside)) & beyond]
    colour = ring.median(0).values
    if float(((ring - colour).abs().amax(-1) < 0.1).float().mean()) < 0.75:
        return None
    return full(around(outside)) & ~beyond & ((view - colour).abs().amax(-1) < 0.1)


def _cubic(t: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The weights of four pixels in a row for a place t between the middle two (bicubic, a = -0.75)."""
    a = -0.75
    w0 = ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a
    w1 = ((a + 2) * t - (a + 3)) * t * t + 1
    w2 = ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1
    return w0, w1, w2, 1 - w0 - w1 - w2


def _read(view: torch.Tensor, depth: torch.Tensor, x: torch.Tensor, y: torch.Tensor, distance: torch.Tensor, slack: torch.Tensor,
          gaps: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """The view's colours at K places, only from pixels that show the same surface: those whose depth is within `slack` of
    `distance`. So nothing in front and no background bleeds in. Smooth (4 x 4 pixels) where all of them do, otherwise
    blended from those of the nearest four that do. Also returns how much of those four does."""
    height, width, channels = view.shape
    deep, wide = depth.shape
    colours, depths = view.reshape(-1, channels), depth.reshape(-1)
    x0, y0 = x.floor(), y.floor()
    tx, ty = x - x0, y - y0
    x0, y0 = x0.long(), y0.long()
    wx, wy = _cubic(tx), _cubic(ty)
    smooth = torch.zeros((len(x), channels), device=view.device)
    linear = torch.zeros_like(smooth)
    covered = torch.zeros_like(x)
    clean = torch.ones_like(x, dtype=torch.bool)
    for j in range(4):
        row = (y0 + j - 1).clamp(0, height - 1)
        deep_row = ((row + 0.5) * (deep / height)).long().clamp_(max=deep - 1) * wide
        for i in range(4):
            column = (x0 + i - 1).clamp(0, width - 1)
            pixel = row * width + column
            same = (depths[deep_row + ((column + 0.5) * (wide / width)).long().clamp_(max=wide - 1)] - distance).abs() <= slack
            if gaps is not None:
                same &= ~gaps.reshape(-1)[pixel]
            colour = colours[pixel]
            smooth.addcmul_((wy[j] * wx[i])[:, None], colour)
            clean &= same
            if j in (1, 2) and i in (1, 2):
                weight = (ty if j == 2 else 1 - ty) * (tx if i == 2 else 1 - tx) * same
                linear.addcmul_(weight[:, None], colour)
                covered += weight
    return torch.where(clean[:, None], smooth, linear / covered.clamp_min(1e-6)[:, None]), covered


def _grown(vertices: torch.Tensor, faces: torch.Tensor, colours: torch.Tensor, known: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The colours of vertices, spread over the mesh from those that are known, one ring at a time: each new one is the middle
    of its neighbours. Parts of the mesh without any known vertex stay unknown."""
    place = _places(vertices)
    count = int(place.max()) + 1

    def middle(where: torch.Tensor, what: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = torch.bincount(where, minlength=count).float()
        return torch.zeros((count, 3), device=vertices.device).index_add_(0, where, what) / n.clamp_min(1.0)[:, None], n > 0

    colour, done = middle(place[known], colours[known])
    a, b, c = place[faces].unbind(1)
    source, target = torch.cat([a, b, c, b, c, a]), torch.cat([b, c, a, a, b, c])
    while True:
        open_ = ~done[target]
        source, target = source[open_], target[open_]
        ready = done[source]
        if not bool(ready.any()):
            return colour[place], done[place]
        found, new = middle(target[ready], colour[source[ready]])
        colour = torch.where(new[:, None], found, colour)
        done |= new


def bake_from_views(mesh: Mesh, views: torch.Tensor, cameras: Sequence[Camera], size: int, sharpness: float = 4.0, fill_unseen: bool = True,
                    masks: torch.Tensor | None = None, device: str | torch.device = "cuda",
                    report: Report = lambda done: None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pictures of a mesh, (V, H, W, 3) with one camera each, put back into its texture.

    Each place takes its colour from all views that show it; those that look at it straight count most, the more so the
    higher `sharpness`. `masks` (V, h, w), or one for all (h, w), say where a view counts, from 0 to 1. What no view shows
    takes the mesh's own texture or vertex colours, or with `fill_unseen` the colours around it on the surface. Returns the
    texture (size, size, 3) and how well each texel was seen (size, size), 0 being not at all, both on the CPU."""
    if mesh.uvs is None:
        raise ValueError("the mesh has no UVs to paint on")
    if len(mesh.faces) == 0:
        raise ValueError("the mesh has no triangles")
    if len(views) != len(cameras):
        raise ValueError(f"{len(views)} pictures for {len(cameras)} cameras")
    if masks is not None:
        masks = masks if masks.ndim == 3 else masks[None]
        masks = masks.expand(len(views), -1, -1) if len(masks) == 1 else masks
        if len(masks) != len(views):
            raise ValueError(f"{len(masks)} masks for {len(views)} pictures")
    device = torch.device(device)
    vertices, faces = mesh.vertices.to(device).float(), mesh.faces.to(device).long()
    normals = mesh.normals.to(device).float() if mesh.normals is not None else smooth_normals(vertices, faces)
    face, parts, covered = laid_out(within_square(mesh.uvs).to(device), faces, size)
    corners = faces[face[covered]]
    parts = parts[covered][:, :, None]
    del face
    points = (parts * vertices[corners]).sum(1)
    facing = F.normalize((parts * normals[corners]).sum(1), dim=-1, eps=1e-6)
    texels = len(points)
    below = None
    if not fill_unseen and mesh.texture is not None:
        below = at_uvs(mesh.texture.to(device), (parts * mesh.uvs.to(device).float()[corners]).sum(1))
    elif not fill_unseen and mesh.colors is not None:
        below = (parts * mesh.colors[:, :3].to(device).float().clamp(0.0, 1.0).pow(1.0 / 2.2)[corners]).sum(1)  # they are linear
    if below is None:  # the vertices are looked up too: the colours of unseen places grow from theirs
        points, facing = torch.cat([points, vertices]), torch.cat([facing, F.normalize(normals, dim=-1, eps=1e-6)])

    height, width = views.shape[1:3]
    shrink = min(1.0, FINEST / max(height, width))
    deep, wide = max(1, round(height * shrink)), max(1, round(width * shrink))
    triangles = vertices[faces]
    depth = torch.stack([seen_from(triangles, camera, wide, deep)[0] for camera in cameras])
    del triangles
    report(0.3)
    pixel = torch.stack([d * (2.0 * camera.half_height / deep) for d, camera in zip(depth, cameras)])
    fades = _fade(_outlines(depth, pixel)).clamp_min_(1e-3)  # never 0: a place that only one view shows keeps its colour
    del pixel

    n = len(points)
    total, weights = torch.zeros((n, 3), device=device), torch.zeros(n, device=device)
    share, seen_well = torch.zeros(n, device=device), torch.zeros(n, device=device)
    for i, camera in enumerate(cameras):
        eye, forward, right, up = camera.basis(device)
        half = camera.half_height
        view = views[i, ..., :3].to(device).float()
        gaps = _gaps(view, ~torch.isfinite(depth[i]))
        if masks is not None:
            mask = F.interpolate(masks[i][None, None].to(device).float(), size=(height, width), mode="bilinear")
            view = torch.cat([view, mask[0, 0, :, :, None]], dim=-1)
        for s in range(0, n, CHUNK):
            away = points[s:s + CHUNK] - eye
            z, distance = away @ forward, away.norm(dim=-1)
            x, y = (away @ right) / (z * half * width / height), (away @ up) / (z * half)
            straight = -(facing[s:s + CHUNK] * away).sum(-1) / distance
            shown = ((z > 0) & (x.abs() < 1.0) & (y.abs() < 1.0) & (straight > 0)).nonzero()[:, 0]
            x, y, z, distance, straight = x[shown], y[shown], z[shown], distance[shown], straight[shown]
            # how much the depth of a slanted surface changes over the pixels that are read
            slant = (1.0 - straight.square()).clamp_min(0.0).sqrt() / straight.clamp_min(0.05)
            slack = 2.5 * (z * (2.0 * half / deep)) * (1.0 + slant) + 1e-4 * distance
            colour, sure = _read(view, depth[i], (x + 1.0) * (0.5 * width) - 0.5, (1.0 - y) * (0.5 * height) - 0.5, distance, slack, gaps)
            if masks is not None:
                sure = sure * colour[:, 3].clamp(0.0, 1.0)
            faded = sure * at_uvs(fades[i][..., None], torch.stack([x + 1.0, 1.0 - y], dim=-1) * 0.5)[:, 0]
            weight = faded * straight.pow(sharpness)
            where = shown + s
            total.index_add_(0, where, weight[:, None] * colour[:, :3])
            weights.index_add_(0, where, weight)
            glancing = ((straight - 0.1) / 0.4).clamp(0.0, 1.0)
            share[where] = torch.maximum(share[where], sure * glancing * glancing * (3.0 - 2.0 * glancing))
            seen_well[where] = torch.maximum(seen_well[where], faded * straight)
        report(0.3 + 0.6 * (i + 1) / len(cameras))

    seen = weights > 0
    painted = total / torch.where(seen, weights, 1.0)[:, None]
    known = covered.clone()
    if below is not None:
        colours = torch.where(seen[:, None], torch.lerp(below, painted, share[:, None]), below)
    else:
        around, reached = _grown(vertices, faces, painted[texels:], seen[texels:])
        colours, filled = painted[:texels], seen[:texels].clone()
        unseen = ~filled
        part = parts[unseen, :, 0] * reached[corners[unseen]]
        colours[unseen] = (part[:, :, None] * around[corners[unseen]]).sum(1) / part.sum(1, keepdim=True).clamp_min(1e-12)
        filled[unseen] = part.sum(1) > 0
        known[covered] = filled
    # a texture of 8192 leaves a card of 12 GB no room for these beside the picture
    del points, facing, parts, corners, total, weights, share, depth, fades, seen, painted, below
    picture = torch.zeros((size, size, 4), device=device)
    picture[covered] = torch.cat([colours.clamp_(0.0, 1.0), seen_well[:texels, None]], -1)
    del colours
    # between the islands lies the colour of the nearest texel, so that the seams do not show
    picture = spread(picture, known)
    picture[..., 3][covered] = seen_well[:texels]  # only colour spreads into places that no view shows
    report(1.0)
    picture = picture.cpu()
    return picture[..., :3], picture[..., 3]


# -- onto the mesh ----------------------------------------------------------------


def apply_textures(mesh: Mesh, base_color: torch.Tensor, metallic: torch.Tensor | None = None, roughness: torch.Tensor | None = None) -> Mesh:
    """The mesh wearing these pictures, from 0 to 1: base colour (H, W, 3), metal and roughness (H, W). With only one of the
    last two, metal counts as 0 and roughness as 1."""
    if mesh.uvs is None:
        raise ValueError("the mesh has no UVs to paint on")
    packed = mesh.metallic_roughness
    if metallic is not None or roughness is not None:
        given = [picture for picture in (metallic, roughness) if picture is not None]
        size = (max(p.shape[0] for p in given), max(p.shape[1] for p in given))

        def channel(picture: torch.Tensor | None, default: float) -> torch.Tensor:
            if picture is None:
                return torch.full(size, default)
            picture = picture.float().clamp(0.0, 1.0).cpu()
            return picture if picture.shape == size else F.interpolate(picture[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]

        packed = torch.stack([torch.ones(size), channel(roughness, 1.0), channel(metallic, 0.0)], dim=-1)
    return dataclasses.replace(mesh, uvs=within_square(mesh.uvs), texture=base_color.float().clamp(0.0, 1.0).cpu(), metallic_roughness=packed)
