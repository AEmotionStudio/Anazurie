"""Which triangle shows where: seen from a camera, or laid out in a texture.

Stands for the ray casting and the UV rasteriser of ComfyUI v0.48.2 (comfy_extras/nodes_mesh_postprocess.py, GPL-3.0). The
arithmetic per pixel is theirs, so the answers are the same, but each triangle is only tried on the pixels its box
covers. That needs no search tree and is many times faster than their PyTorch way.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch

from .camera import Camera

PAIRS = 1 << 22  # pairs of a triangle and a pixel at once
NEAREST = 1e-5  # a camera sees nothing closer than this


def _boxes(low: torch.Tensor, high: torch.Tensor, width: int, height: int) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Every pixel of every box, as (box, x, y), a batch at a time. The boxes run from `low` to `high` (N, 2), both included."""
    limit = low.new_tensor([width - 1, height - 1])
    low, high = torch.minimum(low.clamp_min(0), limit + 1), torch.minimum(high, limit)
    size = (high - low + 1).clamp_min(0)
    count = size.prod(1)
    box = count.nonzero()[:, 0]
    low, size, count = low[box], size[box], count[box]
    ends = count.cumsum(0)
    start = 0
    while start < len(box):
        before = int(ends[start - 1]) if start else 0
        stop = max(start + 1, int(torch.searchsorted(ends, before + PAIRS, right=True)))
        n = count[start:stop]
        which = torch.arange(start, stop, device=low.device).repeat_interleave(n)
        place = torch.arange(len(which), device=low.device) - (ends[which] - count[which] - before)
        yield box[which], low[which, 0] + place % size[which, 0], low[which, 1] + place // size[which, 0]
        start = stop


def rays(camera: Camera, width: int, height: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The camera's place (3,) and the direction (H, W, 3), of length 1, through the middle of each pixel."""
    eye, forward, right, up = camera.basis(device)
    ys = 1.0 - (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height * 2.0
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width * 2.0 - 1.0
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    half = camera.half_height
    ways = right * (x * half * (width / height))[..., None] + up * (y * half)[..., None] + forward
    return eye, torch.nn.functional.normalize(ways, dim=-1, eps=1e-6)


def seen_from(triangles: torch.Tensor, camera: Camera, width: int, height: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per pixel the distance along its ray to the first triangle, infinite where there is none, and its number or -1.
    Both sides of a triangle show."""
    device = triangles.device
    eye, ways = rays(camera, width, height, device)
    ways = ways.reshape(-1, 3)
    _, forward, right, up = camera.basis(device)
    a = triangles[:, 0]
    e1, e2 = triangles[:, 1] - a, triangles[:, 2] - a
    from_a = eye - a
    q = torch.cross(from_a, e1, dim=-1)
    along = (e2 * q).sum(-1)

    corners = triangles - eye
    z = corners @ forward
    half = camera.half_height
    x = (corners @ right / (z * half * width / height) + 1.0) * (0.5 * width) - 0.5
    y = (1.0 - corners @ up / (z * half)) * (0.5 * height) - 0.5
    spots = torch.stack([x, y], -1).clamp(-2.0, max(width, height) + 2.0)
    slack = 0.02  # of a pixel, for what rounding does to an edge
    low, high = (spots.amin(1) - slack).ceil().long(), (spots.amax(1) + slack).floor().long()
    around = z.amin(1) <= NEAREST  # reaches behind the camera, where the projection means nothing
    low[around], high[around] = 0, max(width, height)
    low[z.amax(1) <= 0] = max(width, height) + 1

    distance = torch.full((width * height,), float("inf"), device=device)
    face = torch.full((width * height,), len(triangles), device=device)
    for t, px, py in _boxes(low, high, width, height):
        pixel = py * width + px
        d = ways[pixel]
        p = torch.cross(d, e2[t], dim=-1)
        det = (e1[t] * p).sum(-1)
        inverse = 1.0 / torch.where(det.abs() < 1e-20, 1e-20, det)
        u, v, far = (from_a[t] * p).sum(-1) * inverse, (d * q[t]).sum(-1) * inverse, along[t] * inverse
        hit = (det.abs() > 1e-20) & (u >= 0) & (v >= 0) & (u + v <= 1) & (far > NEAREST)
        t, pixel, far = t[hit], pixel[hit], far[hit]
        before = distance.clone()
        distance.scatter_reduce_(0, pixel, far, "amin")
        face[distance < before] = len(triangles)
        first = far == distance[pixel]
        face.scatter_reduce_(0, pixel[first], t[first], "amin")
    face[face == len(triangles)] = -1
    return distance.view(height, width), face.view(height, width)


def weights_at(points: torch.Tensor, triangles: torch.Tensor) -> torch.Tensor:
    """How much each corner counts (N, 3) at points (N, 3) of triangles (N, 3, 3). They make 1 together."""
    a, b, c = triangles.unbind(1)
    v0, v1, v2 = b - a, c - a, points - a
    d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
    whole = d00 * d11 - d01 * d01
    whole = torch.where(whole.abs() < 1e-20, 1e-20, whole)
    v, w = (d11 * d20 - d01 * d21) / whole, (d00 * d21 - d01 * d20) / whole
    return torch.stack([1.0 - v - w, v, w], -1)


def laid_out(uvs: torch.Tensor, faces: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The mesh in its texture of `size` square: per texel the triangle, how much each of its corners counts (H, W, 3), and
    whether there is one at all. Where several lie over each other, the first counts."""
    device = uvs.device
    corner = (uvs * float(size))[faces]
    (x0, y0), (x1, y1), (x2, y2) = (corner[:, i].unbind(-1) for i in range(3))
    whole = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    low, high = corner.amin(1).floor().long() - 1, corner.amax(1).ceil().long() + 1
    low[whole.abs() <= 1e-20] = size + 1
    face = torch.full((size * size,), len(faces), device=device)
    parts = torch.zeros((size * size, 3), device=device)
    for t, px, py in _boxes(low, high, size, size):
        x, y = px.float() + 0.5, py.float() + 0.5
        b0 = ((y1[t] - y2[t]) * (x - x2[t]) + (x2[t] - x1[t]) * (y - y2[t])) / whole[t]
        b1 = ((y2[t] - y0[t]) * (x - x2[t]) + (x0[t] - x2[t]) * (y - y2[t])) / whole[t]
        b2 = 1.0 - b0 - b1
        inside = (b0 >= -1e-6) & (b1 >= -1e-6) & (b2 >= -1e-6)
        texel, t, weights = (py * size + px)[inside], t[inside], torch.stack([b0, b1, b2], -1)[inside]
        before = face.clone()
        face.scatter_reduce_(0, texel, t, "amin")
        new = (face[texel] == t) & (before[texel] != t)
        parts[texel[new]] = weights[new]
    covered = face < len(faces)
    face[~covered] = 0
    return face.view(size, size), parts.view(size, size, 3), covered.view(size, size)
