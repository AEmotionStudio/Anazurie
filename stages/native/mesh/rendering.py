"""Pictures of a mesh: its normals, its colours, how far away it is, and where each pixel lies on it.

Written after the node RenderMesh of ComfyUI v0.48.2 (comfy_extras/nodes_mesh_postprocess.py, GPL-3.0), for which `render`
stands. Without lights and without smoothed outlines: these pictures are read by models and by the projection.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .camera import Camera
from .files import Mesh
from .raster import rays, seen_from, weights_at
from .uvs import within_square

KINDS = ("world normal", "texture", "depth", "position")


def at_uvs(picture: torch.Tensor, uvs: torch.Tensor) -> torch.Tensor:
    """The colours (K, C) of a picture (H, W, C) at K places from 0 to 1, blended between pixels."""
    grid = (uvs * 2.0 - 1.0).view(1, 1, -1, 2)
    found = torch.nn.functional.grid_sample(picture.permute(2, 0, 1)[None].float(), grid, mode="bilinear", align_corners=False, padding_mode="border")
    return found[0, :, 0].t()


def turned_axes(first: Camera, device: torch.device) -> torch.Tensor:
    """The axes that "world normal" is told in: the world's, turned about +Y so that x runs to the right for the first camera."""
    _, forward, right, _ = first.basis(device)
    y = torch.tensor([0.0, 1.0, 0.0], device=device)
    x = torch.cross(forward, y, dim=-1)
    x = torch.nn.functional.normalize(x, dim=-1, eps=1e-6) if float(x.norm()) > 1e-6 else right
    return torch.stack([x, y, torch.cross(x, y, dim=-1)])


def render(mesh: Mesh, cameras: Sequence[Camera], width: int, height: int, kind: str, background: str = "#000000",
           texture: torch.Tensor | None = None, device: str | torch.device = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """One picture for each camera, (V, H, W, 3), and where the mesh is in it, (V, H, W) of 0 and 1. Both on the CPU.

    "world normal": normals from 0 to 1, the mesh's own if it has any, otherwise flat ones that face the camera; see
    turned_axes. "texture": the mesh's texture, or `texture` (H, W, 3) in its place. "depth": near is white and far black, from
    the first to the last place in each picture. "position": the place itself, in the mesh's own numbers, 0 around it."""
    if kind not in KINDS:
        raise ValueError(f"{kind!r} is not a kind of picture; there are {', '.join(KINDS)}")
    device = torch.device(device)
    vertices, faces = mesh.vertices.to(device).float(), mesh.faces.to(device).long()
    triangles = vertices[faces]
    normals = uvs = axes = None
    if kind == "world normal":
        axes = turned_axes(cameras[0], device)
        normals = mesh.normals.to(device).float() if mesh.normals is not None else None
    if kind == "texture":
        if mesh.uvs is None or (texture is None and mesh.texture is None):
            raise ValueError("the mesh has no texture to show")
        uvs = (mesh.uvs if texture is None else within_square(mesh.uvs)).to(device).float()
        picture = (mesh.texture if texture is None else texture.clamp(0.0, 1.0)).to(device).float()
    behind = torch.tensor([int(background.lstrip("#")[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], device=device)
    images, masks = [], []
    for camera in cameras:
        eye, ways = rays(camera, width, height, device)
        distance, face = seen_from(triangles, camera, width, height)
        hit = face >= 0
        there, way = face[hit], ways[hit]
        spots = eye + distance[hit][:, None] * way
        if kind == "position":
            values = spots
        elif kind == "depth":
            values = distance[hit]
            if len(values):
                near, far = float(values.min()), float(values.max())
                values = ((far - values) / max(far - near, 1e-6)).clamp(0.0, 1.0)
            values = values[:, None].expand(-1, 3)
        else:
            weights = weights_at(spots, triangles[there])[..., None]
            if kind == "texture":
                values = at_uvs(picture, (weights * uvs[faces[there]]).sum(1))
            elif normals is not None:
                values = torch.nn.functional.normalize((weights * normals[faces[there]]).sum(1), dim=-1, eps=1e-6)
            else:
                a, b, c = triangles[there].unbind(1)
                values = torch.nn.functional.normalize(torch.cross(b - a, c - a, dim=-1), dim=-1, eps=1e-6)
                values = torch.where((values * -way).sum(-1, keepdim=True) < 0, -values, values)
            if kind == "world normal":
                values = values @ axes.T * 0.5 + 0.5
            values = values.clamp(0.0, 1.0)
        image = behind.expand(height, width, 3).clone() if kind != "position" else torch.zeros((height, width, 3), device=device)
        image[hit] = values
        images.append(image.cpu())
        masks.append(hit.float().cpu())
    return torch.stack(images), torch.stack(masks)
