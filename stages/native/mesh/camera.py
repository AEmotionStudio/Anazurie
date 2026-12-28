"""Cameras around a mesh.

Written after ComfyUI v0.48.2 (comfy_extras/nodes_camera.py and nodes_mesh_postprocess.py, GPL-3.0). `orbit_camera` stands
for the node CreateCameraInfo in its orbit mode with a mesh, `rig` for CreateCameraOrbit with a full turn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .files import Mesh

Point = tuple[float, float, float]


@dataclass(frozen=True)
class Camera:
    position: Point
    target: Point
    up: Point = (0.0, 1.0, 0.0)
    fov: float = 35.0  # degrees, from top to bottom

    def basis(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Where it stands, and which way is forward, right and up in its picture."""
        eye, target, up = (torch.tensor(p, device=device) for p in (self.position, self.target, self.up))
        forward = torch.nn.functional.normalize(target - eye, dim=-1, eps=1e-6)
        if float((forward * up).sum().abs()) >= 0.99:  # looking along up, which gives no right
            up = torch.tensor([0.0, 0.0, 1.0], device=device)
        right = torch.nn.functional.normalize(torch.cross(forward, up, dim=-1), dim=-1, eps=1e-6)
        return eye, forward, right, torch.cross(right, forward, dim=-1)

    @property
    def half_height(self) -> float:
        """Half the height of the picture at distance 1."""
        return math.tan(math.radians(self.fov) * 0.5)


def orbit_camera(mesh: Mesh, yaw: float, distance: float, fov: float, pitch: float = 0.0) -> Camera:
    """A camera looking at the middle of the mesh. `distance` counts in diameters of the ball around that middle that holds the
    whole mesh, so the same numbers frame any mesh. Yaw 0 looks at its +Z side, and 90 at +X."""
    vertices = mesh.vertices.float()
    vertices = vertices[torch.isfinite(vertices).all(-1)]
    middle = (vertices.amin(0) + vertices.amax(0)) * 0.5
    size = max(2.0 * float((vertices - middle).norm(dim=-1).amax()), 1e-6)
    y, p = math.radians(yaw), math.radians(pitch)
    away = (distance * math.cos(p) * math.sin(y), distance * math.sin(p), distance * math.cos(p) * math.cos(y))
    target = tuple(middle.tolist())
    # through 32-bit numbers, as the camera node hands its result on
    position = torch.tensor([c + size * a for c, a in zip(target, away)], dtype=torch.float32)
    return Camera(tuple(position.tolist()), target, fov=float(fov))


def rig(first: Camera, count: int = 4, poles: bool = False) -> list[Camera]:
    """`count` cameras in a full turn around the target of the first one, and with `poles` one looking straight down and one
    straight up. The tops of those two pictures point away from the first camera, which may not look up or down itself."""
    (px, py, pz), (tx, ty, tz) = first.position, first.target
    dx, dy, dz = px - tx, py - ty, pz - tz
    if dx == 0.0 and dz == 0.0:
        raise ValueError("a rig needs a first camera that does not look straight up or down")
    cameras = []
    for i in range(count):
        angle = math.radians(360.0 / count * i)
        cos, sin = math.cos(angle), math.sin(angle)
        cameras.append(Camera((dx * cos + dz * sin + tx, dy * cos + dy * (1.0 - cos) + ty, dz * cos - dx * sin + tz), first.target, fov=first.fov))
    if poles:
        distance, back = math.dist(first.position, first.target), math.hypot(dx, dz)
        for sign in (1.0, -1.0):
            cameras.append(Camera((tx, ty + sign * distance, tz), first.target, (-dx / back, 0.0, -dz / back), first.fov))
    return cameras
