"""From a mesh to its bones and weights with SkinTokens, for as many seeds as wanted."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from native import packed
from native.skintokens import shape, tokens, writing
from native.skintokens.names import convention_names, mixamo_end_joints
from native.skintokens.network import Networks

UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # model files have Y up; SkinTokens learnt with Z up
WRITER_SEES, SKIN_SEES = 512, 384  # points
MANY = 32768  # vertices; with more, each is worked out only for the bones near it


@dataclass
class Skeleton:
    names: list[str]
    parents: list[int]
    world: np.ndarray  # each bone at rest, in the model's own space: bones x 4 x 4
    weights: np.ndarray  # vertices x bones


def bone_rotation(direction: np.ndarray) -> np.ndarray:
    """How a bone that points this way is turned, as Blender has it (vec_roll_to_mat3 without a roll)."""
    x, y, z = direction
    theta, across = 1.0 + y, x * x + z * z
    if theta <= 6.1e-3 and across <= 2.5e-4 ** 2:
        return np.diag([-1.0, -1.0, 1.0])
    if theta <= 6.1e-3:
        theta = across * 0.5 + across * across * 0.125
    return np.array([[1 - x * x / theta, x, -x * z / theta], [-x, y, -z], [-x * z / theta, z, 1 - z * z / theta]])


def named(joints: np.ndarray, parents: list[int], weights: np.ndarray, convention: str) -> Skeleton:
    """The bones under the names of a convention, with the bones it has besides. Joints have Z up."""
    names = [f"bone_{i}" for i in range(len(joints))]
    directions = shape.bone_directions(joints, parents)
    if convention != "articulated":
        names, parents = convention_names(names, joints, parents, convention)
        if len(names) > len(joints):  # Unreal's root, on the floor in the middle
            joints, directions = np.concatenate([joints, np.zeros((1, 3))]), np.concatenate([directions, [[0.0, 0.0, 1.0]]])
    if convention == "mixamo":
        joints, names, parents = mixamo_end_joints(joints, names, parents)
    world = np.tile(np.eye(4), (len(names), 1, 1))
    world[:, :3, 3] = joints @ UP
    if convention not in ("mixamo", "vroid"):  # those two have no turned bones at rest
        world[:, :3, :3] = [UP.T @ bone_rotation(d) for d in directions]
    return Skeleton(names, parents, world, np.pad(weights, ((0, 0), (0, len(names) - weights.shape[1]))))


class SkinTokens:
    def __init__(self, stage_name: str, path: Path, device: str = "cuda"):
        self.device = device
        self.networks = packed.load(stage_name, Networks, path, device, torch.bfloat16)

    def _on_card(self, values: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(values).float().to(self.device)[None]

    def _made(self, vertices, faces, seed: int, style: str, given: tuple[np.ndarray, list[int]] | None, report):
        """The joints, their parents and the weights, for vertices with Z up."""
        ends = vertices if given is None else np.concatenate([vertices, given[0]])
        low, high = ends.min(axis=0), ends.max(axis=0)
        centre, scale = (high + low) / 2, (high - low).max() / 2
        v = (vertices - centre) / scale

        chance = np.random.default_rng(seed)
        face_normals = shape.face_normals(v, faces)
        points, normals = shape.sample_points(v, faces, face_normals, chance)
        some = np.random.default_rng(0).choice(len(points), WRITER_SEES * 4, replace=False), chance.choice(len(points), SKIN_SEES * 4, replace=False)
        points, normals = self._on_card(points), self._on_card(normals)
        asked = []
        for rows, count in zip(some, (WRITER_SEES, SKIN_SEES)):
            rows = torch.from_numpy(rows).to(self.device)
            asked.append(rows[shape.farthest_points(points[0, rows], count)])
        seen, form = self.networks.look(points, normals, *asked)

        begun = [tokens.START, tokens.STYLES[style]] if given is None else tokens.written((given[0] - centre) / scale, given[1], style)
        row = writing.write(self.networks, seen, begun, seed, report)
        end = row.index(tokens.END)
        joints, parents = tokens.read(row[:end + 1])
        numbers = row[end + 1:end + 1 + len(joints) * tokens.SKIN]
        if len(numbers) != len(joints) * tokens.SKIN:
            raise RuntimeError("SkinTokens wrote fewer numbers for the skin than there are bones")
        numbers = torch.tensor(numbers, device=self.device).reshape(len(joints), tokens.SKIN) - tokens.WORDS

        distance = shape.bone_distances(v, joints, parents)
        places, normals = self._on_card(v), self._on_card(shape.vertex_normals(v, faces, face_normals))
        wanted = [torch.arange(len(v), device=self.device)] * len(joints)
        if len(v) > MANY:
            wanted = self._near(v, distance, numbers, form, places, normals)
        weights = self.networks.weights(numbers, form, places, normals, wanted).cpu().numpy().astype(np.float64)
        weights = shape.clean_weights(v, faces, weights, distance)
        if given is None:
            joints = shape.refine_finger_joints(v, weights, joints, parents, 2.0 / tokens.STEPS)
        return joints * scale + centre, parents, weights

    def _near(self, v, distance, numbers, form, places, normals) -> list[torch.Tensor]:
        """For each bone, the vertices it may move: those near one of a sample that it moves, and those it is the nearest bone of."""
        from scipy.spatial import cKDTree

        sample = np.random.default_rng(0).choice(len(v), MANY, replace=False)
        rows = torch.from_numpy(sample).to(self.device)
        rough = self.networks.weights(numbers, form, places[:, rows], normals[:, rows], [torch.arange(MANY, device=self.device)] * len(numbers)).cpu().numpy()
        rough = rough > 1e-3 * np.maximum(rough.sum(axis=1, keepdims=True), 1e-12)
        near = np.zeros(distance.shape, dtype=bool)
        near[np.arange(len(v)), distance.argmin(axis=1)] = True
        for nearest in cKDTree(v[sample]).query(v, k=8)[1].T:
            near |= rough[nearest]
        return [torch.from_numpy(np.flatnonzero(bone)).to(self.device) for bone in near.T]

    def rig(self, positions: np.ndarray, faces: np.ndarray, seed: int, style: str, convention: str,
            report: Callable[[float], None] = lambda _: None) -> Skeleton:
        """A new skeleton for the mesh. Raises RuntimeError or ValueError when the seed gives none."""
        return named(*self._made(positions @ UP.T, faces, seed, style, None, report), convention)

    def skin(self, positions: np.ndarray, faces: np.ndarray, heads: np.ndarray, parents: list[int], bones: list[int], seed: int, style: str,
             report: Callable[[float], None] = lambda _: None) -> np.ndarray:
        """Weights for a skeleton there is. Only ``bones`` get any; the skeleton must hold together through them."""
        kept, above = shape.trim_skeleton(parents, np.isin(np.arange(len(parents)), bones))
        weights = np.zeros((len(positions), len(parents)))
        weights[:, kept] = self._made(positions @ UP.T, faces, seed, style, (heads[kept] @ UP.T, above), report)[2]
        return weights
