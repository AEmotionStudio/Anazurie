"""Giving a mesh texture coordinates.

Written after the node UnwrapMesh of ComfyUI v0.48.2 (comfy_extras/nodes_mesh_postprocess.py and mesh3d/uv_unwrap/,
GPL-3.0) with its segmenter "pec"; `unwrap` stands for it. charts.py cuts the surface into pieces, flatten.py lays them out
flat and pack.py puts them into one square.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable

import numpy as np
import torch

from .charts import charts, surface
from .files import Mesh
from .flatten import AT_ONCE, flattened, flattened_alone, folds_over, looked_at, stretch
from .pack import packed, placed

Report = Callable[[float], None]  # told how much is done, from 0 to 1

FILLED = 0.62  # how much of the texture the charts are expected to cover
THIN = 100.0  # a chart that comes out this many times longer than wide has collapsed


def _welded(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mesh with vertices at the same place made one, and for each of them one that it was made from."""
    everyone = np.arange(len(vertices))
    size = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    if size == 0.0:
        return vertices, faces, everyone
    _, which = np.unique(np.round(vertices / (1e-5 * size)).astype(np.int64), axis=0, return_inverse=True)
    count = int(which.max()) + 1
    if count == len(vertices):
        return vertices, faces, everyone
    middle = np.zeros((count, 3), dtype=np.float32)
    np.add.at(middle, which, vertices)
    middle /= np.bincount(which)[:, None]
    source = np.empty(count, dtype=np.int64)
    source[which] = everyone
    return middle, which[faces], source


def unwrap(mesh: Mesh, size: int, padding: int, device: str | torch.device = "cuda", report: Report = lambda done: None) -> Mesh:
    """The mesh with new UVs for a texture of `size` pixels a side with `padding` pixels between the charts. Vertices along the
    seams are doubled, so there are more of them. Vertex colours and the texture stay; normals and all else are dropped, as
    is every face that uses a vertex twice."""
    device = torch.device(device)
    original = mesh.vertices.cpu().numpy().astype(np.float32)
    if not len(mesh.faces):
        raise ValueError("the mesh has no triangles")
    vertices, faces, source = _welded(original, mesh.faces.cpu().numpy().astype(np.int64))
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    shape = surface(torch.from_numpy(vertices).to(device), torch.from_numpy(faces).to(device))
    if float((shape.beside >= 0).float().mean()) < 0.25:
        logging.warning("most triangles of the mesh hang together with no other; each will be a chart of its own")
    chart = charts(shape, lambda done: report(0.02 + 0.33 * done))
    count = int(chart.max()) + 1
    areas = torch.zeros(count, device=device).index_add_(0, chart, shape.areas).cpu().numpy().astype(np.float64)
    chart, beside = chart.cpu().numpy(), shape.beside.cpu().numpy()
    del shape

    # from here on the faces are in the order of their charts, and each chart has its own vertices
    order = np.argsort(chart, kind="stable")
    row = np.empty(len(order), dtype=np.int64)
    of_face = chart[order]
    face_starts = np.concatenate([[0], np.bincount(chart, minlength=count).cumsum()])
    row[order] = np.arange(len(order)) - face_starts[of_face]
    keys, corners = np.unique(np.repeat(of_face, 3) * len(vertices) + faces[order].reshape(-1), return_inverse=True)
    corners = corners.reshape(-1, 3)
    used, of_vertex = keys % len(vertices), keys // len(vertices)
    starts = np.concatenate([[0], np.bincount(of_vertex, minlength=count).cumsum()])
    beside = beside[order]
    beside = np.where((beside >= 0) & (chart[beside] == of_face[:, None]), row[beside], -1)
    row = row[order]
    places = vertices[used].astype(np.float64)

    seen = looked_at(places, of_vertex, count)
    whole, worst, turned, empty = stretch(places, seen, corners, of_face, count)
    face_counts, vertex_counts = np.diff(face_starts), np.diff(starts)
    keep = face_counts <= 5
    maybe = ~keep & ((turned == 0) | (turned == face_counts)) & (empty == 0) & (whole <= 1.5) & (worst <= 2.0)
    for c in maybe.nonzero()[0]:
        f, v = slice(face_starts[c], face_starts[c + 1]), slice(starts[c], starts[c + 1])
        keep[c] = not folds_over(seen[v], corners[f] - starts[c], beside[f])
    report(0.4)
    flat = flattened(places, seen, corners, row, of_face, of_vertex, starts, (~keep & (vertex_counts <= AT_ONCE)).nonzero()[0], device)
    for c in (~keep & (vertex_counts > AT_ONCE)).nonzero()[0]:
        f, v = slice(face_starts[c], face_starts[c + 1]), slice(starts[c], starts[c + 1])
        flat[int(c)] = flattened_alone(places[v], seen[v], corners[f] - starts[c], beside[f])
    uvs = seen.astype(np.float32)
    for c, found in flat.items():
        box = np.ptp(found, axis=0)
        if np.isfinite(found).all() and max(box.max(), 1e-12) / max(box.min(), 1e-12) <= THIN:
            uvs[starts[c]:starts[c + 1]] = found
    report(0.65)

    a, b, c = (uvs[corners[:, i]] for i in range(3))
    flat_area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
    flat_areas = np.bincount(of_face, weights=flat_area.astype(np.float64), minlength=count)
    density = math.sqrt(size * size * FILLED / (float(areas.sum()) or 1.0))
    where = packed(uvs, starts, corners - starts[of_face][:, None], of_face, areas, flat_areas, density, padding, device,
                   lambda done: report(0.65 + 0.35 * done))
    uvs = placed(uvs, of_vertex, where)
    uvs[:, 1] = 1.0 - uvs[:, 1]
    out = np.empty_like(corners)
    out[order] = corners
    source = source[used]
    report(1.0)
    return Mesh(torch.from_numpy(original[source]), torch.from_numpy(out.astype(np.int32)), uvs=torch.from_numpy(uvs),
                colors=None if mesh.colors is None else mesh.colors.cpu()[torch.from_numpy(source)], texture=mesh.texture)
