"""Mesh work that more than one stage does: fewer triangles, and no loose crumbs."""

from __future__ import annotations

import numpy as np

GENTLE, HARD = 3, 7  # pyfqmr's aggressiveness
OVER = 1.05  # a result with more than this many times the triangles asked for is reduced again


def reduce_faces(vertices: np.ndarray, faces: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Down to about ``target`` triangles. Gently, which keeps thin parts whole, then hard for what is still too many:
    at very low numbers the gentle way stops early."""
    import pyfqmr

    for aggressiveness in (GENTLE, HARD):
        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(vertices, faces)
        simplifier.simplify_mesh(target_count=target, aggressiveness=aggressiveness, preserve_border=True, verbose=False)
        vertices, faces, _ = simplifier.getMesh()
        vertices, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)
        if len(faces) <= OVER * target:
            break
    return vertices, faces


def keep_large_parts(faces: np.ndarray, vertex_count: int, min_fraction: float) -> tuple[np.ndarray, int]:
    """Which triangles to keep, and how many pieces go: those with less than ``min_fraction`` of all triangles, but never
    the largest. Triangles that share a vertex belong together. Going by shared edges cut off whiskers and strands,
    because where a thin part is folded flat four triangles meet at one edge."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    keep = np.ones(len(faces), dtype=bool)
    if min_fraction <= 0 or len(faces) == 0:
        return keep, 0
    ends = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    link = sparse.coo_matrix((np.ones(len(ends), dtype=np.int8), (ends[:, 0], ends[:, 1])), shape=(vertex_count, vertex_count))
    part = connected_components(link, directed=False)[1][faces[:, 0]]
    counts = np.bincount(part)
    large = counts >= max(1, int(np.ceil(min_fraction * len(faces))))
    large[np.argmax(counts)] = True
    return large[part], int(((counts > 0) & ~large).sum())
