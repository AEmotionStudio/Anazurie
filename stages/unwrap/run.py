"""Unwrap stage: UVs for the low-poly mesh.

Method "charts" (ours):

1. Start from patches of faces that all point roughly the same way.
2. Join neighbouring patches, longest shared border first, for as long as the
   joined island still flattens without folds, without overlapping itself and
   within the stretch limit. Two patches can be joined along one stretch of
   their border only, which is how a limb unrolls into one island with one seam.
3. Flatten every island: a conformal (LSCM) start, then as-rigid-as-possible
   steps, which trade a little angle error for much less stretch.
4. Cut islands that are too long to fit the square at full size.
5. Pack the islands into the square, all at the same texel density, turned where
   that fits better and never mirrored. foil's packer does this; ours, which
   leaves more of the square empty, steps in when foil cannot be used.

Method "foil" hands the whole job to foil (https://github.com/codepawl/foil),
which is part of the `studio` program. It is also what is used when the charts
method fails. Method "xatlas" hands the whole job to xatlas, the last resort.

All are measured the same way from the finished UVs (islands, seam length,
stretch, folds, overlaps, how much of the square is used), so result.json says
how good the layout is whichever method made it.

UVs are in the glTF convention throughout: (0, 0) is the top-left texel corner.
CPU only; runs in the bridge stage's environment (`.venv` is a link to it).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stagelib import Stage  # noqa: E402

PACK_RESOLUTION = 1024  # the size the gap between islands is counted in
ARAP_STEPS = 20
FOIL_SECONDS = 300.0  # it usually needs less than one
FOIL_MAX_PADDING = 16  # the widest gap foil can keep
SQUEEZED = 0.5  # a place with less than this much of the usual sharpness counts as squeezed
SQUEEZED_ISLAND = 0.02  # an island with more of its area squeezed is cut up and laid out again...
SQUEEZED_SPECK = 1e-4  # ...unless what is squeezed is less than this share of the whole surface
TIME_LIMIT = 300.0  # seconds spent joining islands before settling for what there is


# -- the mesh and its edges ---------------------------------------------------


class Surface:
    """A welded triangle mesh with its inner edges (those shared by exactly two faces).

    A corner is one vertex of one face, numbered face * 3 + k. Cutting the mesh
    along seams is done on corners: two corners become the same UV vertex when
    an uncut edge joins them.
    """

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        self.v = np.asarray(vertices, dtype=np.float64)
        self.f = np.asarray(faces, dtype=np.int64)
        m, n = len(self.f), len(self.v)
        start = self.f.reshape(-1)
        end = self.f[:, [1, 2, 0]].reshape(-1)
        key = np.minimum(start, end) * n + np.maximum(start, end)
        order = np.argsort(key, kind="stable")
        sorted_key = key[order]
        first = np.nonzero(np.r_[True, sorted_key[1:] != sorted_key[:-1]])[0]
        count = np.diff(np.r_[first, len(sorted_key)])
        pair = first[count == 2]
        h0, h1 = order[pair], order[pair + 1]
        nxt = lambda h: h - h % 3 + (h % 3 + 1) % 3  # noqa: E731
        same_way = start[h0] == start[h1]  # true only where the two faces are wound against each other
        self.f0, self.f1 = h0 // 3, h1 // 3
        # Corners of the edge's two end vertices, in each of its two faces.
        self.a0, self.b0 = h0, nxt(h0)
        self.a1 = np.where(same_way, h1, nxt(h1))
        self.b1 = np.where(same_way, nxt(h1), h1)
        self.ea, self.eb = start[h0], end[h0]
        self.length = np.linalg.norm(self.v[self.ea] - self.v[self.eb], axis=1)
        self.other_edges = int((count != 2).sum())  # open or shared by three or more faces: always a seam
        # Where two faces are wound against each other the surface doubles back on itself or changes sides
        # (LATO.2's rebuilt surface has a few such edges on thin parts). No island crosses them, so every
        # island has one front side and its UVs are never mirrored.
        self.fixed_seam = same_way
        cross = np.cross(self.v[self.f[:, 1]] - self.v[self.f[:, 0]], self.v[self.f[:, 2]] - self.v[self.f[:, 0]])
        self.area = np.linalg.norm(cross, axis=1) / 2.0
        self.normal = cross / np.maximum(2.0 * self.area[:, None], 1e-30)
        self.corner_vertex = start
        self.m = m

    def labels(self, seam: np.ndarray) -> np.ndarray:
        """Island number of every face: faces joined across edges that are not seams."""
        keep = ~seam
        graph = sparse.coo_matrix((np.ones(int(keep.sum()), dtype=np.int8), (self.f0[keep], self.f1[keep])), shape=(self.m, self.m))
        return connected_components(graph, directed=False)[1]

    def cut(self, face_ids: np.ndarray, joined: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The faces `face_ids` as their own mesh, connected only across `joined` edges.

        Returns (original vertex of every new vertex, faces indexing the new vertices).
        """
        inside = np.zeros(self.m, dtype=bool)
        inside[face_ids] = True
        e = joined & inside[self.f0] & inside[self.f1]
        rows = np.r_[self.a0[e], self.b0[e]]
        cols = np.r_[self.a1[e], self.b1[e]]
        graph = sparse.coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(self.m * 3, self.m * 3))
        group = connected_components(graph, directed=False)[1]
        corners = face_ids[:, None] * 3 + np.arange(3)[None, :]
        unique, first, inverse = np.unique(group[corners.reshape(-1)], return_index=True, return_inverse=True)
        return self.corner_vertex[corners.reshape(-1)[first]], inverse.reshape(-1, 3)


# -- flattening one island -----------------------------------------------------


def reference_triangles(p: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every triangle laid flat by itself: corners at (0,0), (l,0), (a,b). Returns (3 x 2 coordinates, area)."""
    e1 = p[faces[:, 1]] - p[faces[:, 0]]
    e2 = p[faces[:, 2]] - p[faces[:, 0]]
    length = np.maximum(np.linalg.norm(e1, axis=1), 1e-15)
    x_axis = e1 / length[:, None]
    a = np.einsum("ij,ij->i", e2, x_axis)
    b = np.maximum(np.linalg.norm(e2 - a[:, None] * x_axis, axis=1), 1e-15)
    flat = np.zeros((len(faces), 3, 2))
    flat[:, 1, 0] = length
    flat[:, 2, 0] = a
    flat[:, 2, 1] = b
    return flat, length * b / 2.0


def jacobians(flat: np.ndarray, uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The 2x2 map from each flat triangle to its place in the UV layout, as (a, b, c, d) = [[a, b], [c, d]]."""
    length, a, b = flat[:, 1, 0], flat[:, 2, 0], flat[:, 2, 1]
    d1 = uv[faces[:, 1]] - uv[faces[:, 0]]
    d2 = uv[faces[:, 2]] - uv[faces[:, 0]]
    col0 = d1 / length[:, None]
    col1 = (d2 - col0 * a[:, None]) / b[:, None]
    return np.stack([col0[:, 0], col1[:, 0], col0[:, 1], col1[:, 1]], axis=1)


def singular_values(j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Largest and smallest stretch of each triangle; the smallest is negative where the triangle is folded over."""
    e, f = (j[:, 0] + j[:, 3]) / 2.0, (j[:, 0] - j[:, 3]) / 2.0
    g, h = (j[:, 2] + j[:, 1]) / 2.0, (j[:, 2] - j[:, 1]) / 2.0
    q, r = np.hypot(e, h), np.hypot(f, g)
    return q + r, q - r


def lscm(p: np.ndarray, faces: np.ndarray, flat: np.ndarray, area: np.ndarray) -> np.ndarray | None:
    """Least-squares conformal map with two pinned vertices."""
    n = len(p)
    if n == 3:
        return flat[0].copy()
    x, y = flat[:, :, 0], flat[:, :, 1]
    scale = 1.0 / np.sqrt(np.maximum(area, 1e-30))
    bx = (y[:, [1, 2, 0]] - y[:, [2, 0, 1]]) * scale[:, None]  # d/dx weights of the three corners
    by = (x[:, [2, 0, 1]] - x[:, [1, 2, 0]]) * scale[:, None]  # d/dy weights
    t = len(faces)
    row = np.repeat(np.arange(t), 3)
    col = faces.reshape(-1)
    rows = np.r_[row, row, row + t, row + t]
    cols = np.r_[col, col + n, col, col + n]
    vals = np.r_[bx.reshape(-1), -by.reshape(-1), by.reshape(-1), bx.reshape(-1)]
    system = sparse.csc_matrix((vals, (rows, cols)), shape=(2 * t, 2 * n))

    pin_a = int(np.argmax(np.linalg.norm(p - p.mean(axis=0), axis=1)))
    pin_b = int(np.argmax(np.linalg.norm(p - p[pin_a], axis=1)))
    if pin_a == pin_b:
        return None
    pinned = np.array([pin_a, pin_b, pin_a + n, pin_b + n])
    values = np.array([0.0, float(np.linalg.norm(p[pin_b] - p[pin_a])), 0.0, 0.0])
    free = np.setdiff1d(np.arange(2 * n), pinned)
    a_free = system[:, free]
    rhs = -(system[:, pinned] @ values)
    try:
        solution = splu((a_free.T @ a_free).tocsc()).solve(a_free.T @ rhs)
    except RuntimeError:
        return None
    if not np.all(np.isfinite(solution)):
        return None
    full = np.zeros(2 * n)
    full[free] = solution
    full[pinned] = values
    return np.stack([full[:n], full[n:]], axis=1)


def arap(uv: np.ndarray, faces: np.ndarray, flat: np.ndarray, area: np.ndarray, steps: int, good_enough=None) -> np.ndarray | None:
    """As-rigid-as-possible refinement (Liu et al. 2008): pulls every triangle towards its true shape and size.

    `good_enough(uv)`, when given, is asked every few steps and ends the work early once it says yes.
    """
    n, t = len(uv), len(faces)
    i1, i2 = [1, 2, 0], [2, 0, 1]
    # Weight of the edge opposite each corner: the cotangent of the corner's angle, kept positive.
    to1 = flat[:, i1] - flat  # (t, 3, 2): from each corner to the next
    to2 = flat[:, i2] - flat
    cot = np.maximum(np.einsum("tkj,tkj->tk", to1, to2) / np.maximum(2.0 * area[:, None], 1e-30), 1e-3)
    ia, ib = faces[:, i1].reshape(-1), faces[:, i2].reshape(-1)
    w = cot.reshape(-1)
    # One more on the first diagonal entry holds the layout in place; the system is otherwise free to slide.
    laplacian = sparse.coo_matrix(
        (np.r_[w, w, -w, -w, 1.0], (np.r_[ia, ib, ia, ib, 0], np.r_[ia, ib, ib, ia, 0])), shape=(n, n)
    ).tocsc()
    try:
        solver = splu(laplacian)
    except RuntimeError:
        return None
    edge = (flat[:, i1] - flat[:, i2]).reshape(-1, 2) * w[:, None]  # the same edges, weighted, in each triangle's flat frame
    k = np.arange(3 * t)
    gather = sparse.coo_matrix((np.r_[np.ones(3 * t), -np.ones(3 * t)], (np.r_[ia, ib], np.r_[k, k])), shape=(n, 3 * t)).tocsr()
    length, a, b = flat[:, 1, 0], flat[:, 2, 0], flat[:, 2, 1]
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    for step in range(1, steps + 1):
        d1, d2 = uv[f1] - uv[f0], uv[f2] - uv[f0]
        col0 = d1 / length[:, None]
        col1 = (d2 - col0 * a[:, None]) / b[:, None]
        # The rotation closest to each triangle's map from its flat frame into the layout.
        angle = np.arctan2(col0[:, 1] - col1[:, 0], col0[:, 0] + col1[:, 1])
        c, s = np.repeat(np.cos(angle), 3), np.repeat(np.sin(angle), 3)
        target = np.stack([c * edge[:, 0] - s * edge[:, 1], s * edge[:, 0] + c * edge[:, 1]], axis=1)
        uv = solver.solve(gather @ target)
        if not np.all(np.isfinite(uv)):
            return None
        if good_enough is not None and step % 5 == 0 and step < steps and good_enough(uv):
            break
    return uv


def border_edges(faces: np.ndarray) -> np.ndarray:
    """Edges used by one face only, as pairs of vertices."""
    n = int(faces.max()) + 1
    a, b = faces.reshape(-1), faces[:, [1, 2, 0]].reshape(-1)
    key, counts = np.unique(np.minimum(a, b) * n + np.maximum(a, b), return_counts=True)
    key = key[counts == 1]
    return np.stack([key // n, key % n], axis=1)


def wraps_over_itself(uv: np.ndarray, faces: np.ndarray) -> bool:
    """True when the faces around some vertex go more than once round it, so that they lie on top of each other
    without any of them being folded."""
    d1 = uv[faces[:, [1, 2, 0]]] - uv[faces]
    d2 = uv[faces[:, [2, 0, 1]]] - uv[faces]
    angle = np.abs(np.arctan2(d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0], np.einsum("tkj,tkj->tk", d1, d2)))
    total = np.bincount(faces.reshape(-1), weights=angle.reshape(-1), minlength=len(uv))
    return bool(total.max() > 2.0 * np.pi + 1e-3)


def boundary_crosses_itself(uv: np.ndarray, faces: np.ndarray) -> bool:
    """True when the island's outline crosses itself, which means the island overlaps itself."""
    border = border_edges(faces)
    if len(border) < 4:
        return False
    p, q = uv[border[:, 0]], uv[border[:, 1]]
    lo, hi = np.minimum(p, q), np.maximum(p, q)

    def side(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])

    step = max(1, 2_000_000 // len(border))
    for start in range(0, len(border), step):
        sl = slice(start, start + step)
        pi, qi = p[sl, None, :], q[sl, None, :]
        pj, qj = p[None, :, :], q[None, :, :]
        apart = (
            (hi[sl, None, 0] < lo[None, :, 0]) | (hi[None, :, 0] < lo[sl, None, 0])
            | (hi[sl, None, 1] < lo[None, :, 1]) | (hi[None, :, 1] < lo[sl, None, 1])
        )
        shared = (
            (border[sl, None, 0] == border[None, :, 0]) | (border[sl, None, 0] == border[None, :, 1])
            | (border[sl, None, 1] == border[None, :, 0]) | (border[sl, None, 1] == border[None, :, 1])
        )
        crossing = (side(pi, qi, pj) * side(pi, qi, qj) < 0) & (side(pj, qj, pi) * side(pj, qj, qi) < 0)
        if np.any(crossing & ~apart & ~shared):
            return True
    return False


def measure(flat: np.ndarray, area: np.ndarray, uv: np.ndarray, faces: np.ndarray) -> tuple[float, dict]:
    """Scale that makes the layout's area equal the surface's, and the stretch at that scale.

    Stretch of a triangle is the larger of how much it is pulled out one way and
    squeezed the other: 1 is none, 2 means texels twice as long as they should be.
    """
    big, small = singular_values(jacobians(flat, uv, faces))
    folded = small <= 1e-9
    uv_area = float(np.sum(big * np.abs(small) * area))
    scale = np.sqrt(uv_area / max(float(area.sum()), 1e-30)) if uv_area > 0 else 1.0
    stretch = np.maximum(big / scale, scale / np.maximum(small, 1e-9))
    order = np.argsort(stretch)
    cumulative = np.cumsum(area[order]) / max(float(area.sum()), 1e-30)
    p95 = float(stretch[order][min(len(order) - 1, int(np.searchsorted(cumulative, 0.95)))])
    mean = float(np.sum(np.minimum(stretch, 100.0) * area) / max(float(area.sum()), 1e-30))
    squeezed = float(area[np.sqrt(np.maximum(big * small, 0.0)) < SQUEEZED * scale].sum()) / max(float(area.sum()), 1e-30)
    return scale, {"folded": int(folded.sum()), "mean": mean, "p95": p95, "squeezed": squeezed}


def flatten(p: np.ndarray, faces: np.ndarray, limit: float | None) -> np.ndarray | None:
    """UVs for one island at true size, or None when it cannot be laid flat.

    With a limit this answers "can these faces be one island?": the layout must stay within the stretch
    limit, and the relaxing step is skipped when the conformal start already does. With limit None the
    best layout without folds or overlaps is returned whatever its stretch.
    """
    if len(border_edges(faces)) == 0:
        return None  # closed surface: nothing to open it along
    flat, area = reference_triangles(p, faces)
    start = lscm(p, faces, flat, area)
    if start is None:
        return None
    scale, stats = measure(flat, area, start, faces)
    if stats["folded"]:
        return None
    start = start / scale

    def within(s: dict) -> bool:
        return limit is None or (s["folded"] == 0 and s["p95"] <= limit and s["mean"] <= 1.0 + (limit - 1.0) / 2.0)

    candidates = []
    if limit is None or not within(stats):
        early = None if limit is None else (lambda uv: within(measure(flat, area, uv, faces)[1]))
        relaxed = arap(start, faces, flat, area, ARAP_STEPS, early)
        if relaxed is not None:
            scale, relaxed_stats = measure(flat, area, relaxed, faces)
            if relaxed_stats["folded"] == 0 and (relaxed_stats["p95"] <= stats["p95"] or limit is not None) and within(relaxed_stats):
                candidates.append(relaxed / scale)
    if within(stats):
        candidates.append(start)
    for uv in candidates:
        if not wraps_over_itself(uv, faces) and not boundary_crosses_itself(uv, faces):
            return uv
    return None


def project(p: np.ndarray, faces: np.ndarray, normal: np.ndarray) -> np.ndarray | None:
    """Flat projection along the island's average direction; used when nothing better works."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_axis = np.cross(normal, helper)
    u_axis /= np.linalg.norm(u_axis)
    v_axis = np.cross(normal, u_axis)
    uv = np.stack([p @ u_axis, p @ v_axis], axis=1)
    flat, area = reference_triangles(p, faces)
    scale, stats = measure(flat, area, uv, faces)
    if stats["folded"] or wraps_over_itself(uv, faces) or boundary_crosses_itself(uv, faces):
        return None
    return uv / scale


# -- choosing the islands -------------------------------------------------------


def starting_patches(s: Surface, angle: float) -> np.ndarray:
    """Seams around patches of faces that all point within `angle` degrees of their patch's average direction."""
    import heapq

    limit = np.cos(np.radians(angle))
    parent = np.arange(s.m)
    members: dict[int, np.ndarray] = {}
    total = s.normal * s.area[:, None]
    version = np.zeros(s.m, dtype=np.int64)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    def cost(a: int, b: int) -> float:
        na, nb = total[a], total[b]
        return 1.0 - float(na @ nb) / max(float(np.linalg.norm(na) * np.linalg.norm(nb)), 1e-30)

    heap = [(cost(int(a), int(b)), e, 0, 0) for e, (a, b) in enumerate(zip(s.f0, s.f1)) if not s.fixed_seam[e]]
    heapq.heapify(heap)
    while heap:
        c, e, va, vb = heapq.heappop(heap)
        a, b = find(int(s.f0[e])), find(int(s.f1[e]))
        if a == b:
            continue
        if va != version[a] or vb != version[b]:
            heapq.heappush(heap, (cost(a, b), e, int(version[a]), int(version[b])))
            continue
        merged = total[a] + total[b]
        length = np.linalg.norm(merged)
        if length < 1e-30:
            continue
        ids = np.r_[members.get(a, np.array([a])), members.get(b, np.array([b]))]
        if float((s.normal[ids] @ (merged / length)).min()) < limit:
            continue
        parent[b] = a
        total[a] = merged
        members[a] = ids
        members.pop(b, None)
        version[a] += 1
    roots = np.array([find(i) for i in range(s.m)])
    return (roots[s.f0] != roots[s.f1]) | s.fixed_seam


def runs_of(s: Surface, edge_ids: np.ndarray) -> list[np.ndarray]:
    """Split a set of edges into stretches that hang together end to end."""
    if len(edge_ids) == 1:
        return [edge_ids]
    verts, inverse = np.unique(np.r_[s.ea[edge_ids], s.eb[edge_ids]], return_inverse=True)
    k = len(edge_ids)
    rows = np.r_[np.arange(k), np.arange(k)]
    link = sparse.coo_matrix((np.ones(2 * k, dtype=np.int8), (rows, inverse)), shape=(k, len(verts))).tocsr()
    count, label = connected_components(link @ link.T, directed=False)
    return [edge_ids[label == i] for i in range(count)]


class Islands:
    """The seams, and the flat layouts found for islands while deciding where the seams go."""

    def __init__(self, s: Surface, seam: np.ndarray, limit: float, largest: float = 1.0) -> None:
        self.s, self.seam, self.limit = s, seam, limit
        self.largest = largest * float(s.area.sum())  # no island may cover more of the surface than this
        self.layouts: dict[tuple[int, int], np.ndarray] = {}  # by (first face, number of faces): the layout a join was accepted with
        self.tests = 0

    def attempt(self, face_ids: np.ndarray, removed: np.ndarray) -> bool:
        """Can `face_ids` be one island with the seam edges `removed` joined up?"""
        joined = ~self.seam
        joined[removed] = True
        vertex, faces = self.s.cut(np.sort(face_ids), joined)
        self.tests += 1
        uv = flatten(self.s.v[vertex], faces, self.limit)
        if uv is not None:
            self.layouts[(int(face_ids.min()), len(face_ids))] = uv
        return uv is not None

    def join_all(self, stage: Stage | None = None) -> None:
        s = self.s
        rejected: set[tuple] = set()
        started = time.monotonic()
        while True:
            if time.monotonic() - started > TIME_LIMIT:
                if stage:
                    stage.log(f"stopped joining islands after {TIME_LIMIT:.0f} s; the layout is valid but could have fewer islands")
                break
            label = s.labels(self.seam)
            count = int(label.max()) + 1
            order = np.argsort(label, kind="stable")
            bounds = np.searchsorted(label[order], np.arange(count + 1))
            ident = [(int(order[bounds[i]]), int(bounds[i + 1] - bounds[i])) for i in range(count)]  # (first face, size)
            seam_ids = np.nonzero(self.seam & ~s.fixed_seam)[0]
            if len(seam_ids) == 0:
                break
            la, lb = label[s.f0[seam_ids]], label[s.f1[seam_ids]]
            lo, hi = np.minimum(la, lb), np.maximum(la, lb)
            groups, inverse = np.unique(lo * count + hi, return_inverse=True)
            lengths = np.bincount(inverse, weights=s.length[seam_ids])
            by_group = np.argsort(inverse, kind="stable")
            group_bounds = np.searchsorted(inverse[by_group], np.arange(len(groups) + 1))
            done = None
            for g in np.argsort(-lengths):
                a, b = int(groups[g] // count), int(groups[g] % count)
                edges = seam_ids[by_group[group_bounds[g]:group_bounds[g + 1]]]
                faces = order[bounds[a]:bounds[a + 1]] if a == b else np.r_[order[bounds[a]:bounds[a + 1]], order[bounds[b]:bounds[b + 1]]]
                if a != b and float(s.area[faces].sum()) > self.largest:
                    continue
                if a == b:
                    # A seam inside one island: try closing each stretch of it.
                    options = [("self", int(run.min()), len(run), run) for run in runs_of(s, edges)]
                else:
                    options = [("all", 0, 0, edges)]
                for kind, tag_a, tag_b, removed in options:
                    key = (ident[a], ident[b], kind, tag_a, tag_b)
                    if key in rejected:
                        continue
                    result = self.attempt(faces, removed)
                    if not result and kind == "all":
                        rejected.add(key)
                        runs = runs_of(s, edges)
                        if len(runs) > 1:
                            # Joined along its whole border the pair closes into a tube. Try the longest stretch alone.
                            removed = max(runs, key=lambda run: float(s.length[run].sum()))
                            key = (ident[a], ident[b], "run", 0, 0)
                            if key in rejected:
                                continue
                            result = self.attempt(faces, removed)
                    if not result:
                        rejected.add(key)
                        continue
                    done = removed
                    break
                if done is not None:
                    break
            if done is None:
                break
            self.seam[done] = False

    def split(self, face_ids: np.ndarray, second: np.ndarray) -> bool:
        """Put a seam between the faces where `second` is true and the rest. False when either side is empty."""
        if second.all() or not second.any():
            return False
        s = self.s
        side = np.zeros(s.m, dtype=np.int8)
        side[face_ids] = np.where(second, 2, 1)
        self.seam |= (side[s.f0] > 0) & (side[s.f1] > 0) & (side[s.f0] != side[s.f1])
        return True

    def pieces(self, face_ids: np.ndarray, corners: np.ndarray | None) -> list[tuple[np.ndarray, np.ndarray | None]]:
        """The islands `face_ids` now falls into, as `finish` queues them. ``corners``: the layout they had together."""
        label = self.s.labels(self.seam)[face_ids]
        return [(face_ids[label == i], None if corners is None else corners[label == i]) for i in np.unique(label)]

    def finish(self) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], dict]:
        """A layout for every island: (original vertex per UV vertex, faces, UVs), faces in mesh order per island."""
        s = self.s
        label = s.labels(self.seam)
        out, face_order = [], []
        how = {"projected": 0, "halved": 0, "too_long": 0, "squeezed_cut": 0}
        longest = np.sqrt(float(s.area.sum()))  # the packed square is a little wider than this, in the mesh's own unit
        total = float(s.area.sum())
        pending = []  # the faces of an island, and the layout it has already, by corner: the one joining accepted, or its part of a cut one
        for i in range(int(label.max()) + 1):
            face_ids = np.nonzero(label == i)[0]
            vertex, faces = s.cut(face_ids, ~self.seam)
            accepted = self.layouts.get((int(face_ids.min()), len(face_ids)))
            pending.append((face_ids, accepted[faces] if accepted is not None and len(accepted) == len(vertex) else None))
        while pending:
            face_ids, corners = pending.pop()
            vertex, faces = s.cut(face_ids, ~self.seam)
            p = s.v[vertex]
            flat, area = reference_triangles(p, faces)

            def poor(uv: np.ndarray) -> tuple[bool, float]:
                stats = measure(flat, area, uv, faces)[1]
                return stats["squeezed"] > SQUEEZED_ISLAND and stats["squeezed"] * float(area.sum()) > SQUEEZED_SPECK * total, stats["p95"]

            uv = flatten(p, faces, None)
            if corners is not None:
                # Relaxing the layout it has fully is usually better still, but can come out worse or not at all; then
                # the one it has stands.
                kept = np.zeros((len(vertex), 2))
                kept[faces] = corners
                kept /= measure(flat, area, kept, faces)[0]
                if uv is None or poor(uv) > poor(kept):
                    uv = kept
            if uv is None:
                normal = (s.normal[face_ids] * s.area[face_ids, None]).sum(axis=0)
                length = np.linalg.norm(normal)
                uv = project(p, faces, normal / length) if length > 1e-30 else None
                how["projected"] += uv is not None
            if uv is not None and len(face_ids) > 1:
                # A piece longer than the packed square would make every other piece smaller: cut it across the middle.
                long_way = upright(uv)[:, 1]
                if np.ptp(long_way) > longest:
                    along = long_way[faces].mean(axis=1)
                    if self.split(face_ids, along > (long_way.min() + long_way.max()) / 2.0):
                        how["too_long"] += 1
                        pending.extend(self.pieces(face_ids, uv[faces]))
                        continue
            squeezed = uv is not None and poor(uv)[0]
            if (uv is None or squeezed) and len(face_ids) > 1:
                # Cut the island in two across its longest direction and lay out each half; a single face always works.
                centre = s.v[s.f[face_ids]].mean(axis=1)
                centre -= centre.mean(axis=0)
                along = centre @ np.linalg.svd(centre, full_matrices=False)[2][0]
                if not self.split(face_ids, along > np.median(along)):
                    self.split(face_ids, np.arange(len(face_ids)) >= len(face_ids) // 2)
                how["squeezed_cut" if squeezed else "halved"] += 1
                pending.extend(self.pieces(face_ids, None))
                continue
            if uv is None:
                uv = flat[0]
            out.append((vertex, faces, uv))
            face_order.append(face_ids)
        return out, {"face_order": np.concatenate(face_order), **how}


# -- packing, measuring, writing -------------------------------------------------


def upright(uv: np.ndarray) -> np.ndarray:
    """Turn an island so that its smallest enclosing rectangle is upright, tall side up. Never mirrors."""
    from scipy.spatial import ConvexHull, QhullError

    if len(uv) < 3:
        return uv
    try:
        hull = uv[ConvexHull(uv).vertices]
    except QhullError:
        return uv
    edges = np.roll(hull, -1, axis=0) - hull
    best, best_area = uv, np.inf
    for angle in np.unique(np.round(np.arctan2(edges[:, 1], edges[:, 0]) % (np.pi / 2), 6)):
        c, s = np.cos(-angle), np.sin(-angle)
        turned = hull @ np.array([[c, s], [-s, c]])
        size = turned.max(axis=0) - turned.min(axis=0)
        if size[0] * size[1] < best_area:
            best_area = size[0] * size[1]
            best = uv @ np.array([[c, s], [-s, c]])
            if size[0] > size[1]:
                best = best @ np.array([[0.0, 1.0], [-1.0, 0.0]])
    return best


def island_mask(uv: np.ndarray, faces: np.ndarray, scale: float, margin: int) -> tuple[np.ndarray, np.ndarray]:
    """The grid cells an island touches at `scale` cells per unit, grown by `margin` cells. Returns (mask, the
    island's lowest corner in cells, to subtract before adding the mask's position)."""
    from PIL import Image, ImageDraw
    from scipy import ndimage

    cells = uv * scale
    low = np.floor(cells.min(axis=0)) - margin - 1
    size = np.ceil(cells.max(axis=0)).astype(int) - low.astype(int) + margin + 2
    picture = Image.new("1", (int(size[0]), int(size[1])), 0)
    draw = ImageDraw.Draw(picture)
    for tri in (cells - low)[faces]:
        draw.polygon([tuple(q) for q in tri], fill=1, outline=1)
    mask = np.asarray(picture, dtype=bool)
    return ndimage.binary_dilation(mask, iterations=margin + 1), low  # one more cell: polygons are drawn to the nearest cell


def pack(layouts: list[tuple[np.ndarray, np.ndarray]], padding: int, grid: int = 512) -> tuple[list[np.ndarray], float]:
    """Arrange islands, given as (UVs at true size, faces), in the unit square.

    Every island keeps its true size relative to the others, may be turned by a quarter but is never mirrored,
    and stays `padding` texels (of a PACK_RESOLUTION texture) from the others and the border. Islands go in
    tallest first, each at the lowest free place, on a grid of occupied cells; the common scale is lowered until
    all of them fit. Returns the packed UVs per island and the share of the square that is covered.
    """
    from scipy import ndimage
    from scipy.signal import fftconvolve

    margin = int(np.ceil(padding * grid / PACK_RESOLUTION / 2.0))
    turned = [upright(uv) for uv, _ in layouts]
    quarter = np.array([[0.0, 1.0], [-1.0, 0.0]])
    height = [float(np.ptp(uv[:, 1])) for uv in turned]
    order = np.argsort(height)[::-1]
    area = 0.0
    for uv, f in layouts:
        d1, d2 = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
        area += float(np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum()) / 2.0
    longest = max(max(np.ptp(uv, axis=0)) for uv in turned)
    scale = min(grid * np.sqrt(0.9 / max(area, 1e-30)), (grid - 2 * margin - 4) / max(longest, 1e-30))
    while True:
        occupied = np.zeros((grid, grid), dtype=np.float32)
        placed: list[tuple[int, np.ndarray]] = []
        for i in order:
            faces = layouts[i][1]
            best = None
            for uv in (turned[i], turned[i] @ quarter):
                mask, low = island_mask(uv, faces, scale, margin)
                h, w = mask.shape
                if h > grid or w > grid:
                    continue
                clash = fftconvolve(occupied, mask[::-1, ::-1].astype(np.float32), mode="valid") if placed else np.zeros((grid - h + 1, grid - w + 1))
                free = clash < 0.5
                rows = np.nonzero(free.any(axis=1))[0]
                if len(rows) == 0:
                    continue
                y = int(rows[0])
                x = int(np.argmax(free[y]))
                if best is None or y + h < best[0]:
                    best = (y + h, y, x, mask, low, uv)
            if best is None:
                break
            _, y, x, mask, low, uv = best
            # Later islands keep clear of this one's grown outline, so only its own cells are marked.
            own = ndimage.binary_erosion(mask, iterations=margin) if margin else mask
            occupied[y:y + mask.shape[0], x:x + mask.shape[1]] += own
            placed.append((i, (uv * scale - low + [x, y]) / grid))
        if len(placed) == len(layouts):
            break
        scale *= 0.96
    packed: list[np.ndarray] = [None] * len(layouts)  # type: ignore[list-item]
    for i, uv in placed:
        packed[i] = uv
    return packed, float((occupied > 0).mean())


def foil(request: dict) -> tuple[np.ndarray, np.ndarray]:
    """Ask foil, inside the `studio` program, to pack or unwrap. Returns (UVs, faces indexing them)."""
    built = Path(__file__).resolve().parents[2] / "app" / "server" / "target" / "release" / "studio"
    program = Path(os.environ.get("STUDIO_PROGRAM", built))
    if not program.is_file():
        program = built  # the one that started this job has been rebuilt since
    done = subprocess.run([str(program), "uv"], input=json.dumps(request), capture_output=True, text=True, timeout=FOIL_SECONDS)
    if done.returncode:
        raise RuntimeError(f"foil stopped: {done.stderr.strip()[-300:]}")
    answer = json.loads(done.stdout)
    return np.asarray(answer["uv"], dtype=np.float64), np.asarray(answer["faces"], dtype=np.int64)


def pack_with_foil(layouts: list[tuple[np.ndarray, np.ndarray]], padding: int) -> list[np.ndarray]:
    """Like `pack`, but tighter: eight directions, a finer grid, and small islands inside the holes of large ones."""
    islands = []
    for uv, f in layouts:
        d1, d2 = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
        area = float(np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum()) / 2.0
        islands.append({"uv": uv.tolist(), "faces": f.tolist(), "area": area})
    packed, _ = foil({"margin": padding, "pack": islands})
    sizes = [len(uv) for uv, _ in layouts]
    if len(packed) != sum(sizes) or not np.isfinite(packed).all():
        raise RuntimeError("foil's answer does not match the islands it was given")
    return np.split(packed, np.cumsum(sizes)[:-1])


def unwrap_charts(s: Surface, stage: Stage, limit: float, angle: float, padding: int, largest: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    stage.progress("patches", 0.05, "Finding patches that face the same way")
    seam = starting_patches(s, angle)
    patches = int(s.labels(seam).max()) + 1
    stage.progress("join", 0.15, f"Joining {patches:,} patches into islands")
    islands = Islands(s, seam, limit, largest)
    islands.join_all(stage)
    layouts, how = islands.finish()

    stage.progress("pack", 0.8, f"Packing {len(layouts):,} islands")
    flat, packed, packer = [(uv, faces) for _, faces, uv in layouts], None, "foil"
    if padding <= FOIL_MAX_PADDING:
        try:
            packed = pack_with_foil(flat, padding)
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
            stage.log(f"foil could not pack the islands ({error}); using our own packer")
    if packed is None:
        (packed, _), packer = pack(flat, padding), "own"
    face_parts, offset = [], 0
    for _, faces, _ in layouts:
        face_parts.append(faces + offset)
        offset += int(faces.max()) + 1
    vertex = np.concatenate([v for v, _, _ in layouts])
    faces = np.concatenate(face_parts)
    uv = np.concatenate(packed)
    # Back to the mesh's own face order.
    restored = np.empty_like(faces)
    restored[how.pop("face_order")] = faces
    return vertex, restored, uv, {"packer": packer, "patches": patches, "join_tests": islands.tests, "fixed_seam_edges": int(s.fixed_seam.sum()), **how}


def unwrap_foil(s: Surface, stage: Stage, padding: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    stage.progress("foil", 0.2, "Unwrapping with foil")
    uv, uv_faces = foil({"margin": min(padding, FOIL_MAX_PADDING), "unwrap": {"positions": s.v.tolist(), "faces": s.f.tolist()}})
    if uv_faces.shape != s.f.shape:
        raise RuntimeError("foil's answer does not match the mesh it was given")
    # One vertex for every pair of a mesh vertex and a UV that some corner uses.
    corner, corner_uv = s.f.reshape(-1), uv_faces.reshape(-1)
    _, first, faces = np.unique(corner * len(uv) + corner_uv, return_index=True, return_inverse=True)
    return corner[first], faces.reshape(-1, 3), uv[corner_uv[first]], {}


def unwrap_xatlas(s: Surface, stage: Stage, padding: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    import xatlas

    stage.progress("xatlas", 0.2, "Unwrapping with xatlas")
    atlas = xatlas.Atlas()
    atlas.add_mesh(s.v.astype(np.float32), s.f.astype(np.uint32))
    options = xatlas.PackOptions()
    options.resolution = PACK_RESOLUTION
    options.padding = padding
    options.bilinear = True
    atlas.generate(pack_options=options)
    mapping, indices, uv = atlas.get_mesh(0)
    return np.asarray(mapping, dtype=np.int64), np.asarray(indices, dtype=np.int64).reshape(-1, 3), np.asarray(uv, dtype=np.float64), {}


def cover_counts(uv: np.ndarray, faces: np.ndarray, size: int) -> np.ndarray:
    """How many triangles cover each texel centre."""
    tri = uv[faces] * size - 0.5
    counts = np.zeros(size * size, dtype=np.int32)
    lo = np.clip(np.ceil(tri.min(axis=1)).astype(np.int64), 0, size - 1)
    hi = np.clip(np.floor(tri.max(axis=1)).astype(np.int64), 0, size - 1)
    span = (hi - lo + 1).max(axis=1)
    cap = 4
    remaining = np.nonzero((hi >= lo).all(axis=1))[0]
    while len(remaining):
        fits = span[remaining] <= cap
        batch, remaining = remaining[fits], remaining[~fits]
        grid = np.stack(np.meshgrid(np.arange(cap), np.arange(cap), indexing="xy"), axis=-1).reshape(-1, 2)
        step = max(1, 2_000_000 // (cap * cap))
        for start in range(0, len(batch), step):
            ids = batch[start:start + step]
            px = lo[ids][:, None, :] + grid[None, :, :]
            a, b, c = (tri[ids, k][:, None, :] for k in range(3))
            area = (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
            with np.errstate(divide="ignore", invalid="ignore"):
                w0 = ((b[..., 0] - px[..., 0]) * (c[..., 1] - px[..., 1]) - (b[..., 1] - px[..., 1]) * (c[..., 0] - px[..., 0])) / area
                w1 = ((c[..., 0] - px[..., 0]) * (a[..., 1] - px[..., 1]) - (c[..., 1] - px[..., 1]) * (a[..., 0] - px[..., 0])) / area
            w2 = 1.0 - w0 - w1
            eps = 1e-6  # strictly inside, so a texel on an edge shared by two triangles is not counted twice
            inside = (w0 > eps) & (w1 > eps) & (w2 > eps) & (px[..., 0] < size) & (px[..., 1] < size)
            rows, cols = np.nonzero(inside)
            np.add.at(counts, px[rows, cols, 1] * size + px[rows, cols, 0], 1)
        cap *= 2
    return counts.reshape(size, size)


def quality(s: Surface, vertex: np.ndarray, faces: np.ndarray, uv: np.ndarray) -> tuple[dict, np.ndarray]:
    """Measurements of a finished layout, whichever method made it. Also returns each face's island."""
    flat, area = reference_triangles(s.v, s.f)
    big, small = singular_values(jacobians(flat, uv, faces))
    total = float(area.sum())
    uv_area = big * np.abs(small) * area
    scale = np.sqrt(float(uv_area.sum()) / total)

    # Islands: faces joined through shared UV vertices.
    link = sparse.coo_matrix(
        (np.ones(len(faces) * 3, dtype=np.int8), (np.repeat(np.arange(len(faces)), 3), faces.reshape(-1))), shape=(len(faces), len(vertex))
    ).tocsr()
    island_count, island = connected_components(link @ link.T, directed=False)
    # A whole island may be mirrored (xatlas does that); a face is folded when it lies the other way up from its island.
    mirrored = np.bincount(island, weights=np.sign(small) * uv_area, minlength=island_count) < 0
    folded = (small <= 0) != mirrored[island]
    stretch = np.where(folded, 1e6, np.maximum(big / scale, scale / np.maximum(np.abs(small), 1e-9)))
    order = np.argsort(stretch)
    cumulative = np.cumsum(area[order]) / total

    def at(share: float) -> float:
        return float(stretch[order][min(len(order) - 1, int(np.searchsorted(cumulative, share)))])

    # An inner edge is a seam when its two faces do not share both of its UV vertices.
    corner = faces.reshape(-1)
    split = (corner[s.a0] != corner[s.a1]) | (corner[s.b0] != corner[s.b1])
    extent = float((s.v.max(axis=0) - s.v.min(axis=0)).max())
    # Texel density of each island against the whole: 1 everywhere means every island has the same.
    density = np.sqrt(np.bincount(island, weights=uv_area) / np.maximum(np.bincount(island, weights=area), 1e-30)) / scale
    counts = cover_counts(uv, faces, PACK_RESOLUTION)
    return {
        "islands": int(island_count),
        "mirrored_islands": int(mirrored.sum()),
        "uv_vertices": int(len(vertex)),
        "seam_edges": int(split.sum()),
        "seam_length": round(float(s.length[split].sum()) / extent, 2),
        "stretch": {"mean": round(float(np.sum(np.minimum(stretch, 100.0) * area) / total), 3), "p95": round(at(0.95), 3),
                    "p99": round(at(0.99), 3), "max": round(float(stretch.max()), 2)},
        "squeezed_share": round(float(area[np.sqrt(uv_area / np.maximum(area, 1e-30)) < SQUEEZED * scale].sum()) / total, 4),
        "folded_faces": int(folded.sum()),
        "density_spread": [round(float(density.min()), 3), round(float(density.max()), 3)],
        "coverage": round(float((counts > 0).mean()), 3),
        "overlapping_texels": int((counts > 1).sum()),
        "outside_square": bool(uv.min() < -1e-6 or uv.max() > 1 + 1e-6),
    }, island


def layout_picture(uv: np.ndarray, faces: np.ndarray, island: np.ndarray, size: int = 1024):
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(7)
    colours = (rng.uniform(0.35, 0.95, size=(int(island.max()) + 1, 3)) * 255).astype(int)
    picture = Image.new("RGB", (size, size), (24, 24, 28))
    draw = ImageDraw.Draw(picture)
    for tri, i in zip(uv[faces] * size, island):
        colour = tuple(int(c) for c in colours[i])
        draw.polygon([tuple(p) for p in tri], fill=colour, outline=tuple(c // 2 for c in colour))
    return picture


def checker(size: int = 1024, cells: int = 32):
    """A grid that shows stretch on the model: squares stay square where the layout is good."""
    from PIL import Image

    y, x = np.mgrid[0:size, 0:size]
    cell = size // cells
    dark = ((x // cell + y // cell) % 2).astype(np.float64)
    base = 0.55 + 0.3 * dark
    # A slow colour change across the square, so it can be seen which part of the texture lands where.
    r = base * (0.75 + 0.25 * x / size)
    g = base * (0.75 + 0.25 * y / size)
    b = base * (1.0 - 0.25 * x / size)
    line = (x % (cell * 4) == 0) | (y % (cell * 4) == 0)
    image = np.stack([r, g, b], axis=-1)
    image[line] *= 0.5
    return Image.fromarray((image * 255).astype(np.uint8), "RGB")


def smooth_normals(s: Surface) -> np.ndarray:
    total = np.zeros_like(s.v)
    weighted = s.normal * s.area[:, None]
    for corner in range(3):
        np.add.at(total, s.f[:, corner], weighted)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-30)


def main() -> None:
    stage = Stage(Path(__file__).resolve().parent)
    p = stage.params
    low = stage.job_dir / "retopo" / "result.json"
    source = None
    if p["enabled"] and low.is_file():
        relative = stage.previous_result("retopo")["outputs"].get("mesh")
        source = stage.job_path(relative) if relative else None
    if source is None or not source.is_file():
        stage.log("not enabled" if not p["enabled"] else "there is no low-poly mesh to unwrap")
        stage.finish({}, {"skipped": True})
        return
    import trimesh

    timings: dict[str, float] = {}
    stage.progress("load", 0.0, f"Loading {source.name}")
    loaded = trimesh.load(source, process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_geometry()
    mesh = trimesh.Trimesh(vertices=np.asarray(loaded.vertices), faces=np.asarray(loaded.faces), process=False)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    if len(mesh.faces) == 0:
        raise SystemExit(f"unwrap: no triangles found in {source}")
    s = Surface(mesh.vertices, mesh.faces)

    t = time.monotonic()
    method = p["method"]
    note = None
    if method == "charts":
        try:
            vertex, faces, uv, details = unwrap_charts(s, stage, float(p["max_stretch"]), float(p["chart_angle"]), int(p["padding"]), float(p["max_island_share"]))
        except Exception as error:  # the fallback exists so that a job never stops here
            note = f"the charts method failed ({type(error).__name__}: {error}); foil was used instead"
            stage.log(note)
            method = "foil"
    if method == "foil":
        try:
            vertex, faces, uv, details = unwrap_foil(s, stage, int(p["padding"]))
        except Exception as error:
            failed = f"foil failed ({type(error).__name__}: {error}); xatlas was used instead"
            stage.log(failed)
            note = f"{note}; {failed}" if note else failed
            method = "xatlas"
    if method == "xatlas":
        vertex, faces, uv, details = unwrap_xatlas(s, stage, int(p["padding"]))
    timings["unwrap"] = time.monotonic() - t

    stage.progress("measure", 0.9, "Measuring the layout")
    t = time.monotonic()
    metrics, island = quality(s, vertex, faces, uv)
    timings["measure"] = time.monotonic() - t

    stage.progress("write", 0.95, "Writing the unwrapped mesh")
    layout_path = stage.out_dir / "uv_layout.png"
    layout_picture(uv, faces, island).save(layout_path)
    material = trimesh.visual.material.PBRMaterial(
        name="anazurie", baseColorTexture=checker(), baseColorFactor=[255, 255, 255, 255], metallicFactor=0.0, roughnessFactor=0.8
    )
    out = trimesh.Trimesh(
        vertices=s.v[vertex], faces=faces, vertex_normals=smooth_normals(s)[vertex],
        # trimesh keeps V pointing up and turns it over when writing; ours already points down, as glTF wants.
        visual=trimesh.visual.TextureVisuals(uv=uv * [1.0, -1.0] + [0.0, 1.0], material=material), process=False,
    )
    out_path = stage.out_dir / "unwrapped.glb"
    out.export(out_path)

    stage.log(
        f"{method}: {metrics['islands']} islands, seams {metrics['seam_length']} x model size, stretch mean {metrics['stretch']['mean']} "
        f"p95 {metrics['stretch']['p95']}, folded faces {metrics['folded_faces']}, overlapping texels {metrics['overlapping_texels']}, "
        f"coverage {metrics['coverage']}"
    )
    stage.finish(
        outputs={"mesh": stage.relative(out_path), "layout": stage.relative(layout_path)},
        metrics={
            "method": method,
            **({"note": note} if note else {}),
            "faces": int(len(faces)),
            "vertices": int(len(s.v)),
            **metrics,
            **details,
            "bytes": out_path.stat().st_size,
            "timings": {k: round(v, 1) for k, v in timings.items()},
        },
    )


if __name__ == "__main__":
    main()
