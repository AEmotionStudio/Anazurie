"""Changes to the mesh that face shapes need: more vertices where the face moves most, lips cut apart, and a pocket
behind them for the inside of the mouth. numpy and scipy only.

Every function takes per-vertex arrays (``attrs``: places in the texture, skin weights, normals and so on) and gives
each new vertex the mix of its neighbours' values, so the model looks the same at rest.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def welded(pos: np.ndarray) -> np.ndarray:
    """For each vertex, one number shared by every vertex at the same place (copies along UV seams)."""
    _, weld = np.unique(np.round(pos, 7), axis=0, return_inverse=True)
    return weld.reshape(-1)


def edge_keys(faces: np.ndarray, weld: np.ndarray) -> np.ndarray:
    """A number for each corner's edge (corner k to corner k+1), the same on both sides of a UV seam."""
    a, b = weld[faces], weld[np.roll(faces, -1, axis=1)]
    return np.minimum(a, b) * (int(weld.max()) + 1) + np.maximum(a, b)


def near_points(pos: np.ndarray, faces: np.ndarray, points: np.ndarray, radius: float) -> np.ndarray:
    """Faces with a corner or their middle within ``radius`` of any of ``points``."""
    tree = cKDTree(points)
    corner = tree.query(pos)[0] < radius
    centre = tree.query(pos[faces].mean(axis=1))[0] < radius
    return corner[faces].any(axis=1) | centre


def refine(pos: np.ndarray, faces: np.ndarray, marked: np.ndarray, attrs: list[np.ndarray]):
    """Split the marked triangles in four, and their neighbours as needed, so the surface stays closed.

    A neighbour with one split edge is cut in two; one with two or more is split whole. Edges are matched by
    place, so a split on one side of a UV seam splits the other side too; each side gets its own new vertex.
    Old vertices keep their numbers; new ones come after them. Returns pos, faces, attrs.
    """
    weld = welded(pos)
    key = edge_keys(faces, weld)
    full = marked.copy()
    while True:
        split = np.isin(key, np.unique(key[full]))
        more = (split.sum(axis=1) >= 2) & ~full
        if not more.any():
            break
        full |= more
    a, b = faces, np.roll(faces, -1, axis=1)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    new_of: dict[tuple[int, int], int] = {}
    ends: list[tuple[int, int]] = []
    for f, k in zip(*np.nonzero(split)):
        e = (int(lo[f, k]), int(hi[f, k]))
        if e not in new_of:
            new_of[e] = len(pos) + len(ends)
            ends.append(e)
    pair = np.array(ends, np.int64).reshape(-1, 2)
    grow = lambda x: np.concatenate([x, (x[pair[:, 0]] + x[pair[:, 1]]) / 2]) if len(pair) else x  # noqa: E731
    mid = lambda f, k: new_of[(int(lo[f, k]), int(hi[f, k]))]  # noqa: E731
    out = []
    for f in range(len(faces)):
        i, j, l = faces[f]
        if full[f]:
            m0, m1, m2 = mid(f, 0), mid(f, 1), mid(f, 2)
            out += [[i, m0, m2], [m0, j, m1], [m2, m1, l], [m0, m1, m2]]
        elif split[f].any():
            k = int(np.argmax(split[f]))
            c = faces[f][[k, (k + 1) % 3, (k + 2) % 3]]
            m = mid(f, k)
            out += [[c[0], m, c[2]], [m, c[1], c[2]]]
        else:
            out.append([i, j, l])
    return grow(pos), np.array(out, np.int64), [grow(np.asarray(x, np.float64)) for x in attrs]


def cut(pos: np.ndarray, faces: np.ndarray, attrs: list[np.ndarray], at: np.ndarray, xs: np.ndarray, ys: np.ndarray,
        near: np.ndarray):
    """Cut the surface along the curve y = ys(x) of a picture, between xs[0] and xs[-1].

    ``at``: each vertex's place in the picture; ``near``: the vertices that may be cut (the front of the head).
    Edges crossing the curve get a new vertex there and their triangles are split along it. Each new vertex strictly
    between the ends gets a second copy, so the faces above and below no longer share it; the ends stay joined.
    Returns pos, faces, attrs, the side of each vertex (-1 above the cut, +1 below, 0 elsewhere), the (upper, lower)
    pairs ordered along the cut, and the vertices at its two ends.
    """
    weld = welded(pos)
    s = at[:, 1] - np.interp(at[:, 0], xs, ys)
    s[s == 0] = 1e-6
    a, b = faces, np.roll(faces, -1, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = s[a] / (s[a] - s[b])
        cx = at[a, 0] + t * (at[b, 0] - at[a, 0])
    crossing = near[a] & near[b] & (s[a] * s[b] < 0) & (cx >= xs[0]) & (cx <= xs[-1])
    count = crossing.sum(axis=1)
    key = edge_keys(faces, weld)
    end_keys = set(key[count == 1][crossing[count == 1]].tolist())
    V = len(pos)
    new_of: dict[tuple[int, int], int] = {}
    made, along = [], []
    for f, k in zip(*np.nonzero(crossing)):
        i, j = int(a[f, k]), int(b[f, k])
        e = (min(i, j), max(i, j))
        if e not in new_of:
            new_of[e] = V + len(made)
            made.append((e[0], e[1], s[e[0]] / (s[e[0]] - s[e[1]]), int(key[f, k]) in end_keys))
            along.append(cx[f, k])
    pair = np.array([m[:2] for m in made], np.int64).reshape(-1, 2)
    share = np.array([m[2] for m in made]).reshape(-1, 1)
    is_end = np.array([m[3] for m in made], bool)
    grow = lambda x: np.concatenate([x, x[pair[:, 0]] * (1 - share) + x[pair[:, 1]] * share])  # noqa: E731
    pos2, attrs2 = grow(pos), [grow(np.asarray(x, np.float64)) for x in attrs]
    inner = np.nonzero(~is_end)[0]
    lower_of = {V + int(m): len(pos2) + n for n, m in enumerate(inner)}
    pos2 = np.concatenate([pos2, pos2[V + inner]])
    attrs2 = [np.concatenate([x, x[V + inner]]) for x in attrs2]
    mid = lambda i, j: new_of[(min(int(i), int(j)), max(int(i), int(j)))]  # noqa: E731
    below = lambda m: lower_of.get(m, m)  # noqa: E731
    same = lambda m: m  # noqa: E731
    out = []
    for f in range(len(faces)):
        c = faces[f]
        if count[f] == 2:
            k = next(kk for kk in range(3) if crossing[f, kk] and crossing[f, (kk - 1) % 3])  # the corner alone on its side
            c0, c1, c2 = c[k], c[(k + 1) % 3], c[(k + 2) % 3]
            m01, m20 = mid(c0, c1), mid(c2, c0)
            lone, rest = (below, same) if s[c0] > 0 else (same, below)
            out += [[c0, lone(m01), lone(m20)], [rest(m01), c1, c2], [rest(m01), c2, rest(m20)]]
        elif count[f] == 1:
            k = int(np.argmax(crossing[f]))
            c0, c1, c2 = c[k], c[(k + 1) % 3], c[(k + 2) % 3]
            m = mid(c0, c1)
            out += [[c0, m, c2], [m, c1, c2]]
        else:
            out.append(list(c))
    side = np.zeros(len(pos2), np.int64)
    side[V + inner] = -1
    side[list(lower_of.values())] = 1
    order = np.argsort(np.array(along)[inner], kind="stable") if len(inner) else []
    pairs = [(V + int(inner[o]), lower_of[V + int(inner[o])]) for o in order]
    ends = [V + int(m) for m in np.nonzero(is_end)[0]]
    return pos2, np.array(out, np.int64), attrs2, side, pairs, ends


def mouth_pocket(pos: np.ndarray, pairs: list[tuple[int, int]], ends: list[int], depth: float, inward: np.ndarray):
    """A pocket behind the cut: for each place along it a point pushed in, joined to the upper and lower lips.

    Copies along a UV seam are taken once. Returns the new points, their triangles (numbering the new points after
    ``pos``) and the (upper, lower) pair behind each new point.
    """
    seen, chain = set(), []
    for u, l in pairs:
        place = tuple(np.round(pos[u], 7))
        if place not in seen:
            seen.add(place)
            chain.append((u, l))
    if len(chain) < 2:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), []
    first = min(ends, key=lambda e: pos[e][0]) if ends else chain[0][0]
    last = max(ends, key=lambda e: pos[e][0]) if ends else chain[-1][0]
    n = len(chain)
    taper = np.sin(np.pi * (np.arange(n) + 1) / (n + 1)) ** 0.5  # shallow at the corners
    points = np.array([pos[u] for u, _ in chain]) + depth * taper[:, None] * inward
    inside = [len(pos) + k for k in range(n)]
    ups = [first, *[u for u, _ in chain], last]
    lows = [first, *[l for _, l in chain], last]
    ins = [first, *inside, last]
    tris = []
    for k in range(n + 1):
        tris += [[ups[k], ups[k + 1], ins[k + 1]], [ups[k], ins[k + 1], ins[k]],
                 [lows[k], ins[k + 1], lows[k + 1]], [lows[k], ins[k], ins[k + 1]]]
    tris = np.array([t for t in tris if len(set(t)) == 3], np.int64)
    # face the opening: the walls are seen from in front, through the parted lips
    centre = points.mean(axis=0) - depth * inward
    p = np.concatenate([pos, points])
    normal = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    away = np.einsum("ij,ij->i", normal, centre - p[tris].mean(axis=1)) < 0
    tris[away] = tris[away][:, ::-1]
    return points, tris, chain
