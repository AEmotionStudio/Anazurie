"""Cutting a mesh into parts: from a rough opinion about each triangle to separate, closed pieces. numpy and scipy only.

A mesh here is ``positions`` and ``faces`` as they stand in the file, plus ``weld``: one number per vertex, the same for
vertices at the same place. Vertices are split along the texture's seams, so only welded numbers say what is joined.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def weld_vertices(positions: np.ndarray) -> np.ndarray:
    return np.unique(positions, axis=0, return_inverse=True)[1].reshape(-1)


def face_vectors(positions: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each triangle's normal and area."""
    p = positions[faces].astype(np.float64)
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    double = np.linalg.norm(cross, axis=1)
    return cross / np.maximum(double, 1e-30)[:, None], double / 2.0


def sample(positions: np.ndarray, faces: np.ndarray, count: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points spread evenly over the surface: where they are, on which triangle, and their three corner weights."""
    rng = np.random.default_rng(seed)
    area = face_vectors(positions, faces)[1]
    face = rng.choice(len(faces), count, p=area / area.sum())
    r, s = np.sqrt(rng.random(count)), rng.random(count)
    weights = np.stack([1.0 - r, r * (1.0 - s), r * s], axis=1)
    return np.einsum("nk,nkj->nj", weights, positions[faces[face]].astype(np.float64)), face, weights


@dataclass
class Neighbours:
    """Which triangles share an edge, and how long it is."""
    first: np.ndarray
    second: np.ndarray
    length: np.ndarray


def neighbours(positions: np.ndarray, faces: np.ndarray, weld: np.ndarray) -> Neighbours:
    corner = weld[faces]
    a, b = corner.reshape(-1), corner[:, [1, 2, 0]].reshape(-1)
    key = np.minimum(a, b).astype(np.int64) * (int(weld.max()) + 1) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    same = np.nonzero((key[order][1:] == key[order][:-1]) & (a[order][1:] != b[order][1:]))[0]
    i, j = order[same], order[same + 1]
    ends = positions[np.stack([faces.reshape(-1)[i], faces[:, [1, 2, 0]].reshape(-1)[i]], axis=1)].astype(np.float64)
    return Neighbours(i // 3, j // 3, np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1))


def pull(positions: np.ndarray, faces: np.ndarray, near: Neighbours) -> tuple[csr_matrix, np.ndarray]:
    """How much each triangle listens to each neighbour (rows add up to one), and which triangles have none. Opinions pass
    badly over an inward crease, which is where two parts usually meet, so borders settle there."""
    normal, _ = face_vectors(positions, faces)
    middle = positions[faces].astype(np.float64).mean(axis=1)
    turn = np.arccos(np.clip(np.einsum("ij,ij->i", normal[near.first], normal[near.second]), -1.0, 1.0))
    inward = np.einsum("ij,ij->i", normal[near.first], middle[near.second] - middle[near.first]) > 0
    weight = (near.length + 1e-12) * np.exp(-turn / np.where(inward, 0.25, 1.5))
    count = len(faces)
    w = coo_matrix((np.concatenate([weight, weight]), (np.concatenate([near.first, near.second]), np.concatenate([near.second, near.first]))),
                   shape=(count, count)).tocsr()
    total = np.asarray(w.sum(axis=1)).reshape(-1)
    return w.multiply((1.0 / np.maximum(total, 1e-30))[:, None]).tocsr().astype(np.float32), total <= 0


def smooth(chance: np.ndarray, positions: np.ndarray, faces: np.ndarray, near: Neighbours, rounds: int = 30, keep: float = 0.1,
           pulls: tuple[csr_matrix, np.ndarray] | None = None) -> np.ndarray:
    """Let neighbouring triangles agree, so that borders are smooth. ``pulls``: from pull(), when it was made before."""
    w, alone = pulls or pull(positions, faces, near)
    start = chance.astype(np.float32)
    now = start
    for _ in range(rounds):
        now = keep * start + (1.0 - keep) * (w @ now)
        now[alone] = start[alone]
    return now


def pieces(labels: np.ndarray, near: Neighbours) -> np.ndarray:
    """A number for every connected patch of one label."""
    same = labels[near.first] == labels[near.second]
    graph = coo_matrix((np.ones(int(same.sum()), np.int8), (near.first[same], near.second[same])), shape=(len(labels), len(labels)))
    return connected_components(graph, directed=False)[1]


def shared_border(group: np.ndarray, near: Neighbours) -> dict[int, dict[int, float]]:
    """How long the border between every two touching groups is."""
    a, b = group[near.first], group[near.second]
    cut = a != b
    size = int(group.max()) + 1
    keys, at = np.unique(np.minimum(a, b)[cut].astype(np.int64) * size + np.maximum(a, b)[cut], return_inverse=True)
    lengths = np.bincount(at.reshape(-1), weights=near.length[cut], minlength=len(keys))
    border: dict[int, dict[int, float]] = defaultdict(dict)
    for key, length in zip(keys.tolist(), lengths.tolist()):
        border[key // size][key % size] = border[key % size][key // size] = length
    return border


def join_specks(labels: np.ndarray, area: np.ndarray, near: Neighbours, smallest: float, scattered: tuple[int, ...] = ()) -> np.ndarray:
    """Stray patches join the neighbour they share most border with. A patch is stray when it is under ``smallest``
    (a share of the whole surface) or under a tenth of the same part's largest patch. Parts in ``scattered`` may well
    be in several places, large and small: the second rule is not for them."""
    labels = labels.copy()
    floor = smallest * area.sum()
    for _ in range(8):
        patch = pieces(labels, near)
        size = np.bincount(patch, weights=area)
        owner = np.zeros(len(size), np.int64)
        owner[patch] = labels
        largest = np.zeros(int(labels.max()) + 1)
        np.maximum.at(largest, owner, size)
        stray = np.nonzero((size < floor) | ((size < 0.1 * largest[owner]) & ~np.isin(owner, scattered)))[0]
        border = shared_border(patch, near)
        moved = False
        target = owner.copy()
        for k in stray[np.argsort(size[stray])].tolist():
            options = {n: length for n, length in border.get(k, {}).items() if size[n] > size[k]}
            if options:
                target[k] = owner[max(options, key=options.get)]
                moved = True
        if not moved:
            break
        labels = target[patch]
    return labels


def claim_skipped(labels: np.ndarray, skipped: int, middle: np.ndarray, area: np.ndarray, near: Neighbours, own: float) -> tuple[np.ndarray, int]:
    """Surface the model gave to no part: a patch of at least ``own`` (a share of the whole) becomes a part itself,
    the rest joins a neighbour. Returns the labels and how many parts were added; their numbers start at ``skipped``."""
    labels = labels.copy()
    patch = pieces(labels, near)
    size = np.bincount(patch, weights=area)
    ids = np.unique(patch[labels == skipped])
    big = [k for k in ids.tolist() if size[k] >= own * area.sum()]
    given = labels != skipped
    if not given.any() and not big and len(ids):
        big = [int(ids[np.argmax(size[ids])])]
    border = shared_border(patch, near)
    owner = np.zeros(len(size), np.int64)
    owner[patch] = labels
    for n, k in enumerate(sorted(big, key=lambda k: -size[k])):
        owner[k] = skipped + n
    open_ids = set(ids.tolist()) - set(big)
    for k in sorted(open_ids, key=lambda k: -size[k]):
        options = {n: length for n, length in border.get(k, {}).items() if n not in open_ids}
        if options:
            owner[k] = owner[max(options, key=options.get)]
            open_ids.discard(k)
    labels = owner[patch]
    lost = np.isin(patch, list(open_ids))
    if lost.any():  # floating bits that touch nothing
        labels[lost] = labels[~lost][cKDTree(middle[~lost]).query(middle[lost])[1]]
    return labels, len(big)


def join_to_count(labels: np.ndarray, middle: np.ndarray, area: np.ndarray, near: Neighbours, count: int) -> np.ndarray:
    """Join parts, smallest first, until ``count`` are left. Each goes to the part it shares most border with."""
    labels = np.unique(labels, return_inverse=True)[1].reshape(-1)
    size = dict(enumerate(np.bincount(labels, weights=area).tolist()))
    border = shared_border(labels, near)
    into = {k: k for k in size}
    while len(size) > count:
        k = min(size, key=size.get)
        if border.get(k):
            target = max(border[k], key=border[k].get)
        else:  # touches nothing: the part nearest to it
            group = np.array([into[x] for x in range(len(into))])[labels]
            mine = group == k
            others = np.nonzero(~mine)[0]
            distance, at = cKDTree(middle[others]).query(middle[mine])
            target = int(group[others[at[np.argmin(distance)]]])
        for n, length in border.pop(k, {}).items():
            border[n].pop(k, None)
            if n != target:
                border[n][target] = border[target][n] = border[target].get(n, 0.0) + length
        size[target] += size.pop(k)
        into = {a: target if b == k else b for a, b in into.items()}
    return np.array([into[x] for x in range(len(into))])[labels]


# -- cutting and capping ----------------------------------------------------------


def split_walk(walk: list[int]) -> tuple[list[list[int]], list[int]]:
    """Cut a walk into loops that visit no vertex twice. What is left over is the simple path between its ends."""
    loops: list[list[int]] = []
    stack: list[int] = []
    at: dict[int, int] = {}
    for v in walk:
        if v in at:
            start = at[v]
            loops.append(stack[start:])
            for w in stack[start + 1:]:
                del at[w]
            del stack[start + 1:]
        else:
            at[v] = len(stack)
            stack.append(v)
    return [loop for loop in loops if len(loop) >= 3], stack


def flat(loop: np.ndarray, points: np.ndarray | None = None) -> np.ndarray:
    """``points`` (or the loop itself) seen straight onto the loop, so that the loop runs anticlockwise."""
    middle = loop.mean(axis=0)
    normal = np.cross(loop - middle, np.roll(loop, -1, axis=0) - middle).sum(axis=0)
    length = np.linalg.norm(normal)
    normal = normal / length if length > 1e-30 else np.array([0.0, 0.0, 1.0])
    side = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side)
    return (loop if points is None else points) @ np.stack([side, np.cross(normal, side)], axis=1)


def turn_of(a, b, c):
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


def clip_ears(points: np.ndarray, ids: list[int], taken: set[tuple[int, int]]) -> np.ndarray:
    """Triangles that fill a loop, using only its own vertices. The shortest usable cut is made first. Always fills:
    where the loop crosses itself when seen flat, some triangles overlap. ``ids`` are the vertices' numbers and ``taken``
    the edges the surface already has: a filling that used one again would touch the surface there."""
    n = len(points)
    q = flat(points)
    before, after = [(k - 1) % n for k in range(n)], [(k + 1) % n for k in range(n)]
    alive = np.ones(n, bool)
    stamp = [0] * n

    def cost(k: int) -> float:
        return float(np.linalg.norm(points[before[k]] - points[after[k]]))

    queue = [(cost(k), k, 0) for k in range(n)]
    heapq.heapify(queue)
    blocked: list[tuple[float, int, int]] = []
    out = []
    left = n
    while left > 3:
        forced = not queue
        if forced:
            queue, blocked = [entry for entry in blocked if alive[entry[1]] and entry[2] == stamp[entry[1]]], []
            heapq.heapify(queue)
        price, k, mark = heapq.heappop(queue)
        if not alive[k] or mark != stamp[k]:
            continue
        i, j = before[k], after[k]
        if not forced:
            good = turn_of(q[i], q[k], q[j]) > 0 and (min(ids[i], ids[j]), max(ids[i], ids[j])) not in taken
            if good:
                others = alive.copy()
                others[[i, j, k]] = False
                o = q[others]
                good = not ((turn_of(q[i], q[k], o) >= 0) & (turn_of(q[k], q[j], o) >= 0) & (turn_of(q[j], q[i], o) >= 0)).any()
            if not good:
                blocked.append((price, k, mark))
                continue
        out.append((i, k, j))
        alive[k] = False
        left -= 1
        after[i], before[j] = j, i
        for m in (i, j):
            stamp[m] += 1
            heapq.heappush(queue, (cost(m), m, stamp[m]))
        if blocked:  # the cut may have freed others
            for entry in blocked:
                heapq.heappush(queue, entry)
            blocked = []
    k = int(np.nonzero(alive)[0][0])
    out.append((before[k], k, after[k]))
    return np.array(out, np.int64)


@dataclass
class Cuts:
    """The fills of every border, as triangles over the welded vertices followed by ``extra`` new ones."""
    extra: np.ndarray
    caps: dict[int, list[np.ndarray]] = field(default_factory=dict)  # part -> triangles, one entry per border
    irregular: int = 0


def rims(corner: np.ndarray, labels: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The edges where a part's surface ends: those an odd number of its triangles use. With each, the part, and whether
    its triangles run along the edge from the lower to the higher vertex (more than 0) or back."""
    a, b = corner.reshape(-1).astype(np.int64), corner[:, [1, 2, 0]].reshape(-1).astype(np.int64)
    part = np.repeat(labels, 3)
    real = a != b
    a, b, part = a[real], b[real], part[real]
    edge = np.minimum(a, b) * size + np.maximum(a, b)
    order = np.lexsort((part, edge))
    edge, part, way = edge[order], part[order], np.where(a < b, 1, -1)[order]
    first = np.concatenate([[True], (edge[1:] != edge[:-1]) | (part[1:] != part[:-1])])
    net = np.add.reduceat(way, np.nonzero(first)[0])
    odd = net % 2 != 0
    return edge[first][odd], part[first][odd], net[odd]


def cut(places: np.ndarray, corner: np.ndarray, labels: np.ndarray) -> Cuts:
    """Fill the openings that cutting along the borders leaves.

    ``places``: where the welded vertices are; ``corner``: the triangles over them. Each stretch of border between two
    parts is filled once, and both get that same fill, one of them turned over, so their cut faces match exactly. Where
    three or more parts meet, the stretches in between are all filled towards one shared point inside.
    """
    size = len(places)
    edge, part, net = rims(corner, labels, size)
    start = np.concatenate([[True], edge[1:] != edge[:-1]]) if len(edge) else np.zeros(0, bool)
    group = np.cumsum(start) - 1
    many = np.bincount(group) if len(edge) else np.zeros(0, int)
    at = np.nonzero(start)[0]
    regular = at[many == 2]
    result = Cuts(extra=np.zeros((0, 3)), irregular=int((many >= 2).sum() - len(regular)))

    # Each border edge, in the direction the lower-numbered part's triangle runs along it. The direction only decides
    # which way a filling faces: low-poly meshes have triangles that face the wrong way, and they must not stop a cut.
    low, high = edge[regular] // size, edge[regular] % size
    ahead = net[regular] > 0
    source, target = np.where(ahead, low, high).tolist(), np.where(ahead, high, low).tolist()
    between = list(zip(part[regular].tolist(), part[regular + 1].tolist()))
    touching: dict[tuple[int, int], dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    meets: dict[int, set] = defaultdict(set)
    for k, (u, v, two) in enumerate(zip(source, target, between)):
        for end in (v, u):
            touching[two][end].append(k)
            meets[end].add(two)
    junction = {v for v, pairs in meets.items() if len(pairs) > 1}
    junction |= {v for at_vertex in touching.values() for v, edges in at_vertex.items() if len(edges) % 2}
    used = np.zeros(len(source), bool)

    def step(edges: list[int], v: int, forward: bool) -> tuple[int, bool] | None:
        """Along an unused edge from v to its other end, and whether that was forwards. Keeps its way when there is a choice."""
        while edges and used[edges[-1]]:
            edges.pop()
        if not edges:
            return None
        k = next((k for k in reversed(edges) if not used[k] and (source[k] == v) == forward), edges[-1])
        used[k] = True
        return (target[k], True) if source[k] == v else (source[k], False)

    runs = {(u, v) for u, v in zip(source, target)}

    def turned(walk: list[int], closed: bool) -> list[int]:
        """The walk in the direction most of its edges run."""
        steps = list(zip(walk, [*walk[1:], walk[0]] if closed else walk[1:]))
        return walk if 2 * sum(s in runs for s in steps) >= len(steps) else walk[::-1]

    loops: list[tuple[tuple[int, int], list[int]]] = []
    paths: list[tuple[tuple[int, int], list[int]]] = []
    for two, out in sorted(touching.items()):
        for begin in [*sorted(v for v in out if v in junction), *sorted(v for v in out if v not in junction)]:
            while (first := step(out[begin], begin, True)) is not None:
                walk = [begin, first[0]]
                while walk[-1] not in junction and (after := step(out[walk[-1]], walk[-1], first[1])) is not None:
                    walk.append(after[0])
                closed, rest = split_walk(walk)
                loops += [(two, turned(loop, True)) for loop in closed]
                if len(rest) > 1:
                    paths.append((two, turned(rest, False)))

    above: dict[int, int] = {}

    def root(v: int) -> int:
        while above.setdefault(v, v) != v:
            above[v] = above[above[v]]
            v = above[v]
        return v

    for _, path in paths:
        above[root(path[0])] = root(path[-1])
    extra: list[np.ndarray] = []
    on_border = np.zeros(size, bool)
    on_border[source + target] = True
    a, b = corner.reshape(-1), corner[:, [1, 2, 0]].reshape(-1)
    both = on_border[a] & on_border[b]
    taken = set(zip(np.minimum(a, b)[both].tolist(), np.maximum(a, b)[both].tolist()))

    def centre_of(stretches: list[list[int]], closed: bool) -> np.ndarray:
        total, weight = np.zeros(3), 0.0
        for s in stretches:
            p = places[[*s, s[0]] if closed else s]
            length = np.linalg.norm(p[1:] - p[:-1], axis=1)
            total += ((p[1:] + p[:-1]) / 2.0 * length[:, None]).sum(axis=0)
            weight += length.sum()
        return total / max(weight, 1e-30)

    clusters: dict[int, list[list[int]]] = defaultdict(list)
    for _, path in paths:
        clusters[root(path[0])].append(path)
    centres = {}
    for key, stretches in clusters.items():
        centres[key] = size + len(extra)
        extra.append(centre_of(stretches, False))

    def give(two: tuple[int, int], triangles: np.ndarray) -> None:
        # ``triangles`` run along the border as the lower part does, so they are the higher part's cap.
        triangles = triangles[(triangles[:, 0] != triangles[:, 1]) & (triangles[:, 1] != triangles[:, 2]) & (triangles[:, 2] != triangles[:, 0])]
        result.caps.setdefault(two[1], []).append(triangles)
        result.caps.setdefault(two[0], []).append(triangles[:, ::-1])

    def fans_out(points: np.ndarray, centre: np.ndarray) -> bool:
        """Whether lines from the centre reach the whole loop without leaving it, seen flat."""
        q, c = flat(points), flat(points, centre)
        turns = turn_of(np.broadcast_to(c, q.shape), q, np.roll(q, -1, axis=0))
        return -turns[turns < 0].sum() <= 0.002 * np.abs(turns).sum()

    for two, loop in loops:
        points = places[loop]
        ids = np.array(loop)
        if len(loop) == 3:
            give(two, ids[None])
            continue
        centre = centre_of([loop], True)
        if fans_out(points, centre) or len(loop) > 6000:
            c = size + len(extra)
            extra.append(centre)
            give(two, np.stack([ids, np.roll(ids, -1), np.full(len(ids), c)], axis=1))
        else:
            give(two, ids[clip_ears(points, loop, taken)])
    for two, path in paths:
        c = centres[root(path[0])]
        ids = np.array(path)
        give(two, np.stack([ids[:-1], ids[1:], np.full(len(ids) - 1, c)], axis=1))
    result.extra = np.array(extra).reshape(-1, 3)
    return result


def open_edges(corner: np.ndarray) -> int:
    """Edges where the surface ends. Zero: the piece is closed."""
    return len(rims(corner, np.zeros(len(corner), np.int64), int(corner.max()) + 1)[0]) if len(corner) else 0


def volume(places: np.ndarray, corner: np.ndarray) -> float:
    p = places[corner]
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0)
