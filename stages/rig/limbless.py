"""A skeleton for a body without limbs: a snake, a worm, an eel.

SkinTokens learnt mostly from characters. On a snake it left a third of the body without a bone (measured), and
what has no bone cannot bend. Such a body needs no model: its bones lie along its middle. So the middle is found by
walking over the surface from one tip to the other, evenly spaced joints are placed on it, and every vertex follows
the two stretches it lies between.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bakelib import Appender, write_glb
from glblib import accessor, read_glb
from riglib import edges_of, welded

SLENDER = 7.0  # a body at least this many times as long as it is thick
WHOLE = 0.85  # share of the slices along it that must be one ring each; arms and legs make it two or more
MOST = 0.8  # of the surface that must be the body itself and not loose parts
UNEVEN = 0.12  # change in thickness from slice to slice, as a share of it: 0.04 and 0.05 on two snakes, 0.25 and more where a body sits between limbs
ASTRAY = 3.0  # times the distance from the line that a quarter of the surface keeps within; further out, a piece of surface is not around it
SLICES = 64
JOINTS = (12, 28)
APART = 1.6  # joints stand this many body radii apart, within those numbers
FINE = 24000  # the surface is divided until it has this many vertices, so that walks over it come out straight


class Body:
    """The middle line of a limbless body: ``line`` from tail to head, ``run`` the length up to each of its points,
    ``radius`` the thickness there, ``along`` how far from the tail each vertex of the model lies, and ``astray`` the
    share of the surface that lies nowhere near the line."""

    def __init__(self, line: np.ndarray, radius: np.ndarray, along: np.ndarray, astray: float = 0.0) -> None:
        self.line, self.radius, self.along, self.astray = line, radius, along, astray
        self.run = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]

    def at(self, run: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(run, self.run, self.line[:, i]) for i in range(3)], axis=1)


def divided(points: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same surface with every triangle cut into four, until it is fine enough. The first points stay the same."""
    while len(points) < FINE:
        edges = edges_of(faces)
        key = edges[:, 0] * len(points) + edges[:, 1]

        def middle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return len(points) + np.searchsorted(key, np.minimum(a, b) * len(points) + np.maximum(a, b))

        a, b, c = faces.T
        ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
        faces = np.concatenate([np.stack(t, axis=1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
        points = np.concatenate([points, points[edges].mean(axis=1)])
    return points, faces


def on_line(points: np.ndarray, along: np.ndarray, line: np.ndarray, near: float) -> np.ndarray:
    """How far along the line each point lies: at the nearest spot of the line within ``near`` of where it was
    thought to be, so that a point does not jump to another coil that happens to pass close by."""
    run = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    best, out = np.full(len(points), np.inf), along.copy()
    for i in range(len(line) - 1):
        step = line[i + 1] - line[i]
        t = np.clip((points - line[i]) @ step / max(step @ step, 1e-18), 0.0, 1.0)
        far = np.linalg.norm(points - line[i] - t[:, None] * step, axis=1)
        spot = run[i] + t * (run[i + 1] - run[i])
        better = (far < best) & (np.abs(spot - along) < near)
        best[better], out[better] = far[better], spot[better]
    return out


def sliced(points: np.ndarray, along: np.ndarray, whole: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The middle and the radius of the body in each slice, and which slice each point is in."""
    which = np.clip((along / whole * SLICES).astype(int), 0, SLICES - 1)
    count = np.bincount(which, minlength=SLICES)
    filled = np.flatnonzero(count)
    middle = np.stack([np.bincount(which, points[:, i], SLICES) for i in range(3)], axis=1)[filled] / count[filled, None]
    places = np.arange(SLICES)
    middle = np.stack([np.interp(places, filled, middle[:, i]) for i in range(3)], axis=1)
    radius = np.bincount(which, np.linalg.norm(points - middle[which], axis=1), SLICES) / np.maximum(count, 1)
    return middle, np.interp(places, filled, radius[filled]), which


def smooth(line: np.ndarray, passes: int) -> np.ndarray:
    for _ in range(passes):
        line = np.concatenate([line[:1], 0.25 * line[:-2] + 0.5 * line[1:-1] + 0.25 * line[2:], line[-1:]])
    return line


def body_of(positions: np.ndarray, faces: np.ndarray, sure: bool = False) -> Body | None:
    """The middle line of the body, or None when the model has limbs or is too stout. ``sure``: the user says it has none."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from scipy.spatial import cKDTree

    place = welded(positions)
    first = np.zeros(int(place.max()) + 1, dtype=np.int64)
    first[place] = np.arange(len(place))
    flat = place[faces]
    flat = flat[(flat[:, 0] != flat[:, 1]) & (flat[:, 1] != flat[:, 2]) & (flat[:, 2] != flat[:, 0])]
    points, flat = divided(positions[first], flat)

    edges = edges_of(flat)
    lengths = np.maximum(np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1), 1e-12)
    graph = csr_matrix((lengths, (edges[:, 0], edges[:, 1])), shape=(len(points), len(points)))
    _, part = connected_components(graph, directed=False)
    main = part == np.bincount(part).argmax()  # eyes, teeth and the like are loose parts; they follow the body

    far = dijkstra(graph, directed=False, indices=int(np.flatnonzero(main)[0]))
    one = int(np.argmax(np.where(main, far, -1.0)))
    from_one = dijkstra(graph, directed=False, indices=one)
    other = int(np.argmax(np.where(main, from_one, -1.0)))
    from_other = dijkstra(graph, directed=False, indices=other)
    skin = points[main]
    whole = float(from_one[other])
    along = whole * from_one[main] / np.maximum(from_one[main] + from_other[main], 1e-12)

    middle, radius, which = sliced(skin, along, whole)
    if not sure:
        number = np.full(len(points), -1)
        number[main] = np.arange(len(skin))
        inner = number[edges]
        inner = inner[(inner >= 0).all(axis=1)]
        inner = inner[which[inner[:, 0]] == which[inner[:, 1]]]
        _, ring = connected_components(csr_matrix((np.ones(len(inner)), (inner[:, 0], inner[:, 1])), shape=(len(skin), len(skin))), directed=False)
        area = np.linalg.norm(np.cross(points[flat[:, 1]] - points[flat[:, 0]], points[flat[:, 2]] - points[flat[:, 0]]), axis=1)
        if area[main[flat[:, 0]]].sum() < MOST * area.sum():
            return None
        single = 0
        for s in range(SLICES):
            sizes = np.bincount(ring[which == s])
            single += int(sizes.size > 0 and sizes.max() > 0.9 * sizes.sum())
        if single < WHOLE * SLICES or whole < SLENDER * 2.0 * float(np.median(radius)):
            return None

    # Walks over the surface cut corners on the inside of a bend, so the slices lean there. Each point is measured
    # again against the line itself, twice.
    for _ in range(2):
        line = smooth(middle, 3)
        run = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        spot = np.interp((along / whole) * SLICES - 0.5, np.arange(SLICES), run)
        along = on_line(skin, spot, line, 0.08 * run[-1])
        whole = max(float(along.max()), 1e-12)
        middle, radius, _ = sliced(skin, along, whole)
    line = smooth(middle, 3)
    # The line ends in the middle of the last slice; the tips themselves are a little further.
    tips = [skin[np.argmin(along + 1e-6 * from_one[main])], skin[np.argmax(along - 1e-6 * from_other[main])]]
    line = np.concatenate([tips[:1], line, tips[1:]])
    radius = np.r_[radius[0], radius, radius[-1]]
    run = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    spot = np.interp((along / whole) * SLICES - 0.5, np.arange(-1, SLICES + 1), run)
    along = on_line(skin, spot, line, 0.08 * run[-1])
    away = np.linalg.norm(skin - np.stack([np.interp(along, run, line[:, i]) for i in range(3)], axis=1), axis=1)
    # Where coils have grown together, the walk took the short way through the contact and left a loop aside.
    astray = float((away > ASTRAY * float(np.quantile(away, 0.25))).mean())
    which = np.clip(np.searchsorted(run, along) - 1, 0, len(line) - 1)
    count = np.bincount(which, minlength=len(line))
    filled = np.flatnonzero(count)
    radius = np.interp(np.arange(len(line)), filled, np.bincount(which, away, len(line))[filled] / count[filled])

    _, nearest = cKDTree(skin).query(positions)
    of_vertex = along[nearest]
    loose = part[place]
    for p in np.unique(loose[~main[place]]):
        of_vertex[loose == p] = np.median(of_vertex[loose == p])

    if not sure and float(np.abs(np.diff(radius[2:-2])).mean()) > UNEVEN * float(np.median(radius)):
        return None
    # The head is blunt where the tail tapers off; it is also the higher end, and the one nearer the viewer.
    few, size = len(line) // 8, float(np.ptp(positions, axis=0).max())
    a, b = radius[1:few].mean(), radius[-few:-1].mean()
    votes = 2.0 * (b - a) / max(a, b) + 2.0 * (line[-1][1] - line[0][1]) / size + 0.3 * (line[-1][2] - line[0][2]) / size
    if votes < 0:
        line, radius, of_vertex = line[::-1], radius[::-1], run[-1] - of_vertex
    return Body(line, radius, of_vertex, astray)


NAMES = {  # the middle, the front, the neck, the head, the tail
    "mixamo": ("Hips", "Spine{0}", "Neck", "Head", "Tail{0}"), "vroid": ("Hips", "Spine{0}", "Neck", "Head", "Tail{0}"),
    "ue5": ("pelvis", "spine_{0:02d}", "neck_01", "head", "tail_{0:02d}"),
}


def skeleton(body: Body, convention: str) -> tuple[list[str], list[int], np.ndarray, np.ndarray]:
    """Bone names, parents, joints and weights. The body hangs from its middle: one line of bones runs to the head
    and one to the tail. The root stands halfway along a stretch that both lines begin at, so it never has to point
    two ways."""
    whole = float(body.run[-1])
    count = int(np.clip(round(whole / (APART * float(np.median(body.radius)))), *JOINTS))
    stretches = count - 1 + (count - 1) % 2 + 1  # an odd number, so that one is in the middle
    cuts = np.linspace(0.0, whole, stretches + 1)
    half = stretches // 2  # the number of stretches on either side of the middle one
    front, back = cuts[half + 1:-1], cuts[1:half + 1][::-1]
    heads = body.at(np.r_[whole / 2, front, back])
    heads[0] = (heads[1] + heads[1 + half]) / 2
    parents = [-1, 0, *range(1, half), 0, *range(1 + half, 2 * half)]
    if convention in NAMES:
        middle, spine, neck, head, tail = NAMES[convention]
        names = [middle, *(spine.format(i + 1) for i in range(half - 2)), neck, head, *(tail.format(i + 1) for i in range(half))]
    else:
        names = [f"bone_{i}" for i in range(2 * half + 1)]

    return names, parents, heads, shared(body.along / whole * stretches, half)


def shared(stretch: np.ndarray, half: int) -> np.ndarray:
    """The weights of vertices that lie this far along, counted in stretches from the tail tip."""
    stretches = 2 * half + 1
    # Which bone carries each stretch, from the tail to the head; a vertex goes from one to the next between their middles.
    carrier = np.r_[np.arange(2 * half, half, -1), 0, np.arange(1, half + 1)]
    spot = np.clip(stretch - 0.5, 0.0, stretches - 1.0)
    low = np.minimum(spot.astype(int), stretches - 2)
    share = spot - low
    weights = np.zeros((len(spot), stretches))
    rows = np.arange(len(spot))
    weights[rows, carrier[low]] = 1.0 - share
    weights[rows, carrier[low + 1]] = share
    return weights


def moved(body: Body, heads: np.ndarray, at: dict[int, np.ndarray], positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Joints put elsewhere by hand: the joints and the weights after it. A joint of the line is where one stretch
    ends and the next begins, so the vertices around a moved one are measured again against the line through the
    joints as they stand now; the rest keep their weights, and the root goes on standing between the two lines
    unless it was moved itself."""
    half = (len(heads) - 1) // 2
    stretches = 2 * half + 1
    strange = [k for k in at if not 0 <= k < len(heads)]
    if strange:
        raise SystemExit(f"rig: there is no bone {strange[0]}; the skeleton has {len(heads)}")
    old, heads = heads, heads.copy()
    for k, place in at.items():
        heads[k] = place
    if 0 not in at:
        heads[0] = (heads[1] + heads[1 + half]) / 2
    order = [*range(2 * half, half, -1), *range(1, half + 1)]  # the joints from the tail to the head
    # The middle line bends along with the joints: each piece of it moves as the joints at its two ends did, so
    # that it keeps its curve, and the tips go along with the last joints.
    whole = max(float(body.run[-1]), 1e-12)
    cuts = np.linspace(0.0, whole, stretches + 1)
    places = np.unique(np.r_[body.run, cuts])
    shift = np.concatenate([[heads[order[0]] - old[order[0]]], heads[order] - old[order], [heads[order[-1]] - old[order[-1]]]])
    line = body.at(places) + np.stack([np.interp(places, cuts, shift[:, i]) for i in range(3)], axis=1)
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    run = np.interp(cuts, places, along)  # where each joint is along the line now
    stretch = body.along / whole * stretches
    # Only the two stretches on either side of a moved joint are measured again, and their vertices stay in them.
    low, high = np.full(len(stretch), np.inf), np.full(len(stretch), -np.inf)
    for k in at:
        if k:
            j = order.index(k) + 1  # the joint ends stretch j - 1 and begins stretch j
            near = (stretch > j - 1) & (stretch < j + 1)
            low[near], high[near] = np.minimum(low[near], j - 1), np.maximum(high[near], j + 1)
    touched = np.isfinite(low)
    if touched.any():
        i = np.clip(stretch[touched].astype(int), 0, stretches - 1)
        prior = run[i] + (stretch[touched] - i) * (run[i + 1] - run[i])
        spot = np.clip(on_line(positions[touched], prior, line, 1.5 * run[-1] / stretches), run[low[touched].astype(int)],
                       run[high[touched].astype(int)])
        j = np.clip(np.searchsorted(run, spot, side="right") - 1, 0, stretches - 1)
        stretch = stretch.copy()
        stretch[touched] = j + (spot - run[j]) / np.maximum(run[j + 1] - run[j], 1e-12)
    return heads, shared(stretch, half)


def write_skinned(doc: dict, blob: bytes, names: list[str], parents: list[int], heads: np.ndarray, weights: np.ndarray, out: Path) -> bool:
    """Write a model without a skeleton with this one. False when the file is laid out in a way this does not handle."""
    holders = [i for i, node in enumerate(doc["nodes"]) if "mesh" in node]
    primitives = [p for m in doc["meshes"] for p in m["primitives"]]
    if len(holders) != 1 or len(primitives) != 1 or any(k in doc["nodes"][holders[0]] for k in ("matrix", "rotation", "scale", "translation")):
        return False
    prim = primitives[0]
    more = Appender(doc, blob)

    def add(array: np.ndarray, component: int, kind: str, target: int | None = None) -> int:
        doc["accessors"].append({"bufferView": more.view(np.ascontiguousarray(array).tobytes(), target), "componentType": component,
                                 "count": len(array), "type": kind})
        return len(doc["accessors"]) - 1

    top = np.argsort(-weights, axis=1)[:, :4]
    value = np.take_along_axis(weights, top, axis=1).astype(np.float32)
    top[value <= 0] = 0
    prim["attributes"]["JOINTS_0"] = add(top.astype(np.uint8), 5121, "VEC4", 34962)
    prim["attributes"]["WEIGHTS_0"] = add(value, 5126, "VEC4", 34962)
    unplaced = np.tile(np.eye(4, dtype=np.float32), (len(names), 1, 1))
    unplaced[:, :3, 3] = -heads
    binds = add(unplaced.transpose(0, 2, 1), 5126, "MAT4")
    start = len(doc["nodes"])
    for k, name in enumerate(names):
        node = {"name": name, "translation": [float(v) for v in heads[k] - (heads[parents[k]] if parents[k] >= 0 else 0.0)]}
        below = [start + c for c, p in enumerate(parents) if p == k]
        if below:
            node["children"] = below
        doc["nodes"].append(node)
    doc.setdefault("skins", []).append({"joints": [start + k for k in range(len(names))], "inverseBindMatrices": binds, "skeleton": start})
    doc["nodes"][holders[0]]["skin"] = len(doc["skins"]) - 1
    doc["scenes"][doc.get("scene", 0)]["nodes"].append(start)
    write_glb(out, doc, more.blob())
    return True


def placed(source: Path, out: Path, convention: str, body: Body, at: dict[int, np.ndarray]) -> None:
    """Write the model again with joints put elsewhere by hand."""
    doc, blob = read_glb(source)
    prim = doc["meshes"][0]["primitives"][0]
    positions = accessor(doc, blob, prim["attributes"]["POSITION"]).astype(np.float64)
    names, parents, heads, _ = skeleton(body, convention)
    heads, weights = moved(body, heads, at, positions)
    write_skinned(doc, blob, names, parents, heads, weights, out)


def rigged(source: Path, out: Path, convention: str, sure: bool = False) -> Body | None:
    """Write the model with such a skeleton and return its body, or None when the model has limbs."""
    doc, blob = read_glb(source)
    holders = [i for i, node in enumerate(doc["nodes"]) if "mesh" in node]
    primitives = [p for m in doc["meshes"] for p in m["primitives"]]
    if len(holders) != 1 or len(primitives) != 1 or any(k in doc["nodes"][holders[0]] for k in ("matrix", "rotation", "scale", "translation")):
        return None
    prim = primitives[0]
    positions = accessor(doc, blob, prim["attributes"]["POSITION"]).astype(np.float64)
    faces = accessor(doc, blob, prim["indices"]).reshape(-1, 3).astype(np.int64)
    body = body_of(positions, faces, sure)
    if body is None:
        return None
    names, parents, heads, weights = skeleton(body, convention)
    write_skinned(doc, blob, names, parents, heads, weights, out)
    return body
