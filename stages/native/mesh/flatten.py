"""Laying charts out flat.

Written after ComfyUI v0.48.2 (comfy_extras/mesh3d/uv_unwrap/parameterize.py, GPL-3.0). A chart is looked at straight on,
and that is kept if it stretches little and nothing folds over. Otherwise it is flattened with its angles kept as well as
can be (ABF++'s linear form of LSCM), the small ones many at a time. "Joined" arrays hold the vertices or faces of all
charts one after another.
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

AT_ONCE = 256  # charts with more vertices than this are solved one by one
CHUNK = (96 << 20) // 8  # numbers in the matrices of the charts that are solved together


def looked_at(vertices: np.ndarray, chart: np.ndarray, count: int) -> np.ndarray:
    """Every chart seen along the direction in which it is thinnest. `chart` is that of each vertex."""
    size = np.bincount(chart, minlength=count).clip(min=1).astype(np.float64)
    middle = np.stack([np.bincount(chart, weights=vertices[:, i], minlength=count) for i in range(3)], axis=1) / size[:, None]
    d = vertices - middle[chart]
    spread = np.zeros((count, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            spread[:, i, j] = spread[:, j, i] = np.bincount(chart, weights=d[:, i] * d[:, j], minlength=count)
    normal = np.linalg.eigh(spread)[1][:, :, 0]
    x = np.eye(3)[np.argmin(np.abs(normal), axis=1)]
    x = x - normal * (normal * x).sum(axis=1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-20)
    y = np.cross(normal, x)
    return np.stack([(vertices * x[chart]).sum(1), (vertices * y[chart]).sum(1)], axis=1)


def stretch(vertices: np.ndarray, uvs: np.ndarray, faces: np.ndarray, chart: np.ndarray, count: int) -> tuple[np.ndarray, ...]:
    """Per chart how much it stretches on the whole and at most (Sander), and how many faces are turned over or without area.
    `chart` is that of each face."""
    p, t = vertices[faces], uvs[faces]
    signed = 0.5 * ((t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0]) - (t[:, 2, 1] - t[:, 0, 1]) * (t[:, 1, 0] - t[:, 0, 0]))
    turned = np.bincount(chart[signed < -1e-12], minlength=count)
    empty = np.bincount(chart[np.abs(signed) < 1e-12], minlength=count)
    flat = np.abs(signed).clip(min=1e-20)
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    u, v = t[..., 0], t[..., 1]
    along_u = sum(p[:, i] * (u[:, (i + 1) % 3] - u[:, (i + 2) % 3])[:, None] for i in range(3)) / (2.0 * flat)[:, None]
    along_v = sum(p[:, i] * (v[:, (i + 2) % 3] - v[:, (i + 1) % 3])[:, None] for i in range(3)) / (2.0 * flat)[:, None]
    a, b, c = (along_u * along_u).sum(1), (along_u * along_v).sum(1), (along_v * along_v).sum(1)
    most = 0.5 * (a + c + np.sqrt(np.maximum(0.0, (a - c) ** 2 + 4 * b ** 2)))
    counts = (area > 1e-12) & (np.abs(signed) > 1e-12)
    which = chart[counts]
    total = np.bincount(which, weights=area[counts], minlength=count)
    laid = np.bincount(which, weights=flat[counts], minlength=count)
    mean = np.bincount(which, weights=((a + c) * 0.5 * area)[counts], minlength=count)
    worst = np.zeros(count)
    np.maximum.at(worst, which, most[counts])
    known = total > 0.0
    total = np.where(known, total, 1.0)
    scale = np.sqrt(laid / total)
    return np.where(known, np.sqrt(mean / total) * scale, np.inf), np.where(known, np.sqrt(worst) * scale, np.inf), turned, empty


def folds_over(uvs: np.ndarray, faces: np.ndarray, beside: np.ndarray) -> bool:
    """Whether the outline of a chart crosses itself. `beside` is -1 at the edges on the outline."""
    face, corner = np.nonzero(beside < 0)
    n = len(face)
    if n < 2:
        return False
    a = uvs[faces[face, corner]]
    d = uvs[faces[face, (corner + 1) % 3]] - a
    chunk = max(1, min(n, 1_000_000 // n))
    for s in range(0, n, chunk):
        mine = d[s:s + chunk, None]
        whole = mine[..., 0] * d[None, :, 1] - mine[..., 1] * d[None, :, 0]
        x, y = a[None, :, 0] - a[s:s + chunk, None, 0], a[None, :, 1] - a[s:s + chunk, None, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (x * d[None, :, 1] - y * d[None, :, 0]) / whole
            u = (x * mine[..., 1] - y * mine[..., 0]) / whole
        if bool(((np.abs(whole) >= 1e-9) & (t > 1e-9) & (t < 1.0 - 1e-9) & (u > 1e-9) & (u < 1.0 - 1e-9)).any()):
            return True
    return False


def _angles(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """What keeps the angles of each face: its corners, turned so that the one with the largest sine comes last, a cosine and a
    sine for them, and whether the face has angles at all."""
    p = vertices[faces]
    edge = [p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 0] - p[:, 2]]
    length = [np.linalg.norm(e, axis=1).clip(min=1e-20) for e in edge]
    cos = [(-edge[i - 1] * edge[i]).sum(axis=1) / (length[i - 1] * length[i]) for i in range(3)]
    angle = np.stack([np.arccos(c.clip(-1.0, 1.0)) for c in cos], axis=1)
    sine = np.sin(angle)
    good = (angle > 1e-12).all(axis=1)
    s0, s1, s2 = sine.T
    second = (s1 > s0) & (s1 > s2)
    first = ~second & (s0 > s1) & (s0 > s2)
    turn = np.where(second[:, None], [2, 0, 1], np.where(first[:, None], [1, 2, 0], [0, 1, 2]))
    corners, angle, sine = (np.take_along_axis(a, turn, axis=1) for a in (faces.astype(np.int64), angle, sine))
    ratio = np.where(sine[:, 2] > 0.0, sine[:, 1] / sine[:, 2].clip(min=1e-20), 1.0)
    return corners, np.cos(angle[:, 0]) * ratio, sine[:, 0] * ratio, good


def _flat_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Each face laid flat by itself, (F, 3, 2)."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    length = np.linalg.norm(b - a, axis=1).clip(min=1e-20)
    x = (b - a) / length[:, None]
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=1e-20)
    out = np.zeros((len(faces), 3, 2))
    out[:, 1, 0] = length
    out[:, 2, 0], out[:, 2, 1] = ((c - a) * x).sum(axis=1), ((c - a) * np.cross(normal, x)).sum(axis=1)
    return out


def _equations(vertices: np.ndarray, faces: np.ndarray, row: np.ndarray, start: np.ndarray, width: np.ndarray | int) -> tuple[np.ndarray, ...]:
    """Two equations for each face, as rows, columns, values and the face each belongs to. `row` is the number of the face in
    its chart and `start` the first vertex of the chart; the u of its vertices come first and the v `width` later."""
    corners, cos, sin, good = _angles(vertices, faces)
    rows, columns, values, whose = [], [], [], []

    def add(row_: np.ndarray, column: np.ndarray, value: np.ndarray, face: np.ndarray) -> None:
        rows.append(row_), columns.append(column), values.append(value), whose.append(face)

    n = good.nonzero()[0]
    (a, b, c), cos, sin, r = (corners[n] - start[n, None]).T, cos[n], sin[n], row[n] * 2
    one = np.ones(len(n))
    for column, value in ((a, cos - 1.0), (a + width, -sin), (b, -cos), (b + width, sin), (c, one)):
        add(r, column, value, n)
    for column, value in ((a, sin), (a + width, cos - 1.0), (b, -sin), (b + width, -cos), (c + width, one)):
        add(r + 1, column, value, n)
    n = (~good).nonzero()[0]
    if len(n):  # a face without angles only gets to stay in shape
        flat = _flat_faces(vertices, faces[n])
        twice = flat[:, 1, 0] * flat[:, 2, 1] - flat[:, 1, 1] * flat[:, 2, 0]
        weight = 1.0 / np.sqrt(2.0 * np.abs(twice).clip(min=1e-20))
        r = row[n] * 2
        for i in range(3):
            x, y = ((flat[:, (i + 1) % 3, k] - flat[:, (i + 2) % 3, k]) * weight for k in range(2))
            column = faces[n, i] - start[n]
            for r_, column_, value in ((r, column, x), (r, column + width, -y), (r + 1, column, y), (r + 1, column + width, x)):
                add(r_, column_, value, n)
    return tuple(np.concatenate(part) for part in (rows, columns, values, whose))


def _largest(values: np.ndarray, chart: np.ndarray, count: int) -> np.ndarray:
    """Per chart the first place with its largest value, or -1."""
    most = np.full(count, -np.inf)
    np.maximum.at(most, chart, values)
    there = (values == most[chart]).nonzero()[0]
    first = np.full(count, len(values), dtype=np.int64)
    np.minimum.at(first, chart[there], there)
    return np.where(first == len(values), -1, first)


def flattened(vertices: np.ndarray, seen: np.ndarray, faces: np.ndarray, row: np.ndarray, chart_of_face: np.ndarray, chart_of_vertex: np.ndarray,
              starts: np.ndarray, wanted: np.ndarray, device: torch.device) -> dict[int, np.ndarray]:
    """The wanted charts, each with at most AT_ONCE vertices, flattened many at a time. `seen` are the UVs of looked_at: two
    vertices far apart in each chart stay where those have them. `starts` is the first vertex of each chart, and the end."""
    out: dict[int, np.ndarray] = {}
    if not len(wanted):
        return out
    count = len(starts) - 1
    sizes = np.diff(starts)
    mine = np.isin(chart_of_face, wanted).nonzero()[0]
    face_counts = np.bincount(chart_of_face[mine], minlength=count)
    of_vertex = np.isin(chart_of_vertex, wanted).nonzero()[0]
    chart = chart_of_vertex[of_vertex]

    def farthest(origin: np.ndarray) -> np.ndarray:
        place = _largest(((vertices[of_vertex] - vertices[origin[chart]]) ** 2).sum(1), chart, count)
        return np.where(place >= 0, of_vertex[place.clip(min=0)], -1)

    pin_a = farthest(starts[:-1])
    pin_b = farthest(pin_a.clip(min=0))
    pin_b = np.where(pin_a == pin_b, np.where(pin_a == starts[:-1], starts[:-1] + 1, starts[:-1]), pin_b)

    wanted = wanted[np.argsort(sizes[wanted], kind="stable")]
    batches, first, most_faces, most_vertices = [], 0, 0, 0
    for i, c in enumerate(wanted):
        f, v, n = max(most_faces, face_counts[c]), max(most_vertices, sizes[c]), i - first + 1
        if n > 1 and (n > 128 or n * 4 * f * v > CHUNK):
            batches.append(wanted[first:i])
            first, f, v = i, face_counts[c], sizes[c]
        most_faces, most_vertices = f, v
    batches.append(wanted[first:])

    for batch in batches:
        n, wide, tall = len(batch), int(sizes[batch].max()), 2 * int(face_counts[batch].max())
        slot = np.full(count, -1)
        slot[batch] = np.arange(n)
        part = mine[slot[chart_of_face[mine]] >= 0]
        rows, columns, values, whose = _equations(vertices, faces[part], row[part], starts[chart_of_face[part]], wide)
        place = (slot[chart_of_face[part]][whose] * tall + rows) * (2 * wide) + columns
        matrix = torch.from_numpy(np.bincount(place, weights=values, minlength=n * tall * 2 * wide).reshape(n, tall, 2 * wide)).to(device)
        # the pinned vertices, and the empty places after the last vertex of a smaller chart, are given instead of solved for
        ends = np.stack([pin_a[batch], pin_b[batch]], 1)
        pins = np.concatenate([ends - starts[batch][:, None], ends - starts[batch][:, None] + wide], 1)
        given = np.tile(np.arange(wide)[None] >= sizes[batch][:, None], (1, 2))
        np.put_along_axis(given, pins, True, axis=1)
        value = np.zeros((n, 2 * wide))
        np.put_along_axis(value, pins, np.concatenate([seen[ends, 0], seen[ends, 1]], 1), axis=1)
        given, value = torch.from_numpy(given).to(device), torch.from_numpy(value).to(device)
        right = -(matrix @ value[..., None])
        matrix = matrix * ~given[:, None]
        square = matrix.mT @ matrix
        diagonal = square.diagonal(dim1=1, dim2=2)
        # a touch on the diagonal keeps it solvable; by the middle value, since one broken face can make the largest enormous
        middle = torch.where(diagonal > 0, diagonal, float("nan")).nanmedian(dim=1).values
        touch = 1e-12 * torch.nan_to_num(middle, nan=1e-8).clamp_min(1e-20)
        diagonal += torch.where(given, 1.0, touch[:, None])
        solved = torch.linalg.solve(square, torch.where(given, value, (matrix.mT @ right)[..., 0])).cpu().numpy()
        for x, c in zip(solved, batch):
            size = sizes[c]
            out[int(c)] = np.stack([x[:size], x[wide:wide + size]], 1).astype(np.float32)
    return out


def _outline(faces: np.ndarray, beside: np.ndarray) -> np.ndarray:
    """The vertices along the outline of a chart, one loop after another. Of several as far out, the first gets chosen to stay in
    place, so their order matters."""
    face, corner = np.nonzero(beside < 0)
    after = dict(zip(faces[face, corner].tolist(), faces[face, (corner + 1) % 3].tolist()))
    met: set[int] = set()
    out: list[int] = []
    for first in after:
        loop, now = [], first
        while now is not None and now not in met:
            met.add(now)
            loop.append(now)
            now = after.get(now)
        if len(loop) >= 3:
            out += loop
    return np.array(out, dtype=np.int64)


def flattened_alone(vertices: np.ndarray, seen: np.ndarray, faces: np.ndarray, beside: np.ndarray) -> np.ndarray:
    """One chart of any size, flattened; `seen` itself if that cannot be done. The two vertices that stay in place are the
    farthest apart of those that lie outermost on its outline along x, y or z."""
    count = len(vertices)
    outline = _outline(faces, beside)
    if len(outline):
        ends = [(outline[vertices[outline, i].argmin()], outline[vertices[outline, i].argmax()]) for i in range(3)]
        apart = [np.linalg.norm(vertices[a] - vertices[b]) for a, b in ends]
        pins = ends[0] if apart[0] > apart[1] and apart[0] > apart[2] else ends[1] if apart[1] > apart[2] else ends[2]
    else:  # closed all round
        a = int(((vertices - vertices[0]) ** 2).sum(1).argmax())
        pins = a, int(((vertices - vertices[a]) ** 2).sum(1).argmax())
    rows, columns, values, _ = _equations(vertices, faces, np.arange(len(faces)), np.zeros(len(faces), dtype=np.int64), count)
    matrix = sp.csr_matrix((values, (rows, columns)), shape=(2 * len(faces), 2 * count))
    pins = np.array([*pins, pins[0] + count, pins[1] + count])
    solved = np.zeros(2 * count)
    solved[pins] = seen.T.reshape(-1)[pins]
    free = np.ones(2 * count, dtype=bool)
    free[pins] = False
    right = -(matrix[:, pins] @ solved[pins])
    matrix = matrix[:, free]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", category=spla.MatrixRankWarning)
            solved[free] = spla.spsolve((matrix.T.tocsr() @ matrix).tocsc(), matrix.T @ right)
    except (spla.MatrixRankWarning, RuntimeError):
        return seen.astype(np.float32)
    uvs = solved.reshape(2, count).T.astype(np.float32)
    return uvs if np.isfinite(uvs).all() else seen.astype(np.float32)
