"""Expression shapes for a game model's face, from the ICT-FaceKit Light template (MIT).

The template head is laid onto the face through the points found on the front picture, its 53 expressions are
copied onto our mesh vertex by vertex, and the blinks are built on the eye openings found in the picture, since a
painted eye has no eyeball behind it as the template's has.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from facefind import LIDS, SIZE, Front, eye_opening

INNER = list(range(17, 68))  # brows, nose, eyes and mouth of the 68 points; the jaw line is unreliable on stylised faces
SAMPLES = 40  # points taken on each template triangle


def arkit_name(name: str) -> str:
    """ICT's names with ARKit's endings: eyeBlink_L -> eyeBlinkLeft. Left and right are the face's own."""
    return name[:-2] + "Left" if name.endswith("_L") else name[:-2] + "Right" if name.endswith("_R") else name


class Template:
    """The packed template (scripts/setup-face.sh): its neutral face, triangles, 68 landmark vertices and expressions."""

    def __init__(self, path: Path) -> None:
        data = np.load(path)
        self.neutral = data["neutral"].astype(np.float64)
        self.faces = data["faces"].astype(np.int64)
        self.landmarks = data["landmarks"].astype(np.int64)
        self.deltas = data["deltas"].astype(np.float64)  # [expressions, vertices, 3]
        self.names = [str(n) for n in data["names"]]


def similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """The scale, turn and move taking src onto dst most closely (Umeyama)."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - ms, dst - md
    u, s, vt = np.linalg.svd(b.T @ a)
    d = np.sign(np.linalg.det(u @ vt))
    turn = u @ np.diag([1, 1, d]) @ vt
    scale = float((s * [1, 1, d]).sum() / (a ** 2).sum())
    return scale, turn, md - scale * turn @ ms


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class Fitted:
    """The template laid onto our face."""

    def __init__(self, template: Template, ours68: np.ndarray, found: np.ndarray, face_size: float) -> None:
        use = [i for i in INNER if found[i]]
        self.scale, self.turn, self.move = similarity(template.neutral[template.landmarks[use]], ours68[use])
        placed = template.neutral * self.scale @ self.turn.T + self.move
        gap = np.linalg.norm(placed[template.landmarks[use]] - ours68[use], axis=1)
        self.gap = float(gap.mean() / face_size)
        # a smooth warp lands every inner point exactly on ours
        self.warp = RBFInterpolator(placed[template.landmarks[use]], ours68[use] - placed[template.landmarks[use]],
                                    kernel="thin_plate_spline", smoothing=1e-6 * face_size)
        self.placed = placed
        warped = placed + self.warp(placed)
        rng = np.random.default_rng(0)
        u, v = rng.random((2, len(template.faces), SAMPLES))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        self.w = np.stack([1 - u - v, u, v], axis=-1)  # [triangles, samples, 3]
        self.samples = (warped[template.faces][:, None] * self.w[..., None]).sum(axis=2).reshape(-1, 3)
        self.template = template
        self.face_size = face_size

    def in_our_frame(self, deltas: np.ndarray) -> np.ndarray:
        return deltas * self.scale @ self.turn.T

    def at_samples(self, per_vertex: np.ndarray) -> np.ndarray:
        """A per-template-vertex array at every sample."""
        return (per_vertex[self.template.faces][:, None] * self.w[..., None]).sum(axis=2).reshape(-1, per_vertex.shape[-1])


def transfer(fit: Fitted, pos: np.ndarray, faces: np.ndarray, ours: np.ndarray, front: Front, mouth: dict) -> dict[str, np.ndarray]:
    """Every expression of the template on our vertices ``ours`` (the head), as offsets per vertex.

    ``mouth``: the lip cut, {"xs", "ys" (the line in the picture), "side" (per vertex: -1 upper lip, +1 lower, 0 off
    the cut), "z" (the mouth's depth), "pairs" (upper, lower) along the cut}. Between the mouth corners each lip takes
    the template's same lip only, so the cut can open; the motion around the mouth is then smoothed.
    """
    t, face_size = fit.template, fit.face_size
    tree = cKDTree(fit.samples)
    dist, j = tree.query(pos[ours])
    at = front.to_px(pos[:, :2])
    xs, ys = mouth["xs"], mouth["ys"]
    width = xs[-1] - xs[0]
    sv = at[:, 1] - np.interp(at[:, 0], xs, ys)
    which = np.where(mouth["side"] != 0, mouth["side"], np.sign(sv))
    zone = ((at[:, 0] > xs[0]) & (at[:, 0] < xs[-1]) & (np.abs(sv) < 0.8 * width) & (pos[:, 2] > mouth["z"] - 0.3 * face_size))[ours]
    # The template's side of the mouth: its lips curl inwards, so their place in the picture misleads; how far each
    # point drops when the jaw opens does not.
    drop = -fit.at_samples(fit.in_our_frame(t.deltas[t.names.index("jawOpen")]))[:, 1]
    sample_side = np.where(drop > 0.35 * np.percentile(drop, 99.5), 1, -1)
    for sign in (-1, 1):
        mine = zone & (which[ours] == sign)
        theirs = np.nonzero(sample_side == sign)[0]
        if mine.any() and len(theirs):
            d2, j2 = cKDTree(fit.samples[theirs]).query(pos[ours[mine]])
            dist[mine], j[mine] = d2, theirs[j2]
    ti, si = j // SAMPLES, j % SAMPLES
    wts = fit.w[ti, si]
    near = np.clip(1.5 - dist / (0.08 * face_size), 0, 1)  # fade out where the template is not near our surface
    near[zone] = 1  # the template's lips are a little apart, ours touch: no fading between the mouth corners
    # The warp's local stretch carries the template's motion over; where it squeezes a gap shut (the template's lips)
    # it nears 0 across the gap, so each direction is kept between half and double.
    spot = (fit.placed[t.faces[ti]] * wts[..., None]).sum(axis=1)
    eps = 1e-3 * face_size
    stretch = np.stack([(fit.warp(spot + eps * e) - fit.warp(spot - eps * e)) / (2 * eps) for e in np.eye(3)], axis=-1) + np.eye(3)
    u, s, vt = np.linalg.svd(stretch)
    stretch = u @ (np.clip(s, 0.5, 2.0)[..., None] * vt)
    shapes = {}
    for k, name in enumerate(t.names):
        moved = fit.in_our_frame(t.deltas[k])
        d = (moved[t.faces[ti]] * wts[..., None]).sum(axis=1)
        d = np.einsum("nij,nj->ni", stretch, d) * near[:, None]
        full = np.zeros_like(pos)
        full[ours] = d
        shapes[name] = full
    _smooth_mouth(shapes, pos, faces, at, sv, which, xs, width, mouth["z"], face_size)
    _even_lips(shapes, mouth["pairs"])
    return shapes


def _smooth_mouth(shapes, pos, faces, at, sv, which, xs, width, mouth_z, face_size) -> None:
    """Smooth the motion around the mouth over the mesh (six rounds). Copies at one place on the same side of the
    cut count as one vertex (UV seams); the two lips never mix."""
    around = ((at[:, 0] > xs[0] - 0.4 * width) & (at[:, 0] < xs[-1] + 0.4 * width) & (np.abs(sv) < 0.8 * width)
              & (pos[:, 2] > mouth_z - 0.3 * face_size))
    _, group = np.unique(np.concatenate([np.round(pos, 7), which[:, None]], axis=1), axis=0, return_inverse=True)
    group = group.reshape(-1)
    G = int(group.max()) + 1
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(group[e], axis=1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    link = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(G, G)).tocsr()
    degree = np.maximum(np.asarray(link.sum(axis=1)).ravel(), 1)
    inside = np.zeros(G, bool)
    inside[group[around]] = True
    count = np.bincount(group, minlength=G)
    for name in shapes:
        d = np.zeros((G, 3))
        np.add.at(d, group, shapes[name])
        d /= count[:, None]
        for _ in range(6):
            d[inside] = 0.5 * d[inside] + 0.5 * (link @ d / degree[:, None])[inside]
        shapes[name][around] = d[group[around]]


def _even_lips(shapes, pairs) -> None:
    """Along the cut each lip moves as its neighbours do (a median of five), and the opening narrows to nothing at
    the mouth corners, as a mouth's does; what the two lips share is kept."""
    if not pairs:
        return
    up, low = np.array([u for u, _ in pairs]), np.array([l for _, l in pairs])
    n = len(pairs)
    taper = (np.sin(np.pi * (np.arange(n) + 1) / (n + 1)) ** 0.7)[:, None]

    def median5(d):
        padded = np.concatenate([d[:1], d[:1], d, d[-1:], d[-1:]])
        return np.median(np.stack([padded[i:i + n] for i in range(5)]), axis=0)

    for name in shapes:
        du, dl = median5(shapes[name][up]), median5(shapes[name][low])
        mean, gap = (du + dl) / 2, (dl - du) * taper
        shapes[name][up], shapes[name][low] = mean - gap / 2, mean + gap / 2


def blinks(front: Front, pos: np.ndarray, held: np.ndarray, points: np.ndarray, ours68: np.ndarray, face_size: float,
           labels: np.ndarray | None) -> tuple[dict[str, np.ndarray], dict]:
    """A blink for each eye, built on its opening in the picture: everything inside folds onto a line three quarters
    of the way down, the skin above stretches down to it and the skin below rises a little, each vertex staying on
    the head's own surface. Returns {"eyeBlink_L": offsets, "eyeBlink_R": ...} and what was found."""
    from facefind import PARSE_EYE

    at = front.to_px(pos[:, :2])
    x, y = at[:, 0], at[:, 1]
    out, info = {}, {}
    for side, (up_i, low_i) in LIDS.items():
        opening, how = eye_opening(front.picture, points[up_i], points[low_i], labels, PARSE_EYE[side])
        cols = np.nonzero(opening.any(axis=0))[0]
        top = np.array([np.argmax(opening[:, c]) for c in cols], float)
        bottom = np.array([SIZE - 1 - np.argmax(opening[::-1, c]) for c in cols], float)
        width, height = float(cols[-1] - cols[0]), float((bottom - top).max())
        meet = top + 0.75 * (bottom - top)
        eye_z = (ours68[36:42] if side == "R" else ours68[42:48]).mean(axis=0)[2]
        near = (held > 0.5) & (pos[:, 2] > eye_z - 0.2 * face_size)
        yu, yl, ym = (np.interp(x + 0.5, cols + 0.5, v + 0.5) for v in (top, bottom, meet))
        target = np.where(y < yu, y + (ym - yu) * smoothstep(1 - (yu - y) / (0.6 * height)),
                          np.where(y > yl, y + (ym - yl) * smoothstep(1 - (y - yl) / (0.5 * height)), ym))
        fade = np.clip(1 - np.maximum(cols[0] - x, x - cols[-1]) / (0.2 * width), 0, 1)  # out past the corners
        target = y + (target - y) * fade
        moving = np.nonzero(near & (np.abs(target - y) > 0.05))[0]
        landed, ok = front.at(np.stack([x[moving], target[moving]], axis=-1), pos)
        blink = np.zeros_like(pos)
        blink[moving[ok]] = landed[ok] - pos[moving[ok]]
        out[f"eyeBlink_{side}"] = blink
        info[side] = {"opening_px": [int(width), int(round(height))], "found_by": how, "moving": int(ok.sum())}
    return out, info
