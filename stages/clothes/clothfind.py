"""Which part of a rigged character below the hips is loose cloth: a skirt, a dress, a robe, coat tails, a loincloth.

The legs from the hips to the ankles are cut into thin horizontal slices. In each slice the mesh falls into rings (its
connected pieces there), and each ring is one of:

- a skirt: it crosses the middle line between the legs, in front or behind, facing outwards (a crotch faces down);
- a flap: it covers less than half the way round either leg (coat tails, a loincloth, a tabard);
- a leg: anything else.

A run of skirt slices from the top is the pelvis, not cloth, when it ends where the body is recessed between the legs
(trousers, a body suit), or when the legs hold less of it than the hips (a round body). The first
does not count when both legs already stand free inside the run, as under a skirt with a cape round it: a pelvis ends
where the legs begin. Below the ankles, the hem is
whatever the cloth above reaches that is further from the shins and feet than they reach themselves. Small pieces, short
pieces and pieces that start well below the hips are dropped, but for folds of a skirt that hang from the hips.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

BANDS = 40  # slices from the hips to the ankles
MIDDLE = 0.15  # of the hips' width: how near the middle line between the legs a skirt crosses it
RECESS = 0.12  # of the hips' width: a body this far in between the legs, under a run of skirt, is the pelvis
PELVIS_BANDS = BANDS // 2  # a run of skirt longer than this is the pelvis only when most of it goes in, not just its end
LEG_SHARE = 0.5  # a run of skirt the legs hold less of than this is the pelvis of a round body
SMALLEST = 40  # vertices: a piece of cloth smaller than this is left out
SHORTEST = 0.15  # of the leg's length: a piece of cloth shorter than this is left out
LOWEST_TOP = 0.3  # of the leg's length: a piece of cloth starting further below the hips than this is left out
ROUND = 0.9  # of the directions round a leg: a ring that covers this many of one leg's, and few of the other's, is that leg
OPEN = 0.85  # of the directions round the body: a sheet hanging from above the waist that covers more is a robe or the body
WIDE = 0.25  # the same: one that covers less is a belt's end, a pouch or a scabbard, no cape
LEG_NAMES = ("UpLeg", "Leg", "Foot")


@dataclass
class Found:
    cloth: np.ndarray  # per vertex
    run: int  # skirt slices from the top, before the pelvis test
    pelvis: bool  # the run was taken for the pelvis
    long_closed: bool  # cloth all round the legs from the hips to the ankles (a long dress, a robe)
    top: float  # the hips' joints' height
    bottom: float  # the ankles' joints' height
    sep: float  # between the hips' joints
    kinds: dict = field(default_factory=dict)  # how many rings of each kind


def bone(rig, name: str) -> int | None:
    """A Mixamo-named bone, with or without the mixamorig prefix."""
    for candidate in (name, f"mixamorig:{name}"):
        if candidate in rig.names:
            return rig.names.index(candidate)
    return None


def has_legs(rig) -> bool:
    return all(bone(rig, f"{side}{part}") is not None for side in ("Left", "Right") for part in LEG_NAMES) \
        and bone(rig, "Hips") is not None


def leg_line(rig, side: str) -> np.ndarray:
    """The hip, knee and ankle joints of one leg, top to bottom."""
    return np.array([rig.heads[bone(rig, f"{side}{part}")] for part in LEG_NAMES])


def at_height(line: np.ndarray, y: float) -> np.ndarray:
    """The point of a leg line (top to bottom) at height y, clamped to its ends."""
    ys = line[:, 1]
    if y >= ys[0]:
        return line[0]
    if y <= ys[-1]:
        return line[-1]
    k = np.nonzero(ys >= y)[0][-1]
    t = (ys[k] - y) / max(ys[k] - ys[k + 1], 1e-9)
    return line[k] + t * (line[k + 1] - line[k])


def share_of(rig, roots: list[str]) -> np.ndarray:
    """Per vertex: how much of its weight the bones under these go to."""
    bones = [k for name in roots if bone(rig, name) is not None for k in rig.subtree(bone(rig, name))]
    return rig.weights[:, bones].sum(axis=1) / np.maximum(rig.weights.sum(axis=1), 1e-9)


def _crossings(pos: np.ndarray, faces: np.ndarray, h: float) -> np.ndarray:
    """Where each triangle crosses the height h: the middle of its crossing edges."""
    t = pos[faces]
    found = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, c = t[:, i], t[:, j]
        rise = c[:, 1] - a[:, 1]
        u = (h - a[:, 1]) / np.where(np.abs(rise) < 1e-12, 1e-12, rise)
        ok = (u >= 0) & (u <= 1)
        found.append(np.where(ok[:, None], a + u[:, None] * (c - a), np.nan))
    return np.nanmean(np.stack(found), axis=0)


def _adjacency(weld: np.ndarray, faces: np.ndarray):
    n = int(weld.max()) + 1
    e = np.concatenate([weld[faces[:, [0, 1]]], weld[faces[:, [1, 2]]], weld[faces[:, [2, 0]]]])
    adj = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    adj.data[:] = 1
    return adj


def find_cape(rig, weld: np.ndarray, cloth: np.ndarray) -> np.ndarray:
    """Per vertex: a cape, or a coat open in front, below the waist: a piece of the mesh there that is joined to the rest
    only above the waist, goes part of the way round the body and has loose cloth in it. The rig binds it to the thighs
    behind it like a skirt, but it hangs from the shoulders."""
    pos, faces = rig.positions, rig.faces
    none = np.zeros(len(pos), bool)
    chest = next((bone(rig, name) for name in ("Spine2", "Spine1", "Spine") if bone(rig, name) is not None), None)
    if chest is None:
        return none
    legs = [leg_line(rig, s) for s in ("Left", "Right")]
    top = float(min(line[0, 1] for line in legs))
    waist = (top + float(rig.heads[chest, 1])) / 2
    if waist <= top:
        return none
    n = int(weld.max()) + 1
    under = np.zeros(n, bool)
    under[weld[(pos[:, 1] < waist) & ~(share_of(rig, ["LeftShoulder", "RightShoulder"]) > 0.5)]] = True
    under[weld[(pos[:, 1] < top) & ~cloth]] = False  # no legs, which may touch it
    inside = faces[under[weld[faces]].all(axis=1)]
    _, piece = connected_components(_adjacency(weld, inside) if len(inside) else coo_matrix((n, n)), directed=False)
    piece = np.where(under, piece, -1)[weld]
    heights = np.linspace(top, waist, 6)[1:-1]
    low, high = pos[inside][:, :, 1].min(axis=1), pos[inside][:, :, 1].max(axis=1)
    out = none
    for k in np.unique(piece[cloth & (piece >= 0)]):
        own = piece[inside[:, 0]] == k
        round_body = []
        for h in heights:
            cut = _crossings(pos, inside[own & (low < h) & (high > h)], h)
            off = cut - (at_height(legs[0], h) + at_height(legs[1], h)) / 2
            angles = np.arctan2(off[:, 0], off[:, 2])
            round_body.append((np.histogram(angles, bins=24, range=(-np.pi, np.pi))[0] > 0).mean())
        if all(WIDE <= share <= OPEN for share in round_body):
            out = out | (piece == k)
    return out


def classify(rig, weld: np.ndarray) -> Found:
    """`weld`: per vertex, one index shared by vertices at the same place (riglib.welded)."""
    pos, faces = rig.positions, rig.faces
    legs = [leg_line(rig, s) for s in ("Left", "Right")]
    on_arm = share_of(rig, ["LeftShoulder", "RightShoulder"]) > 0.5
    top = float(min(line[0, 1] for line in legs))
    bottom = float(max(line[2, 1] for line in legs))
    sep = float(np.linalg.norm(legs[0][0, [0, 2]] - legs[1][0, [0, 2]]))
    leg_len = top - bottom
    step = leg_len / BANDS
    n = int(weld.max()) + 1
    cloth = np.zeros(len(pos), bool)
    seen = np.zeros(len(pos), bool)
    band_of = np.full(len(pos), -1)
    skirt_band = np.zeros(BANDS, bool)
    recess = np.zeros(BANDS)
    free = np.zeros((BANDS, 2), bool)  # this leg is a ring of its own here
    kinds = {"skirt": 0, "flap": 0, "leg": 0}
    tri_y = pos[faces][:, :, 1]
    lo_t, hi_t = tri_y.min(axis=1), tri_y.max(axis=1)
    tri_n = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    tri_n /= np.maximum(np.linalg.norm(tri_n, axis=1, keepdims=True), 1e-12)
    arm_tri = on_arm[faces].any(axis=1)
    for b in range(BANDS):
        h = top - (b + 0.5) * step
        tris = np.nonzero((lo_t < h) & (hi_t > h) & ~arm_tri)[0]
        if not len(tris):
            continue
        f = weld[faces[tris]]
        rows = np.concatenate([f[:, 0], f[:, 1], f[:, 0]])
        cols = np.concatenate([f[:, 1], f[:, 2], f[:, 2]])
        _, ring_of = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
        tri_ring = ring_of[f[:, 0]]
        cut = _crossings(pos, faces[tris], h)
        good = ~np.isnan(cut).any(axis=1)
        try:
            hull = ConvexHull(cut[good][:, [0, 2]]) if good.sum() >= 3 else None
        except Exception:  # noqa: BLE001 - a flat or degenerate slice
            hull = None
        pts = [at_height(line, h) for line in legs]
        mid = (pts[0] + pts[1]) / 2
        across = pts[1] - pts[0]
        across[1] = 0
        across /= max(float(np.linalg.norm(across)), 1e-9)
        for r in np.unique(tri_ring):
            sel = (tri_ring == r) & good
            if not sel.any():
                continue
            p, nrm = cut[sel], tri_n[tris[sel]]
            out = p - mid
            out[:, 1] = 0
            facing = (nrm * out).sum(axis=1) / np.maximum(np.linalg.norm(out, axis=1), 1e-9)
            on_mid = (np.abs(out @ across) < MIDDLE * sep) & (np.abs(nrm[:, 1]) < 0.6) & (facing > 0.3)
            if on_mid.any() and hull is not None:
                q = p[on_mid]
                for point in (q[np.argmax(q[:, 2])], q[np.argmin(q[:, 2])]):  # the front and the back
                    depth = float(-(hull.equations[:, :2] @ point[[0, 2]] + hull.equations[:, 2]).max())
                    recess[b] = max(recess[b], max(depth, 0.0) / max(sep, 1e-9))
            cover = []
            for q in pts:
                ang = np.arctan2(p[:, 2] - q[2], p[:, 0] - q[0])
                cover.append((np.histogram(ang, bins=12, range=(-np.pi, np.pi))[0] > 0).mean())
            kind = "skirt" if on_mid.sum() >= 2 else ("flap" if max(cover) < 0.5 else "leg")
            kinds[kind] += 1
            if kind == "leg" and max(cover) >= ROUND and min(cover) < 0.5:
                free[b, int(np.argmax(cover))] = True
            vs = np.unique(faces[tris[sel]])
            vs = vs[np.abs(pos[vs, 1] - h) <= step / 2]
            seen[vs] = True
            band_of[vs] = b
            skirt_band[b] |= kind == "skirt"
            if kind != "leg":
                cloth[vs] = True

    # a run of skirt from the hips down is the pelvis when it ends where the body goes in between the legs, or when
    # the legs hold less of it than the hips
    run = 0
    while run < BANDS and skirt_band[run]:
        run += 1
    in_run = cloth & (band_of >= 0) & (band_of < run)
    leg_held = share_of(rig, ["LeftUpLeg", "RightUpLeg"])
    held = float(leg_held[in_run].mean()) if in_run.any() else 0.0
    legs_free = run and free[:run].all(axis=1).mean() > 0.5
    # A robe to the ankles also goes in at its end, between the boots; legs in one piece do so all the way down.
    goes_in = float(recess[max(run - 3, 0):run].max() if run <= PELVIS_BANDS else np.median(recess[:run])) if run else 0.0
    pelvis = bool(run and (held < LEG_SHARE or (not legs_free and goes_in > RECESS)))
    if pelvis:
        cloth[in_run] = False

    # vertices between slices take their neighbours' kind
    adj = _adjacency(weld, faces)
    span = (pos[:, 1] <= top) & (pos[:, 1] >= bottom - step) & ~on_arm
    for _ in range(3):
        c_w, s_w = np.zeros(n), np.zeros(n)
        np.add.at(c_w, weld, (cloth & seen).astype(float))
        np.add.at(s_w, weld, seen.astype(float))
        votes, count = adj @ np.minimum(c_w, 1), adj @ np.minimum(s_w, 1)
        fill = span & ~seen & (count[weld] > 0)
        cloth[fill] = votes[weld[fill]] > count[weld[fill]] / 2
        seen |= fill

    # the hem below the ankles: cloth reached from the cloth above, further from the shins and feet than their skin
    foot_lines = []
    for side in ("Left", "Right"):
        joints = [bone(rig, f"{side}{part}") for part in ("Leg", "Foot", "ToeBase")]
        foot_lines.append(np.array([rig.heads[k] for k in joints if k is not None]))

    def from_feet(p: np.ndarray) -> np.ndarray:
        best = np.full(len(p), np.inf)
        for line in foot_lines:
            for a, c in zip(line[:-1], line[1:]):
                u = np.clip(((p - a) @ (c - a)) / max(float((c - a) @ (c - a)), 1e-12), 0, 1)
                best = np.minimum(best, np.linalg.norm(p - (a + u[:, None] * (c - a)), axis=1))
        return best

    shins = [k for k in (bone(rig, "LeftLeg"), bone(rig, "RightLeg"))]
    held_low = (rig.weights[:, shins].sum(axis=1) > 0.5) & ~cloth & (pos[:, 1] > bottom)
    reach = float(np.median(from_feet(pos[held_low]))) * 1.3 if held_low.sum() >= 20 else 0.8 * sep
    below = (pos[:, 1] < bottom + step) & ~on_arm & (from_feet(pos) > reach)
    for _ in range(30):
        c_w = np.zeros(n)
        c_w[weld[cloth]] = 1
        grow = below & ~cloth & ((adj @ c_w)[weld] > 0)
        if not grow.any():
            break
        cloth |= grow

    # pieces too small, too short or starting too low to swing are left out
    c_mask = np.zeros(n, bool)
    c_mask[weld[cloth]] = True
    ids = np.nonzero(c_mask)[0]
    if len(ids):
        _, piece = connected_components(adj[c_mask][:, c_mask], directed=False)
        sizes = np.bincount(piece)
        low, high = np.full(len(sizes), np.inf), np.full(len(sizes), -np.inf)
        y_w = np.zeros(n)
        y_w[weld] = pos[:, 1]
        np.minimum.at(low, piece, y_w[ids])
        np.maximum.at(high, piece, y_w[ids])
        small = (sizes < SMALLEST) | (high - low < SHORTEST * leg_len) | (high < top - LOWEST_TOP * leg_len)
        if run and not pelvis:
            # a fold of the skirt that is a piece of its own: few points on a light mesh, their triangles from the hips
            corner = np.concatenate([weld[faces[:, [i, j]]] for i, j in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2))])
            above = np.zeros(n, bool)
            above[corner[y_w[corner[:, 1]] >= top, 0]] = True
            hangs = np.zeros(len(sizes), bool)
            hangs[piece[above[ids]]] = True
            small &= ~(hangs & (top - low >= SHORTEST * leg_len))
        drop = np.zeros(n, bool)
        drop[ids[small[piece]]] = True
        cloth &= ~drop[weld]
    long_closed = bool(not pelvis and run >= BANDS - 1 and cloth.any())
    return Found(cloth, run, pelvis, long_closed, top, bottom, sep, kinds)
