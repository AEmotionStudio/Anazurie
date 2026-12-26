"""NeDO for the clothes stage's cloth: the dress simulated against the legs through each clip, then put back on the
cloth bones, so that every export carries it as ordinary bone tracks.

The animate stage runs this in NeDO's own environment (scripts/setup-nedo.sh), after the springs:

    vendor/venv/bin/python drape.py <in.npz> <out.npz> <work dir>

For each clip:

- **The garment** is the cloth surface the clothes stage found, welded across UV seams, its triangles turned to agree
  with their neighbours and remeshed evenly at 2 cm (at a height of 1.7 m). As modelled, with edges from millimetres to
  centimetres and thin triangles, NeDO tore it apart within a tenth of a second.
- **The body** is closed tubes round the thighs, shins, arms and hands, as wide as the stage's capsules but inside the
  cloth at rest, and a floor. The model's own mesh is open where the cloth joins it, and NeDO, made for closed bodies,
  blew up against it. In each frame an arm's tube narrows where it would come within 2 cm of a leg's tube or the
  floor, as cloth pinched between a forearm and a thigh tears; a clip that tears all the same is simulated again
  without the arms. The cloth's top edge is attached to the body where the mesh joins it, above the knees.
- **The timeline:** the body stands still, then moves into the clip's first pose, then plays the clip, four times when
  it loops. The cloth starts at rest: in the clip's first pose the old weights stretch a long dress between the legs.
- **The loop:** cloth in a jog never comes round to quite the same place twice, so a loop cannot just be one time
  round. After the first time round, the stretch of one clip's length that ends nearest where it began is kept, so the
  seam may fall anywhere in the clip; the frames before the seam are blended into those that led up to the stretch's
  start, which run on into it as simulated.
- **Back on the bones:** in each frame each cloth bone gets the rigid turn and place that bring the skinned cloth
  closest to NeDO's (sweeps of weighted Procrustes, as in Dem Bones; the weights stay as the clothes stage made them),
  starting from where the springs put it. What else the cloth bones hold is of two kinds. The cloth's underside
  between the ankles and the hem's copies cut from them are cloth: they ride on the simulated cloth where it is
  nearest, at the same offset. What is left of the legs under a long dress is held where the model's own bones would
  carry it. Fitted to the cloth alone, all of it went wherever the cloth bones took it and left the shoes floating
  outside the hem; held by the old weights, the underside stayed round the feet when the hem flew up, a red lump on
  the dancer, and riding on the cloth, the wizard's shins left his boots on their own.

Writes for clip i `cloth_world_i` [frames, cloth bones, 4, 4] (bone matrices in the model's space), or nothing for a clip
that failed, and `metrics` (JSON) for all.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
NEDO = STAGE_DIR / "vendor" / "nedo"
CHECKPOINT = NEDO / "checkpoints" / "2026-12-08.pt"

HEIGHT_M = 1.7  # the model is simulated at this height
EDGE_M = 0.02  # the garment's edges after remeshing
STILL, RAMP = 10, 20  # frames standing still, then moving into the clip's first pose
LOOPS = 4  # times round a looping clip; the loop is taken from the last three
BLEND = 10  # frames before a loop's seam blended across it, at most a third of the loop
SUBSTEPS = 10  # solver steps per frame
SWEEPS = 4  # rounds of fitting the bones
ARM_ROOM = 0.02  # metres an arm's tube keeps clear of the legs' tubes and the floor, for the cloth between them
NARROWEST = 0.1  # of its radius: the narrowest an arm's tube becomes to keep that room
ROWS = 8  # rings along a tube
TUBE_INSET = 0.85  # a tube reaches no further than this share of the cloth's nearest approach at rest
# of the model's height: an arm's tube is no wider than an arm. The capsules are as wide as the arm's skin, sleeve and
# all; the wizard's bell sleeves made his forearms' 7.5 cm, and NeDO's cloth went 4 cm through them or tore.
ARM_WIDEST = (("ForeArm", 0.022), ("Arm", 0.03), ("Hand", 0.02))
ATTACH = 0.75  # of the edge length: remeshed vertices this near an attached one are attached too
FEET_OUT = 0.15  # metres: with no legs under the cloth, feet this far from it in a frame stand there on their own
TORN = 3.0  # an edge stretched further than this (99th percentile) means the simulation failed
ATTACH_STIFFNESS = 1000.0
DAMPING = 0.0  # per second: how fast the cloth's own speed dies away, like air


# -- the garment and the body ------------------------------------------------------------------------------------------


def welded(points: np.ndarray) -> np.ndarray:
    _, place = np.unique(points.astype(np.float32), axis=0, return_inverse=True)
    return place.reshape(-1)


def garment_of(pos: np.ndarray, faces: np.ndarray, garment: np.ndarray):
    """The garment's own mesh: its triangles (all three corners garment), welded across UV seams. Returns the
    original vertex of each garment vertex, the garment vertex of each original one (or -1), and the triangles."""
    keep = garment[faces].all(axis=1)
    used = np.unique(faces[keep])
    place = welded(pos[used])
    g_of = np.full(len(pos), -1)
    g_of[used] = place
    first = np.zeros(place.max() + 1, int)
    first[place] = used
    tri = g_of[faces[keep]]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    return first, g_of, tri


def joined(pos: np.ndarray, faces: np.ndarray, garment: np.ndarray, first: np.ndarray, above: float) -> dict[int, tuple]:
    """Where the garment's mesh joins the rest of the model above the height `above`: for each such garment vertex,
    a triangle of the rest of the model with a corner at the same place, and which corner."""
    keep = garment[faces].all(axis=1)
    places = welded(pos)
    corner: dict[int, tuple[int, int]] = {}
    for t in np.nonzero(~keep)[0]:
        for slot, v in enumerate(faces[t]):
            corner.setdefault(int(places[v]), (int(t), slot))
    return {g: corner[int(places[v])] for g, v in enumerate(first) if pos[v, 1] > above and int(places[v]) in corner}


def legs_under(pos: np.ndarray, garment: np.ndarray, riding: np.ndarray, old_weights: np.ndarray, names: list[str],
               knees: float) -> bool:
    """Whether legs are modelled under the cloth: something the legs' own bones held below the knees, besides the
    cloth, reaching above half the knees' height. Under the dancer's dress there is only the hem's rim, at the shoes."""
    legs = [k for k, name in enumerate(names) if name.endswith("Leg")]
    floor = float(pos[:, 1].min())
    under = (old_weights[:, legs].sum(axis=1) > 0.5) & ~garment & ~riding & (pos[:, 1] < knees)
    return bool(under.any()) and float(pos[under, 1].max()) - floor > 0.5 * (knees - floor)


def tube(a: np.ndarray, b: np.ndarray, r: float | np.ndarray, around: int = 16, rows: int = ROWS):
    """A closed tube from a to b, facing out; `r` one radius, or one for each row."""
    axis = (b - a) / np.linalg.norm(b - a)
    side = np.cross(axis, [1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.cross(axis, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    other = np.cross(axis, side)
    t = np.arange(around) * 2 * np.pi / around
    ring = np.cos(t)[:, None] * side + np.sin(t)[:, None] * other
    radii = np.broadcast_to(r, rows)
    v = np.concatenate([a + u * (b - a) + wide * ring for u, wide in zip(np.linspace(0, 1, rows), radii)] + [a[None], b[None]])
    f = []
    for i in range(rows - 1):
        for j in range(around):
            p, q = i * around + j, i * around + (j + 1) % around
            f += [(p, q, p + around), (q, q + around, p + around)]
    lo, hi = rows * around, rows * around + 1
    for j in range(around):
        f += [(lo, (j + 1) % around, j), (hi, (rows - 1) * around + j, (rows - 1) * around + (j + 1) % around)]
    return v, np.array(f)


def body_tubes(heads: np.ndarray, names: list[str], colliders: list[tuple[int, int, float]], cloth_rest: np.ndarray,
               height: float = np.inf):
    """Tubes for the thighs, shins, upper arms, forearms and hands: [(bone, vertices, triangles)], no wider than the
    capsules nor than the cloth's nearest approach at rest, and the arms' no wider than an arm of a model this
    `height`. A thigh's tube starts a fifth of the way down, clear of the hips. A leg's tube narrows only where the
    cloth is near: with one width for all of it, the one point at the hip where a dress lay close made the thighs a third
    of their width, and they came through the dress."""
    out = []
    for a, b, r in colliders:
        if not names[a].endswith(("Leg", "Arm", "Hand")):
            continue
        r = min(r, next((share * height for part, share in ARM_WIDEST if names[a].endswith(part)), r))
        pa, pb = heads[a], heads[b]
        rel = cloth_rest - pa
        u = rel @ (pb - pa) / max(float((pb - pa) @ (pb - pa)), 1e-12)
        gap = np.linalg.norm(rel - np.clip(u, 0, 1)[:, None] * (pb - pa), axis=1)
        along = (u > 0.2) & (u < 1.0)
        first = 0.2 if "UpLeg" in names[a] else 0.0
        start = pa + first * (pb - pa)
        if names[a].endswith("Leg"):
            rows = np.linspace(first, 1.0, ROWS)
            near = [np.abs(np.clip(u, 0, 1) - row) <= 1.01 * (1.0 - first) / (ROWS - 1) for row in rows]
            r = np.array([min(r, TUBE_INSET * float(gap[close].min())) if close.any() else r for close in near])
        elif along.any():
            r = min(r, TUBE_INSET * float(gap[along].min()))
        v, f = tube(start, pb, r)
        out.append((a, v, f))
    return out


def narrowed(tubes: list[np.ndarray], arm: list[bool], floor: float, room: float, around: int = 16) -> list[np.ndarray]:
    """The posed tubes, each arm tube's rings narrowed so that it stays `room` clear of the leg tubes and of the floor:
    reaching down, the forearms lie on the thighs, and cloth caught between two tubes has nowhere to go. Where an arm
    leaves the room, the cloth goes with the leg."""
    def axis(v):
        return v[-2], v[-1]

    legs = []
    for v, is_arm in zip(tubes, arm):
        if not is_arm:
            a, b = axis(v)
            legs.append((a, b, float((np.linalg.norm(np.cross(v[:-2] - a, b - a), axis=1) / np.linalg.norm(b - a)).max())))
    out = []
    for v, is_arm in zip(tubes, arm):
        if not is_arm:
            out.append(v)
            continue
        a, b = axis(v)
        rings = v[:-2].reshape(-1, around, 3)
        centres = a + np.linspace(0.0, 1.0, len(rings))[:, None] * (b - a)
        free = centres[:, 1] - floor - room
        for la, lb, lr in legs:
            u = np.clip((centres - la) @ (lb - la) / max(float((lb - la) @ (lb - la)), 1e-12), 0.0, 1.0)
            free = np.minimum(free, np.linalg.norm(centres - la - u[:, None] * (lb - la), axis=1) - lr - room)
        r = np.linalg.norm(rings[:, 0] - centres, axis=1)
        share = np.clip(free / np.maximum(r, 1e-12), NARROWEST, 1.0)
        rings = centres[:, None] + (rings - centres[:, None]) * share[:, None, None]
        out.append(np.concatenate([rings.reshape(-1, 3), v[-2:]]))
    return out


def floor_sheet(centre: np.ndarray, side: float, count: int = 31):
    """A still square sheet at height 0, facing up."""
    gx, gz = np.meshgrid(np.linspace(-side / 2, side / 2, count), np.linspace(-side / 2, side / 2, count), indexing="ij")
    v = np.stack([gx.ravel() + centre[0], np.zeros(gx.size), gz.ravel() + centre[2]], 1)
    a = np.arange(count * count).reshape(count, count)[:-1, :-1].ravel()
    return v, np.concatenate([np.stack([a, a + 1, a + count + 1], 1), np.stack([a, a + count + 1, a + count], 1)])


def closest_on_triangles(points: np.ndarray, verts: np.ndarray, faces: np.ndarray):
    """For each point, the nearest triangle among the 24 with the nearest middles, the place in it and how far. A point
    over the mesh gets its exact nearest place; beyond its edge, a near one (the place's weights are clipped, not
    projected), which is close enough to carry the garment's vertices."""
    from scipy.spatial import cKDTree

    if not len(points):
        return np.zeros(0, int), np.zeros((0, 3)), np.zeros(0)
    _, cand = cKDTree(verts[faces].mean(axis=1)).query(points, k=min(24, len(faces)))
    cand = cand.reshape(len(points), -1)
    best_t, best_b, best_d = np.zeros(len(points), int), np.zeros((len(points), 3)), np.full(len(points), np.inf)
    for c in range(cand.shape[1]):
        t = cand[:, c]
        a, b, cc = verts[faces[t, 0]], verts[faces[t, 1]], verts[faces[t, 2]]
        ab, ac, ap = b - a, cc - a, points - a
        d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
        d20, d21 = (ap * ab).sum(1), (ap * ac).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-18)
        v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
        bary = np.clip(np.stack([1 - v - w, v, w], 1), 0, None)
        bary /= np.maximum(bary.sum(1, keepdims=True), 1e-12)
        d = np.linalg.norm(points - (bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * cc), axis=1)
        better = d < best_d
        best_d[better], best_t[better], best_b[better] = d[better], t[better], bary[better]
    return best_t, best_b, best_d


def triangle_basis(tri: np.ndarray) -> np.ndarray:
    """The frame NeDO places an attachment's offset in: the first edge, across, the normal (as columns)."""
    first = tri[..., 1, :] - tri[..., 0, :]
    first = first / np.linalg.norm(first, axis=-1, keepdims=True)
    normal = np.cross(first, tri[..., 2, :] - tri[..., 0, :])
    normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.stack([first, np.cross(normal, first), normal], axis=-1)


def collapse_short(verts: np.ndarray, faces: np.ndarray, shortest: float) -> tuple[np.ndarray, np.ndarray]:
    """Edges shorter than `shortest` collapsed, shortest first, where that keeps the surface a surface and turns no
    triangle over. The remesh leaves some where the cloth folds tightly, and the learned solver blows up on them."""
    verts, faces = verts.copy(), faces.copy()
    for _ in range(8):
        e = np.sort(np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1)
        edges, count = np.unique(e, axis=0, return_counts=True)
        length = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)
        short = np.argsort(length)[: int((length < shortest).sum())]
        if not len(short):
            break
        rim = np.zeros(len(verts), bool)
        rim[edges[count == 1].ravel()] = True
        on_rim_edge = {tuple(x) for x in edges[count == 1]}
        around: list[list[int]] = [[] for _ in verts]
        for k, face in enumerate(faces):
            for v in face:
                around[v].append(k)
        alive, touched = np.ones(len(faces), bool), np.zeros(len(verts), bool)
        for a, b in edges[short]:
            if touched[a] or touched[b] or (rim[a] and rim[b] and (a, b) not in on_rim_edge):
                continue
            ring = [k for k in set(around[a]) | set(around[b]) if alive[k]]
            shared = [k for k in ring if a in faces[k] and b in faces[k]]
            near_a = {v for k in ring if a in faces[k] for v in faces[k]} - {a, b}
            near_b = {v for k in ring if b in faces[k] for v in faces[k]} - {a, b}
            if len(near_a & near_b) != len(shared):
                continue  # the link condition: collapsing would pinch the surface
            to = verts[a] if rim[a] and not rim[b] else verts[b] if rim[b] and not rim[a] else (verts[a] + verts[b]) / 2
            kept = [k for k in ring if k not in shared]
            before = faces[kept]
            after = np.where(before == b, a, before)
            moved = verts.copy()
            moved[a] = to
            n0 = np.cross(verts[before[:, 1]] - verts[before[:, 0]], verts[before[:, 2]] - verts[before[:, 0]])
            n1 = np.cross(moved[after[:, 1]] - moved[after[:, 0]], moved[after[:, 2]] - moved[after[:, 0]])
            n0 /= np.linalg.norm(n0, axis=1, keepdims=True) + 1e-20
            n1 /= np.linalg.norm(n1, axis=1, keepdims=True) + 1e-20
            if len(kept) and (n0 * n1).sum(axis=1).min() < 0.2:
                continue
            verts[a] = to
            faces[kept] = after
            alive[shared] = False
            touched[np.unique(faces[ring])] = True
        faces = faces[alive]
    used = np.unique(faces)
    renumber = np.full(len(verts), -1)
    renumber[used] = np.arange(len(used))
    return verts[used], renumber[faces]


def held_pieces(faces: np.ndarray, count: int, attached: np.ndarray) -> np.ndarray:
    """Which vertices belong to a piece of the mesh with an attached vertex: a piece held by nothing would fall."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = np.r_[faces[:, [0, 1]], faces[:, [1, 2]]]
    _, piece = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(count, count)), directed=False)
    return np.isin(piece, np.unique(piece[attached]))


def carried_by(states: np.ndarray, tri: np.ndarray, bary: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Points carried by a moving surface [..., vertices, 3]: each at its place in a triangle and at its offset in that
    triangle's frame (see triangle_basis)."""
    corners = states[..., tri, :]
    return (corners * bary[..., None]).sum(-2) + np.einsum("...nij,nj->...ni", triangle_basis(corners), offset)


def even(verts: np.ndarray, faces: np.ndarray, h: float):
    """The garment remeshed evenly with edges about h long, staying within h/4 of its surface, then cleared of the
    short edges that remain where it folds tightly."""
    import pymeshlab
    import trimesh

    mesh = trimesh.Trimesh(verts, faces, process=False)
    trimesh.repair.fix_winding(mesh)
    meshes = pymeshlab.MeshSet()
    meshes.add_mesh(pymeshlab.Mesh(np.asarray(verts, np.float64), np.asarray(mesh.faces, np.int32)))
    meshes.meshing_isotropic_explicit_remeshing(iterations=10, targetlen=pymeshlab.PureValue(h), featuredeg=60,
                                                checksurfdist=True, maxsurfdist=pymeshlab.PureValue(h / 4), reprojectflag=True)
    out = meshes.current_mesh()
    return collapse_short(out.vertex_matrix(), out.face_matrix().astype(np.int64), 0.35 * h)


# -- the timeline and the result ---------------------------------------------------------------------------------------


def timeline(frames: int, looped: bool) -> np.ndarray:
    """The clip frame for each simulated frame: -1 for the still frames and the move into the first pose, then the clip,
    LOOPS times round when it loops, ending on its first frame again."""
    lead = np.full(STILL + RAMP, -1)
    if looped:
        return np.r_[lead, np.tile(np.arange(frames - 1), LOOPS), 0]
    return np.r_[lead, np.arange(frames)]


def loop_start(states: np.ndarray, period: int) -> tuple[int, np.ndarray]:
    """The simulated frame, after the first time round, from which one clip's length on the cloth is nearest where it
    was. Returns it and how far each vertex is from where it was."""
    first = STILL + RAMP + period
    starts = np.arange(first, len(states) - period)
    gaps = [np.linalg.norm(states[s + period] - states[s], axis=1) for s in starts]
    best = int(np.argmin([g.mean() for g in gaps]))
    return int(starts[best]), gaps[best]


def looped_frames(states: np.ndarray, start: int, period: int) -> np.ndarray:
    """The loop that starts at the simulated frame `start`, in the clip's order (period + 1 frames, the last the first
    again). The frames before its seam are blended towards those one clip's length earlier, which run on into its
    first frame as simulated."""
    blend = max(1, min(BLEND, period // 3))
    out = np.empty((period + 1, *states.shape[1:]))
    phase = (start - STILL - RAMP) % period
    for i in range(period):
        now = states[start + i]
        if i >= period - blend:
            x = (i - (period - blend) + 1) / (blend + 1)
            share = x * x * (3 - 2 * x)
            now = (1 - share) * now + share * states[start + i - period]
        out[(phase + i) % period] = now
    out[period] = out[0]
    return out


def kabsch(p: np.ndarray, q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The rigid motion that takes the points p to q, weighted by s."""
    s = s / s.sum()
    cp, cq = (p * s[:, None]).sum(0), (q * s[:, None]).sum(0)
    u, _, vt = np.linalg.svd(((p - cp) * s[:, None]).T @ (q - cq))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, cq - r @ cp
    return m


def fit_bones(pos: np.ndarray, weights: np.ndarray, moved: np.ndarray, cloth: list[int], idx: np.ndarray,
              target: np.ndarray, sweeps: int = SWEEPS, importance: np.ndarray | None = None) -> np.ndarray:
    """The cloth bones' motions (world @ inverse rest, [bones, 4, 4] with the rest as given in `moved`) that bring the
    vertices `idx` skinned closest to `target`, one bone at a time; each vertex counting `importance` times (1)."""
    m = moved.copy()
    importance = np.ones(len(pos)) if importance is None else importance

    def skin(ms, rows):
        blend = np.einsum("vb,bij->vij", weights[rows], ms)
        return np.einsum("vij,vj->vi", blend[:, :3, :3], pos[rows]) + blend[:, :3, 3]

    for _ in range(sweeps):
        for c in cloth:
            own = idx[weights[idx, c] > 0.05]
            if len(own) < 3:
                continue
            others = m.copy()
            others[c] = 0.0
            q = (target[own] - skin(others, own)) / weights[own, c][:, None]
            m[c] = kabsch(pos[own], q, weights[own, c] ** 2 * importance[own])
    return m


# -- NeDO --------------------------------------------------------------------------------------------------------------


def simulate(work: Path, garment: dict, bodies: np.ndarray, body_tris: np.ndarray, fps: int) -> tuple[dict, list[dict]]:
    """One run of NeDO. Returns its rollout and its measurements."""
    sys.path.insert(0, str(NEDO))
    from infer import run_rollout

    scene = work / "scene"
    scene.mkdir(parents=True, exist_ok=True)
    np.savez(scene / "garment.npz", **garment)
    np.savez(scene / "body.npz", vertices=bodies.astype(np.float32), body_triangles=body_tris.astype(np.int64),
             timestamps=np.arange(len(bodies)) / fps)
    (scene / "plan.yaml").write_text(
        f"base_config: {NEDO / 'config.yaml'}\nsequence: .\nphysics:\n  dt: {1.0 / (fps * SUBSTEPS)!r}\n  damping_rate: {DAMPING!r}\n"
        f"attachment_stiffness: {ATTACH_STIFFNESS}\nsave_stride: {SUBSTEPS}\ncheck_stride: {3 * SUBSTEPS}\n")
    out = work / "run"
    shutil.rmtree(out, ignore_errors=True)  # a clip may run twice, and NeDO will not write over a run
    run_rollout(scene / "plan.yaml", CHECKPOINT, out)
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines() if line.strip()]
    return dict(np.load(out / "rollout.npz")), rows


def main() -> None:
    source, dest, work = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    data = np.load(source, allow_pickle=False)
    pos, faces, weights, old_weights = data["positions"], data["faces"], data["weights"], data["old_weights"]
    rest_world, garment_mask = data["rest_world"], data["garment"].astype(bool)
    names = [str(n) for n in data["names"]]
    cloth = [int(k) for k in data["cloth"]]
    colliders = [(int(a), int(b), float(r)) for a, b, r in zip(data["tube_a"], data["tube_b"], data["tube_r"])]
    fps, knees = int(data["fps"]), float(data["knees"])
    floor = float(pos[:, 1].min())
    scale = HEIGHT_M / float(np.ptp(pos[:, 1]))
    heads = rest_world[:, :3, 3]

    def to_m(p):
        return (p - [0.0, floor, 0.0]) * scale

    started = time.time()
    first, g_of, g_tris = garment_of(pos, faces, garment_mask)
    g_rest = pos[first]
    tubes = body_tubes(heads, names, colliders, g_rest, float(np.ptp(pos[:, 1])))
    new_v, new_f = even(to_m(g_rest), g_tris, EDGE_M)
    embed_t, embed_b, off = closest_on_triangles(to_m(g_rest), new_v, new_f)
    embed_t = new_f[embed_t]  # the corners of the remeshed triangle each garment vertex sits on
    # the attachments, at rest: remeshed vertices near a garment vertex that the mesh joins to the rest of the model
    joins = joined(pos, faces, garment_mask, first, knees)
    tied = np.array(sorted(joins), int)
    near_d, near_i = (np.full(len(new_v), np.inf), np.zeros(len(new_v), int))
    if len(tied):
        from scipy.spatial import cKDTree

        near_d, near_i = cKDTree(to_m(g_rest[tied])).query(new_v)
    # pieces nothing holds are left out; the garment vertices on them follow the old weights instead
    held = held_pieces(new_f, len(new_v), near_d < ATTACH * EDGE_M)
    renumber = np.cumsum(held) - 1
    g_held = held[embed_t].all(axis=1)
    embed_t = np.where(g_held[:, None], renumber[embed_t], 0)
    loose = int((~held).sum())
    new_v, new_f = new_v[held], renumber[new_f[held[new_f[:, 0]]]]
    near_d, near_i = near_d[held], near_i[held]
    pick = np.nonzero(near_d < ATTACH * EDGE_M)[0]
    att_tri = np.array([faces[joins[tied[k]][0]] for k in near_i[pick]], np.int64).reshape(-1, 3)
    att_bary = np.zeros((len(pick), 3))
    att_bary[np.arange(len(pick)), [joins[tied[k]][1] for k in near_i[pick]]] = 1.0
    body_rest = to_m(pos)
    tri = body_rest[att_tri]
    anchor = (tri * att_bary[..., None]).sum(1)
    offset = np.einsum("nji,nj->ni", triangle_basis(tri), new_v[pick] - anchor) if len(pick) else np.zeros((0, 3))
    garment = dict(rest=new_v.astype(np.float32), cloth_positions=new_v.astype(np.float32),
                   cloth_velocities=np.zeros((len(new_v), 3), np.float32), triangles=new_f,
                   component_id=np.zeros(len(new_v), np.int64), cloth_vertex_ids=pick.astype(np.int64),
                   body_vertex_ids=att_tri, barycentric=att_bary.astype(np.float32), local_offset=offset.astype(np.float32))
    tube_v = np.concatenate([v for _, v, _ in tubes]) if tubes else np.zeros((0, 3))
    tube_sizes = [len(v) for _, v, _ in tubes]
    tube_arm = [names[a].endswith(("Arm", "Hand")) for a, _, _ in tubes]
    tube_owner = np.concatenate([np.full(len(v), a) for a, v, _ in tubes]) if tubes else np.zeros(0, int)
    tube_f, count = [], len(pos)
    for _, v, f in tubes:
        tube_f.append(f + count)
        count += len(v)
    ground_v, ground_f = floor_sheet(body_rest.mean(axis=0), 3.0)
    body_tris = np.concatenate(tube_f + [ground_f + count]) if tube_f else ground_f + count
    fit_idx = np.nonzero(weights[:, cloth].sum(axis=1) > 0.05)[0]
    on_garment = (g_of[fit_idx] >= 0) & g_held[np.maximum(g_of[fit_idx], 0)]
    # the cloth's underside and the hem's copies ride on the remeshed cloth where they are nearest at rest; what else
    # the cloth bones hold (under a long dress, what is left of the legs) is held where the old weights carry it
    riding = data["riding"].astype(bool) if "riding" in data.files else np.zeros(len(pos), bool)
    others = fit_idx[~on_garment & riding[fit_idx]]
    o_tri, o_bary, _ = closest_on_triangles(to_m(pos[others]), new_v, new_f)
    o_tri = new_f[o_tri]
    o_anchor = (new_v[o_tri] * o_bary[..., None]).sum(1)
    o_offset = np.einsum("nji,nj->ni", triangle_basis(new_v[o_tri]), to_m(pos[others]) - o_anchor)
    w = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    body_w = old_weights / np.maximum(old_weights.sum(axis=1, keepdims=True), 1e-12)
    rides = np.isin(fit_idx, others)
    # with no legs under the cloth, the feet it covers at rest must stay under it
    feet = np.zeros(0, int)
    if not legs_under(pos, garment_mask, riding, old_weights, names, knees):
        from scipy.spatial import cKDTree

        below = np.nonzero((w[:, cloth].sum(axis=1) < 0.05) & ~garment_mask & (pos[:, 1] < knees))[0]
        if len(below):  # those within 5 cm of it at rest
            feet = below[cKDTree(new_v).query(to_m(pos[below]))[0] < 0.05]
    o_share = w[others][:, cloth].sum(axis=1, keepdims=True)  # how far the clothes stage gave each to the cloth bones
    prepared = time.time() - started

    results, report = {}, []
    for i in range(int(data["clips"]) if len(pick) else 0):
        clip_started = time.time()
        world, looped = data[f"world_{i}"], bool(data[f"looped_{i}"])
        frames = len(world)
        moved = world @ np.linalg.inv(rest_world)[None]
        order = timeline(frames, looped)

        def body_at(f, arms):
            if f < 0:
                tubes_now = tube_v.copy()
            else:
                # the body as it was bound before the clothes stage: the cloth is attached where the mesh joins it,
                # and the clothes stage gave some of the body there to the cloth bones, which would carry the
                # attachments with the springs' swing and pull them apart (7 times on the pirate, squatting)
                blend = np.einsum("vb,bij->vij", body_w, moved[f])
                mesh = np.einsum("vij,vj->vi", blend[:, :3, :3], pos) + blend[:, :3, 3]
                tubes_now = np.einsum("vij,vj->vi", moved[f][tube_owner][:, :3, :3], tube_v) + moved[f][tube_owner][:, :3, 3]
                if tubes:
                    tubes_now = np.concatenate(narrowed(np.split(tubes_now, np.cumsum(tube_sizes)[:-1]), tube_arm, floor,
                                                        ARM_ROOM / scale))
            if not arms:  # out of the way, far below the floor
                tubes_now[np.repeat(tube_arm, tube_sizes)] -= [0.0, 100.0 / scale, 0.0]
            return np.concatenate([body_rest if f < 0 else to_m(mesh), to_m(tubes_now), ground_v])

        # with the arms first; cloth caught between a hand and a leg can tear, and then without them
        for arms in (True, False) if any(tube_arm) else (False,):
            clip_bodies = {f: body_at(f, arms) for f in np.unique(order)}
            still, start = clip_bodies[-1], clip_bodies[int(order[STILL + RAMP])]
            bodies = [still] * STILL + [still + (start - still) * (k + 1) / RAMP for k in range(RAMP)]
            bodies += [clip_bodies[int(f)] for f in order[STILL + RAMP:]]
            try:
                rollout, rows = simulate(work / f"clip_{i}", garment, np.stack(bodies), body_tris, fps)
            except Exception as error:  # noqa: BLE001 - one clip failing leaves the others
                failed = {"clip": i, "failed": f"{type(error).__name__}: {error}"}
                continue
            stretch = max(r["edge_p99"] for r in rows)
            failed = {"clip": i, "failed": f"the cloth tore: edges stretched {stretch:.1f} times",
                      "stretch_p99": round(stretch, 2)}
            if stretch <= TORN:
                failed = None
                break
        if failed:
            report.append(failed)
            continue
        steps = list(rollout["saved_steps"])
        states = np.stack([rollout["positions"][steps.index(f * SUBSTEPS)] for f in range(len(order))]).astype(np.float64)
        seam = np.zeros(1)
        if looped:
            start, seam = loop_start(states, frames - 1)
            kept = looped_frames(states, start, frames - 1)
        else:
            kept = states[STILL + RAMP:]
        targets = (kept[:, embed_t] * embed_b[None, ..., None]).sum(2) / scale + [0.0, floor, 0.0]
        ride = carried_by(kept, o_tri, o_bary, o_offset) / scale + [0.0, floor, 0.0]
        fitted, errors, carried, feet_out = np.zeros((frames, len(cloth), 4, 4)), [], [], 0.0
        for t in range(frames):
            full = np.zeros_like(pos)
            held = np.einsum("vb,bij->vij", old_weights[fit_idx], moved[t])
            full[fit_idx] = np.einsum("vij,vj->vi", held[:, :3, :3], pos[fit_idx]) + held[:, :3, 3]
            full[others] = (1 - o_share) * full[others] + o_share * ride[t]
            full[fit_idx[on_garment]] = targets[t][g_of[fit_idx[on_garment]]]
            m = fit_bones(pos, w, moved[t], cloth, fit_idx, full)
            blend = np.einsum("vb,bij->vij", w[fit_idx], m)
            skinned = np.einsum("vij,vj->vi", blend[:, :3, :3], pos[fit_idx]) + blend[:, :3, 3]
            gap = np.linalg.norm(skinned - full[fit_idx], axis=1)
            if len(feet):  # how far the feet are from the cloth as it will be seen
                from scipy.spatial import cKDTree

                blend = np.einsum("vb,bij->vij", w[feet], moved[t])
                at = np.einsum("vij,vj->vi", blend[:, :3, :3], pos[feet]) + blend[:, :3, 3]
                feet_out = max(feet_out, float(cKDTree(skinned[on_garment]).query(at)[0].max()) * scale)
            errors.append(gap[on_garment])
            carried.append(gap[rides])
            fitted[t] = m[cloth] @ rest_world[cloth]
        if looped:
            fitted[-1] = fitted[0]
        if feet_out > FEET_OUT:
            report.append({"clip": i, "failed": f"the feet came {feet_out * 100:.0f} cm out from under the cloth, with no legs "
                           "modelled under it", "stretch_p99": round(stretch, 2), "feet_out_mm": round(feet_out * 1000)})
            continue
        results[f"cloth_world_{i}"] = fitted
        e = np.concatenate(errors) * scale * 1000
        report.append({"clip": i, "arms": arms, "stretch_p99": round(stretch, 2),
                       "loop_seam_mm": [round(float(seam.mean()) * 1000, 1), round(float(seam.max()) * 1000, 1)],
                       "fit_mean_mm": round(float(e.mean()), 1), "fit_p95_mm": round(float(np.percentile(e, 95)), 1),
                       "feet_out_mm": round(feet_out * 1000) if len(feet) else None,
                       "carried_fit_mean_mm": round(float(np.concatenate(carried).mean() * scale * 1000), 1) if len(others) else 0.0,
                       "deepest_mm": round(max(r.get("body_max_depth_mm", 0.0) for r in rows), 1),
                       "seconds": round(time.time() - clip_started, 1)})
    if not len(pick):
        report = [{"clip": i, "failed": "nothing holds the cloth up"} for i in range(int(data["clips"]))]
    metrics = {"garment_vertices": int(len(new_v)), "garment_triangles": int(len(new_f)), "attached": int(len(pick)),
               "loose_vertices": loose, "tubes": len(tubes),
               "off_the_remesh_mm": round(float(off[g_held].max(initial=0.0)) * 1000, 1),
               "prepared_seconds": round(prepared, 1), "clips": report}
    np.savez(dest, metrics=json.dumps(metrics), **results)


if __name__ == "__main__":
    main()
