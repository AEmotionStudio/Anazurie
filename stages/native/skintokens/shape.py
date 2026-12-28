"""The mesh as SkinTokens needs it: points on its surface, normals, distances to the bones; and what is put right in the weights."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def dfs_order(parents):
    sons = defaultdict(list)
    stack = []
    for i, p in enumerate(parents):
        if p == -1:
            stack.append(i)
        else:
            sons[p].append(i)
    order = []
    while stack:
        u = stack.pop()
        order.append(u)
        stack.extend(reversed(sons[u]))
    return order


def trim_skeleton(parents, has_skin):
    """Without the joints that have no skin, unless they carry a branch. Returns the kept ones, each after its parent, and their parents."""
    n = len(parents)
    order = dfs_order(parents)
    if has_skin.any():
        sons = defaultdict(list)
        for u in order:
            if parents[u] != -1:
                sons[parents[u]].append(u)
        sub = [False] * n
        for u in reversed(order):
            sub[u] = bool(has_skin[u]) or any(sub[v] for v in sons[u])
        good = {u: [v for v in sons[u] if sub[v]] for u in range(n)}
        keep = [False] * n
        for u in order:
            p = parents[u]
            if has_skin[u] or len(good[u]) >= 2:
                keep[u] = True
            elif len(good[u]) == 1 and p != -1:
                keep[u] = len(good[p]) >= 2 or (len(good[p]) == 1 and good[p][0] != u)
    else:
        keep = [True] * n
    kept = [u for u in order if keep[u]]
    position = {u: i for i, u in enumerate(kept)}
    new_parents = []
    for u in kept:
        p = parents[u]
        while p != -1 and p not in position:
            p = parents[p]
        new_parents.append(-1 if p == -1 else position[p])
    if new_parents.count(-1) > 1:
        raise ValueError("SkinTokens needs a skeleton whose bones all hang on one")
    return kept, new_parents


def face_normals(vertices, faces):
    """Unit face normals, zero for faces without a surface."""
    cross = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    norm = np.sqrt((cross * cross).sum(axis=1))
    valid = norm > 1e-13
    out = np.zeros_like(cross)
    out[valid] = cross[valid] / norm[valid, None]
    return out


def sample_points(vertices, faces, face_normals, rng, count=54000):
    """Points spread evenly over the surface, with the normals of their faces."""
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    weight_cum = np.cumsum(np.sqrt((np.cross(b - a, c - a) ** 2).sum(axis=1)))
    face_index = np.searchsorted(weight_cum, rng.random(count) * weight_cum[-1])
    lengths = rng.random((count, 2, 1))
    lengths[lengths.sum(axis=1).reshape(-1) > 1.0] -= 1.0
    lengths = np.abs(lengths)
    vectors = np.stack([b - a, c - a], axis=1)[face_index]
    return (vectors * lengths).sum(axis=1) + a[face_index], face_normals[face_index]


def farthest_points(points, count):
    """Points as far from each other as can be, from the first one on: [n, 3] -> indices [count]."""
    selected = torch.empty(count, dtype=torch.long, device=points.device)
    distance = torch.full((points.shape[0],), float("inf"), device=points.device)
    farthest = torch.zeros((), dtype=torch.long, device=points.device)
    for i in range(count):
        selected[i] = farthest
        distance = torch.minimum(distance, ((points - points[farthest]) ** 2).sum(dim=-1))
        farthest = torch.argmax(distance)
    return selected


def vertex_normals(vertices, faces, face_normals):
    """Vertex normals, each face weighted by its angle there, as trimesh has them; zero for vertices without faces."""
    tri = vertices[faces]

    def unit(a):
        n = np.sqrt((a * a).sum(axis=1))
        return a / np.where(n > 1e-13, n, 1.0)[:, None]

    u, v, w = unit(tri[:, 1] - tri[:, 0]), unit(tri[:, 2] - tri[:, 0]), unit(tri[:, 2] - tri[:, 1])
    angles = np.zeros((len(faces), 3))
    angles[:, 0] = np.arccos(np.clip((u * v).sum(axis=1), -1, 1))
    angles[:, 1] = np.arccos(np.clip((-u * w).sum(axis=1), -1, 1))
    angles[:, 2] = np.pi - angles[:, 0] - angles[:, 1]
    angles[(angles < 1e-8).any(axis=1)] = 0.0
    ok = (face_normals * face_normals).sum(axis=1) > 0.5
    f, fn, fa = faces[ok], face_normals[ok], angles[ok]
    if not fa.all():
        weight = np.bincount(f.ravel(), weights=fa.ravel(), minlength=len(vertices))
        fa = np.where(weight[f] > 0.0, fa, 1.0)
    contrib = (fa[:, :, None] * fn[:, None, :]).reshape(-1, 3)
    return unit(np.stack([np.bincount(f.ravel(), weights=contrib[:, c], minlength=len(vertices)) for c in range(3)], axis=1))


def bone_directions(joints, parents):
    """Bone tail directions: towards the child that continues the chain (the one most in line with the parent-to-head
    direction, +Z for the root). Leaves continue their parent's direction."""
    out = np.zeros_like(joints)
    children = defaultdict(list)
    for i, p in enumerate(parents):
        d = joints[i] - joints[p] if p != -1 else np.zeros(3)
        n = np.linalg.norm(d)
        out[i] = d / n if p != -1 and n >= 1e-6 else (0.0, 0.0, 1.0)
        if p != -1:
            children[p].append(i)
    incoming = out.copy()
    for i, kids in children.items():
        offsets = joints[kids] - joints[i]
        lengths = np.linalg.norm(offsets, axis=1)
        if lengths.max() >= 1e-6:
            d = offsets[lengths >= 1e-6] / lengths[lengths >= 1e-6, None]
            out[i] = d[np.argmax(d @ incoming[i])]
    return out


def bone_distances(points, joints, parents):
    """Distance [N, J] from points to each bone: head to each child head, leaves extruded away from their parent by half the mean bone length."""
    children = defaultdict(list)
    for i, p in enumerate(parents):
        if p != -1:
            children[p].append(i)
    lengths = [np.linalg.norm(joints[i] - joints[p]) for i, p in enumerate(parents) if p != -1]
    extrude = 0.5 * np.mean(lengths) if lengths else 0.05
    out = np.full((len(points), len(joints)), np.inf)
    for i, d in enumerate(bone_directions(joints, parents)):
        for tail in [joints[c] for c in children[i]] or [joints[i] + d * extrude]:
            ab = tail - joints[i]
            t = np.clip(((points - joints[i]) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
            out[:, i] = np.minimum(out[:, i], np.linalg.norm(points - joints[i] - t[:, None] * ab, axis=1))
    return out


def clean_weights(vertices, faces, weights, distance, threshold=0.01):
    """Drop a bone's weight on surface patches that do not connect back to that bone's territory (vertices within 1.5x the
    distance of their nearest bone, distance from bone_distances), e.g. thigh weight on a hand resting on the thigh.
    Patches are found on the mesh welded at seams."""
    extent = np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))
    _, weld = np.unique(np.round(vertices / (extent * 1e-6)).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    count = weld.max() + 1
    edges = weld[np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])]
    territory = distance <= 1.5 * distance.min(axis=1, keepdims=True) + 0.01 * extent
    w = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    out = weights.copy()
    for j in range(weights.shape[1]):
        region = np.zeros(count, bool)
        region[weld[w[:, j] > threshold]] = True
        seed = np.zeros(count, bool)
        seed[weld[territory[:, j]]] = True
        e = edges[region[edges[:, 0]] & region[edges[:, 1]]]
        _, label = connected_components(csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(count, count)), directed=False)
        keep = np.isin(label, np.unique(label[region & seed]))
        out[~keep[weld], j] = 0.0
    lost = out.sum(axis=1) <= 0
    out[lost] = weights[lost]
    return out


def refine_finger_joints(vertices, weights, joints, parents, step):
    """Move finger joints (below the first joint of each chain under a joint with 4+ children) to the centre of the band
    where their weight meets their parent's, at most `step` away. Joint tokens sit on a grid of that step, about a finger
    segment wide; the decoded weights mark the knuckles at full resolution."""
    w = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    top2 = np.sort(np.argsort(-w, axis=1)[:, :2], axis=1)
    children = defaultdict(list)
    for i, p in enumerate(parents):
        if p != -1:
            children[p].append(i)
    fingers, stack = [], [c for h in children if len(children[h]) >= 4 for c in children[h]]
    while stack:
        for c in children[stack.pop()]:
            fingers.append(c)
            stack.append(c)
    out = joints.copy()
    for j in fingers:
        p = parents[j]
        low = np.minimum(w[:, j], w[:, p])
        band = (top2[:, 0] == min(j, p)) & (top2[:, 1] == max(j, p)) & (low > 0.25)
        if band.sum() < 3:
            continue
        shift = (vertices[band] * low[band, None]).sum(axis=0) / low[band].sum() - joints[j]
        out[j] = joints[j] + shift * min(1.0, step / max(np.linalg.norm(shift), 1e-12))
    return out
