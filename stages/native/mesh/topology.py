"""Which faces of a mesh hang together, and how.

Written after ComfyUI v0.48.2 (comfy_extras/mesh3d/postprocess/qem_decimate.py, GPL-3.0).
"""

from __future__ import annotations

import torch


def edge_keys(faces: torch.Tensor, count: int) -> torch.Tensor:
    """One number for each edge of each face, sorted: smaller vertex * (count + 1) + larger vertex."""
    ends = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).long()
    return (ends.amin(1) * (count + 1) + ends.amax(1)).sort().values


def components(edges: torch.Tensor, n: int) -> torch.Tensor:
    """For each of n nodes the smallest node that edges (E, 2) join it to."""
    label = torch.arange(n, dtype=torch.int32, device=edges.device)
    a, b = edges[:, 0], edges[:, 1]
    while True:
        low = torch.minimum(label[a], label[b])
        new = label.clone()
        new.scatter_reduce_(0, a, low, "amin")
        new.scatter_reduce_(0, b, low, "amin")
        new = new[new]
        if torch.equal(new, label):
            return label.long()
        label = new


def large_parts(faces: torch.Tensor, count: int, share: float) -> torch.Tensor:
    """The faces of all parts that have at least `share` of the faces of the largest one."""
    label = components(torch.cat([faces[:, :2], faces[:, 1:]]), count)
    _, part, sizes = torch.unique(label[faces[:, 0]], return_inverse=True, return_counts=True)
    return faces[sizes[part] >= max(1, int(int(sizes.max()) * share))]


def used_only(vertices: torch.Tensor, faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The mesh without vertices that no face uses."""
    used = torch.zeros(len(vertices), dtype=torch.bool, device=vertices.device)
    used[faces.reshape(-1)] = True
    return vertices[used], (used.cumsum(0) - 1)[faces]


def split_sheets(v: torch.Tensor, f: torch.Tensor, max_passes: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Takes sheets apart that touch along an edge or at a vertex. Returns the faces and, for each new vertex, the old one.

    At an edge of three or more faces, those running one way pair with those running the other way whose normals agree
    best. Where such choices clash around a vertex, the least sure of each group is turned over, up to `max_passes` times.
    A closed mesh stays closed."""
    dev = f.device
    m = f.shape[0]
    n = int(f.max()) + 1
    fv = f.reshape(-1)
    nxt = lambda c: c - c % 3 + (c + 1) % 3   # the corner after c in its face: c -> nxt(c) is the half-edge
    fe = f.roll(-1, 1).reshape(-1)
    key = torch.minimum(fv, fe) * n + torch.maximum(fv, fe)
    del fe
    order = torch.argsort(key)
    ks = key[order]
    edge_cnt = torch.unique_consecutive(ks, return_counts=True)[1]
    cnt = torch.repeat_interleave(edge_cnt, edge_cnt)
    pair = torch.nonzero(ks[1:] == ks[:-1], as_tuple=True)[0]
    pair = pair[cnt[pair] == 2]
    h1, h2 = order[pair], order[pair + 1]
    del pair

    fans = bool((cnt > 2).any())
    if fans:
        h = order[cnt > 2]
        size = edge_cnt[edge_cnt > 2]
        fan_key = ks[torch.cumsum(edge_cnt, 0) - edge_cnt][edge_cnt > 2]
        g = torch.repeat_interleave(torch.arange(size.numel(), device=dev), size)
        d = (fv[h] > fv[nxt(h)]).long()
        o = torch.argsort((g * 2 + d) * (3 * m) + h)
        h, g, d = h[o], g[o], d[o]
        per_dir = torch.bincount(g * 2 + d, minlength=2 * size.numel()).view(-1, 2)
        g_start = torch.cumsum(size, 0) - size
        rank = torch.arange(h.numel(), device=dev) - g_start[g] - d * per_dir[g, 0]
        # dot[g, i, j]: normal agreement of the i-th forward and j-th backward face
        first2 = rank < 2
        tri = v[f[h[first2] // 3]]
        fn = torch.nn.functional.normalize(torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1)
        nrm = torch.zeros((size.numel(), 2, 2, 3), dtype=v.dtype, device=dev)
        nrm[g[first2], d[first2], rank[first2]] = fn
        dot = torch.einsum("gic,gjc->gij", nrm[:, 0], nrm[:, 1])
        nf, nb = per_dir[:, 0], per_dir[:, 1]
        swap = ((dot[:, 0, 1] + dot[:, 1, 0]) > (dot[:, 0, 0] + dot[:, 1, 1])).long()
        pick_f = (dot[:, 1, 0] > dot[:, 0, 0]).long()
        pick_b = (dot[:, 0, 1] > dot[:, 0, 0]).long()
        # how sure each choice is; larger fans pair by order and gain nothing from a flip
        margin = torch.full_like(dot[:, 0, 0], float("inf"))
        margin = torch.where((nf == 2) & (nb == 2), (dot[:, 0, 1] + dot[:, 1, 0] - dot[:, 0, 0] - dot[:, 1, 1]).abs(), margin)
        margin = torch.where((nf == 2) & (nb == 1), (dot[:, 1, 0] - dot[:, 0, 0]).abs(), margin)
        margin = torch.where((nf == 1) & (nb == 2), (dot[:, 0, 1] - dot[:, 0, 0]).abs(), margin)
        hf, gf, rf = h[d == 0], g[d == 0], rank[d == 0]
    del key, order, ks, edge_cnt, cnt

    def join(flip):
        a1, a2 = h1, h2
        if fans:
            sw, pf, pb = swap ^ flip, pick_f ^ flip, pick_b ^ flip
            partner = torch.where(rf < nb[gf], rf, -1)  # larger fans pair by order
            partner = torch.where((nf[gf] == 2) & (nb[gf] == 2), rf ^ sw[gf], partner)
            partner = torch.where((nf[gf] == 2) & (nb[gf] == 1), torch.where(rf == pf[gf], 0, -1), partner)
            partner = torch.where((nf[gf] == 1) & (nb[gf] == 2), pb[gf], partner)
            ok = partner >= 0
            a1 = torch.cat([a1, hf[ok]])
            a2 = torch.cat([a2, h[g_start[gf[ok]] + nf[gf[ok]] + partner[ok]]])
        same_dir = fv[a1] == fv[a2]
        a = torch.cat([a1, nxt(a1)])
        b = torch.cat([torch.where(same_dir, a2, nxt(a2)), torch.where(same_dir, nxt(a2), a2)])
        return components(torch.stack([a, b], 1), 3 * m)

    flip = 0
    for _ in range(max_passes):
        label = join(flip)
        if not fans:
            break
        # fan edges still shared after the split: corners only merge within one vertex, so a label pair can repeat
        # only among the half-edges of one edge, and the fans' own half-edges suffice
        lk = torch.minimum(label[h], label[nxt(h)]) * (3 * m) + torch.maximum(label[h], label[nxt(h)])
        _, inv, c = torch.unique(lk, return_inverse=True, return_counts=True)
        stuck = torch.zeros(size.numel(), dtype=torch.bool, device=dev)
        stuck[g[c[inv] > 2]] = True
        stuck &= torch.isfinite(margin)
        if not bool(stuck.any()):
            break
        # flipping all of them keeps a ring of conflicting fans inconsistent: flip the least sure one per group
        idx = stuck.nonzero().squeeze(1)
        va, vb = fan_key[idx] // n, fan_key[idx] % n
        grp = components(torch.stack([va, vb], 1), n)[va]
        least = torch.full((n,), float("inf"), dtype=margin.dtype, device=dev).scatter_reduce(0, grp, margin[idx], "amin")
        flip = flip ^ torch.zeros_like(fan_key).index_fill(0, idx[margin[idx] == least[grp]], 1)
    # labels are the smallest corner of their component, so the roots in order are the new vertices
    root = label == torch.arange(3 * m, device=dev)
    return (root.cumsum(0) - 1)[label].view(m, 3), fv[root]
