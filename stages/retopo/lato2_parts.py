"""LATO.2 part by part (run with the LATO.2 environment's Python, `.venv`).

    python lato2_parts.py --repo LATO2_DIR --ckpt CKPT_DIR --input mesh.glb --labels labels.npz --output out.glb
        [--vert_num 4700] [--seed 42] [--margin 0.03] [--dump F.npz]

The paper's part-wise generation (LATO.2, section 3.3), which its code does not include. LATO.2 places vertices in
a grid that spans the whole model, so a hand gets only the few cells it covers. Here every part is placed alone,
enlarged to fill the grid, with its own share of the vertices; the vertices are moved back, and the topology flow
joins all of them at once, conditioned on the whole model. Each part is placed with a margin of its neighbours
around it, so its vertices reach across the cut, and then keeps only the vertices that lie on its own surface.

labels.npz holds the input's positions, faces and one part number per face (the parts stage's split). The faces are
rebuilt from the edge logits by the ComfyUI-LATO2 runner's lato2_surface (GPL-3.0), as for whole-model LATO.2.
Progress lines start with "[lato2 progress]", like the runner's.
"""
import argparse
import importlib.util
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
RUNNERS = HERE / "vendor" / "ComfyUI-LATO2" / "runners"
CLOSE_HOLES = 3  # as the runner removes inner walls
VIEW_DIRECTIONS = 64
FEWEST = 150  # vertices a part gets at least
MOST_PER_PART = 5000  # what LATO.2 was trained to place in one model
SMALL_PART = 0.003  # parts with less of the surface than this join their nearest neighbour
# LATO.2 places more vertices than asked, the more so the fewer it is asked for (measured on one character: 150 asked
# gave 140-280 kept on the part's own surface, 1,500-3,500 asked gave about 1.07 times as many).
OVER_SMALL, OVER_LARGE = 1.6, 1.08


def progress(value, text):
    print(f"[lato2 progress] {value} {text}", flush=True)


def log(text):
    print(f"[lato2 parts] {text}", flush=True)


def solid(vertices, faces):
    """Faces that can be seen from outside (the runner's inner-wall removal)."""
    from exterior_fill import exterior_triangles
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.merge_vertices()
    mask, _ = exterior_triangles(np.asarray(mesh.vertices), np.asarray(mesh.faces), seal_bottom=True, up_axis=1,
                                 close_holes=CLOSE_HOLES, view_directions=VIEW_DIRECTIONS)
    if not mask.any():
        mask[:] = True
    return np.asarray(mesh.vertices), np.asarray(mesh.faces), mask


def join_small(labels, middle, area):
    """Parts with too little surface join the part whose faces are nearest."""
    labels = labels.copy()
    while True:
        share = np.bincount(labels, weights=area) / area.sum()
        small = [k for k in np.unique(labels) if share[k] < SMALL_PART]
        if not small or len(np.unique(labels)) == 1:
            return labels
        k = min(small, key=lambda j: share[j])
        mine = labels == k
        others = cKDTree(middle[~mine])
        _, nearest = others.query(middle[mine])
        votes = np.bincount(labels[~mine][nearest], minlength=labels.max() + 1)
        labels[mine] = int(votes.argmax())


def budgets(labels, area, total):
    """Vertices to ask for per part, in proportion to surface, between FEWEST and MOST_PER_PART, so that what LATO.2
    places comes to about total."""
    parts = np.unique(labels)
    share = np.array([area[labels == k].sum() for k in parts]) / area.sum()
    floor = np.zeros(len(parts), dtype=bool)
    for _ in range(len(parts)):
        rest = max(total - OVER_SMALL * FEWEST * floor.sum(), 0.0) / OVER_LARGE
        ask = share * rest / max(share[~floor].sum(), 1e-9)
        now = floor | (ask < FEWEST)
        if (now == floor).all():
            break
        floor = now
    counts = np.where(floor, FEWEST, np.clip(np.round(ask), FEWEST, MOST_PER_PART)).astype(int)
    return dict(zip(parts.tolist(), counts.tolist()))


def decode_logits(tvae, z, verts, mask, threshold, chunk_size=20000):
    """TopologyVAE.decode, keeping every vertex pair's logit above threshold (as the runner does)."""
    import torch
    rope = tvae.connection_rope(verts.long())
    feats = tvae.decoder(z=z, verts_mask=mask)
    for block in tvae.connection_transformer_blocks:
        feats = block(feats, mask, rope_phases=rope)
    item = feats[0][mask[0]]
    count = int(item.shape[0])
    u_idx, v_idx = torch.triu_indices(count, count, offset=1, device=z.device)
    pairs, logits = [], []
    for start in range(0, u_idx.numel(), chunk_size):
        cu, cv = u_idx[start:start + chunk_size], v_idx[start:start + chunk_size]
        got = tvae.connection_predictor(item[cu].unsqueeze(0), item[cv].unsqueeze(0)).squeeze(0).float()
        take = got > threshold
        pairs.append(torch.stack([cu[take], cv[take]], dim=-1))
        logits.append(got[take])
    return torch.cat(pairs).cpu().numpy(), torch.cat(logits).cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--dino_hub_dir', default=None)
    parser.add_argument('--input', required=True, help='the mesh, only for its name in the log; labels.npz has it')
    parser.add_argument('--labels', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--vert_num', type=int, default=4700)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--vflow_steps', type=int, default=24)
    parser.add_argument('--tflow_steps', type=int, default=50)
    parser.add_argument('--cfg', type=float, default=3.0)
    parser.add_argument('--margin', type=float, default=0.03, help='neighbouring surface placed with each part, '
                        'as a share of the whole model\'s size')
    parser.add_argument('--max_hole', type=int, default=400, help='longest hole the surface rebuild fills; the cuts '
                        'between parts can leave cracks longer than the 200 that whole-model LATO.2 needs')
    parser.add_argument('--renderer', default='auto', choices=['auto', 'nvdiffrast', 'numpy'])
    parser.add_argument('--dump', default=None)
    parser.add_argument('--keep_parts', default=None, help='also save each part\'s own vertices here (a folder)')
    args = parser.parse_args()
    for key in ('repo', 'ckpt', 'dino_hub_dir', 'input', 'labels', 'output', 'dump', 'keep_parts'):
        if getattr(args, key):
            setattr(args, key, os.path.abspath(getattr(args, key)))
    sys.path.insert(0, str(RUNNERS))

    progress(2, 'Preparing parts')
    with np.load(args.labels) as got:
        vertices, faces, labels = got['positions'].astype(np.float64), got['faces'].astype(np.int64), got['labels']
    vertices, faces, mask = solid(vertices, faces)
    faces, labels = faces[mask], labels[mask]
    log(f"removed {int((~mask).sum())} of {len(mask)} interior faces")
    lo, hi = vertices[np.unique(faces)].min(axis=0), vertices[np.unique(faces)].max(axis=0)
    center, extent = (lo + hi) / 2.0, float((hi - lo).max())
    normal = (vertices - center) / extent  # the whole model in LATO.2's frame, [-0.5, 0.5]
    middle = normal[faces].mean(axis=1)
    area = trimesh.triangles.area(normal[faces])
    labels = join_small(np.asarray(labels, dtype=np.int64), middle, area)
    want = budgets(labels, area, args.vert_num)
    log(f"{len(want)} parts, vertices each: {want}")

    import portable
    portable.install(log=lambda m: print(m, flush=True))
    sys.path.insert(0, args.repo)
    os.chdir(args.repo)
    import dataset.mesh_render as mesh_render
    import white_model_render
    white_model_render.BACKEND = args.renderer
    mesh_render.WhiteModelRenderer = white_model_render.WhiteModelRenderer
    spec = importlib.util.spec_from_file_location('lato2_e2e', os.path.join(args.repo, 'scripts', 'e2e_inference.py'))
    e2e = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e2e)
    import torch
    from lato2_surface import CANDIDATE_LOGIT, rebuild

    device = torch.device('cuda')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ckpt = lambda name: os.path.join(args.ckpt, name)  # noqa: E731
    vflow, vflow_cfg = e2e.load_latov2_model(e2e.VertexSLatFlowModel, ckpt('vflow.pt'), device)
    vvae, vvae_cfg = e2e.load_latov2_model(e2e.VertexVAE, ckpt('vvae.pt'), device)
    offset_head, _ = e2e.load_latov2_model(e2e.OffsetHead, ckpt('offset_head.pt'), device)
    dino = e2e.DinoV2Encoder(model_name=vflow_cfg['dino_version'], hub_dir=args.dino_hub_dir or ckpt('dinov2'),
                             img_res=vflow_cfg['image_resolution']).to(device).eval()
    res, min_res = vvae_cfg['resolution'], vvae_cfg['min_resolution']
    latent_dim, density_max = vflow_cfg['latent_dim'], vflow_cfg['max_vertex_num']
    sampler = e2e.VertFlowEulerCfgSampler()

    work = tempfile.mkdtemp(prefix='lato2_parts_')
    t0 = time.time()
    try:
        # Each part with a margin of the surface around it, as its own mesh file.
        parts_dir, whole_dir = os.path.join(work, 'parts'), os.path.join(work, 'whole')
        os.makedirs(parts_dir)
        os.makedirs(whole_dir)
        tree = cKDTree(middle)
        frames = {}
        for k in want:
            mine = np.flatnonzero(labels == k)
            # Every face within the margin of the part: one distance per face, so memory stays as the mesh is. (Listing
            # each part face's neighbours instead took 22 GB on a million-triangle character and stopped the machine.)
            gap, _ = cKDTree(middle[mine]).query(middle, distance_upper_bound=args.margin)
            take = np.flatnonzero(np.isfinite(gap))
            piece = trimesh.Trimesh(vertices=normal, faces=faces[take], process=False)
            piece.remove_unreferenced_vertices()
            p_lo, p_hi = piece.vertices.min(axis=0), piece.vertices.max(axis=0)
            frames[k] = ((p_lo + p_hi) / 2.0, float((p_hi - p_lo).max()))
            piece.export(os.path.join(parts_dir, f'part{k:03d}.obj'))
        whole_mesh = trimesh.Trimesh(vertices=normal, faces=faces, process=False)
        whole_mesh.remove_unreferenced_vertices()
        whole_mesh.export(os.path.join(whole_dir, 'whole.obj'))

        # V-Flow on each part in its own frame, moved back into the whole model's frame.
        data = e2e.VoxelVertexDataset(root_dir=parts_dir, resolution=res, min_resolution=min_res,
                                      need_encoder_inputs=False, render=True)
        placed, owner = [], []
        for n, file in enumerate(data.files):
            k = int(file[4:7])
            item = e2e.collate_fn([data[n]], resolution=res, min_resolution=min_res)
            if item['errors']:
                raise RuntimeError(f"part {k}: {item['errors'][0]['error'].splitlines()[0]}")
            progress(5 + int(55 * n / len(data.files)), f'Placing vertices on part {n + 1} of {len(data.files)}')
            density = torch.tensor([want[k] / density_max * 1000.0], dtype=torch.float32, device=device)
            with torch.no_grad():
                cond = dino(np.stack(item['image'])).float()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    active = item[f'active_voxels_{min_res}'].to(device)
                    noise = e2e.SparseTensor(coords=active.int(),
                                             feats=torch.randn(active.shape[0], latent_dim, device=device))
                    z = sampler.sample(model=vflow, noise=noise, cond=cond, neg_cond=torch.zeros_like(cond),
                                       steps=args.vflow_steps, cfg_strength=args.cfg, rescale_t=1.0, density=density)
                    coords, offsets = e2e.decode_vertices(vvae, offset_head, z, 0.5)
            local = coords[:, 1:].numpy().astype(np.float64) / res - 0.5 + offsets.numpy().astype(np.float64) / (res * 2.0)
            p_center, p_extent = frames[k]
            points = local * p_extent + p_center
            # Keep the vertices on this part's own surface, not on the margin.
            _, face = tree.query(points)
            keep = labels[face] == k
            log(f"part {k}: asked {want[k]}, placed {len(points)}, kept {int(keep.sum())} (size {p_extent:.3f})")
            if args.keep_parts:
                os.makedirs(args.keep_parts, exist_ok=True)
                trimesh.PointCloud(points[keep] * extent + center).export(os.path.join(args.keep_parts, f'part{k:03d}.ply'))
            placed.append(points[keep])
            owner.append(np.full(int(keep.sum()), k))
        points, owner = np.concatenate(placed), np.concatenate(owner)
        del vflow, vvae, offset_head, dino
        torch.cuda.empty_cache()

        # One vertex per grid cell, as LATO.2's own vertices are.
        cells = np.clip(np.floor((points + 0.5) * res), 0, res - 1).astype(np.int64)
        _, first = np.unique(cells, axis=0, return_index=True)
        first = np.sort(first)
        points, cells, owner = points[first], cells[first], owner[first]

        progress(62, f'Joining {len(points)} vertices')
        tflow, tflow_cfg = e2e.load_latov2_model(e2e.TopologySiTFlow, ckpt('tflow.pt'), device)
        tvae, _ = e2e.load_latov2_model(e2e.TopologyVAE, ckpt('tvae.pt'), device)
        voxel_encoder, venc_cfg = e2e.load_latov2_model(e2e.VoxelFieldConditioner, ckpt('voxel_encoder.pt'), device)
        most = int(tflow_cfg['args']['max_vertices'])
        if len(points) > most:
            raise RuntimeError(f"{len(points)} vertices, more than the {most} LATO.2 can join; ask for fewer")
        whole = e2e.VoxelVertexDataset(root_dir=whole_dir, resolution=res, min_resolution=min_res,
                                       need_encoder_inputs=False, render=False)[0]
        if 'error' in whole:
            raise RuntimeError(whole['error'].splitlines()[0])
        with torch.no_grad():
            verts, vmask, _ = e2e.pad_verts([torch.from_numpy(cells)], device)
            field = e2e.build_voxel_fields([whole[f'active_voxels_{min_res}'].long()], int(venc_cfg['resolution']), device)
            cond = voxel_encoder(field)
            z0 = torch.randn(1, verts.shape[1], int(tflow_cfg['args']['z_dim']), device=device)
            z = e2e.TopoFlowEulerSampler().sample(model=tflow, noise=z0, verts=verts, mask=vmask, cond=cond,
                                                 steps=args.tflow_steps)
            z = z.float() / float(tflow_cfg['latent_scale'])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pairs, logits = decode_logits(tvae, z, verts, vmask, CANDIDATE_LOGIT)
        del tflow, tvae, voxel_encoder
        torch.cuda.empty_cache()

        progress(85, 'Rebuilding the surface')
        t1 = time.time()
        rebuilt, info = rebuild(points, pairs, logits, source=(normal, faces), max_hole=args.max_hole)
        log(f"surface rebuilt in {time.time() - t1:.1f}s: {len(rebuilt)} faces {info}")
        if args.dump:
            np.savez_compressed(args.dump, vertices=points, owner=owner, pairs=pairs, logits=logits, faces=rebuilt,
                                source_vertices=normal, source_faces=faces, labels=labels)
        out = trimesh.Trimesh(vertices=points * extent + center, faces=rebuilt, process=False)
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        out.export(args.output)
        log(f"{Path(args.input).name}: {len(out.vertices)} vertices, {len(out.faces)} faces from {len(want)} parts "
            f"in {time.time() - t0:.1f}s -> {args.output}")
        progress(100, 'Done')
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
