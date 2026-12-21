"""HairDeck's hair cards and spring chains for the hair found on a model.

The hair's surface, as 10,000 points with normals in HairDeck's head frame, is encoded by Dora-VAE 1.1; HairDeck's
point-cloud model draws several sets of cards for it; each card is cut where it leaves the hair (bangs over a face
that has none); the set closest to the hair, both ways, is kept; HairDeck's chain model draws spring chains for it.
HairDeck's own code (stages/hair/vendor/HairDeck, Apache-2.0) does the model work; this file only calls it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

POINTS = 10_000  # HairDeck's condition: points on the hair
SLOTS = 192  # most cards in one hairstyle
CHAIN_SLOTS = 48  # most chains
STEPS, CFG = 50, 2.0  # sampling, as HairDeck released it


def surface_points(pos: np.ndarray, faces: np.ndarray, which: np.ndarray, count: int,
                   rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points spread over the chosen triangles by area: places, unit normals (by the triangles' winding) and the
    triangle of each."""
    tri = pos[faces[which]]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    pick = rng.choice(len(tri), count, p=area / area.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[pick]
    xyz = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    return xyz, cross[pick] / np.maximum(area[pick, None], 1e-12), which[pick]


def resample(seq: np.ndarray, rows: int) -> np.ndarray:
    """A card with `rows` control points spread evenly along its length (fewer vertices); unchanged if it has fewer."""
    if len(seq) <= rows:
        return seq
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seq[:, :3], axis=0), axis=1))]
    if d[-1] <= 0:
        return seq[:rows]
    t = np.linspace(0, d[-1], rows)
    return np.stack([np.interp(t, d, seq[:, k]) for k in range(seq.shape[1])], 1)


def trim(cards: list, on_hair, covers=None) -> tuple[list, int, int]:
    """Cards cut where they leave the hair: from the root, the rows whose nearest surface is hair and none of whose four
    corners covers something it must not (the face); two rows off in a row end the card. A card left with fewer than 3
    rows is dropped. on_hair(points) and covers(points) -> bool per point."""
    kept, dropped, trimmed = [], 0, 0
    for seq, shape in cards:
        on = on_hair(seq[:, :3])
        if covers is not None:
            corners, _ = card_mesh(seq, shape)
            if len(corners) == 4 * len(seq):
                on &= ~covers(corners).reshape(len(seq), 4).any(axis=1)
        off = np.nonzero(~on[1:] & ~np.r_[on[2:], False])[0]
        end = len(seq) if len(off) == 0 else int(off[0]) + 1
        if end < 3:
            dropped += 1
            continue
        trimmed += end < len(seq)
        kept.append((seq[:end], shape))
    return kept, dropped, trimmed


class HairDeck:
    """HairDeck's point-cloud card model, its card decoder, the chain model and the Dora-VAE 1.1 encoder, on one
    device."""

    def __init__(self, vendor: Path, device: str = "cuda") -> None:
        os.environ["HAIRDECK_ROOT"] = str(vendor / "root")
        import sys

        sys.path.insert(0, str(vendor / "HairDeck"))
        import torch
        from hairdeck import paths
        from hairdeck.cards.tokens import LatentDecoder
        from hairdeck.cards.vae import load_vae
        from hairdeck.encoders.dora import build_dora
        from hairdeck.models.pc_dit import load_pc_dit
        from hairdeck.spring.chaindit import chain_stats, load_chain_dit, make_tok

        self.torch, self.device = torch, device
        self.dora = build_dora(device=device)
        self.model, self.tok, args = load_pc_dit(paths.resolve("ckpt/pointcloud_model/model.safetensors"), device)
        self.decoder = LatentDecoder(paths.ckpt(args.vae), device)
        self.chain_model, chain_args, self.chain_dim = load_chain_dit(paths.ckpt("chain_model", "model.safetensors"), device)
        self.chain_tok = make_tok(chain_args["vae"], device)
        self.chain_vae = load_vae(paths.ckpt(chain_args["vae"]), device)
        self.chain_stats = chain_stats()

    def condition(self, xyz: np.ndarray, normals: np.ndarray):
        """Dora-VAE 1.1 tokens of a hair surface in HairDeck's frame, as HairDeck made its condition: positions doubled,
        fp32 with TF32 off, the same points in both branches, kept as float16."""
        from hairdeck.encoders.dora import encode_dora

        torch = self.torch
        x = np.concatenate([xyz * 2.0, normals], 1).astype(np.float32)
        flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            return encode_dora(self.dora, torch.from_numpy(x)[None].to(self.device), 512, "copy").half()
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags

    def cards(self, cond, samples: int, seed: int) -> list[list[tuple[np.ndarray, int]]]:
        """`samples` hairstyles for one condition: each a list of (rows [n, 8], shape 0 square / 1 triangle)."""
        from hairdeck.cards.tokens import tokens_to_cards
        from hairdeck.sampling.flow import fm_sample

        torch = self.torch
        g = torch.Generator(device=self.device).manual_seed(seed)
        c = cond.expand(samples, -1, -1).contiguous()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            x = fm_sample(self.model, self.model.encode_cond(c), SLOTS, self.tok.dim, STEPS, CFG, 1.0, g, "euler")
        return [[(np.asarray(seq, np.float64), int(shape)) for seq, shape in hair if len(seq) >= 3]
                for hair in tokens_to_cards(self.tok, x, self.decoder)]

    def chains(self, cards: list[tuple[np.ndarray, int]], seed: int) -> list[dict]:
        """Spring chains for cards in HairDeck's head frame: dicts with joints [n, 3] and stiffness 0-1."""
        from hairdeck.cards.codec import sign_root_normals
        from hairdeck.cards.vae import pad_seqs
        from hairdeck.sampling.flow import fm_sample
        from hairdeck.spring.chaindit import NCARD, decode

        torch = self.torch
        cards = cards[:NCARD]
        if not cards:
            return []
        n, vae = NCARD, self.chain_vae
        root = np.zeros((1, n, 1, 3), np.float32)
        normal = np.zeros((1, n, 3), np.float32)
        shape = np.zeros((1, n), np.int64)
        latent = np.zeros((1, n, vae.zdim), np.float32)
        mask = np.zeros((1, n), bool)
        rows, lengths = pad_seqs([seq for seq, _ in cards], vae.L)
        latent[0, :len(cards)] = vae.encode_padded(rows, lengths)
        roots = np.stack([seq[0, :3] for seq, _ in cards])
        root[0, :len(cards), 0] = roots
        normal[0, :len(cards)] = sign_root_normals(np.stack([seq[0, 5:8] for seq, _ in cards]), roots)[0]
        shape[0, :len(cards)] = [s for _, s in cards]
        mask[0, :len(cards)] = True
        t = lambda a: torch.from_numpy(a).to(self.device)  # noqa: E731
        tokens = self.chain_tok.encode(t(root), t(normal), None, t(shape), t(mask), t(latent))
        g = torch.Generator(device=self.device).manual_seed(seed)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            x = fm_sample(self.chain_model, self.chain_model.encode_cond(tokens), CHAIN_SLOTS, self.chain_dim, STEPS, CFG, 1.0, g, "euler")
        return [{"joints": np.asarray(c["joints"], np.float64), "stiffness": float(c["stiffness"])}
                for c in decode(x[0].float().cpu().numpy(), self.chain_stats)]


def card_mesh(seq: np.ndarray, shape: int) -> tuple[np.ndarray, np.ndarray]:
    """HairDeck's mesh of one card: four vertices to a row (a thin flat tube), and its triangles."""
    from hairdeck.cards.mesh import card_mesh_vf

    return card_mesh_vf(seq, shape)


def closeness(cards: list, hair: np.ndarray, scale: float) -> tuple[float, float, float]:
    """How well cards match the hair surface, in face widths: mean distance from the cards to the hair, from the hair to
    the cards, and their sum (lower is better)."""
    if not cards:
        return np.inf, np.inf, np.inf
    v = np.concatenate([card_mesh(seq, shape)[0] for seq, shape in cards])
    to_hair = float(cKDTree(hair).query(v)[0].mean() / scale)
    to_cards = float(cKDTree(v).query(hair)[0].mean() / scale)
    return to_hair + to_cards, to_hair, to_cards
