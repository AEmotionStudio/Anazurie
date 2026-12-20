"""Writes motion clips for any skeleton with UniMate, a text-to-motion model that learnt from animals, monsters and
people alike. Started by creature.py in a process of its own, so that the graphics memory is free again when it ends.

    unimate_motion.py <request.json>

The request names a skeleton file (.npz: the joints at rest, parents ahead of their children with the root first, and
each joint's parent), a label for every joint ("Left Wing", "Tail"), the clips (description, seed, windows, whether to
close a loop, and whether the movement is one that repeats, such as a walk), the steps, the guidance and the folder to
write to. Each clip comes out as an .npz file with, for every joint of that skeleton:

    turn      [frames, joints, 3, 3]  how far the joint has turned in the world since the rest pose
    at        [frames, joints, 3]     where it is, in the skeleton's own units
    loops     whether the last frame is the first one again

UniMate writes windows of two seconds. Longer clips and loops are put together here: a window can be made to begin with
the last frames of the one before it, and the last window also to end with the first frames of the clip. The clip then
repeats without a jump, whatever it shows. A motion that does not come back to where it began (falling over) is left as
one window that plays once.

Only the network itself is UniMate's code. The preparing, the sampling and the decoding are done here, which leaves out
the libraries its own programs need.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import types
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"  # everything is on disk already; a job never downloads

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE = HERE / "vendor" / "unimate"
WEIGHTS = HERE / "vendor" / "unimate_models"
# The general model learnt from people, animals and objects; the other from animals only, 70 kinds with a few snakes
# among them. Measured on two snakes: with the general model the body only sways, with the other it winds.
MODELS = {"general": ("unimate_uniml3d_f60_v3", "checkpoint_step_150000.pt"),
          "animals": ("unimate_truebones_f60_v2", "checkpoint_step_80000.pt")}

WINDOW = 60  # frames the model writes at once, at 30 a second
TAKES = 4  # of the first window, for a walk and other movements that repeat
OVERLAP = 10  # frames that two windows share
EASED = 8  # frames on each side of a join over which a jump is spread
ACROSS = 2.0  # the model's size for every skeleton: the longest way from one joint to another along the bones
COMES_BACK = 0.6  # of its own reach: a motion that ends nearer than this to how it began is made into a loop
CALM = 0.05  # of a model that is ACROSS in size: a motion that gets no further than this is measured against this instead
CONSTANT = 1e-6  # channels that vary less than this are always the same in the training data
UNTURNED = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])


# -- the way UniMate writes a motion down -----------------------------------------------------------
#
# Twelve numbers for each joint and frame: its place seen from the root, a rotation, its speed. The rotation is the one
# of the joint ABOVE it, against that joint's own parent. The root keeps its height, which way the body faces (the turn
# that brings it back to +Z) and its speed over the ground.


def to_matrix(six: np.ndarray) -> np.ndarray:
    """The rotation whose first two columns these six numbers stand for."""
    a, b = six[..., :3], six[..., 3:]
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
    b = b - (a * b).sum(-1, keepdims=True) * a
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-9)
    return np.stack([a, b, np.cross(a, b)], axis=-1)


def to_six(matrix: np.ndarray) -> np.ndarray:
    return np.concatenate([matrix[..., 0], matrix[..., 1]], axis=-1)


def faced(motion: np.ndarray, parents: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The same motion [frames, joints, 12] in a world turned by ``q``."""
    out = motion.copy()
    out[:, 0, 3:9] = to_six(to_matrix(motion[:, 0, 3:9]) @ q.T)
    under = np.flatnonzero(parents == 0)
    out[:, under, 3:9] = to_six(q @ to_matrix(motion[:, under, 3:9]))
    return out


def decoded(motion: np.ndarray, parents: np.ndarray, rest: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each joint's turn in the world and its place, from the rotations."""
    frames, count = motion.shape[:2]
    own = np.tile(np.eye(3), (frames, count, 1, 1))
    written = to_matrix(motion[:, 1:, 3:9])
    for k in np.unique(parents[1:]):  # every child has a copy of its parent's rotation: take their middle
        u, _, vt = np.linalg.svd(written[:, parents[1:] == k].sum(axis=1))
        u[..., -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
        own[:, k] = u @ vt
    speed = np.zeros((frames, 3))
    speed[1:, [0, 2]] = motion[:-1, 0][:, [9, 11]]
    root = np.cumsum(np.einsum("tba,tb->ta", to_matrix(motion[:, 0, 3:9]), speed), axis=0)
    root[:, 1] = motion[:, 0, 1]
    turn, at = own.copy(), np.empty((frames, count, 3))
    at[:, 0] = root
    for k in range(1, count):
        p = parents[k]
        turn[:, k] = turn[:, p] @ own[:, k]
        at[:, k] = at[:, p] + turn[:, p] @ (rest[k] - rest[p])
    return turn, at


def eased(turn: np.ndarray, at: np.ndarray, parents: np.ndarray, rest: np.ndarray, joins: list[int], loops: bool) -> tuple[np.ndarray, np.ndarray]:
    """The motion without the small jump where one window ends and the next begins. ``joins``: the last frame of each
    window but the last, and of a loop. What a joint does there beyond its usual step is spread over the frames on both sides. In a
    loop the last frame is the first one again, and the frames go round."""
    from scipy.spatial.transform import Rotation

    frames, count = turn.shape[:2]
    own = turn.copy()
    own[:, 1:] = np.swapaxes(turn[:, parents[1:]], -1, -2) @ turn[:, 1:]
    root = at[:, 0].copy()
    travel = np.zeros(3)
    if loops:  # without the travel and without the last frame it is a ring
        travel = root[-1] - root[0]
        frames -= 1
        own, root = own[:frames], root[:frames] - np.arange(frames)[:, None] / frames * travel
    share = 0.25 * (1.0 + np.cos(np.pi * np.arange(EASED) / EASED))  # half on each side, less and less further away

    def step(a: int, b: int) -> np.ndarray:
        """Each joint's turn from one frame to another, in its own frame."""
        return Rotation.from_matrix(np.swapaxes(own[a], -1, -2) @ own[b]).as_rotvec()

    for last in joins:
        before, a, b, after = (last + i for i in (-1, 0, 1, 2))
        if loops:
            before, a, b, after = (i % frames for i in (before, a, b, after))
        elif before < 0 or after >= frames:
            continue
        jump = step(a, b) - (step(before, a) + step(b, after)) / 2
        moved = root[b] - root[a] - (root[a] - root[before] + root[after] - root[b]) / 2
        for i, part in enumerate(share):
            for k, sign in ((a - i, 1.0), (b + i, -1.0)):
                if loops or 0 <= k < frames:
                    k %= frames
                    own[k] = own[k] @ Rotation.from_rotvec(sign * part * jump).as_matrix()
                    root[k] += sign * part * moved
    if loops:
        own = np.concatenate([own, own[:1]])
        root = np.concatenate([root + np.arange(frames)[:, None] / frames * travel, root[:1] + travel])
    turn, at = own.copy(), np.empty_like(at)
    at[:, 0] = root
    for k in range(1, count):
        p = parents[k]
        turn[:, k] = turn[:, p] @ own[:, k]
        at[:, k] = at[:, p] + turn[:, p] @ (rest[k] - rest[p])
    return turn, at


def across(parents: np.ndarray, rest: np.ndarray) -> float:
    """The longest way from one joint to another along the bones."""
    far = np.zeros((len(parents), len(parents)))
    for k in range(1, len(parents)):
        p = parents[k]
        far[k, :k] = far[:k, k] = far[p, :k] + np.linalg.norm(rest[k] - rest[p])
    return float(far.max())


# -- the model ------------------------------------------------------------------------------------------


def load(device: str, which: str = "general"):
    """The network with its averaged weights, and the numbers its training data was scaled by."""
    sys.path.insert(0, str(CODE))
    # Parts that are imported but not used by this model, and a logger that wants a library of its own.
    unused = types.ModuleType("torch_geometric.nn")
    unused.GCNConv = None
    sys.modules["torch_geometric"], sys.modules["torch_geometric.nn"] = types.ModuleType("torch_geometric"), unused
    logger = types.ModuleType("unimate.utils.logger")
    logger.get_logger = lambda *_, **__: logging.getLogger("unimate")
    sys.modules["unimate.utils.logger"] = logger
    from unimate.models.denoiser import UniMateGraphAdaLN

    folder, checkpoint = WEIGHTS / MODELS[which][0], MODELS[which][1]
    config = json.loads((folder / "config.json").read_text())
    data, model = config["dataset"], config["model"]
    if (model["attention"], model["text_cond"], data["max_motion_length"]) != ("graph", "adaln", WINDOW):
        raise SystemExit("animate: this is not the UniMate model this stage was written for")
    net = UniMateGraphAdaLN(
        text_dim=768, **{k: data[k] for k in ("feature_len", "max_motion_length", "max_joints", "max_depth")},
        **{k: model[k] for k in (
            "latent_dim", "ff_size", "num_layers", "num_heads", "dropout", "use_spectral_rope", "max_freqs", "use_signnet",
            "cond_mode", "cond_mask_prob", "use_joint_name_emb", "use_graph_emb", "use_depth_emb", "concat_parent_features",
            "num_tpos_queries", "inject_tpos_to_adaln", "use_graph_attn_bias", "share_graph_attn_bias")})
    saved = torch.load(folder / "checkpoints" / checkpoint, map_location="cpu", weights_only=True, mmap=True)
    net.load_state_dict(saved["model_state_dict"])
    averaged = saved["ema_state_dict"]["shadow_params"]
    for mine, theirs in zip((p for p in net.parameters() if p.requires_grad), averaged, strict=True):
        mine.data.copy_(theirs)
    scale = next(iter(np.load(folder / "dataset_stats.npy", allow_pickle=True).item().values()))
    return net.to(device).eval(), scale, data["max_joints"]


@torch.no_grad()
def read(texts: list[str], device: str) -> dict[str, np.ndarray]:
    """What the text model makes of each description and label: the mean over its words."""
    from transformers import AutoTokenizer, T5EncoderModel

    folder = WEIGHTS / "flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = T5EncoderModel.from_pretrained(folder, dtype=torch.float32).to(device).eval()
    out = {}
    for text in dict.fromkeys(texts):
        out[text] = model(**tokenizer(text, return_tensors="pt").to(device)).last_hidden_state[0].mean(0).cpu().numpy()
    return out


class Writer:
    """Writes windows of motion for one skeleton."""

    def __init__(self, parents: np.ndarray, rest: np.ndarray, labels: list[str], device: str, which: str = "general") -> None:
        self.parents, self.device, self.which = parents, device, which
        self.size = ACROSS / across(parents, rest)
        # The model expects the root over the origin and the lowest joint on the ground.
        self.origin = np.array([rest[0, 0], rest[:, 1].min(), rest[0, 2]])
        self.rest = (rest - self.origin) * self.size
        self.words = {label: None for label in labels}
        self.labels = labels

    def ready(self, prompts: list[str]) -> None:
        words = read([*prompts, *self.labels], self.device)
        torch.cuda.empty_cache()
        self.net, scale, self.places = load(self.device, self.which)
        if len(self.parents) > self.places:
            raise SystemExit(f"animate: the skeleton has more than {self.places} joints")
        from data_process.utils.topology import (compute_edge_indexs, compute_edge_relations_and_distances,
                                                 compute_joint_depths, compute_laplacian_eigenvectors)
        from unimate.dataset.mixture.collate import mixture_batch_collate

        count = len(self.parents)
        self.mean = np.stack([scale["mean_root"], *[scale["mean_local"]] * (count - 1)])
        self.std = np.stack([scale["std_root"], *[scale["std_local"]] * (count - 1)])
        still = np.concatenate([self.rest, np.tile(UNTURNED, (count, 1)), np.zeros((count, 3))], axis=1)
        still = (still - self.mean) / self.std
        relations, steps = compute_edge_relations_and_distances(self.parents, max_path_len=5)
        one = {
            "motion": np.zeros((WINDOW, count, 12)), "motion_length": WINDOW, "start_idx": 0, "max_joints": self.places,
            "parents": self.parents, "edge_indexs": compute_edge_indexs(self.parents), "mean": self.mean, "std": self.std,
            "tpos_first_frame": still, "tpos_first_frame_parents": still[np.maximum(self.parents, 0)],
            "offsets": np.where(self.parents[:, None] >= 0, self.rest - self.rest[self.parents], self.rest),
            "joint_relations": relations, "joint_graph_dist": steps, "joint_depths": compute_joint_depths(self.parents),
            "spectral_feats": compute_laplacian_eigenvectors(self.parents, max_freqs=8)[0],
            "joint_names_emb": np.stack([words[label] for label in self.labels]),
        }
        _, about = mixture_batch_collate([{**one, "caption_emb": words[p], "caption_tokens": words[p][None]} for p in prompts])
        self.about = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in about.items()}

    def normal(self, motion: np.ndarray) -> np.ndarray:
        return np.where(self.std < CONSTANT, 0.0, (motion - self.mean) / self.std)

    @torch.no_grad()
    def windows(self, which: list[int], noise: list[torch.Tensor], steps: int, guidance: float,
                given: list[tuple[np.ndarray, np.ndarray]] | None = None) -> list[np.ndarray]:
        """One window [frames, joints, 12] for each of the clips ``which``. ``given``: for each, the frames that are
        settled already (all of WINDOW, the others ignored) and which ones those are."""
        count = len(self.parents)
        about = {k: v[which] if torch.is_tensor(v) else [v[i] for i in which] for k, v in self.about.items()}
        noise = torch.stack(noise).to(self.device)
        x, known, fixed = noise, None, None
        if given:
            known, fixed = torch.zeros_like(noise), torch.zeros((len(which), 1, 1, WINDOW), dtype=torch.bool, device=self.device)
            for i, (frames, settled) in enumerate(given):
                known[i, :count] = torch.from_numpy(self.normal(frames).transpose(1, 2, 0)).to(noise)
                fixed[i, :, :, torch.from_numpy(settled).to(self.device)] = True
            x = torch.where(fixed, noise, x)
        for step in range(steps):
            now = torch.full((len(which),), step / steps, device=self.device)
            free = self.net(x, now, about, force_mask=True)
            x = x + (free + guidance * (self.net(x, now, about) - free)) / steps
            if given:
                then = (step + 1) / steps
                x = torch.where(fixed, (1 - then) * noise + then * known, x)
        out = x[:, :count].double().cpu().numpy().transpose(0, 3, 1, 2)
        return [motion * self.std + self.mean for motion in out]


def comes_back(motion: np.ndarray) -> float:
    """How far the end of a window is from its beginning, as a share of the furthest it gets from it. Standing still
    ends close to its beginning, however little it moves on the way."""
    places = motion[:, :, :3]
    away = np.linalg.norm(places[:, None] - places[None, :OVERLAP], axis=-1).mean(axis=2).min(axis=1)
    return float(away[WINDOW // 2:].min() / max(away.max(), CALM))


def keeps_moving(motion: np.ndarray) -> float:
    """How much the body moves in the calmest third of a window: little when it only starts to walk halfway."""
    speed = np.linalg.norm(np.diff(motion[:, :, :3], axis=0), axis=-1).mean(axis=1)
    return min(float(part.mean()) for part in np.array_split(speed, 3))


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text())
    out, clips = Path(request["out"]), request["clips"]
    steps, guidance = request["steps"], request["guidance"]
    print(json.dumps({"done": 0}), flush=True)
    skeleton = np.load(request["skeleton"])
    parents = skeleton["parents"].astype(np.int64)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    writer = Writer(parents, skeleton["rest"].astype(np.float64), request["labels"], device, request["model"])
    writer.ready([clip["prompt"] for clip in clips])
    draws = [torch.Generator().manual_seed(clip["seed"]) for clip in clips]

    def noise(which: list[int]) -> list[torch.Tensor]:
        return [torch.randn((writer.places, 12, WINDOW), generator=draws[i]) for i in which]

    rounds = max(clip["windows"] for clip in clips)
    chains = writer.windows(list(range(len(clips))), noise(list(range(len(clips)))), steps, guidance)
    # A walk is wanted steady and from the first moment, and some takes only start walking, or stop. So the movements
    # that repeat get a few more takes, and the one that moves most steadily wins among those that come back.
    again = [i for i, clip in enumerate(clips) if clip["loop"] and clip["windows"] > 1 and clip["repeats"]]
    for _ in range(TAKES - 1 if again else 0):
        for i, take in zip(again, writer.windows(again, noise(again), steps, guidance)):
            if (comes_back(take) < COMES_BACK, keeps_moving(take)) > (comes_back(chains[i]) < COMES_BACK, keeps_moving(chains[i])):
                chains[i] = take
    back = [comes_back(chain) for chain in chains]
    looped = [clip["loop"] and clip["windows"] > 1 and share < COMES_BACK for clip, share in zip(clips, back)]
    print(json.dumps({"done": 1 / rounds}), flush=True)
    for n in range(1, rounds):
        which = [i for i, clip in enumerate(clips) if n < clip["windows"] and back[i] < COMES_BACK]
        if not which:
            break
        given, turns = [], []
        for i in which:
            chain, closing = chains[i], looped[i] and n == clips[i]["windows"] - 1
            q = to_matrix(chain[-OVERLAP, 0, 3:9])  # a window always begins facing forward
            frames, settled = np.zeros((WINDOW, *chain.shape[1:])), np.zeros(WINDOW, dtype=bool)
            frames[..., 3:9] = UNTURNED
            frames[:OVERLAP], settled[:OVERLAP] = faced(chain[-OVERLAP:], parents, q), True
            if closing:
                frames[-OVERLAP:], settled[-OVERLAP:] = faced(chain[:OVERLAP], parents, q), True
            given.append((frames, settled))
            turns.append(q)
        for i, q, window in zip(which, turns, writer.windows(which, noise(which), steps, guidance, given)):
            chains[i] = np.concatenate([chains[i], faced(window, parents, q.T)[OVERLAP:]])
        print(json.dumps({"done": (n + 1) / rounds}), flush=True)

    for i, chain in enumerate(chains):
        if looped[i]:  # the last frames are the first ones again: keep just one of them
            chain = chain[:len(chain) - OVERLAP + 1]
        turn, at = decoded(chain, parents, writer.rest)
        joins = list(range(WINDOW - 1, len(chain) - 2, WINDOW - OVERLAP)) + ([len(chain) - 2] if looped[i] else [])
        turn, at = eased(turn, at, parents, writer.rest, joins, looped[i])
        np.savez(out / f"clip{i:02d}.npz", turn=turn, at=at / writer.size + writer.origin, loops=looped[i], back=back[i])
    print(json.dumps({"peak_mib": round(torch.cuda.max_memory_reserved() / 2**20) if device == "cuda" else 0}), flush=True)


if __name__ == "__main__":
    main()
