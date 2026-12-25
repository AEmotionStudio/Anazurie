"""Watches videos and says how a skeleton would move to do the same, with MoCapAnything V2. Started by video.py in a
process of its own, in the cut-out stage's Python environment, so that the graphics memory is free again when it ends.

    video_motion.py <request.json>

The request names the skeleton (.npz: `parents`, parents ahead of their children and the root first; `offset`, each
joint from its parent at rest, the farthest joint being 1 away from the root along some axis; `front`, a picture of the
model at rest from the front; `still`, pictures of it from all round), a few plain words for every joint ("leg left 01"),
the videos and the folder to write to.
Each video comes out as an .npz file, and so does what the model makes of `still` (`still.npz`), with

    position  [frames, joints, 3]  each joint's place, in the picture's directions, seen from the root
    six       [frames, joints, 6]  its rotation against its parent, as the first two rows of the matrix
    times     [frames]             when each frame was, in seconds
    seen, cut [frames]             whether anything was found in the frame, and whether it runs out of the picture

Everything outside the subject is taken away with BEN3 first. MoCapAnything's own programs, which need Blender and
another background remover, are not used; only its network is.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"  # everything is on disk already; a job never downloads

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE = HERE / "vendor" / "mocapanything"
WEIGHTS = HERE / "vendor" / "mocapanything_models"
CUTOUT = HERE.parent / "cutout"

JOINTS = 150  # the network's room for joints
SIDE = 224  # pixels of the picture it sees
FASTEST = 36.0  # frames a second: of a faster video every second, third... frame is watched
LONGEST = 30.0  # seconds of a video that are used
WINDOW, SHARED = 240, 40  # frames watched at once, and how many of them two windows have in common
LARGEST = 1280  # pixels: a larger frame is made smaller first
CUTTING = 640  # pixels the cut-out is made at: three times as fast as BEN3's own 1024, and 97 to 98 % the same
BATCH = 4  # frames cut out at once
SPECK = 0.25  # of the subject: a piece larger than this beside it is somebody else
SELF, PARENT, CHILD, SIBLING, NOTHING, END = range(6)  # what one joint can be to another; END is SELF at the end of a limb
EDGE = 0.05  # of the subject's own width or height along an edge of the picture: it is cut off there


def say(share: float) -> None:
    print(json.dumps({"done": round(share, 3)}), flush=True)


# -- the video --------------------------------------------------------------------------------------------


def frames_of(path: Path):
    """The frames that are watched, one at a time: the picture (RGB), its time in seconds and how far along it is."""
    video = cv2.VideoCapture(str(path))
    rate = video.get(cv2.CAP_PROP_FPS)
    rate = rate if 1.0 <= rate <= 1000.0 else 30.0
    count = max(video.get(cv2.CAP_PROP_FRAME_COUNT), 1.0)
    every, n = max(1, int(np.ceil(rate / FASTEST))), 0
    while n / rate <= LONGEST and video.grab():
        if n % every == 0:
            ok, frame = video.retrieve()
            if not ok:
                break
            large = LARGEST / max(frame.shape[:2])
            if large < 1.0:
                frame = cv2.resize(frame, None, fx=large, fy=large, interpolation=cv2.INTER_AREA)
            yield frame[:, :, ::-1].copy(), n / rate, min(n / min(count, LONGEST * rate), 1.0)
        n += 1
    video.release()


def subject(alpha: np.ndarray, before: np.ndarray | None) -> np.ndarray | None:
    """The alpha with only the subject left: the largest piece, or the one that was the subject in the frame before,
    and the small pieces close to it (a foot behind a pole). None when there is nothing."""
    solid = (alpha > 127).astype(np.uint8)
    count, piece, facts, _ = cv2.connectedComponentsWithStats(solid)
    if count < 2 or facts[1:, 4].max() < 0.0005 * solid.size:
        return None
    main = 1 + int(np.argmax(facts[1:, 4]))
    if before is not None:
        shared = np.bincount(piece[before > 127], minlength=count)[1:]
        if shared.max(initial=0) > 0:
            main = 1 + int(np.argmax(shared))
    x, y, w, h, area = facts[main]
    room = 0.1 * max(w, h)
    keep = np.zeros(count, bool)
    for i in range(1, count):
        a, b, c, d, size = facts[i]
        near = a < x + w + room and a + c > x - room and b < y + h + room and b + d > y - room
        keep[i] = i == main or (near and 0.0005 * area < size < SPECK * area)
    around = cv2.dilate(keep[piece].astype(np.uint8), np.ones((5, 5), np.uint8))  # with its soft edge
    return np.where(around > 0, alpha, 0).astype(np.uint8)


def framed(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """The subject on white in the middle of a square, as the network was taught: a tenth of its size free all round,
    then the middle 224 of 256 pixels."""
    rows, columns = np.flatnonzero((alpha > 8).any(axis=1)), np.flatnonzero((alpha > 8).any(axis=0))
    y, x, h, w = rows[0], columns[0], rows[-1] - rows[0] + 1, columns[-1] - columns[0] + 1
    part = alpha[y:y + h, x:x + w, None] / 255.0
    part = rgb[y:y + h, x:x + w] * part + 255.0 * (1.0 - part)
    side = int(max(w, h) * 0.1)
    left, top = (side, int(side + (w - h) / 2)) if w > h else (int(side + (h - w) / 2), side)
    whole = np.full((h + 2 * top, w + 2 * left, 3), 255, np.uint8)
    whole[top:top + h, left:left + w] = part.astype(np.uint8)
    image = Image.fromarray(whole)
    scale = 256 / min(image.size)
    image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BICUBIC)
    left, top = (image.width - SIDE) // 2, (image.height - SIDE) // 2
    return np.asarray(image.crop((left, top, left + SIDE, top + SIDE)))


def masks(cutter, frames: list[np.ndarray]) -> np.ndarray:
    """BEN3's alpha for each of these frames, which are all of one size."""
    small = np.stack([cv2.resize(f, (CUTTING, CUTTING), interpolation=cv2.INTER_AREA) for f in frames])
    with torch.inference_mode():
        alpha = cutter.forward(torch.from_numpy(small).permute(0, 3, 1, 2).float() / 255.0).float()
        alpha = torch.nn.functional.interpolate(alpha.reshape(len(frames), 1, *alpha.shape[-2:]), size=frames[0].shape[:2], mode="bilinear")
    return (alpha[:, 0].clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()


def cut_off(alpha: np.ndarray) -> bool:
    solid = alpha > 127
    wide, high = solid.any(axis=0).sum(), solid.any(axis=1).sum()
    return bool(max(solid[:2].any(axis=0).sum() / wide, solid[-2:].any(axis=0).sum() / wide,
                    solid[:, :2].any(axis=1).sum() / high, solid[:, -2:].any(axis=1).sum() / high) > EDGE)


def watched(path: Path, cutter, told) -> dict:
    """The subject in every frame, framed for the network."""
    views, times, seen, cut, before, samples = [], [], [], [], None, []
    batch: list = []

    def work() -> None:
        nonlocal before
        for (rgb, when, _), mask in zip(batch, masks(cutter, [f[0] for f in batch])):
            alpha = subject(mask, before)
            seen.append(alpha is not None)
            times.append(when)
            cut.append(alpha is not None and cut_off(alpha))
            views.append(framed(rgb, alpha) if alpha is not None else views[-1] if views else np.full((SIDE, SIDE, 3), 255, np.uint8))
            before = alpha if alpha is not None else before
        batch.clear()

    for item in frames_of(path):
        batch.append(item)
        if len(batch) == BATCH:
            told(item[2])
            work()
    if batch:
        work()
    return {"views": np.array(views), "times": np.array(times), "seen": np.array(seen), "cut": np.array(cut)}


# -- the network ------------------------------------------------------------------------------------------


def related(parents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the network is told of the skeleton: what every joint is to every other, and how many bones lie between
    them, at most five. The numbers are the ones it was taught with."""
    count = len(parents)
    kin, apart = np.full((count, count), NOTHING), np.zeros((count, count), int)
    for i in range(count):
        for j in range(count):
            if i == j:
                kin[i, j] = SELF if (parents == i).any() else END
            elif parents[j] == i:
                kin[i, j] = CHILD
            elif parents[i] == j:
                kin[i, j] = PARENT
            elif parents[i] == parents[j]:
                kin[i, j] = SIBLING
            if j > i:  # a parent comes before its children
                apart[i, j] = apart[j, i] = apart[i, parents[j]] + 1
    return kin, np.minimum(apart, 5)


def words_read(words: list[str]) -> np.ndarray:
    from transformers import AutoTokenizer, T5EncoderModel

    folder = WEIGHTS / "t5-base"
    reader = T5EncoderModel.from_pretrained(folder).eval()
    given = AutoTokenizer.from_pretrained(folder)(words, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = reader(**given).last_hidden_state
    share = given["attention_mask"].unsqueeze(-1)
    return ((out * share).sum(1) / share.sum(1)).numpy()


class Eyes:
    """DINOv2, which turns pictures into the numbers the network works from."""

    def __init__(self, device: str) -> None:
        from transformers import Dinov2Model

        self.device = device
        self.model = Dinov2Model.from_pretrained(WEIGHTS / "dinov2-large", dtype=torch.float16).to(device).eval()

    @torch.no_grad()
    def see(self, views: np.ndarray) -> torch.Tensor:
        out = []
        for part in np.array_split(views, max(1, int(np.ceil(len(views) / 32)))):
            x = torch.from_numpy(part).to(self.device).permute(0, 3, 1, 2).float() / 255.0
            x = (x - x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            out.append(self.model(x.half()).last_hidden_state.float().cpu())
        return torch.cat(out)


def load(device: str):
    import yaml

    sys.path.insert(0, str(CODE))
    from models.v2.video2pose2rot.model import Video2Pose2RotModel

    config = yaml.safe_load((CODE / "demo" / "configs" / "demo_wild.yaml").read_text())["model"]
    net = Video2Pose2RotModel(**config["params"])
    given = torch.load(WEIGHTS / "video2pos2rot_epoch60.pt", map_location="cpu", weights_only=True)
    given = next((given[k] for k in ("model_state", "model", "model_state_dict", "state_dict") if k in given), given)
    net.load_state_dict({k.removeprefix("module."): v for k, v in given.items()})
    return net.float().to(device).eval(), config["attention_kwargs"]


class Mover:
    def __init__(self, skeleton, words: list[str], front: torch.Tensor, device: str) -> None:
        self.net, self.attention = load(device)
        self.device = device
        parents, offset = skeleton["parents"].astype(np.int64), skeleton["offset"].astype(np.float32)
        self.count = count = len(parents)
        kin, apart = related(parents)
        place, above = np.zeros((count, 3), np.float32), np.zeros((JOINTS, JOINTS), bool)
        for j, p in enumerate(parents):
            above[j, j] = True
            if p >= 0:
                place[j] = place[p] + offset[j]
                above[j] |= above[p]

        def room(x: np.ndarray, fill=0) -> torch.Tensor:
            out = np.full((JOINTS, *x.shape[1:]), fill, x.dtype)
            out[:count] = x
            return torch.from_numpy(out)

        def both(x: np.ndarray, fill: int) -> torch.Tensor:
            out = np.full((JOINTS, JOINTS), fill, np.int64)
            out[:count, :count] = x
            return torch.from_numpy(out)

        unturned = np.tile(np.array([1, 0, 0, 0, 1, 0], np.float32), (count, 1))
        root = np.arange(count) == 0
        self.known = {
            "ref_position": room(place), "joint_mask": torch.from_numpy(np.arange(JOINTS) < count), "ancestor_mask": torch.from_numpy(above),
            "J_valid": torch.tensor(count, dtype=torch.int32), "global_scale": torch.tensor(1.0),
            "graph_hop": both(apart, 5), "graph_edge": both(kin, 4), "joint_t5embed": room(words_read(words).astype(np.float32)),
            "static_rot_joint_mask": room(np.zeros(count, bool), False), "static_pos_joint_mask": room(root, False),
            "memory_pose": room(place)[None], "memory_rot6d": room(unturned)[None], "ref_rot6d_a": room(unturned),
            "parent_a": room(parents, -1), "offset_a": room(offset), "ref_image_embed": front,
        }

    @torch.no_grad()
    def move(self, seen: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Places and rotations for one stretch of frames."""
        batch = {k: v[None].to(self.device) for k, v in self.known.items()}
        batch["image_embed"] = seen[None].to(self.device)
        # The network takes the number of frames from these; what is in them is not used.
        batch["position"] = torch.zeros(1, len(seen), JOINTS, 3, device=self.device)
        batch["rot6d_a"] = torch.zeros(1, len(seen), JOINTS, 6, device=self.device)
        batch["species"] = ["model"]
        out = self.net(batch, attention_kwargs={**self.attention, "seq_len": len(seen)})
        return tuple(out[k][0, :, :self.count].float().cpu().numpy() for k in ("pred_position", "pred_rot6d"))

    def follow(self, seen: torch.Tensor, told=lambda share: None) -> tuple[np.ndarray, np.ndarray]:
        """The same for any number of frames, in windows that run into each other."""
        total = len(seen)
        places, sixes, share = np.zeros((total, self.count, 3)), np.zeros((total, self.count, 6)), np.zeros(total)
        for first, last in windows(total):
            got = self.move(seen[first:last])
            weight = np.full(last - first, float(SHARED))  # less towards an end that another window takes over from
            if first:
                weight = np.minimum(weight, np.arange(1, last - first + 1))
            if last < total:
                weight = np.minimum(weight, np.arange(last - first, 0, -1))
            places[first:last] += got[0] * weight[:, None, None]
            sixes[first:last] += got[1] * weight[:, None, None]
            share[first:last] += weight
            told(last / total)
        return places / share[:, None, None], sixes / share[:, None, None]


def windows(total: int) -> list[tuple[int, int]]:
    """Stretches of at most WINDOW frames, of about the same length, two neighbours sharing at least SHARED."""
    if total <= WINDOW:
        return [(0, total)]
    count = int(np.ceil((total - SHARED) / (WINDOW - SHARED)))
    return [(int(first), int(first) + WINDOW) for first in np.linspace(0, total - WINDOW, count).round()]


def main() -> None:
    started, took = time.monotonic(), {}

    def lap(name: str) -> None:
        took[name] = round(time.monotonic() - started - sum(took.values()), 1)

    request = json.loads(Path(sys.argv[1]).read_text())
    out, device = Path(request["out"]), "cuda"
    skeleton = np.load(request["skeleton"])
    sys.path.insert(0, str(CUTOUT))
    from run import load_ben3

    cutter, films, count = load_ben3(device), [], len(request["videos"])
    for i, path in enumerate(request["videos"]):
        films.append(watched(Path(path), cutter, lambda share, i=i: say(0.7 * (i + share) / count)))
    lap("cut out")
    del cutter
    torch.cuda.empty_cache()
    eyes = Eyes(device)
    still = eyes.see(np.stack([framed(p[..., :3], p[..., 3]) for p in skeleton["still"]]))
    front = eyes.see(framed(skeleton["front"][..., :3], skeleton["front"][..., 3])[None])[0]
    seen = [eyes.see(film["views"]) if len(film["views"]) else None for film in films]
    lap("see")
    del eyes
    torch.cuda.empty_cache()
    say(0.8)
    mover = Mover(skeleton, request["words"], front, device)
    held = [mover.move(one[None].expand(request["held"], -1, -1)) for one in still]
    np.savez(out / "still.npz", position=np.stack([p.mean(axis=0) for p, _ in held]), six=np.stack([s.mean(axis=0) for _, s in held]))
    say(0.9)
    for i, (film, one) in enumerate(zip(films, seen)):
        if one is None:
            np.savez(out / f"video{i:02d}.npz", times=np.zeros(0))
            continue
        places, sixes = mover.follow(one, lambda share, i=i: say(0.9 + 0.1 * (i + share) / count))
        np.savez_compressed(out / f"video{i:02d}.npz", position=places.astype(np.float32), six=sixes.astype(np.float32),
                            **{k: film[k] for k in ("times", "seen", "cut")}, views=film["views"][:: max(1, len(film["views"]) // 6)][:6])
    lap("move")
    print(json.dumps({"seconds": took, "frames": [len(film["views"]) for film in films],
                      "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}), flush=True)


if __name__ == "__main__":
    main()
