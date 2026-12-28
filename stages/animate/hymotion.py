"""Writes motion clips with HY-Motion 1.0, Tencent's text-to-motion model. Started by run.py in a process of its own, so
that the graphics memory is free again when it ends.

    hymotion.py <request.json>

The request lists the clips (description, frames, seed), the guidance, and the folder to write to. Each clip comes out as
an .npz file with, for the 22 joints of the body, all in float32:

    rot6d        [frames, 22, 6]   each joint's turn against the joint above it: the first two columns of its matrix, row by row
    keypoints3d  [frames, 22, 3]   each joint's position in metres; the lowest point of the skin touches height 0

The network, the smoothing, the body and the words around a description are Tencent's, under the Tencent HY-Motion
Community Licence. They are not part of Anazurie: they are read from vendor/, where setup puts them. What is here is the
way through them, after the sampler node of ComfyUI-HyMotion (https://github.com/Aero-Ex/ComfyUI-HyMotion, MIT): the same
noise for a seed, and the same solver. That solver picks its own steps, so the number of steps in the settings changes nothing.

A description is read by two networks. Qwen3 8B is read from the disk one layer at a time, so little of it is on the card
at once. CLIP's reader is written after transformers (Apache-2.0, Copyright 2021 The OpenAI Team Authors and The HuggingFace
Team, all rights reserved; the text of the licence is in stages/native/flux2.LICENSE).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import picturelib  # noqa: E402
from native import flux2, packed, words  # noqa: E402

PACK = HERE / "vendor" / "comfy_nodes" / "ComfyUI-HyMotion"
MODELS = HERE / "vendor" / "comfy_models"
NETWORK = MODELS / "hymotion" / "HY-Motion-1.0" / "latest.ckpt"
CLIP = MODELS / "text_encoders" / "clip-vit-large-patch14.safetensors"
QWEN = MODELS / "text_encoders" / "Qwen3-8B_fp8.safetensors"
CLIP_WORDS = PACK / "models_configs" / "clip-vit-large-patch14" / "tokenizer.json"

SHAPE = {"input_dim": 201, "feat_dim": 1280, "num_layers": 27, "num_heads": 20, "mlp_ratio": 4.0, "ctxt_input_dim": 4096,
         "vtxt_input_dim": 768, "mask_mode": "narrowband", "apply_rope_to_single_branch": False, "time_factor": 1000.0}
WINDOW = 360  # frames the network always works on; a shorter clip is the first of them
JOINTS = 22
CLOSE = 1e-4  # how exact each step of the solver must be
LONGEST = 128  # tokens of a description
READ_LAYERS, READ, INNER, FILL = 36, 4096, 12288, 151643
READING = 0.15  # of the work


# --- CLIP's reader ---------------------------------------------------------------------------------------------------


class ClipAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(width, width) for _ in range(4))

    def forward(self, x):
        q, k, v = (part(x).unflatten(-1, (self.heads, -1)).transpose(1, 2) for part in (self.q_proj, self.k_proj, self.v_proj))
        return self.out_proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).flatten(2))


class ClipLayer(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.layer_norm1, self.layer_norm2, self.self_attn = nn.LayerNorm(width), nn.LayerNorm(width), ClipAttention(width, heads)
        self.mlp = nn.Module()
        self.mlp.fc1, self.mlp.fc2 = nn.Linear(width, width * 4), nn.Linear(width * 4, width)

    def forward(self, x):
        x = x + self.self_attn(self.layer_norm1(x))
        inner = self.mlp.fc1(self.layer_norm2(x))
        return x + self.mlp.fc2(inner * torch.sigmoid(1.702 * inner))


class Clip(nn.Module):
    def __init__(self, known: int = 49408, width: int = 768, heads: int = 12, layers: int = 12, longest: int = 77):
        super().__init__()
        self.embeddings, self.encoder = nn.Module(), nn.Module()
        self.embeddings.token_embedding, self.embeddings.position_embedding = nn.Embedding(known, width), nn.Embedding(longest, width)
        self.encoder.layers = nn.ModuleList(ClipLayer(width, heads) for _ in range(layers))
        self.final_layer_norm = nn.LayerNorm(width)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """What it makes of a whole text, taken at the mark for its end, which has the highest number of all."""
        x = self.embeddings.token_embedding(tokens) + self.embeddings.position_embedding.weight[:tokens.shape[1]]
        for layer in self.encoder.layers:
            x = layer(x)
        return self.final_layer_norm(x)[:, tokens[0].argmax()]


# --- Reading the descriptions ----------------------------------------------------------------------------------------


def asked(cut, system: str, text: str) -> tuple[list[int], int, int]:
    """The tokens of a description with Tencent's words before it, filled up to one length; where the description begins,
    and how many of the tokens are text."""
    before = cut.encode(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n").ids
    length = len(before) + LONGEST
    tokens = cut.encode(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n").ids[:length]
    return tokens + [FILL] * (length - len(tokens)), len(before), len(tokens)


def read_long(texts: list[str], system: str, device: str, report) -> dict[str, tuple[torch.Tensor, int]]:
    """Qwen's thoughts on each description, one for each token [1, 128, 4096], and how many of them are text."""
    cut = words.qwen3()
    rows = {text: asked(cut, system, text) for text in texts}
    file = packed.File("animate", QWEN, device, torch.float32)
    thoughts = {text: file.rows("model.embed_tokens", tokens)[None].to(device) for text, (tokens, _, _) in rows.items()}
    like = next(iter(thoughts.values()))
    length = like.shape[1]
    places = flux2.reader_places(torch.arange(length, device=device)[:, None], 1e6, like)
    masks = {}
    for text, (_, _, real) in rows.items():
        masks[text] = torch.ones(length, length, dtype=torch.bool, device=device).tril()
        masks[text][:, real:] = False
    for i in range(READ_LAYERS):
        report(i / READ_LAYERS)
        layer = file.part(lambda: flux2.ReaderLayer(READ, INNER), f"model.layers.{i}.")
        thoughts = {text: layer(x, *places, masks[text]) for text, x in thoughts.items()}
        del layer  # before the next is read
    norm = file.part(lambda: nn.RMSNorm(READ, eps=1e-6), "model.norm.")
    return {text: (norm(x)[:, rows[text][1]:], rows[text][2] - rows[text][1]) for text, x in thoughts.items()}


def read_short(texts: list[str], device: str) -> dict[str, torch.Tensor]:
    """CLIP's one thought on each description [1, 1, 768]."""
    from tokenizers import Tokenizer

    cut = Tokenizer.from_file(str(CLIP_WORDS))
    cut.enable_truncation(77)
    clip = packed.File("animate", CLIP, device, torch.float32).part(Clip, "text_model.")
    return {text: clip(torch.tensor([cut.encode(text).ids], device=device))[:, None] for text in texts}


# --- From noise to motion --------------------------------------------------------------------------------------------


class Motion:
    """The network that writes the motion, and what its file says beside it."""

    def __init__(self, path: Path, device: str, shape: dict = SHAPE):
        from hymotion.network.hymotion_mmdit import HunyuanMotionMMDiT
        from hymotion.network.positional_encoding import RotaryEmbedding

        try:
            told = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["model_state_dict"]
            with torch.device("meta"):
                self.network = HunyuanMotionMMDiT(**shape)
            inside = {name.removeprefix("motion_transformer."): value.to(device) for name, value in told.items() if name.startswith("motion_transformer.")}
            self.network.load_state_dict(inside, assign=True)
            self.mean, self.spread = told["mean"].to(device), told["std"].to(device)
            self.nothing = told["null_vtxt_feat"].to(device), told["null_ctxt_input"].to(device)
        except torch.cuda.OutOfMemoryError:
            raise
        except (KeyError, RuntimeError, OSError) as error:
            raise SystemExit(f"animate: {path} is not the file this model needs: {str(error)[:200]}") from None
        self.network.eval().requires_grad_(False)
        # How far each frame turns is no part of the file. It was worked out without numbers above; all layers share it.
        turns = None
        for part in self.network.modules():
            if isinstance(part, RotaryEmbedding):
                turns = turns or tuple(t.to(device) for t in RotaryEmbedding(part.num_feats, part.max_seq_len, use_real=True).freqs_cis)
                part.freqs_cis = turns

    def __call__(self, short: torch.Tensor, long: torch.Tensor, real: int, frames: int, seed: int, guidance: float, report) -> torch.Tensor:
        """A clip in the network's own numbers [1, frames, 201]: where the pelvis is, 22 turns of 6, and positions, which are not used."""
        from torchdiffeq import odeint

        device = long.device
        dice = torch.Generator(device).manual_seed(seed)
        noise = torch.randn((1, WINDOW, len(self.mean)), generator=dice, device=device)
        guided = guidance > 1.0
        if guided:  # the network is also asked for a motion without a description, and pushed away from it
            short = torch.cat([self.nothing[0], short])
            long = torch.cat([self.nothing[1].expand_as(long), long])
        seen = torch.arange(WINDOW, device=device).expand(len(short), -1) < frames
        text = torch.arange(long.shape[1], device=device).expand(len(short), -1) < real

        def way(t: torch.Tensor, now: torch.Tensor) -> torch.Tensor:
            report(min(float(t), 1.0))  # the last step may reach past the end
            made = self.network(x=now.expand(len(short), -1, -1), timesteps=t.expand(len(short)), vtxt_input=short, ctxt_input=long,
                                x_mask_temporal=seen, ctxt_mask_temporal=text)
            return made[:1] + guidance * (made[1:] - made[:1]) if guided else made

        made = odeint(way, noise, torch.tensor([0.0, 1.0], device=device), method="dopri5", rtol=CLOSE, atol=CLOSE)[-1][:, :frames]
        return made * torch.where(self.spread < 1e-3, 0.0, self.spread) + self.mean


def posed(made: torch.Tensor, body) -> dict[str, np.ndarray]:
    """The motion smoothed, moved to begin at the middle, and set on the ground by the lowest point of the skin."""
    from hymotion.pipeline.motion_diffusion import MotionGeneration

    turns = MotionGeneration.smooth_with_slerp(made[..., 3:3 + JOINTS * 6].unflatten(-1, (JOINTS, 6)), sigma=1.0)
    path = MotionGeneration.smooth_with_savgol(made[..., :3], window_length=11, polyorder=5)
    shown = body.forward_batch({"rot6d": turns, "trans": path - path[:, :1]}, chunk_size=64)
    places = shown["keypoints3d"][0, :, :JOINTS]
    places[..., 1] -= shown["vertices"][..., 1].min()
    return {"rot6d": turns[0].cpu().numpy(), "keypoints3d": places.cpu().numpy()}


def say(done: float) -> None:
    print(json.dumps({"done": round(done, 4)}), flush=True)


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text())
    out, clips = Path(request["out"]), request["clips"]
    # Its package has the name of this file, which is no trouble as long as this file is a program and not imported.
    sys.path.insert(0, str(PACK))
    from hymotion.network.text_encoders.model_constants import PROMPT_TEMPLATE_ENCODE_HUMAN_MOTION
    from hymotion.pipeline.body_model import WoodenMesh

    say(0)
    picturelib.start("animate", "cuda")
    with picturelib.plainly("animate"):
        texts = list(dict.fromkeys(clip["prompt"] for clip in clips))
        long = read_long(texts, PROMPT_TEMPLATE_ENCODE_HUMAN_MOTION, "cuda", lambda share: say(READING * share))
        short = read_short(texts, "cuda")
        packed.free()
        motion, body = Motion(NETWORK, "cuda"), WoodenMesh().to("cuda")
        for i, clip in enumerate(clips):
            made = motion(short[clip["prompt"]], *long[clip["prompt"]], clip["frames"], clip["seed"], request["guidance"],
                          lambda share, i=i: say(READING + (1 - READING) * (i + share) / len(clips)))
            np.savez(out / f"clip{i:02d}.npz", **posed(made, body))
        say(1)
    print(json.dumps({"peak_mib": round(torch.cuda.max_memory_reserved() / 2**20)}), flush=True)


if __name__ == "__main__":
    main()
