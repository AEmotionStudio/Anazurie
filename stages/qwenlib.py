"""Qwen-Image 2.1, run by Anazurie itself: draws a picture from words, or redraws one or more as the words ask.

The networks are in stages/native/qwen.py. The way from noise to picture is the one of ComfyUI (GPL-3.0) and its template for
the quick version of this model ("Turbo"): the same noise for a seed, and the same eight steps.
The reader is larger than the network that draws. Only one of its layers is on the card at a time. It sees the pictures as
well, with eyes of its own; the network that draws gets them from the VAE.
"""

from __future__ import annotations

from pathlib import Path

import picturelib
from modelfiles import find_model_path, need_path
from picturelib import Report

SOURCE = "Qwen-Image 2.1"
FILES = {"clip": ("text_encoders", "qwen3vl_8b_int8_convrot.safetensors"), "vae": ("vae", "qwen_image_2.1_vae_bf16.safetensors")}
TURBO = ("diffusion_models", "qwen_image_2.1_turbo_int8_convrot.safetensors")
# The model as it was before it was made quick, and the LoRA that makes it so.
BASE = {"unet": ("diffusion_models", "qwen_image_2.1_int8_convrot.safetensors"),
        "lora": ("loras", "qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors")}
TASK = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"  # read, but not passed on
ASKED = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
SHOWN = "<image{}><|vision_start|><|image_pad|><|vision_end|>"  # stands before the words, for each picture
SPOT, TURN = "<|image_pad|>", "<|im_start|>"
# How much noise is left before each step, and 0 at the end.
SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]


def files(stage_name: str) -> dict[str, Path]:
    found = {key: need_path(stage_name, kind, name, SOURCE) for key, (kind, name) in FILES.items()}
    turbo = find_model_path(*TURBO)
    if turbo:
        return {**found, "unet": turbo}
    return {**found, **{key: need_path(stage_name, kind, name, SOURCE) for key, (kind, name) in BASE.items()}}


def needs(size: int, text: str = "") -> int:
    """MiB of the card. With its memory capped, a picture of 1024 was drawn within 8150, and one of 2048 within 9900; PyTorch
    itself comes on top. What is kept of the words takes half a MiB for each token, up to 1000 for a long text in Hindi. What is
    kept of pictures to redraw goes to the memory of the computer when the card is full: 9 GB for a turnaround sheet."""
    from native import words

    return round(7900 + 600 * (size / 1024) ** 2 + 0.5 * len(words.qwen3().encode(text).ids))


class Qwen:
    """Reads all the texts at once, then draws after any of them. With pictures to redraw (``after``), each is seen with about
    ``size`` x ``size`` pixels, and what is drawn has the shape of the first."""

    def __init__(self, stage_name: str, texts: list[str], where: dict[str, Path], report: Report = lambda *_: None, device: str = "cuda",
                 after: list = (), size: int = 1024):
        import torch

        from native import flux2, packed, qwen, words

        self.stage_name, self.device = stage_name, device
        picturelib.start(stage_name, device)
        with picturelib.plainly(stage_name):
            seen = [picturelib.pixels(picturelib.fitted(shown, size, 32), device) for shown in after]
            self.shape = tuple(side // 16 for side in seen[0].shape[2:]) if seen else None
            report("Reading the picture" if seen else "Reading the description", 0.0)
            file = packed.File(stage_name, where["clip"], device, torch.float32)
            told = []
            if seen:
                looker = file.part(qwen.Looker, "model.visual.")
                told = [looker(picture) for picture in seen]
                del looker
            cut = words.qwen3()
            pad, turn = cut.token_to_id(SPOT), cut.token_to_id(TURN)
            texts = list(dict.fromkeys(texts))
            read, turns, masks, spots, before = [], [], [], [], []
            for text in texts:
                ids = cut.encode(TASK + ASKED.format(" ".join(SHOWN.format(i + 1) for i in range(len(seen))) + text)).ids
                parts, runs, at = [], [], 0
                places = [i for i, token in enumerate(ids) if token == pad][:len(seen)]
                for place, picture, (means, _) in zip(places, seen, told):
                    parts += [file.rows("model.embed_tokens", ids[at:place])[None].to(device), means]
                    runs += [place - at, tuple(side // 32 for side in picture.shape[2:])]
                    at = place + 1
                parts.append(file.rows("model.embed_tokens", ids[at:])[None].to(device))
                runs.append(len(ids) - at)
                read.append(torch.cat(parts, dim=1))
                turns.append(qwen.reader_turns(runs, read[-1]))
                masks.append(torch.ones(read[-1].shape[1], read[-1].shape[1], dtype=torch.bool, device=device).tril())
                spots.append(torch.cat([torch.full((part.shape[1],), i % 2 == 1, device=device) for i, part in enumerate(parts)]))
                # Where each picture lies among the words that are passed on.
                before = [place - i - ids.index(turn, 1) for i, place in enumerate(places)]
            for i in range(qwen.READ_LAYERS):
                report("Reading the picture" if seen else "Reading the description", 0.7 * i / qwen.READ_LAYERS)
                layer = file.part(lambda: flux2.ReaderLayer(qwen.READ, qwen.READ_INNER), f"model.layers.{i}.")
                read = [layer(x, *turn, mask) for x, turn, mask in zip(read, turns, masks)]
                del layer  # before the next is read
                if seen and i < len(told[0][1]):
                    for x, spot in zip(read, spots):
                        x[:, spot] += torch.cat([more[i] for _, more in told], dim=1)
            task = len(cut.encode(TASK).ids)
            read = [x[:, task:][:, ~spot[task:]] for x, spot in zip(read, spots)]
            del file, told, masks, turns
            packed.free()
            pictures = []
            if seen:
                encoder = picturelib.half(stage_name, qwen.Encoder, where["vae"], device, torch.bfloat16)
                pictures = [encoder(picture) for picture in seen]
                del encoder, seen
                packed.free()
            report("Loading the drawing model", 0.7)
            self.where = where
            self.network = self._drawing()
            self.decoder = picturelib.half(stage_name, qwen.Decoder, where["vae"], "cpu", torch.bfloat16)  # the card has no room for it yet
            self.known = {text: self.network.look_up(x, pictures, before, self.shape or (0, 0)) for text, x in zip(texts, read)}

    def _drawing(self):
        import torch

        from native import lora, packed, qwen

        network = packed.load(self.stage_name, qwen.Qwen, self.where["unet"], self.device, torch.bfloat16)
        return lora.put_on(self.stage_name, network, [(self.where["lora"], 1.0)]) if "lora" in self.where else network

    def __call__(self, text: str, seed: int, size: int = 1024, report: Report = lambda *_: None, last: bool = False):
        """A square picture of this ``size``, or one in the shape of the first picture to redraw. The network makes
        room for the last step, and is read again when there is more to draw after this; after the ``last`` there is not."""
        import torch

        from native import packed

        steps = len(SIGMAS) - 1
        with picturelib.plainly(self.stage_name):
            self.network = self.network or self._drawing()
            shape = self.shape or (size // 16, size // 16)
            now = torch.randn((1, 64, *shape), generator=torch.Generator().manual_seed(seed)).to(self.device)
            for i, (level, following) in enumerate(zip(SIGMAS, SIGMAS[1:])):
                report(f"step {i + 1}/{steps}", i / (steps + 1))
                now = now + self.network(now, self.known[text], level) * (following - level)
            report("", steps / (steps + 1))
            self.network = None
            if last:
                self.known = None
            packed.free()  # the last step wants its memory in large pieces
            made = picturelib.picture(self.decoder.to(self.device)(now))
            self.decoder.to("cpu")
            return made

    def close(self) -> None:
        """Gives the card back to whoever is next."""
        from native import packed

        self.network = self.known = self.decoder = None
        packed.free()
