"""UltraTex, run by Anazurie itself: paints a mesh from one picture of it, as six views at once.

UltraTex is a set of LoRAs for FLUX.2 klein 9B, with a VAE of its own. The network is in stages/native/flux2.py. It is
used the way ComfyUI v0.48.2 (GPL-3.0; comfy_extras/nodes_ultratex.py, and comfy/ldm/flux/model.py for the tokens) and its
template for this model do. The six views are the tiles of one picture, which the network draws after the normals of the
mesh, laid out the same way, and after the pictures given, each at the place of the view it shows. Only the squares of
16 pixels that show the object take part; the rest is background from the start.

The network has 9 GB, so what does not fit on the card waits in the memory of the computer (native/visiting.py).
"""

from __future__ import annotations

import math
from pathlib import Path

import picturelib
from modelfiles import need_path
from picturelib import Report

FILES = {"unet": ("diffusion_models", "flux-2-klein-base-9b_int8_convrot.safetensors"),
         "distill": ("loras", "flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors"),
         "albedo": ("loras", "ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors"),
         "surface": ("loras", "ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors"),
         "words": ("embeddings", "flux-2-klein-9b_empty_prompt.safetensors"),
         "vae": ("vae", "ultratex_flux2_vae_fp32.safetensors")}
LORAS = {"albedo": (("distill", 0.5), ("albedo", 1.0)), "surface": (("surface", 1.0),)}
VIEWS = ("front", "right", "back", "left", "top", "bottom")  # as UltraTex names them
TILES = ((0, 0), (0, 2), (1, 0), (0, 1), (1, 1), (1, 2))  # where each view lies in the picture of all: row and column
SQUARE = 16  # pixels to a side of a token
SHIFT = 2.02  # how much longer the picture stays with much noise
ROWS = 2048  # tokens that the widest parts of the network work on at a time
SHARE = 0.25  # of all tokens, that each looks at closely when there are many; as near to all as ComfyUI's kernel comes with 0.2
DECODING = 1900  # bytes of the card for each pixel of a view that is made of its numbers


def files(stage_name: str) -> dict[str, Path]:
    return {key: need_path(stage_name, kind, name, "UltraTex") for key, (kind, name) in FILES.items()}


def levels(steps: int) -> list[float]:
    """How much noise is left before each step, and 0 at the end."""
    left = [(10000 - int(i * 10000 / steps)) / 10000 for i in range(steps)]
    return [math.exp(SHIFT) / (math.exp(SHIFT) + 1 / t - 1) for t in left] + [0.0]


def tiled(views):
    """Six views x channels x rows x columns -> one picture of them, 1 x channels x 2 rows x 3 columns."""
    rows, columns = views.shape[2:]
    out = views.new_zeros(1, views.shape[1], 2 * rows, 3 * columns)
    for view, (row, column) in zip(views, TILES):
        out[0, :, row * rows:(row + 1) * rows, column * columns:(column + 1) * columns] = view
    return out


def untiled(picture):
    """The other way round."""
    import torch

    rows, columns = picture.shape[2] // 2, picture.shape[3] // 3
    return torch.stack([picture[0, :, r * rows:(r + 1) * rows, c * columns:(c + 1) * columns] for r, c in TILES])


def with_object(masks):
    """Which tokens of pictures show any of the object, and the ones to the right of and below those. Pictures x height x
    width, from 0 to 1 -> pictures x 1 x rows x columns."""
    import torch.nn.functional as F

    size = tuple(side // SQUARE for side in masks.shape[1:])
    found = F.interpolate(masks[:, None].float(), size=size, mode="bilinear", antialias=True) > 0.5 / 255
    return F.max_pool2d(F.pad(found.float(), (1, 0, 1, 0)), 2, stride=1) > 0


def on_white(pictures, masks):
    return pictures * masks[..., None] + (1.0 - masks[..., None])


class UltraTex:
    """Looks at the mesh and the pictures once, then paints its colours, or how metallic and rough it is, any number of times.

    ``normals`` (6 x size x size x 3) and ``masks`` (6 x size x size) are those of native.mesh.render, in the order of VIEWS.
    ``shown`` has a picture (size x size x 3) for the front and for any other views, and ``front_mask`` says where the object is
    in the first."""

    def __init__(self, stage_name: str, where: dict[str, Path], normals, masks, shown: dict[str, object], front_mask,
                 report: Report = lambda *_: None, device: str = "cuda"):
        import torch

        from native import flux2

        self.stage_name, self.where, self.device = stage_name, where, device
        self.network = self.wearing = None
        picturelib.start(stage_name, device)
        with picturelib.plainly(stage_name):
            report("Looking at the pictures", 0.0)
            encoder = picturelib.vae(stage_name, flux2.Encoder, where["vae"], device)

            def encoded(pictures):
                """Pictures x height x width x 3, from 0 to 1 -> pictures x 128 x rows x columns."""
                return torch.cat([encoder(one[None].movedim(-1, 1).to(device) * 2 - 1) for one in pictures])

            masks = masks.to(device)
            normals = normals.to(device).clone()
            normals[..., 1] = 1.0 - normals[..., 1]  # it was trained with the axis that points up turned round
            size = masks.shape[1] // SQUARE
            self.size = size
            self.kept = tiled(with_object(masks)).flatten().nonzero()[:, 0]
            self.seen, places = [], [flux2.picture_places(2 * size, 3 * size, device)[self.kept]]

            def add(picture, keep, *place):
                """One more picture to draw after."""
                keep = keep.flatten().nonzero()[:, 0]
                self.seen.append(flux2.tokens_of(picture)[:, keep])
                places.append(flux2.picture_places(*picture.shape[2:], device, *place)[keep])

            add(tiled(encoded(on_white(normals, masks))), with_object(tiled(masks[:, None])[0]), 1)
            for i, name in enumerate(VIEWS):
                if name in shown:
                    mask = front_mask.to(device) if name == "front" else masks[i]
                    row, column = TILES[i]
                    add(encoded(on_white(shown[name].to(device), mask)[None]), with_object(mask[None]), 2, row * size, column * size)
            self.places = torch.cat(places)
            self.nothing = encoded(torch.zeros(1, *masks.shape[1:], 3))  # black, the background that its VAE was trained with
            del encoder
            self.decoder = picturelib.vae(stage_name, flux2.Decoder, where["vae"], device)
            self.words = self._words()

    def _words(self):
        """What the reader of the words makes of no words at all."""
        from native import packed

        file = packed.File(self.stage_name, self.where["words"], self.device, None)
        with file.named():
            return file.file.get_tensor("conditioning")

    @property
    def tokens(self) -> int:
        return len(self.places) + self.words.shape[1]

    def room(self) -> int:
        """Bytes of the card that the network leaves free for its own work."""
        return round(2.3 * 2**30 + 105_000 * self.tokens)

    def _wear(self, what: str, report: Report) -> None:
        import torch

        from native import flux2, lora, packed, visiting

        if self.wearing == what:
            return
        report("Loading the texture model", 0.0)
        self.close_network()
        file = packed.File(self.stage_name, self.where["unet"], "cpu", torch.bfloat16)
        with file.named():
            sizes = flux2.sizes(self.where["unet"])
        network = file.part(lambda: flux2.Klein(**sizes))
        blocks = [*network.double_blocks, *network.single_blocks]
        for name, part in network.named_children():
            if name not in ("double_blocks", "single_blocks"):
                part.to(self.device)
        waiting = visiting.settle(blocks, self.device, self.room()) if self.device == "cuda" else []
        lora.put_on(self.stage_name, network, [(self.where[name], strength) for name, strength in LORAS[what]], self.device)
        visiting.visit(waiting, self.device)
        packed.free()
        self.network, self.wearing = flux2.for_long(network, ROWS, SHARE), what

    def paint(self, what: str, seed: int, steps: int, report: Report = lambda *_: None):
        """The six views, 6 x size x size x 3 from 0 to 1. ``what`` is "albedo" or "surface": in that, green is how rough and
        blue how metallic."""
        import torch

        from native import flux2

        with picturelib.plainly(self.stage_name):
            self._wear(what, report)
            size = self.size
            # Drawn on the processor, so that a seed means the same on every card.
            noise = torch.randn(len(VIEWS), 128, size, size, generator=torch.Generator().manual_seed(seed)).to(self.device)
            now = flux2.tokens_of(tiled(noise))[:, self.kept]
            way = levels(steps)
            for i, (level, following) in enumerate(zip(way, way[1:])):
                report(f"step {i + 1}/{steps}", 0.1 + 0.8 * i / steps)
                made = self.network.tokens(torch.cat([now, *self.seen], dim=1), self.places, self.words, level, len(self.kept))
                now = now + made.float() * (following - level)
            report("", 0.9)
            whole = flux2.tokens_of(tiled(self.nothing.expand(len(VIEWS), -1, -1, -1))).clone()
            whole[:, self.kept] = now
            self._clear_for_decoding()
            views = untiled(whole.transpose(1, 2).reshape(1, 128, 2 * size, 3 * size))
            return torch.cat([(self.decoder(view[None]).float().movedim(1, -1) * 0.5 + 0.5).clamp(0, 1).cpu() for view in views])

    def _clear_for_decoding(self) -> None:
        """Large views need so much of the card that the network has to go first. It is read again if it is needed again."""
        import torch

        from native import packed

        packed.free()
        if self.device == "cuda" and torch.cuda.mem_get_info()[0] < DECODING * (self.size * SQUARE) ** 2:
            self.close_network()

    def close_network(self) -> None:
        from native import packed, visiting

        self.network = self.wearing = None
        packed.free()
        visiting.leave()

    def close(self) -> None:
        """Gives the card back to whoever is next."""
        self.seen = self.places = self.kept = self.words = self.nothing = self.decoder = None
        self.close_network()
