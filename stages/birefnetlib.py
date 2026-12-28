"""BiRefNet, run by Anazurie itself: says for each pixel of a picture how much of it belongs to the object.

The network is in stages/native/birefnet.py. It is used the way ComfyUI (GPL-3.0) does.
"""

from __future__ import annotations

from pathlib import Path

import picturelib
from modelfiles import need_path

FILE = ("background_removal", "birefnet.safetensors")
SIDE = 1024  # it looks at a square of this size
NEEDS = 4500  # MiB of the card


def file(stage_name: str) -> Path:
    return need_path(stage_name, *FILE, "BiRefNet")


class BiRefNet:
    def __init__(self, stage_name: str, path: Path, device: str = "cuda"):
        import torch
        from safetensors import SafetensorError
        from safetensors.torch import load_file

        from native import birefnet

        self.stage_name, self.device = stage_name, device
        picturelib.start(stage_name, device)
        with torch.device("meta"):
            network = birefnet.BiRefNet(operations=torch.nn)
        try:
            network.load_state_dict(load_file(path), assign=True)
        except (RuntimeError, OSError, SafetensorError) as error:
            raise SystemExit(f"{stage_name}: {path} is not the file this model needs: {str(error)[:200]}") from None
        with picturelib.plainly(stage_name):
            self.network = network.to(device, torch.float32).eval()

    def __call__(self, shown):
        """A grey picture of the same size, white where the object is."""
        import numpy as np
        import torch
        from PIL import Image

        solid = self.solid(torch.from_numpy(np.asarray(shown.convert("RGB")).astype(np.float32) / 255))
        return Image.fromarray((solid * 255).byte().cpu().numpy())

    def solid(self, shown):
        """The same for numbers from 0 to 1: height x width x 3 -> height x width."""
        import torch
        import torch.nn.functional as F

        with picturelib.plainly(self.stage_name):
            x = shown.movedim(-1, 0)[None].to(self.device)
            sides = x.shape[2:]
            if sides != (SIDE, SIDE):
                x = F.interpolate(x, size=(SIDE, SIDE), mode="bicubic", antialias=True)
            x = (x * 255).clip(0, 255).round() / 255
            mean, spread = (torch.tensor(v, device=self.device).view(3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
            return F.interpolate(self.network((x - mean) / spread).float(), size=sides, mode="bicubic").sigmoid()[0, 0]
