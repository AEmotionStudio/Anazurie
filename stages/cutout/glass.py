"""Glass in the cut-out: a dome, a visor, a bottle.

The background remover leaves glass half transparent over an area, where everything else has half-transparent pixels
only along its outline. On a white ground such glass turns white, and the painting model then makes it solid white.
A tint under it keeps it looking like glass. It stays a solid surface: no later step knows transparency."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

TINT = np.array([150.0, 172.0, 180.0])
THICK = 5 / 1024  # half-transparent this far in from its edge, as a share of the picture, is glass and no outline
LEAST = 0.004  # of the object; smaller spots are left alone


def find_glass(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """0 to 1 for every pixel: how much it is glass. ``rgb``: the object on white, 0 to 255. All 0 when there is none."""
    half = (alpha > 0.1) & (alpha < 0.9)
    reach = max(2, round(THICK * max(alpha.shape)))
    core = ndimage.binary_erosion(half, iterations=reach)
    if core.sum() < LEAST * max(1, (alpha > 0.1).sum()):
        return np.zeros(alpha.shape, np.float32)
    # Glass is pale and has no colour of its own; things seen through it are darker and stay as they are.
    low, high = rgb.min(axis=2), rgb.max(axis=2)
    pale = np.clip((low - 120.0) / 80.0, 0.0, 1.0) * np.clip((60.0 - (high - low)) / 30.0, 0.0, 1.0)
    # The remover is surer of some of the glass than of the rest. Go on from the core to what is pale and not quite solid.
    glass = ndimage.binary_propagation(core, mask=core | ((pale > 0.3) & (alpha > 0.03) & (alpha < 0.997)))
    glass = ndimage.binary_closing(glass, iterations=reach) & (alpha > 0.03)
    return (ndimage.gaussian_filter(glass.astype(np.float32), 1.0) * pale * (alpha > 0.03)).astype(np.float32)


def on_ground(rgba: np.ndarray) -> tuple[np.ndarray, float]:
    """The cut-out on white, its glass tinted, and the glass's share of the object."""
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    white = rgba[:, :, :3] * alpha[:, :, None] + 255.0 * (1.0 - alpha[:, :, None])
    glass = find_glass(white, alpha)
    mixed = white * (1.0 - glass[:, :, None] * (1.0 - TINT / 255.0))
    return mixed.round().clip(0, 255).astype(np.uint8), float((glass > 0.5).sum() / max(1, (alpha > 0.1).sum()))


def taken_out(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """The cut-out without its glass, so that the model is built of what is inside it; the glass by itself, its
    colour as it was and its alpha how much each pixel is glass; and the glass's share of the object."""
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    white = rgba[:, :, :3] * alpha[:, :, None] + 255.0 * (1.0 - alpha[:, :, None])
    glass = find_glass(white, alpha)
    # The things seen through it stay; the pale glass between them goes, a little beyond its edge.
    sure = ndimage.binary_dilation(glass > 0.3, iterations=2) & (glass > 0.0) | (glass > 0.3)
    left = rgba.copy()
    left[sure, 3] = 0
    alone = np.zeros_like(rgba)
    alone[:, :, :3] = rgba[:, :, :3]
    alone[:, :, 3] = (glass * 255).round().astype(np.uint8)
    return left, alone, float(sure.sum() / max(1, (alpha > 0.1).sum()))
