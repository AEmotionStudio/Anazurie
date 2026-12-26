"""Where the painted views from above and below may be wrong.

UltraTex paints them without a picture to go by, and takes the edges of a collar for ears: two spots of skin then land on
the shoulders. The four sides are painted closer to the picture, and see at least a part of most such spots. Where they
show another colour there, the view from above or below does not count for the whole spot."""

from __future__ import annotations

import numpy as np

UNLIKE = 25.0  # colours this far apart (CIE Lab) are different ones
GLIMPSED = 0.02  # a side sees a place at all (cosine, less near outlines)
SHARE = 0.25  # of a spot has to be seen by a side, or there is nothing to hold against the painted view
LARGEST = 0.03  # of the model in the view: a slip is small; anything larger is taken as meant
AROUND = 0.004  # of the picture's width: colours are compared over this far around, so that a fine pattern may be a little off
RIM = 0.004  # and this far around a wrong spot its blurred edge goes as well


def lab(rgb: np.ndarray) -> np.ndarray:
    """CIE Lab of 8-bit sRGB colours."""
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]) / (0.9505, 1.0, 1.089)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def compare(painted: np.ndarray, sides: np.ndarray, seen: np.ndarray, model: np.ndarray) -> np.ndarray:
    """How much each pixel of a painted view counts, 0 to 1. `sides`: the same view of the model with the colours of the
    four sides alone; `seen`: how well those saw each place; `model`: where the model is."""
    from scipy import ndimage

    size = 2 * max(1, round(AROUND * seen.shape[1] / 2)) + 1
    weight = np.maximum(ndimage.uniform_filter(model.astype(np.float64), size), 1e-6)

    def around(picture: np.ndarray) -> np.ndarray:
        colours = lab(picture) * model[..., None]
        return ndimage.uniform_filter(colours, (size, size, 1)) / weight[..., None]

    unlike = (np.linalg.norm(around(painted) - around(sides), axis=-1) > UNLIKE) & model
    spots, count = ndimage.label(unlike)
    pixels = np.bincount(spots.ravel(), minlength=count + 1)
    glimpsed = np.bincount(spots.ravel(), weights=(seen > GLIMPSED).ravel(), minlength=count + 1)
    wrong = (glimpsed >= SHARE * pixels) & (pixels <= LARGEST * model.sum())
    wrong[0] = False
    rim = 2 * max(1, round(RIM * seen.shape[1])) + 1
    return 1.0 - ndimage.uniform_filter(ndimage.maximum_filter(wrong[spots].astype(np.float64), rim), 3)
