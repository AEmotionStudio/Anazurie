"""Colours that the painter made up.

UltraTex has no picture of the sides and the back unless one is given. Now and then it makes something up there: long
brown hair that ends in grey-white, for one. Another seed then usually paints it right. The front is painted close to the
picture, so a colour that covers a good part of another side but hardly occurs on the front is most likely such a slip."""

from __future__ import annotations

import numpy as np

from poles import lab

NEAR = 16.0  # colours up to this far apart (CIE Lab) are the same one in another light
RARE = 0.003  # a colour is foreign when less than this share of the front is near it
LIMIT = 0.02  # of a side in foreign colours. Grey hair ends came to 0.04, a good painting to 0.005, a snake's belly to 0.018
TRIES = 3  # seeds, before the best of them is taken
STEP = 4.0  # colours are counted in cubes this wide
RIM = 0.003  # of the picture's width: the outline, where the background shines through, is left out


def counted(picture: np.ndarray, model: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The colours of the model in a painted view, and the share of it that each covers."""
    from scipy import ndimage

    inside = ndimage.binary_erosion(model, iterations=max(1, round(RIM * model.shape[1])))
    if not inside.any():
        return np.zeros((0, 3)), np.zeros(0)
    cubes = np.round(ndimage.uniform_filter(lab(picture), (3, 3, 1))[inside] / STEP).astype(np.int64) + 512
    codes, counts = np.unique(cubes @ (1 << 20, 1 << 10, 1), return_counts=True)
    colours = np.stack([codes >> 20, codes >> 10 & 1023, codes & 1023], axis=1) - 512
    return colours * STEP, counts / counts.sum()


def invented(views: list[np.ndarray], models: list[np.ndarray], known: set[int]) -> list[float]:
    """The share of each painted view in colours that the `known` ones, those painted after a picture, hardly show.
    `models`: where the model is in each view."""
    from scipy.spatial import cKDTree

    step = max(1, views[0].shape[1] // 1024)
    found = [counted(view[::step, ::step], model[::step, ::step]) for view, model in zip(views, models, strict=True)]
    trees = [(cKDTree(found[i][0]), found[i][1]) for i in sorted(known) if len(found[i][0])]
    shares = []
    for i, (colours, covers) in enumerate(found):
        if i in known or not len(colours) or not trees:
            shares.append(0.0)
            continue
        shown = np.max([[covered[near].sum() for near in tree.query_ball_point(colours, NEAR)] for tree, covered in trees], axis=0)
        shares.append(float(covers[shown < RARE].sum()))
    return shares


def better(shares: dict[int, float]) -> int:
    """The seed to keep, from the worst share of each one tried, in the order they were tried. When none is within the
    limit and another is not much better, the first stays: what is in every painting is meant."""
    first = next(iter(shares))
    best = min(shares, key=shares.get)
    return best if shares[best] <= LIMIT or shares[best] < shares[first] / 2 else first
