"""Colours that the painter made up on the sides and the back."""

import sys

import numpy as np
from conftest import STAGES

sys.path.insert(0, str(STAGES / "texture"))
from invented import LIMIT, better, invented  # noqa: E402

HAIR, SKIN, DRESS, GREY = (45, 26, 12), (225, 170, 130), (165, 5, 8), (190, 190, 195)
N = 512


def views():
    """Front, side, back, side: a figure with a face on the front only and hair down the back."""
    y, x = np.mgrid[:N, :N]
    model = (abs(x - 256) < 60) & (abs(y - 256) < 220)
    front = np.full((N, N, 3), 255, np.uint8)
    front[model] = DRESS
    front[model & (y < 120)] = HAIR
    front[model & (y > 60) & (y < 110) & (abs(x - 256) < 40)] = SKIN
    back = front.copy()
    back[model & (y < 220)] = HAIR
    return [front, back.copy(), back, back.copy()], [model] * 4


def test_grey_hair_ends_are_found():
    pictures, models = views()
    assert max(invented(pictures, models, {0})) <= LIMIT / 4
    pictures[2][190:220, 197:315] = GREY
    shares = invented(pictures, models, {0})
    assert shares[2] > 2 * LIMIT and max(shares[0], shares[1], shares[3]) <= LIMIT / 4


def test_shading_and_small_things_are_let_pass():
    pictures, models = views()
    pictures[2] = np.where(models[2][..., None], (pictures[2] * 0.85).astype(np.uint8), pictures[2])
    pictures[2][300:312, 250:262] = GREY  # a buckle
    assert max(invented(pictures, models, {0})) <= LIMIT


def test_a_side_with_a_picture_of_its_own_is_not_doubted():
    pictures, models = views()
    pictures[2][190:220, 197:315] = GREY
    pictures[1][190:220, 197:315] = GREY
    assert max(invented(pictures, models, {0, 2})) <= LIMIT / 2


def test_nothing_to_compare():
    assert invented([np.zeros((N, N, 3), np.uint8)] * 4, [np.zeros((N, N), bool)] * 4, {0}) == [0.0] * 4


def test_which_seed_is_kept():
    assert better({1: 0.0}) == 1
    assert better({1: 0.04, 2: 0.001}) == 2
    assert better({1: 0.05, 2: 0.04, 3: 0.045}) == 1  # it is meant
    assert better({1: 0.20, 2: 0.06, 3: 0.07}) == 2
