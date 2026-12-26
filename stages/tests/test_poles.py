"""Where the painted views from above and below count."""

import sys

import numpy as np
from conftest import STAGES

sys.path.insert(0, str(STAGES / "texture"))
from poles import compare  # noqa: E402

CLOTH, SKIN, HAIR = (70, 70, 74), (215, 150, 120), (70, 45, 25)
N = 512


def views():
    """A jacket from above with a head in the middle, which no side sees; the sides see the jacket at a slant."""
    y, x = np.mgrid[:N, :N]
    model = (abs(x - 256) < 200) & (abs(y - 256) < 100)
    head = (x - 256) ** 2 + (y - 256) ** 2 < 60**2
    painted = np.full((N, N, 3), 255, np.uint8)
    painted[model], painted[head] = CLOTH, HAIR
    sides = np.zeros((N, N, 3), np.uint8)
    sides[model], sides[head] = CLOTH, (150, 140, 170)  # a guess
    seen = np.where(model & ~head, 0.05, 0.0)
    return painted, sides, seen, model


def test_a_spot_the_sides_do_not_show_is_left_out():
    painted, sides, seen, model = views()
    painted[245:267, 325:347] = SKIN
    seen[245:267, 325:341] = 0.0  # only a quarter of it is seen
    counts = compare(painted, sides, seen, model)
    assert counts[244:268, 324:348].max() < 0.5
    assert (counts[model] < 0.5).mean() < 0.02


def test_what_no_side_sees_is_kept():
    assert compare(*views()).min() == 1.0
    painted, sides, seen, model = views()
    painted[245:267, 325:347] = SKIN
    assert compare(painted, sides, np.zeros_like(seen), model).min() == 1.0


def test_a_large_difference_is_taken_as_meant():
    painted, sides, seen, model = views()
    painted[160:350, 330:450] = SKIN
    assert compare(painted, sides, seen, model)[180:330, 350:430].min() == 1.0


def test_a_fine_pattern_a_little_off_is_no_difference():
    painted, sides, seen, model = views()
    stripes = np.where((np.arange(N) // 2 % 2)[:, None, None] == 0, 60, 90).astype(np.uint8)
    painted = np.where(model[..., None], stripes, painted)
    sides = np.where(model[..., None], np.roll(stripes, 2, axis=0), sides)
    assert compare(painted, sides, seen, model).min() == 1.0
