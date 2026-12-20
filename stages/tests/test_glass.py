"""Finding glass in a cut-out."""

import sys

import numpy as np
from conftest import STAGES

sys.path.insert(0, str(STAGES / "cutout"))
import glass  # noqa: E402


def figure(dome_alpha):
    """A dark body with a pale dome on it, and an outline that is half transparent."""
    rgba = np.zeros((512, 512, 4), np.uint8)
    rgba[198:402, 148:352] = (60, 50, 40, 128)
    rgba[200:400, 150:350] = (60, 50, 40, 255)
    rgba[100:200, 200:300] = (230, 232, 235, dome_alpha)
    rgba[150:200, 240:260] = (40, 40, 40, 255)  # something inside it
    return rgba


def test_glass_is_tinted_and_the_rest_is_left_alone():
    plain, none = glass.on_ground(figure(255))
    tinted, share = glass.on_ground(figure(120))
    assert none == 0.0 and (plain[150, 220] > 225).all()
    assert 0.1 < share < 0.3
    assert tinted[150, 220, 0] < 170 and tinted[150, 220, 2] > tinted[150, 220, 0]  # blue-grey
    assert (tinted[180, 250] == 40).all() and (tinted[300, 250] == (60, 50, 40)).all() and (tinted[10, 10] == 255).all()
