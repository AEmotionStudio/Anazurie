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


def test_glass_is_taken_out_and_comes_back_as_a_round_shell(tmp_path):
    import glasslib
    from conftest import write_figure
    from riglib import Rig

    rgba = figure(120)
    left, alone, share = glass.taken_out(rgba)
    assert 0.1 < share < 0.35
    assert left[150, 220, 3] == 0 and left[180, 250, 3] == 255 and left[300, 250, 3] == 255  # the glass goes, what is inside stays
    assert alone[150, 220, 3] > 100 and alone[300, 250, 3] == 0

    # A model as wide and tall as the object without the glass: the body, from row 198 to 402.
    rig = Rig(write_figure(tmp_path / "f.glb"))
    low, high = rig.positions.min(axis=0), rig.positions.max(axis=0)
    shell = glasslib.shell(alone, left[:, :, 3].astype(np.float32) / 255, rig.positions)
    assert shell is not None
    per_pixel = (high[1] - low[1]) / (401 - 150)  # the cut-out without the glass reaches from row 150 (inside it) down to 401
    top = high[1] + (150 - 100) * per_pixel
    assert abs(shell.positions[:, 1].max() - top) < 3 * per_pixel
    assert abs(np.ptp(shell.positions[:, 0]) - 100 * per_pixel) < 6 * per_pixel  # as wide as the dome
    assert abs(np.ptp(shell.positions[:, 2]) - np.ptp(shell.positions[:, 0])) < 1e-6  # and round

    glasslib.put_back(tmp_path / "f.glb", shell)
    again = Rig(tmp_path / "f.glb")  # the skin is the same; the glass is beside it
    assert np.allclose(again.weights, rig.weights)
    back = glasslib.taken_off(tmp_path / "f.glb", tmp_path / "g.glb")
    assert back is not None and np.allclose(back.positions, shell.positions, atol=1e-5)
    assert glasslib.taken_off(tmp_path / "g.glb", tmp_path / "h.glb") is None
