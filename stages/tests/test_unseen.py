"""Colours for the places no view shows."""

import sys

import numpy as np
import pytest
import trimesh
from conftest import STAGES

sys.path.insert(0, str(STAGES / "texture"))
from unseen import smooth_fill  # noqa: E402


def test_unseen_places_run_smoothly_between_the_seen_ones():
    ball = trimesh.creation.icosphere(subdivisions=4)
    places, faces = np.asarray(ball.vertices), np.asarray(ball.faces)
    known = np.abs(places[:, 1]) > 0.7
    colours = np.where(places[:, 1:2] > 0, [[200.0, 0.0, 0.0]], [[0.0, 0.0, 100.0]])
    colours[~known] = 255.0  # what was there must not show through
    filled = smooth_fill(places, faces, colours, known)
    assert np.array_equal(filled[known], colours[known])
    assert filled[:, 0].max() <= 200 + 1e-6 and filled[:, 1].max() < 1e-6
    middle = np.abs(places[:, 1]) < 0.05
    assert np.allclose(filled[middle, 0], 100, atol=12) and np.allclose(filled[middle, 2], 50, atol=6)


def test_a_piece_nobody_saw_takes_the_nearest_colour():
    one = trimesh.creation.icosphere(subdivisions=2)
    other = one.copy()
    other.apply_translation([3, 0, 0])
    both = trimesh.util.concatenate([one, other])
    known = np.asarray(both.vertices)[:, 0] < 1.5
    colours = np.where(known[:, None], 80.0, 0.0)
    assert smooth_fill(np.asarray(both.vertices), np.asarray(both.faces), colours, known) == pytest.approx(80.0)
