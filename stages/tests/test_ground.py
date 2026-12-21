import sys

import numpy as np
import trimesh
from conftest import STAGES

sys.path.insert(0, str(STAGES / "bridge"))
import ground  # noqa: E402


def figure(plate: bool) -> trimesh.Trimesh:
    """A box standing on y = 0, on a thin slab twice as wide as the figure is tall if ``plate``."""
    body = trimesh.creation.box(extents=(0.4, 1.0, 0.4))
    body.apply_translation((0, 0.5, 0))
    if not plate:
        return body
    slab = trimesh.creation.box(extents=(2.0, 0.01, 2.0))
    slab.apply_translation((0, -0.005, 0))
    return trimesh.util.concatenate([body, slab])


def test_a_plate_is_found_and_cut_away_with_the_soles_closed():
    whole = figure(plate=True)
    found = ground.find_plate(np.asarray(whole.vertices), np.asarray(whole.faces))
    assert found is not None and found["share"] > 0.9
    assert 0.0 < found["height"] < 0.02  # just above the slab's top
    v, f, filled = ground.cut_below(np.asarray(whole.vertices), np.asarray(whole.faces), found["height"])
    cut = trimesh.Trimesh(v, f, process=False)
    cut.merge_vertices()
    assert filled == 1
    assert cut.is_watertight and cut.is_winding_consistent
    assert v[:, 1].min() >= found["height"] - 1e-9
    # The figure, a sliver shorter, and nothing of the slab.
    assert abs(cut.volume - 0.4 * 0.4 * (1.0 - found["height"])) < 1e-6
    sole = np.abs(cut.triangles_center[:, 1] - found["height"]) < 1e-9
    assert sole.any() and (cut.face_normals[sole, 1] < -0.99).all()


def test_a_figure_without_a_plate_is_left_alone():
    body = figure(plate=False)
    assert ground.find_plate(np.asarray(body.vertices), np.asarray(body.faces)) is None
