"""Parts picked by clicking: what the setting says, how clicks make a part, and how picked parts go over the others."""

import json

import numpy as np
import pytest
from conftest import load

import partslib as pl
import pick


class Ball:
    """A sphere as the parts stage sees a model."""

    def __init__(self, rings=24, around=48):
        up, turn = np.meshgrid(np.linspace(0, np.pi, rings + 1), np.arange(around) * 2 * np.pi / around, indexing="ij")
        self.positions = np.stack([np.sin(up) * np.cos(turn), np.cos(up), np.sin(up) * np.sin(turn)], -1).reshape(-1, 3).astype(np.float32).round(6)
        at = lambda r, a: r * around + a % around  # noqa: E731
        self.faces = np.array([t for r in range(rings) for a in range(around) for t in (
            (at(r, a), at(r, a + 1), at(r + 1, a)), (at(r, a + 1), at(r + 1, a + 1), at(r + 1, a)))])
        self.weld = pl.weld_vertices(self.positions)
        self.normals, self.area = pl.face_vectors(self.positions, self.faces)
        whole = self.area > 1e-9  # at the poles half the triangles are flat
        self.faces, self.normals, self.area = self.faces[whole], self.normals[whole], self.area[whole]
        self.middle = self.positions[self.faces].astype(np.float64).mean(axis=1)
        self.near = pl.neighbours(self.positions, self.faces, self.weld)


@pytest.fixture(scope="module")
def ball():
    return Ball()


def test_the_setting_is_read():
    run = load("parts")
    assert run.picked_parts("") == [] == run.picked_parts("[]")
    made = run.picked_parts(json.dumps([{"name": "  Big\n hat ", "pieces": [{"at": [1, 2, 3]}, {"at": [0, 0, 0], "add": False, "guess": 2}]}, {"name": "empty", "pieces": []}]))
    assert made == [{"name": "Big hat", "pieces": [{"at": [1., 2., 3.], "add": True, "guess": 0}, {"at": [0., 0., 0.], "add": False, "guess": 2}]}]
    for broken in ("{", "3", '[{"name": "x"}]', '[{"pieces": [{"at": ["a"]}]}]', '["x"]'):
        with pytest.raises(SystemExit, match="pick them again"):
            run.picked_parts(broken)


def test_a_malformed_click_is_refused():
    assert pick.read([{"at": [1, 2, 3]}]) == [{"at": [1., 2., 3.], "add": True, "guess": 0}]
    for broken in ([{"add": True}], [{"at": [1, 2]}], [{"at": [1, 2, "a"]}], [{"at": [1, 2, float("nan")]}], [{"at": [1, 2, 3], "guess": -1}], ["x"], 5):
        with pytest.raises(ValueError, match="three numbers"):
            pick.read(broken)


def test_a_picked_part_goes_over_the_others(ball):
    run = load("parts")
    y = ball.middle[:, 1]
    halves = (y > 0).astype(np.int64)  # 0: below, 1: above
    cap, band = y > 0.7, np.abs(y) < 0.3
    labels, became = run.put_picked(ball, halves, np.array([cap, band]), 0.0005, False)
    assert (labels[cap] == became[0]).all() and (labels[band] == became[1]).all()
    assert len(np.unique(labels)) == 4  # two picked, and what is left of the halves
    # Where two overlap, the later one has it; nothing left of the first is said.
    labels, became = run.put_picked(ball, halves, np.array([cap, y > 0.5]), 0.0005, False)
    assert became[0] == -1 and (labels[y > 0.5] == became[1]).all()


def test_little_that_is_left_of_a_part_joins_the_one_beside_it(ball):
    run = load("parts")
    y = ball.middle[:, 1]
    labels = np.where(y > 0.5, 2, (y > 0).astype(np.int64))
    labels, became = run.put_picked(ball, labels, np.array([y > 0.55]), 0.0005, False)
    ring = (y > 0.5) & (y < 0.55)
    assert ring.any() and (labels[ring] == 1).all()


def test_the_rest_in_one_piece_stays_one_piece(ball):
    run = load("parts")
    y = ball.middle[:, 1]
    # A belt high up: what is above it is less than a tenth of what is below, and still belongs to the rest.
    belt = (y > 0.6) & (y < 0.85)
    labels, became = run.put_picked(ball, np.zeros(len(y), np.int64), belt[None], 0.0005, True)
    assert (labels[belt] == became[0]).all() and (labels[~belt] == 0).all()


def test_clicks_are_added_and_taken_away_and_kept(ball, tmp_path):
    y = ball.middle[:, 1]
    picker = pick.Picker.__new__(pick.Picker)
    picker.surface = ball
    picker.kept, picker.known = tmp_path / "kept", {}
    picker.near, picker.area, picker.state = ball.near, ball.area, None
    asked = []
    views = {(0., 1., 0.): [(0, 0, 0), (1, 0, 0), (2, 0, 0)], (0., .9, 0.): [(3, 0, 0)], (1., 0., 0.): [(4, 0, 0)]}
    seen = {0: y > 0.2, 1: y > 0.201, 2: y > 0.6, 3: y > 0.8, 4: np.zeros(len(y), bool)}
    picker.open = lambda: None
    picker.seen_from = lambda at: list(views[tuple(at)])
    picker.masks = lambda view, *_: asked.append(view) or view
    picker.on_surface = lambda view: seen[view]

    top = {"at": [0., 1., 0.], "add": True, "guess": 0}
    assert (picker.part([top]) == seen[0]).all() and asked == [0]
    # The second drawing says the same as the first, so the next guess is the third's. After the last comes the first.
    assert (picker.part([{**top, "guess": 1}]) == seen[2]).all() and asked == [0, 1, 2]
    assert picker.piece(top["at"], 1)[1] == 2 and (picker.part([{**top, "guess": 2}]) == seen[0]).all()
    assert (picker.part([top, {"at": [0., .9, 0.], "add": False}]) == (seen[0] & ~seen[3])).all()
    with pytest.raises(ValueError, match="Nothing was found"):
        picker.part([{"at": [1., 0., 0.]}])
    # Another run finds the answers on disk.
    before = len(asked)
    picker.known = {}
    assert (picker.part([{**top, "guess": 1}]) == seen[2]).all() and len(asked) == before


def test_the_drawings_look_at_the_middle_from_all_round():
    cams = pick.cameras(np.array([.5, .3, 1.]))
    assert cams.shape == (12, 4, 4)
    for cam in cams:
        assert np.allclose(cam[:3, :3].T @ cam[:3, :3], np.eye(3)) and np.linalg.det(cam[:3, :3]) > 0
        assert np.allclose(cam[:3, 2] * np.linalg.norm(cam[:3, 3]), cam[:3, 3])
    assert np.allclose(cams[0][:3, 2], [0, -1, 0])  # the first from the front, which is -y with z up
    assert np.allclose(pick.upright(np.array([1., 2., 3.])), [1, -3, 2])
