"""Videos as a source of motion: what the network is told of a skeleton, its answer put on our bones, and the way covered
told from the feet. The network itself is not run."""

from types import SimpleNamespace

import numpy as np
import pytest
from conftest import FIGURE, load, write_figure
from riglib import Rig
from scipy.spatial.transform import Rotation
from test_beasts import Stand, dog
from test_rig import beast

import video


def test_people_and_animals_in_the_words_the_network_knows(tmp_path):
    rig = Rig(write_figure(tmp_path / "man.glb", FIGURE))
    said, parts = video.words(rig, True, "mixamo")
    at = dict(zip(rig.names, zip(said, parts)))
    assert at["Hips"] == ("hips", "trunk") and at["Head"] == ("head", "head") and at["LeftArm"] == ("arm left 01", "arm")
    assert at["RightLeg"] == ("leg right 02", "leg") and at["Spine2"] == ("spine 03", "trunk")
    rig = Rig(write_figure(tmp_path / "dog.glb", beast()))  # its own names are wrong and must not be used
    said, parts = video.words(rig, False, "mixamo")
    at = dict(zip(rig.names, zip(said, parts)))
    assert at["RightForeArm"][1] == "head" and at["Head"] == ("quadruped shoulder right", "arm") and at["tail_a"][1] == "tail"
    assert all(w.startswith("quadruped ") for w in said)


def test_a_body_without_known_names_is_told_by_its_shape():
    names, parents, heads = dog()
    found = video.by_shape(Stand(names, parents, heads))
    assert found[names.index("head")] == ("head", "head") and found[0] == ("hips", "trunk")
    kinds = sorted(found[k][0] for k, name in enumerate(names) if name == "leg")
    assert kinds == ["arm left 01", "arm right 01", "leg left 01", "leg right 01"]


def six_of(world, parents):
    local = np.stack([world[:, j] if p < 0 else np.swapaxes(world[:, p], -1, -2) @ world[:, j] for j, p in enumerate(parents)], axis=1)
    return local[..., :2, :].reshape(*local.shape[:2], 6)


def test_what_is_wrong_with_the_model_at_rest_is_taken_out():
    """The network sees every body a little wrongly. What it gets wrong of the model standing still is known, and must not
    end up in the clip; which way the body faces must."""
    names, parents, heads = dog()
    parents = np.array(parents)
    offset = np.where(parents[:, None] < 0, 0.0, heads - heads[np.maximum(parents, 0)])
    lie = Rotation.from_rotvec(np.random.default_rng(1).normal(0, 0.15, (len(parents), 3))).as_matrix()
    lie[0] = np.eye(3)
    frames, knee = 40, names.index("knee")
    swing = np.tile(np.eye(3), (frames, len(parents), 1, 1))
    swing[:, knee:knee + 2] = Rotation.from_euler("x", 0.5 * np.sin(np.arange(frames) / 6)[:, None]).as_matrix()[:, None]

    def seen(turn, degrees):
        world = video.about_upright(np.radians(np.full(len(turn), degrees)))[:, None] @ turn @ lie
        return video.places_of(world, parents, offset), six_of(world, parents)

    views = [seen(np.eye(3)[None, None].repeat(len(parents), 1), 30.0 * i) for i in range(12)]
    still = {"position": np.concatenate([v[0] for v in views]), "six": np.concatenate([v[1] for v in views])}
    for own in (0.0, 1.0):
        turn, facing = video.turned(*seen(swing, 75.0), still, parents, offset, np.full(len(parents), own))
        assert np.abs(np.degrees(facing) - 75).max() < 8
        level = np.swapaxes(video.about_upright(facing), -1, -2)[:, None] @ turn
        off = np.degrees(np.linalg.norm(Rotation.from_matrix((np.swapaxes(level, -1, -2) @ swing)[:, knee]).as_rotvec(), axis=1))
        assert off.mean() < 8, (own, off.mean())


@pytest.mark.parametrize("heading", [0.0, 180.0, 90.0])
def test_the_way_is_told_from_the_feet(heading):
    """Two feet that take turns to stand: forwards, backwards and sideways, though the body faces +z all the time."""
    frames, stride = 120, 0.4
    phase = np.arange(frames) / 30.0
    soles = []
    for shift in (0.0, 0.5):
        p = (phase + shift) % 1.0
        along = np.where(p < 0.5, stride * (0.5 - 2 * p), stride * (2 * p - 1.5))  # standing, it goes back under the body
        up = np.where(p < 0.5, 0.0, 0.1 * np.sin((p - 0.5) * 2 * np.pi))
        d = np.array([np.sin(np.radians(heading)), 0.0, np.cos(np.radians(heading))])
        soles.append(along[:, None] * d + up[:, None] * [0, 1, 0] - [0, 0.9, 0])
    root = video.way(np.stack(soles, axis=1), 1.7, np.zeros(frames))
    went = root[-1] - root[0]
    assert abs(root[60, 1] - 0.9) < 0.02
    assert np.linalg.norm(went - 2 * stride * phase[-1] * d) < 0.25 * 2 * stride * phase[-1], went


def test_other_frame_rates_and_a_body_that_walks_in():
    times = np.arange(25) / 24.0
    assert np.allclose(video.on_time(times, times[:, None] * [1.0, 2.0])[:, 0], np.arange(31) / 30.0)
    cut = np.r_[np.ones(10, bool), np.zeros(60, bool), np.ones(5, bool)]
    made = {"times": np.arange(75) / 30, "seen": np.ones(75, bool), "cut": cut, "position": np.zeros((75, 2, 3)), "six": np.zeros((75, 2, 6)), "views": 0}
    assert len(video.whole_part(made)["times"]) == 60
    assert len(video.whole_part({**made, "cut": np.ones(75, bool)})["times"]) == 75  # never whole: all of it is used


def test_an_animals_loop_is_found():
    run = load("animate")
    names, parents, heads = dog()
    frames = 130
    turn = np.tile(np.eye(3), (frames, len(parents), 1, 1))
    for i, k in enumerate(j for j, name in enumerate(names) if name == "leg"):
        turn[:, k:k + 3] = Rotation.from_euler("x", 0.5 * np.sin(np.arange(frames) / 30 * 2 * np.pi + i * np.pi)[:, None]).as_matrix()[:, None]
    offset = np.where(np.array(parents)[:, None] < 0, 0.0, heads - heads[np.maximum(parents, 0)])
    at = video.places_of(turn, np.array(parents), offset) + heads[0] + np.linspace(0, 3, frames)[:, None, None] * [0, 0, 1]
    clip, match = run.animal_loop({"world": turn, "at": at, "rest": heads, "parents": np.array(parents)})
    assert match is not None and match < 0.05 and len(clip["world"]) % 30 in (0, 1, 2)
    assert np.allclose(clip["world"][0], clip["world"][-1]) and clip["at"][-1, 0, 2] - clip["at"][0, 0, 2] > 1
    still = {"world": turn[:20], "at": at[:20], "rest": heads, "parents": np.array(parents)}
    assert run.animal_loop(still)[1] is None  # too short to repeat


def test_a_video_without_the_model_is_left_out_with_a_reason(tmp_path, monkeypatch):
    (tmp_path / "input" / "clips").mkdir(parents=True)
    (tmp_path / "input" / "clips" / "walk.mp4").write_bytes(b"")
    monkeypatch.setattr(video, "set_up", lambda: False)
    stage = SimpleNamespace(job_dir=tmp_path, out_dir=tmp_path / "animate")
    made, doubts = video.picked(stage, None, None, None, True, "mixamo", ["walk.mp4", "gone.mov"], set(), [])
    assert made == [] and len(doubts) == 2 and "gone.mov" in doubts[0] and "MoCapAnything" in doubts[1] and "walk.mp4" in doubts[1]
    assert video.is_video("A.MP4") and not video.is_video("a.glb")


def test_the_picture_of_the_model(tmp_path):
    rig = Rig(write_figure(tmp_path / "man.glb", FIGURE))
    front, side = (video.Painter(rig).picture(d)[..., 3] > 0 for d in (0.0, 90.0))
    assert front.any(axis=0).sum() > 1.5 * side.any(axis=0).sum()  # wider from the front, with its arms out
    assert abs(int(front.any(axis=1).sum()) - int(side.any(axis=1).sum())) < 20 and not front[0].any()


def test_long_videos_are_watched_in_windows():
    pytest.importorskip("cv2")
    pytest.importorskip("torch")
    import video_motion

    for total in (50, 240, 241, 700, 900):
        parts = video_motion.windows(total)
        assert parts[0][0] == 0 and parts[-1][1] == total and all(b - a <= video_motion.WINDOW for a, b in parts)
        assert all(first[1] - second[0] >= video_motion.SHARED for first, second in zip(parts, parts[1:]))
