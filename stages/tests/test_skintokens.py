"""SkinTokens without its weights: the row of numbers and back, what may follow what, the drawing, and the way to a rigged file."""

import sys

import numpy as np
import pytest
from conftest import FIGURE, STAGES, load, write_figure

torch = pytest.importorskip("torch")
sys.path[:0] = [str(STAGES / "rig"), str(STAGES)]
import skintokenslib  # noqa: E402
from bakelib import write_glb  # noqa: E402
from glblib import accessor, read_glb  # noqa: E402
from native import packed  # noqa: E402
from native.skintokens import network, rigging, shape, tokens, writing  # noqa: E402
from riglib import Rig  # noqa: E402

JOINTS = np.array([[0, 0, 0], [0, 0, .5], [0, 0, .9], [.4, 0, .5], [.7, 0, .4]])
PARENTS = [-1, 0, 1, 1, 3]


@pytest.fixture
def small(monkeypatch):
    """The networks with a writer of two narrow layers, filled with small random numbers."""
    monkeypatch.setattr(network, "WIDTH", 64)
    monkeypatch.setattr(network, "LAYERS", 2)
    torch.manual_seed(0)
    made = network.Networks().eval().requires_grad_(False)
    made.llm["model"].embed_tokens.weight.mul_(0.05)
    return made


def bare(path, figure):
    """The block figure without its bones."""
    doc, blob = read_glb(write_figure(figure))
    doc["nodes"], doc["scenes"] = [{"mesh": 0}], [{"nodes": [0]}]
    del doc["skins"]
    for name in ("JOINTS_0", "WEIGHTS_0"):
        del doc["meshes"][0]["primitives"][0]["attributes"][name]
    write_glb(path, doc, blob)
    return path


def test_a_skeleton_survives_being_written():
    row = tokens.written(JOINTS, PARENTS, "articulation")
    assert row[:2] == [tokens.START, 266] and row[-1] == tokens.END and row.count(tokens.BRANCH) == 1
    joints, parents = tokens.read(row)
    assert parents == PARENTS
    np.testing.assert_allclose(joints, JOINTS, atol=2 / tokens.STEPS)


def test_only_a_whole_skeleton_with_its_skin_may_be_written():
    masks = tokens.masks("cpu")
    row = [*tokens.written(JOINTS, PARENTS, "vroid"), *range(tokens.WORDS, tokens.WORDS + 4 * len(JOINTS) - 1), tokens.LAST]
    place = tokens.Place()
    for token in row:
        assert masks[place.state, token] == 0
        place = place.after(token)
    assert place.bones == len(JOINTS) and place.state == tokens.AT_END
    begun = tokens.Place().after(tokens.START).after(266)
    assert masks[begun.after(5).state, tokens.END] < 0  # not in the middle of a joint


def test_the_drawing_gives_the_same_row_for_the_same_seed():
    def row(seed, most=300):
        step = 0

        def following(last, rows):
            nonlocal step
            step += 1
            likely = torch.arange(tokens.VOCABULARY).expand(1 if last is None else len(last), -1) % 7 * 0.1
            likely[:, tokens.END] = 9.0 if step > 6 else -9.0
            return likely

        return writing.drawn(following, [tokens.START, 266], most, torch.Generator().manual_seed(seed))

    assert row(3) == row(3) != row(4)
    whole = [tokens.START, 266, *row(3)]
    joints, _ = tokens.read(whole[:whole.index(tokens.END) + 1])
    assert whole[-1] == tokens.LAST and len(whole) - whole.index(tokens.END) - 1 == 4 * len(joints)
    with pytest.raises(RuntimeError, match="did not finish"):
        row(3, most=0)


def test_the_writer_remembers_what_it_read(small, monkeypatch):
    """One number at a time, with rows that change places and a memory that grows, gives what reading each whole row gives."""
    monkeypatch.setattr(writing, "ATTEMPTS", 3)
    monkeypatch.setattr(writing, "ROOM", 2)
    writer = small.llm["model"]
    begun = torch.randint(0, tokens.VOCABULARY, (1, 5))
    following = writing.Following(writer, writer.embed_tokens(begun))
    following(None, None)
    rows, order = begun.expand(3, -1), torch.tensor([2, 0, 0])
    for _ in range(5):
        last = torch.randint(0, tokens.VOCABULARY, (3,))
        rows = torch.cat([rows[order], last[:, None]], dim=1)
        for row, likely in zip(rows, following(last, order)):
            whole = writing.Following(writer, writer.embed_tokens(row[None]))(None, None)
            torch.testing.assert_close(likely, whole[0], atol=1e-4, rtol=1e-3)


def test_a_bone_without_points_near_it_gets_no_weight(small):
    points = torch.rand(1, 40, 3)
    made = small.weights(torch.randint(0, 8 ** 5, (2, 4)), torch.rand(1, 6, 512), points, points, [torch.arange(40), torch.arange(0)])
    assert made.shape == (40, 2) and (made[:, 0] > 0).all() and not made[:, 1].any()


def test_numbers_turned_in_groups_of_64_come_back():
    x = torch.rand(3, 896)
    torch.testing.assert_close(packed.turned(packed.turned(x, 64), 64), x)
    weight = torch.randint(-127, 128, (32, 128), dtype=torch.int8)
    layer = packed.Packed(packed.INT8, weight, torch.full((32, 1), 0.01), turn=64)
    torch.testing.assert_close(layer(x[:, :128]), packed.turned(x[:, :128], 64) @ (weight.float() * 0.01).T)


def test_bones_without_skin_are_left_out_unless_they_branch():
    assert shape.trim_skeleton(PARENTS, np.array([True, False, True, True, False])) == ([0, 1, 2, 3], [-1, 0, 1, 1])
    with pytest.raises(ValueError):
        shape.trim_skeleton([-1, -1], np.array([True, True]))


@pytest.mark.parametrize("convention", ["mixamo", "ue5", "vroid", "articulated"])
def test_a_rigged_file_stands_as_it_was(tmp_path, convention):
    """The bones are where they were put, and at rest they move nothing."""
    source = bare(tmp_path / "bare.glb", tmp_path / "figure.glb")
    names = [bone[0] for bone in FIGURE]
    heads = np.array([bone[2] for bone in FIGURE], float)
    doc, blob = read_glb(source)
    count = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["count"]
    weights = np.eye(len(names))[np.arange(count) // 8]
    made = rigging.named(heads @ rigging.UP.T, [names.index(b[1]) if b[1] else -1 for b in FIGURE], weights, convention)
    skintokenslib.write(doc, blob, made, tmp_path / "out.glb")
    rig = Rig(tmp_path / "out.glb")
    assert rig.names == made.names and rig.parents == made.parents
    np.testing.assert_allclose(rig.heads[:len(heads)], heads, atol=1e-6)
    np.testing.assert_allclose(rig.weights[:, :len(names)], weights, atol=1e-6)
    binds = accessor(rig.doc, bytes(rig.blob), rig.doc["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    np.testing.assert_allclose(rig.rest_world @ binds, np.broadcast_to(np.eye(4), binds.shape), atol=1e-6)


@pytest.mark.parametrize("axis", [(0, 0, 0), (3.1, 0, 0), (0, 3.1, 0), (0, 0, 3.1), (1, -2, .5)])
def test_quaternions(axis):
    from riglib import node_matrix, rotation

    angle = float(np.linalg.norm(axis))
    turn = rotation(np.array(axis) / angle, angle) if angle else np.eye(3)
    np.testing.assert_allclose(node_matrix({"rotation": skintokenslib.quaternion(turn)})[:3, :3], turn, atol=1e-9)


def test_from_mesh_to_weights_with_a_stand_in_for_the_writer(small, tmp_path, monkeypatch):
    """Everything around the writer, for a new skeleton and for one there is."""
    monkeypatch.setattr(rigging, "WRITER_SEES", 64)
    monkeypatch.setattr(rigging, "SKIN_SEES", 32)
    model = object.__new__(rigging.SkinTokens)
    model.device, model.networks = "cpu", small
    skin = list(range(tokens.WORDS, tokens.WORDS + 4 * len(JOINTS)))
    monkeypatch.setattr(writing, "write", lambda networks, seen, begun, seed, report: tokens.written(JOINTS, PARENTS, "articulation") + skin + [tokens.LAST])
    source = bare(tmp_path / "bare.glb", tmp_path / "figure.glb")
    skintokenslib.rigged(model, "rig", source, tmp_path / "out.glb", 1, "articulation", "articulated", lambda _: None)
    rig = Rig(tmp_path / "out.glb")
    assert rig.names == [f"bone_{k}" for k in range(5)] and rig.parents == PARENTS
    np.testing.assert_allclose(rig.weights.sum(axis=1), 1, atol=1e-5)

    monkeypatch.setattr(writing, "write", lambda networks, seen, begun, seed, report: begun + skin[:4 * begun_bones(begun)] + [tokens.LAST])
    weights = skintokenslib.skinned(model, "rig", rig, [0, 1, 2, 3], 1, "articulation", lambda _: None)
    assert weights.shape == rig.weights.shape and weights[:, :4].any() and not weights[:, 4].any()


def begun_bones(row):
    return len(tokens.read(row)[0])


def test_a_seed_that_fails_is_passed_over(stage_of, tmp_path, monkeypatch):
    stage = stage_of("rig", {"tries": 3})
    run = load("rig")

    def rigged(network, name, source, out, seed, *more):
        if seed == 1:
            raise RuntimeError("SkinTokens did not finish")
        out.write_text("made")

    monkeypatch.setattr(run.skintokenslib, "load", lambda *a: None)
    monkeypatch.setattr(run.skintokenslib, "rigged", rigged)
    assert list(run.run_model(stage, tmp_path, tmp_path, [0, 1, 2], stage.out_dir / "_tries")) == [0, 2]


def test_a_full_card_ends_the_stage_as_a_crash(capsys):
    with pytest.raises(SystemExit, match="ran out of memory"), skintokenslib.plainly("rig"):
        raise torch.cuda.OutOfMemoryError("full")
    assert '"crashed"' in capsys.readouterr().out
