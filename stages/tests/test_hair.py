"""The hair stage's own parts, which need no models: binding to chains, the new bones and their binding written into the
GLB, the rings of the own hair, cutting cards where they leave the hair or cover the face, and the head frame."""

import sys

import numpy as np
from conftest import FIGURE, STAGES, load, write_figure
from riglib import Rig

sys.path[:0] = [str(STAGES / "hair"), str(STAGES / "face")]
hair = load("hair")
import skinlib  # noqa: E402
load("animate")
import cards  # noqa: E402
import hairfind  # noqa: E402
import springs  # noqa: E402
from glblib import accessor, read_glb  # noqa: E402


def test_chain_weights_grow_from_the_root_and_blend_across_joints():
    joints = np.array([[0, 1.0, 0], [0, 0.8, 0], [0, 0.6, 0], [0, 0.4, 0]])
    points = np.array([[0.01, 1.0, 0], [0.01, 0.9, 0], [0.01, 0.81, 0], [0.01, 0.5, 0], [0.01, 0.4, 0]])
    w, strength = skinlib.chain_weights(points, joints, [5, 6, 7], ramp=0.05, count=9)
    assert strength[0] == 0 and (strength[1:] == 1).all()
    assert np.allclose(w.sum(axis=1), strength)
    assert w[1, 5] == 1  # the middle of the first segment follows its bone alone
    assert 0.4 < w[2, 5] < 0.6 and 0.4 < w[2, 6] < 0.6  # at a joint, half each
    assert w[4, 7] == 1  # the end of the last segment
    assert not w[:, [0, 1, 2, 3, 4, 8]].any()


def test_the_nearest_chain_within_reach():
    a = np.array([[0, 1.0, 0], [0, 0.5, 0]])
    b = np.array([[1, 1.0, 0], [1, 0.5, 0]])
    points = np.array([[0.1, 0.7, 0], [0.8, 0.7, 0], [0.5, 0.7, 0], [3, 0.7, 0]])
    assert skinlib.nearest_chain(points, [a, b], reach=0.45).tolist() == [0, 1, -1, -1]
    assert skinlib.nearest_chain(points, [], reach=1).tolist() == [-1] * 4


def test_bones_added_under_the_head_and_written_with_their_binding(tmp_path):
    model = skinlib.Model(write_figure(tmp_path / "figure.glb"))
    head = model.rig.names.index("Head")
    before = len(model.rig.names)
    chains = [np.array([[0.05, 0.98, -0.03], [0.07, 0.9, -0.05], [0.08, 0.8, -0.05]]),
              np.array([[-0.05, 0.98, -0.03], [-0.07, 0.88, -0.05]])]
    columns = skinlib.add_bones(model, head, chains)
    assert columns == [[before, before + 1, before + 2], [before + 3, before + 4]]
    # the head's skin: the upper box; half of it bound to the first chain
    held = np.nonzero(model.held_by([head]) > 0.5)[0]
    near = held[:4]
    w, strength = skinlib.chain_weights(model.pos[near], chains[0], columns[0][:-1], 0.001, model.weights.shape[1])
    model.weights[near] = model.weights[near] * (1 - strength[:, None]) + w
    skinlib.write(model, tmp_path / "haired.glb")

    rig = Rig(tmp_path / "haired.glb")
    assert rig.names[before:] == ["hair_01_01", "hair_01_02", "hair_01_03", "hair_02_01", "hair_02_02"]
    assert [rig.parents[k] for k in range(before, before + 5)] == [head, before, before + 1, head, before + 3]
    assert np.allclose(rig.heads[before:before + 3], chains[0]) and np.allclose(rig.heads[before + 3:], chains[1])
    assert np.allclose(rig.rest_world[before:, :3, :3], rig.rest_world[head, :3, :3])  # only the place is new
    assert np.allclose(rig.weights.sum(axis=1), 1, atol=1e-5)
    assert strength.max() == 1 and np.allclose(rig.weights[near][:, before:before + 2].sum(axis=1), strength, atol=1e-5)
    assert np.allclose(rig.positions, model.pos, atol=1e-6)
    # at rest, every bone's binding leaves the skin where it is
    doc, blob = read_glb(tmp_path / "haired.glb")
    binds = accessor(doc, blob, doc["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    assert np.allclose(rig.rest_world @ binds, np.eye(4), atol=1e-5)

    # the hair bones that hold skin are left to swing: not the tip, nor the chain that holds no skin
    still = {k: np.tile([0.0, 0.0, 0.0, 1.0], (5, 1)) for k in range(before)}
    made = {"frames": 5, "tracks": still, "place": {rig.names.index("Hips"): np.tile([0.0, 0.5, 0.0], (5, 1))}}
    assert [rig.names[k] for k in springs.loose_bones(rig, [made])] == ["hair_01_01", "hair_01_02"]


def test_a_lock_of_many_bones_swings_about_where_the_head_carries_it(tmp_path):
    """Swinging about its parent's swung pose alone, each bone added to the one before and the lock turned over."""
    from scipy.spatial.transform import Rotation

    def turns(held):
        model = skinlib.Model(write_figure(tmp_path / "figure.glb"))
        head = model.rig.names.index("Head")
        chain = np.array([[0.05, 0.98 - 0.03 * j, -0.05] for j in range(6)])
        columns = skinlib.add_bones(model, head, [chain])
        near = np.nonzero(model.held_by([head]) > 0.5)[0][:5]
        model.weights[near] = 0
        model.weights[near, columns[0][:-1]] = 1
        if held:
            hair.hold_to_head(model, head, columns)
        skinlib.write(model, tmp_path / "haired.glb")
        rig = Rig(tmp_path / "haired.glb")
        # up and down and forward twice a second, as the head goes in a run
        t = np.arange(31) / 30 * 2 * np.pi * 2
        tracks = {k: np.tile([0.0, 0.0, 0.0, 1.0], (31, 1)) for k, name in enumerate(rig.names) if not name.startswith("hair_")}
        made = {"frames": 31, "tracks": tracks, "place": {rig.names.index("Hips"): np.stack([0 * t, 0.5 + 0.03 * np.cos(t), 0.03 * np.sin(t)], 1)}}
        springs.swing(rig, made, springs.loose_bones(rig, [made]), looped=True)
        world = springs._posed(rig, made)[:, columns[0][:-1], :3, :3]
        return np.degrees([Rotation.from_matrix(world[:, j]).magnitude().max() for j in range(5)])

    assert turns(held=False).max() > 90
    held = turns(held=True)
    assert 5 < held[0] <= 30.5 and 5 < held[-1] and held.max() < 60


def test_rings_count_in_from_where_the_hair_ends():
    n = 8
    ys, xs = np.mgrid[0:n, 0:n] / (n - 1)
    pos = np.stack([xs.ravel(), ys.ravel(), np.zeros(n * n)], axis=1)
    k = np.arange(n * n).reshape(n, n)
    a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel()
    faces = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    on = pos[faces].mean(axis=1)[:, 0] > 0.55  # columns 4 to 7 are hair
    rings = hair.rings_in(pos, faces, on)
    column = np.round(xs.ravel() * (n - 1)).astype(int)
    assert (rings[column < 4] == -1).all()
    assert (rings[column == 4] == 0).all()
    assert (rings[column == 7] == 3).all()
    assert (hair.rings_in(pos, faces, np.ones(len(faces), bool)) == hair.EDGE_RINGS).all()  # nothing else: all hair


def test_cards_are_cut_where_they_leave_the_hair_or_cover_the_face(monkeypatch):
    def flat_mesh(seq, shape):
        offsets = np.array([[-0.01, 0, 0], [0, 0, 0.01], [0.01, 0, 0], [0, 0, -0.01]])
        return (seq[:, None, :3] + offsets[None]).reshape(-1, 3), np.zeros((0, 3), int)

    monkeypatch.setattr(cards, "card_mesh", flat_mesh)
    card = lambda xs: (np.stack([xs, -np.arange(len(xs), dtype=float), np.zeros(len(xs))], 1), 0)  # noqa: E731
    on_hair = lambda p: p[:, 0] < 5  # noqa: E731
    whole = card(np.zeros(8))
    leaves = card(np.array([0, 0, 0, 0, 9, 9, 0, 0.0]))  # off for two rows: ends there
    dips = card(np.array([0, 0, 0, 9, 0, 0, 0, 0.0]))  # off for one row only: kept whole
    short = card(np.array([0, 0, 9, 9, 0.0]))
    kept, dropped, trimmed = cards.trim([whole, leaves, dips, short], on_hair)
    assert [len(seq) for seq, _ in kept] == [8, 4, 8] and dropped == 1 and trimmed == 1
    over_face = lambda p: p[:, 1] < -4.5  # noqa: E731
    kept, _, trimmed = cards.trim([whole], on_hair, over_face)
    assert [len(seq) for seq, _ in kept] == [5] and trimmed == 1


def head_at(anchor, width):
    """A head with MediaPipe's points on a flat face in HairDeck's frame: eyelids and brows at their heights."""
    grid = np.stack(np.meshgrid(np.linspace(-0.5, 0.5, 22), np.linspace(-1.1, 0.1, 22)), -1).reshape(-1, 2)[:478]
    frame = np.c_[grid[:, 0] * hairfind.W, hairfind.O[1] + grid[:, 1] * hairfind.W, np.full(478, hairfind.O[2] + 0.3 * hairfind.W)]
    for k in hairfind.EYELIDS:
        frame[k, 1] = hairfind.O[1] - 0.5 * hairfind.W
    for k in hairfind.BROWS:
        frame[k, 1] = hairfind.O[1] - 0.3 * hairfind.W
    head = hairfind.Head(np.zeros((478, 3)), np.ones(478, bool), np.zeros(3), 0.0, width, np.asarray(anchor, float))
    head.points = head.to_model(frame)
    return head


def test_the_head_frame_goes_both_ways_and_the_face_is_covered_below_the_brows():
    head = head_at([0.1, 1.6, 0.05], 0.09)
    x = np.random.default_rng(0).normal(size=(20, 3))
    assert np.allclose(head.to_frame(head.to_model(x)), x)
    assert np.allclose(head.to_model(hairfind.O), head.anchor)
    covers = hairfind.over_face(head)
    face_z = hairfind.O[2] + 0.3 * hairfind.W
    at = lambda y, z: np.array([[0.0, hairfind.O[1] + y * hairfind.W, z]])  # noqa: E731
    assert covers(at(-0.8, face_z + 0.02))[0]  # in front of the mouth
    assert covers(at(-0.48, face_z + 0.02))[0]  # in front of the eyes
    assert not covers(at(-0.1, face_z + 0.02))[0]  # the forehead, above it
    assert not covers(at(-0.8, face_z - 0.2 * hairfind.W))[0]  # behind the face
    assert not covers(np.array([[2 * hairfind.W, hairfind.O[1] - 0.8 * hairfind.W, face_z]]))[0]  # beside the head


def test_a_chin_under_a_beard_that_the_neck_holds():
    """The beard is not among the head's triangles, so nothing is seen at the chin; its place in the picture is known all the same."""
    from types import SimpleNamespace

    side = np.linspace(-.5, .5, 21)
    pos = np.array([[x, y, 0.1 * y] for y in side for x in side])
    faces = np.array([t for r in range(20) for c in range(20) for k in [r * 21 + c] for t in ((k, k + 1, k + 22), (k, k + 22, k + 21))])
    held = (pos[:, 1] > -.2).astype(float)
    points = np.random.default_rng(0).uniform((300, 100), (700, 600), (478, 2))
    points[hairfind.CHIN] = (512, 900)
    points[hairfind.NOSE] = (512, 400)
    head, presence = hairfind.find_head(pos, faces, None, None, held, SimpleNamespace(find=lambda picture: (points, 1.0)))
    assert presence == 1.0 and head is not None and not head.found[hairfind.CHIN]
    assert head.chin[1] < -.2 and abs(head.chin[0]) < .02 and head.width > 0
