"""The NeDO motion for loose cloth, without NeDO: what the clothes stage hands over, the garment's mesh made ready for the
solver (welded, its joins found, short edges collapsed, unheld pieces left out), the clip's timeline and loop seam, the fit of
the cloth bones to the simulated cloth, and its tracks turned back into the same bones' places; and the cloth kept off the
arms afterwards, with the springs as with NeDO."""

import sys

import numpy as np
from conftest import STAGES, load
from test_clothes import FIGURE, dressed, skinlib, still_clip, write_figure

sys.path[:0] = [str(STAGES / "clothes")]
clothes = load("clothes")
import drape  # noqa: E402

animate = load("animate")
import clearance  # noqa: E402
import cloth  # noqa: E402
import springs  # noqa: E402
from riglib import Rig  # noqa: E402


def grid(n=6, step=0.02):
    """A flat square of n x n vertices in the xz plane, two triangles to a square, all facing up."""
    x, z = np.meshgrid(np.arange(n) * step, np.arange(n) * step)
    v = np.stack([x.ravel(), np.zeros(n * n), z.ravel()], axis=1)
    f = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            f += [(a, a + n, a + 1), (a + 1, a + n, a + n + 1)]
    return v, np.array(f)


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def turn(axis, degrees):
    """A 4 x 4 turn about an axis through the origin."""
    from scipy.spatial.transform import Rotation

    m = np.eye(4)
    m[:3, :3] = Rotation.from_rotvec(np.radians(degrees) * np.asarray(axis, float) / np.linalg.norm(axis)).as_matrix()
    return m


# -- what the clothes stage hands over ---------------------------------------------------------------------------------


def test_the_clothes_stage_hands_over_the_surface_and_the_weights_before_the_cloth_bones(tmp_path):
    model = skinlib.Model(dressed(tmp_path, hem=.04))
    before = len(model.rig.names)
    made = clothes.dress(model, 8)
    surface, old, riding = made["_surface"], made["_old"], made["_riding"]
    assert made["long_closed"]
    # one row for every vertex, any copies cut from the hem included, which are no part of the cloth's surface
    assert len(surface) == len(old) == len(model.pos)
    assert not surface[len(surface) - made["cut_vertices"]:].any()
    # the surface is the dress alone: the shins under it go with the cloth bones too, but NeDO gets no shins to simulate
    assert (made["_cloth"] | ~surface).all() and surface.sum() < made["_cloth"].sum()
    # the old weights hold everything with the model's own bones; the new ones moved the cloth onto the cloth bones
    assert old.shape[1] == before and np.allclose(old.sum(axis=1), 1, atol=1e-5)
    assert model.weights[surface][:, before:].sum(axis=1).max() > 0.99
    assert .06 < made["_knees"] < .48
    # the hem's copies ride on the simulated cloth; nothing rides that NeDO simulates, and only the cloth bones' own
    assert len(riding) == len(surface) and riding[len(riding) - made["cut_vertices"]:].all()
    assert not (riding & surface).any() and (made["_cloth"] | ~riding[:len(made["_cloth"])]).all()


# -- the garment's mesh ------------------------------------------------------------------------------------------------


def test_the_garment_is_welded_across_seams_and_joined_where_it_meets_the_rest():
    v, f = grid(4)
    # the top row is the rest of the model; a copy of a middle vertex makes a seam in the garment
    pos = np.r_[v, v[5:6]]  # vertex 16, a copy of 5 that one triangle uses
    faces = f.copy()
    first_use = np.nonzero((faces == 5).any(axis=1))[0][0]
    faces[first_use][faces[first_use] == 5] = 16
    garment = np.r_[v[:, 2] < 0.05, True]
    first, g_of, tris = drape.garment_of(pos, faces, garment)
    assert len(first) == garment.sum() - 1  # the copy is welded to its twin
    assert g_of[5] == g_of[16] and (g_of[~garment] == -1).all()
    assert garment[faces].all(axis=1).sum() == len(tris)
    # the garment's top edge (z = 0.04) meets the rest's triangles, and nowhere else
    joins = drape.joined(pos, faces, garment, first, above=-1.0)
    met = sorted(int(round(pos[first[g], 0] / 0.02)) for g in joins)
    assert met == [0, 1, 2, 3] and all(np.isclose(pos[first[g], 2], 0.04) for g in joins)
    for g, (t, slot) in joins.items():
        assert not garment[faces[t]].all() and np.allclose(pos[faces[t, slot]], pos[first[g]])


def test_short_edges_are_collapsed_and_the_surface_stays_whole():
    v, f = grid(6)
    v[14, 0] = v[15, 0] - 0.002  # one edge of 2 mm in the middle
    nv, nf = drape.collapse_short(v, f, 0.007)
    e = np.unique(np.sort(np.r_[nf[:, [0, 1]], nf[:, [1, 2]], nf[:, [2, 0]]], axis=1), axis=0, return_counts=True)
    length = np.linalg.norm(nv[e[0][:, 0]] - nv[e[0][:, 1]], axis=1)
    assert length.min() > 0.007 and (e[1] <= 2).all()
    assert len(nv) == len(v) - 1 and len(nf) == len(f) - 2
    assert (normals(nv, nf)[:, 1] > 0.9).all()  # nothing turned over
    # the edge round the square stays where it was
    rim = (np.isclose(v[:, 0], 0) | np.isclose(v[:, 0], 0.1) | np.isclose(v[:, 2], 0) | np.isclose(v[:, 2], 0.1))
    assert all(np.isclose(np.linalg.norm(nv - p, axis=1), 0).any() for p in v[rim])


def test_a_piece_nothing_holds_is_left_out():
    v, f = grid(3)
    w, g = grid(3)
    faces = np.r_[f, g + len(v)]
    attached = np.zeros(2 * len(v), bool)
    attached[0] = True
    held = drape.held_pieces(faces, 2 * len(v), attached)
    assert held[: len(v)].all() and not held[len(v):].any()


def test_the_attachment_frame_is_a_right_handed_turn():
    tri = np.array([[[0, 0, 0], [2, 0, 0], [1, 0, -3]], [[1, 1, 1], [1, 2, 1], [3, 1, 1]]], float)
    b = drape.triangle_basis(tri)
    assert np.allclose(b.transpose(0, 2, 1) @ b, np.eye(3)) and np.allclose(np.linalg.det(b), 1)
    assert np.allclose(b[0][:, 0], [1, 0, 0]) and np.allclose(b[0][:, 2], [0, 1, 0])


def test_the_nearest_place_on_the_triangles_is_found():
    v, f = grid(4)
    points = np.array([[0.031, 0.05, 0.012], [0.055, -0.02, 0.003]])
    t, bary, d = drape.closest_on_triangles(points, v, f)
    on = (bary[:, :, None] * v[f[t]]).sum(axis=1)
    assert np.allclose(on, [[0.031, 0, 0.012], [0.055, 0, 0.003]]) and np.allclose(d, [0.05, 0.02])
    # beyond the mesh's edge the place found is near, though not always the nearest
    _, _, d = drape.closest_on_triangles(np.array([[-0.01, -0.02, 0.03]]), v, f)
    assert np.hypot(0.01, 0.02) <= d[0] < 0.03


# -- the timeline, the loop and the fit --------------------------------------------------------------------------------


def test_a_looped_clip_runs_round_several_times():
    lead = drape.STILL + drape.RAMP
    order = drape.timeline(11, looped=True)
    assert (order[:lead] == -1).all() and len(order) == lead + drape.LOOPS * 10 + 1
    assert order[lead:lead + 10].tolist() == list(range(10)) and order[-1] == 0
    assert drape.timeline(11, looped=False)[lead:].tolist() == list(range(11))


def wandering(period, loops, seed=3):
    """Cloth states that go round with the clip and wander off a little more each frame, except near one frame."""
    lead = drape.STILL + drape.RAMP
    n = lead + loops * period + 1
    f = np.arange(n)
    round_ = np.sin(2 * np.pi * (f - lead) / period)
    walk = np.random.default_rng(seed).normal(scale=0.01, size=(n, 4, 3)).cumsum(axis=0)
    return round_[:, None, None] * np.ones((1, 4, 3)) + walk, lead


def test_the_loop_starts_where_the_cloth_comes_back_nearest():
    period = 12
    states, lead = wandering(period, 4)
    start, gap = drape.loop_start(states, period)
    assert lead + period <= start <= len(states) - 1 - period
    best = min(range(lead + period, len(states) - period), key=lambda s: np.linalg.norm(states[s + period] - states[s], axis=1).mean())
    assert start == best and np.allclose(gap, np.linalg.norm(states[start + period] - states[start], axis=1))


def test_a_loop_runs_on_as_simulated_and_blends_only_before_its_seam():
    period = 30
    states, lead = wandering(period, 4)
    start = lead + period + 7  # the seam falls at the clip's frame 7
    out = drape.looped_frames(states, start, period)
    assert len(out) == period + 1 and np.allclose(out[-1], out[0])
    blend = min(drape.BLEND, period // 3)
    # from the seam on, the simulation itself, in the clip's order
    for i in range(period - blend):
        assert np.allclose(out[(7 + i) % period], states[start + i])
    # just before the seam, close to what led up to the start as simulated
    before = np.linalg.norm(out[6] - states[start - 1], axis=1).max()
    assert before < 0.2 * np.linalg.norm(states[start + period - 1] - states[start - 1], axis=1).max()
    # and the cloth exactly periodic is left as it is
    exact = np.tile(states[lead:lead + period], (5, 1, 1))[: len(states) - lead]
    exact = np.r_[states[:lead], exact]
    assert np.allclose(drape.looped_frames(exact, start, period)[:period], np.roll(exact[start:start + period], 7, axis=0))


def test_the_fit_finds_the_bones_motions_again():
    # two cloth bones holding a strip between them, blended in the middle, and one body bone that moves too
    x = np.linspace(0, 1, 21)
    pos = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=1)
    pos = np.r_[pos, pos + [0, 0.1, 0]]
    s = np.clip((pos[:, 0] - 0.4) / 0.2, 0, 1)
    weights = np.zeros((len(pos), 3))
    weights[:, 1], weights[:, 2] = 1 - s, s
    weights[:3, 0], weights[:3, 1] = 0.5, 0.5
    truth = np.stack([turn([0, 1, 0], 10), turn([0, 0, 1], 25), turn([1, 0, 0], -30)])
    truth[1, :3, 3], truth[2, :3, 3] = [0.05, 0, 0], [0, 0.1, -0.05]
    blend = np.einsum("vb,bij->vij", weights, truth)
    target = np.einsum("vij,vj->vi", blend[:, :3, :3], pos) + blend[:, :3, 3]
    start = np.stack([truth[0], np.eye(4), np.eye(4)])
    m = drape.fit_bones(pos, weights, start, [1, 2], np.arange(len(pos)), target, sweeps=30)
    assert np.allclose(m[0], truth[0])
    blend = np.einsum("vb,bij->vij", weights, m)
    assert np.abs(np.einsum("vij,vj->vi", blend[:, :3, :3], pos) + blend[:, :3, 3] - target).max() < 1e-3


def test_kabsch_finds_a_rigid_motion():
    rng = np.random.default_rng(2)
    p = rng.normal(size=(30, 3))
    m = turn([1, 2, 3], 40)
    m[:3, 3] = [1, -2, 0.5]
    q = p @ m[:3, :3].T + m[:3, 3]
    assert np.allclose(drape.kabsch(p, q, np.ones(len(p))), m)


# -- back on the bones -------------------------------------------------------------------------------------------------


def test_the_tracks_put_the_cloth_bones_where_the_fit_put_them(tmp_path):
    chain = [("Cloth1", "Hips", (0, .48, .12), (0, .36, .12)), ("Cloth2", "Cloth1", (0, .36, .12), (0, .22, .12))]
    rig = Rig(write_figure(tmp_path / "skirted.glb", FIGURE + chain))
    frames = 7
    hips = np.stack([np.zeros(frames), np.full(frames, .5), np.linspace(0, .2, frames)], axis=1)
    clip = still_clip(rig, hips)
    world = springs._posed(rig, clip)
    bones = [rig.names.index("Cloth1"), rig.names.index("Cloth2")]
    # each cloth bone turned and moved its own way in each frame, apart from its parent
    wanted = world[:, bones].copy()
    for t in range(frames):
        for n, k in enumerate(bones):
            m = turn([1, n, 2 - t], 8 * t + 5 * n)
            m[:3, 3] = [0.01 * t, -0.02 * n, 0.03]
            wanted[t, n] = m @ wanted[t, n]
    turns, places = cloth.as_tracks(rig, world, wanted, bones)
    clip["tracks"].update(turns)
    clip["place"].update(places)
    assert np.allclose(springs._posed(rig, clip)[:, bones], wanted, atol=1e-9)
    for q in turns.values():  # no flips from one frame to the next
        assert ((q[1:] * q[:-1]).sum(axis=1) > 0).all()


def test_what_rides_on_the_cloth_moves_with_it():
    v, f = grid(4)
    tri, bary = f[[2, 6]], np.array([[0.2, 0.5, 0.3], [1 / 3, 1 / 3, 1 / 3]])
    offset = np.array([[0.0, 0.0, 0.01], [0.004, -0.002, -0.03]])
    at_rest = drape.carried_by(v, tri, bary, offset)
    # the offset in the triangle's frame: along its first edge (+z here), across it (+x), and off its face (+y, up)
    on = (bary[:, :, None] * v[tri]).sum(axis=1)
    assert np.allclose(at_rest - on, [[0, 0.01, 0], [-0.002, -0.03, 0.004]])
    # the cloth turned and moved over three frames: what rides on it turns and moves the same
    moves = [turn([1, 2, 0], 30 * t) for t in range(3)]
    for m in moves:
        m[:3, 3] = [0.1, -0.2, 0.05]
    states = np.stack([v @ m[:3, :3].T + m[:3, 3] for m in moves])
    carried = drape.carried_by(states, tri, bary, offset)
    assert carried.shape == (3, 2, 3)
    for t, m in enumerate(moves):
        assert np.allclose(carried[t], at_rest @ m[:3, :3].T + m[:3, 3])


def test_legs_count_under_the_cloth_only_when_they_reach_up_towards_the_knees():
    names = ["Hips", "LeftUpLeg", "LeftLeg", "LeftFoot"]
    knees = 0.5
    # a shin from the floor to the knee, and a shoe at the floor; the dress over them, and a rim riding on it
    pos = np.array([[0, y, 0] for y in (0.0, 0.1, 0.2, 0.3, 0.4)] + [[0, 0.02, 0.1], [0.2, 0.3, 0], [0.2, 0.05, 0]])
    held = np.zeros((len(pos), 4))
    held[:5, 2], held[5, 3], held[6:, 1] = 1, 1, 1
    garment = np.zeros(len(pos), bool)
    garment[6] = True
    riding = np.zeros(len(pos), bool)
    riding[7] = True
    assert drape.legs_under(pos, garment, riding, held, names, knees)
    # the dancer: no shin, only the shoe, and the rim; the rim's legs' weights do not make it a leg
    shoe_only = np.r_[False, False, False, False, False, True, True, True]
    held[7, 2], held[7, 1] = 1, 0
    assert not drape.legs_under(pos[shoe_only], garment[shoe_only], riding[shoe_only], held[shoe_only], names, knees)
    # a stub of shin under the ankle is no leg either
    stub = np.r_[True, True, False, False, False, True, True, True]
    assert not drape.legs_under(pos[stub], garment[stub], riding[stub], held[stub], names, knees)


def test_every_clip_keys_every_bone_any_clip_keys():
    nodes = [{"translation": [0, 1, 0]}, {"rotation": [0, 0, 0.6, 0.8]}, {}]
    walk = {"frames": 3, "tracks": {1: np.ones((3, 4))}, "place": {0: np.zeros((3, 3)), 2: np.full((3, 3), 5.0)}}
    jog = {"frames": 2, "tracks": {2: np.ones((2, 4))}, "place": {0: np.ones((2, 3))}}
    animate.keyed_alike(nodes, [0, 1, 2], [walk, jog])
    # the walk moved bone 2 out of place: the jog holds it at its rest, and bone 1's turn too
    assert np.allclose(jog["place"][2], [[0, 0, 0]] * 2) and np.allclose(jog["tracks"][1], [[0, 0, 0.6, 0.8]] * 2)
    assert np.allclose(walk["tracks"][2], [[0, 0, 0, 1]] * 3) and np.allclose(jog["place"][0], 1)
    assert set(walk["place"]) == set(jog["place"]) and set(walk["tracks"]) == set(jog["tracks"])


# -- the arms ----------------------------------------------------------------------------------------------------------


def test_the_arms_are_capsules_as_wide_as_their_own_skin():
    from types import SimpleNamespace

    names = ["LeftArm", "LeftForeArm", "LeftHand", "LeftHandMiddle1", "LeftHandMiddle4"]
    heads = np.array([[.1, 1, 0], [.35, 1, 0], [.6, 1, 0], [.7, 1, 0], [.78, 1, 0]])
    t = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    pos, owner = [], []
    for k, (r, a, b) in enumerate([(.03, .1, .35), (.025, .35, .6), (.015, .6, .78)]):
        for x in np.linspace(a, b, 10):
            pos += [[x, 1 + r * np.cos(s), r * np.sin(s)] for s in t]
            owner += [k] * len(t)
    # a wide cuff of cloth round the forearm, which is no part of the arm
    cuff = [[x, 1 + .09 * np.cos(s), .09 * np.sin(s)] for x in np.linspace(.4, .55, 5) for s in t]
    pos, owner = np.array(pos + cuff), np.array(owner + [1] * len(cuff))
    weights = np.zeros((len(pos), len(names)))
    weights[np.arange(len(pos)), owner] = 1
    cloth = np.r_[np.zeros(len(pos) - len(cuff), bool), np.ones(len(cuff), bool)]
    rig = SimpleNamespace(names=names, heads=heads, positions=pos, weights=weights)
    made = clothes.arm_capsules(rig, cloth)
    # the hand reaches to the fingertip; the right arm is not there and gets none
    assert [(a, b) for a, b, _ in made] == [("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand"),
                                            ("LeftHand", "LeftHandMiddle4")]
    assert np.allclose([r for _, _, r in made], [.03, .025, .015], atol=1e-3)


def test_the_arms_get_tubes_too_and_the_feet_none():
    names = ["LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandIndex4"]
    heads = np.array([[.1, .9, 0], [.1, .5, 0], [.1, .1, 0], [.1, 0, .1],
                      [.2, 1.4, 0], [.45, 1.4, 0], [.7, 1.4, 0], [.85, 1.4, 0]])
    colliders = [(0, 1, .06), (1, 2, .05), (2, 3, .04), (4, 5, .03), (5, 6, .03), (6, 7, .02)]
    tubes = drape.body_tubes(heads, names, colliders, np.array([[5.0, 5.0, 5.0]]))
    assert [names[k] for k, _, _ in tubes] == ["LeftUpLeg", "LeftLeg", "LeftArm", "LeftForeArm", "LeftHand"]


def test_an_arm_tube_is_no_wider_than_an_arm_whatever_the_sleeve():
    names = ["LeftUpLeg", "LeftLeg", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandIndex4"]
    heads = np.array([[.1, .9, 0], [.1, .5, 0], [.2, 1.4, 0], [.45, 1.4, 0], [.7, 1.4, 0], [.85, 1.4, 0]])
    # a bell sleeve made the forearm's capsule 7.5 cm; the legs, and the arms within an arm's width, keep theirs
    colliders = [(0, 1, .09), (2, 3, .045), (3, 4, .075), (4, 5, .05)]

    def radius(v):
        return np.linalg.norm(v[0] - v[-2])

    tubes = drape.body_tubes(heads, names, colliders, np.array([[5.0, 5.0, 5.0]]), height=1.7)
    assert np.allclose([radius(v) for _, v, _ in tubes], [.09, .045, .022 * 1.7, .02 * 1.7])
    unknown = drape.body_tubes(heads, names, colliders, np.array([[5.0, 5.0, 5.0]]))
    assert np.allclose([radius(v) for _, v, _ in unknown], [.09, .045, .075, .05])


def test_an_arm_tube_narrows_where_it_comes_near_a_leg_or_the_floor():
    leg = drape.tube(np.array([0, .5, 0.]), np.array([0, .1, 0.]), .05)[0]
    arm = drape.tube(np.array([.08, .3, 0.]), np.array([.3, .3, 0.]), .03)[0]
    low = drape.tube(np.array([1, .03, 0.]), np.array([1.2, .03, 0.]), .03)[0]
    out = drape.narrowed([leg, arm, low], [False, True, True], floor=0.0, room=.02)
    assert out[0] is leg  # the legs stay as they are

    def widths(v):
        rings = v[:-2].reshape(-1, 16, 3)
        return np.linalg.norm(rings - rings.mean(axis=1, keepdims=True), axis=2).mean(axis=1)

    # next to the leg, 8 cm from its middle: 1 cm is left between the leg and the room; far from it, the whole arm
    w = widths(out[1])
    assert np.isclose(w[0], .01, atol=1e-4) and np.isclose(w[-1], .03) and (np.diff(w) >= -1e-9).all()
    assert np.allclose(out[1][-2:], arm[-2:])  # the ends' middles stay where they are
    # 3 cm off the floor all along it: narrowed to a third, no less
    assert np.allclose(widths(out[2]), .01, atol=1e-4)
    deep = drape.narrowed([leg, drape.tube(np.array([.04, .3, 0.]), np.array([.3, .3, 0.]), .03)[0]], [False, True], 0.0, .02)
    assert np.isclose(widths(deep[1])[0], drape.NARROWEST * .03)


# -- the cloth kept off the arms ---------------------------------------------------------------------------------------


def test_cloth_inside_an_arm_goes_straight_out_from_its_bone():
    world = np.tile(np.eye(4), (2, 1, 1))
    world[1, :3, 3] = [1, 0, 0]  # an arm along x, 5 cm thick
    v = np.array([[.5, .02, 0], [.5, 0, .049], [.5, .052, 0], [.5, .06, 0], [-.01, 0, 0], [.5, .01, 0]])
    on_cloth = np.array([True, True, True, True, True, False])
    out, deepest, went, share = clearance.pushed_out(v, world, [(0, 1, .05)], on_cloth, .005)
    # inside, and in the room beyond, out to the room's edge; further out, past the shoulder, or skin: left be
    assert went.tolist() == [True, True, True, False, False, False]
    assert np.allclose(out[:3], [[.5, .055, 0], [.5, 0, .055], [.5, .055, 0]]) and np.allclose(out[3:], v[3:])
    assert np.isclose(deepest, .03)
    assert np.allclose(share[:3], [1, 1, .6])
    assert clearance.pushed_out(v[3:5], world, [(0, 1, .05)], on_cloth[3:5], .005)[1] == -np.inf


def test_a_steady_correction_stays_and_a_loop_is_smoothed_round_its_seam():
    frames = 13
    delta = np.tile(np.eye(4), (frames, 2, 1, 1))
    delta[:, 0] = turn([0, 0, 1], 20)
    delta[:, 0, :3, 3] = [.01, 0, 0]
    delta[1, 1] = turn([1, 0, 0], 30)  # one bone corrected in one frame, by the loop's seam
    out = clearance.smoothed(delta, looped=False)
    assert np.allclose(out[:, 0], delta[:, 0])
    assert 0 < np.degrees(np.arccos((np.trace(out[1, 1, :3, :3]) - 1) / 2)) < 30
    assert np.allclose(out[-3, 1], np.eye(4))
    # looped, the last frame is the first again: the correction reaches round to the end
    assert not np.allclose(clearance.smoothed(delta, looped=True)[-3, 1], np.eye(4))


def test_a_vertex_that_counts_more_is_fitted_closer():
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1.]])
    weights = np.ones((len(pos), 1))
    target = pos.copy()
    target[4] += [0, 0, .3]  # one vertex wanted elsewhere, the rest where they are

    def miss(importance):
        m = drape.fit_bones(pos, weights, np.eye(4)[None], [0], np.arange(len(pos)), target, importance=importance)
        return np.linalg.norm(pos[4] @ m[0, :3, :3].T + m[0, :3, 3] - target[4])

    assert miss(np.array([1, 1, 1, 1, 100.])) < miss(None) / 5


def reaching_into_the_skirt(tmp_path, held=6):
    """The dressed figure leaning left, its left arm lowered into the skirt over 6 frames and held there."""
    from scipy.spatial.transform import Rotation
    from test_clothes import clothes as clothes_stage

    model = skinlib.Model(dressed(tmp_path, hem=.25))
    clothes_stage.dress(model, 8)
    skinlib.write(model, tmp_path / "clothed.glb")
    rig = Rig(tmp_path / "clothed.glb")
    bones = cloth.cloth_bones(rig)
    # the block figure has no skin on its arms to measure: capsules as the clothes stage would write them
    rig.doc["nodes"][rig.joint_nodes[bones[0]]]["extras"]["colliders"] += [["LeftArm", "LeftForeArm", .03],
                                                                           ["LeftForeArm", "LeftHand", .03]]
    ramp = np.r_[np.linspace(0, 1, 6), np.ones(held)][:, None]
    turns = {"Spine": Rotation.from_euler("z", -25 * ramp, degrees=True).as_quat(),
             "LeftArm": Rotation.from_euler("z", -60 * ramp, degrees=True).as_quat()}
    return rig, still_clip(rig, np.tile([0, .5, 0], (len(ramp), 1)), turns)


def in_the_arms(rig, clip):
    """How deep the cloth goes into the arms in each frame (0 when it is out)."""
    bones = cloth.cloth_bones(rig)
    on = rig.weights[:, bones].sum(axis=1) > .5
    deep = []
    for posed in springs._posed(rig, clip):
        moved = posed @ np.linalg.inv(rig.rest_world)
        v = springs.skinned(rig, rig.weights, moved[:, :3, :3], posed[:, :3, 3])
        deep.append(max(clearance.pushed_out(v, posed, clearance.arm_capsules(rig, bones), on, 0.0)[1], 0.0))
    return np.array(deep)


def test_a_hand_in_the_skirt_is_kept_out_and_the_cloth_held_still_while_it_stays(tmp_path):
    rig, clip = reaching_into_the_skirt(tmp_path)
    bones = cloth.cloth_bones(rig)
    assert clearance.arm_capsules(rig, bones) == [(rig.names.index("LeftArm"), rig.names.index("LeftForeArm"), .03),
                                                  (rig.names.index("LeftForeArm"), rig.names.index("LeftHand"), .03)]
    before = springs._posed(rig, clip)
    deep = in_the_arms(rig, clip)
    assert deep.max() > .01 and (deep > .01).sum() == 7
    kept = clearance.keep_off_arms(rig, clip, looped=False)
    assert kept["frames_kept_off"] >= 7 and kept["arms_in_mm"][0] > 15 and kept["arms_in_mm"][1] < 1
    assert in_the_arms(rig, clip).max() < .001
    # only the cloth bones get new tracks; while the arm is held still, so is the cloth
    assert set(clip["place"]) - {rig.names.index("Hips")} <= set(bones)
    world = springs._posed(rig, clip)[:, bones]
    assert np.abs(world[-1] - world[-3]).max() < 1e-3
    # the skirt's far side, nowhere near the arm, stays where it hung
    right = [k for k in bones if rig.rest_world[k, 0, 3] < -.05]
    assert len(right) >= 8 and np.abs(springs._posed(rig, clip)[:, right, :3, 3] - before[:, right, :3, 3]).max() < .01


def test_no_arms_nothing_to_keep_off(tmp_path):
    rig, clip = reaching_into_the_skirt(tmp_path)
    rig.doc["nodes"][rig.joint_nodes[cloth.cloth_bones(rig)[0]]]["extras"]["colliders"] = [["LeftUpLeg", "LeftLeg", .04]]
    tracks = {k: q.copy() for k, q in clip["tracks"].items()}
    assert clearance.keep_off_arms(rig, clip, looped=False) == {}
    assert all(np.array_equal(clip["tracks"][k], q) for k, q in tracks.items())


def test_a_leg_narrows_only_where_the_cloth_is_near():
    """One width for all of it, and the point where a dress lies close to the hip made the whole thigh thin."""
    heads, names = np.array([[0.0, .5, 0.0], [0.0, .1, 0.0]]), ["LeftUpLeg", "LeftLeg"]
    close, far = [.03, .42, 0.0], [.2, .2, 0.0]
    (_, v, f), = drape.body_tubes(heads, names, [(0, 1, .08)], np.array([close, far]))
    rings = v[:-2].reshape(drape.ROWS, -1, 3)
    wide = np.linalg.norm(rings[:, :, [0, 2]], axis=2)
    assert np.allclose(wide, wide[:, :1])  # each ring round
    assert np.isclose(wide[0, 0], drape.TUBE_INSET * .03) and np.allclose(wide[2:, 0], .08)
    edges = np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()  # still closed
