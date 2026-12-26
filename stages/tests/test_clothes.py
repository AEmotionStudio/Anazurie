"""The clothes stage, which needs no models: finding loose cloth below the hips, the chains hung in it and their binding,
the hem cut from the ankles, and what the springs do with what it writes (the legs kept out, the swing held, the cloth
carried as the legs carried it)."""

import sys

import numpy as np
import pytest
from conftest import FIGURE, STAGES, load, write_figure
from riglib import Rig, welded

sys.path[:0] = [str(STAGES / "clothes"), str(STAGES / "face")]
clothes = load("clothes")
import clothfind  # noqa: E402
import skinlib  # noqa: E402

load("animate")
import springs  # noqa: E402

FRAMES = 61


def tube(cx, cz, r, top, bottom, rows, around=24):
    """An open tube standing upright, its vertices row by row from the top."""
    a = np.arange(around) * 2 * np.pi / around
    ys = np.linspace(top, bottom, rows)
    v = np.array([[cx + r * np.sin(t), y, cz + r * np.cos(t)] for y in ys for t in a])
    f = []
    for i in range(rows - 1):
        for j in range(around):
            p, q = i * around + j, i * around + (j + 1) % around
            f += [(p, p + around, q), (q, p + around, q + around)]
    return v, np.array(f)


def dressed(tmp_path, hem=None, held_by_hips=False, cape=False, cape_top=.49, drawn_in=False, in_one_piece=False):
    """The block figure's bones with a body of tubes: two legs from the hips to the ankles and, when `hem` is given, a
    skirt round both from the hips down to that height. The skirt's left half is held by the left leg, the right half
    by the right (or all of it by the hips). `cape`: one that hangs lower than the skirt, its back drawn in along the middle, from
    `cape_top` down. `drawn_in`: the skirt's hem goes in between the feet, in front and behind, and no legs are modelled under it.
    `in_one_piece`: trousers that are one down to `hem`, with a deep fold between the legs all the way."""
    model = skinlib.Model(write_figure(tmp_path / "figure.glb"))
    names = model.rig.names
    parts = []
    for side, x in (() if drawn_in else (("Left", .08), ("Right", -.08))):
        v, f = tube(x, 0, .035, hem if in_one_piece else .48, .05, 44, 16)
        bones = np.where(v[:, 1] > .27, names.index(f"{side}UpLeg"), names.index(f"{side}Leg"))
        parts.append((v, f, bones))
    v, f = tube(0, 0, .1, .2, .1, 6, 16)  # the belly, above the slices
    parts.append((v, f, np.full(len(v), names.index("Spine"))))
    if hem is not None:
        v, f = tube(0, 0, .16, .49, hem, int(round((.49 - hem) / .01)) + 1, 32)
        if drawn_in:
            v[:, 2] -= np.sign(v[:, 2]) * .06 * np.exp(-(v[:, 0] / .05) ** 2) * (v[:, 1] < .12)
        if in_one_piece:
            v[:, 2] -= np.sign(v[:, 2]) * .1 * np.exp(-(v[:, 0] / .05) ** 2)
        knee = v[:, 1] > .27
        bones = np.where(v[:, 0] >= 0, np.where(knee, names.index("LeftUpLeg"), names.index("LeftLeg")),
                         np.where(knee, names.index("RightUpLeg"), names.index("RightLeg")))
        parts.append((v, f, np.full(len(v), names.index("Hips")) if held_by_hips else bones))
    if cape:
        v, f = tube(0, 0, .22, cape_top, .12, int(round((cape_top - .12) / .01)) + 1, 32)
        v[:, 2] += .08 * np.exp(-(v[:, 0] / .08) ** 2) * (v[:, 2] < 0)
        f = f[(v[f][:, :, 2] < .1).all(axis=1)]  # open in front
        parts.append((v, f, np.where(v[:, 0] >= 0, names.index("LeftUpLeg"), names.index("RightUpLeg"))))
    pos, faces, weights, start = [], [], [], 0
    for v, f, bones in parts:
        pos.append(v)
        faces.append(f + start)
        w = np.zeros((len(v), len(names)))
        w[np.arange(len(v)), bones] = 1
        weights.append(w)
        start += len(v)
    model.pos, model.faces, model.weights = np.concatenate(pos), np.concatenate(faces), np.concatenate(weights)
    model.normals = skinlib.vertex_normals(model.pos, model.faces)
    model.uv = model.pos[:, :2] % 1.0
    model.tangents = None
    skinlib.add_bones(model, names.index("Hips"), [])  # no new bones, only the skin to write
    skinlib.write(model, tmp_path / "dressed.glb")
    return tmp_path / "dressed.glb"


def found(path):
    rig = Rig(path)
    return rig, clothfind.classify(rig, welded(rig.positions))


def test_a_skirt_is_cloth_and_the_legs_under_it_are_not(tmp_path):
    rig, f = found(dressed(tmp_path, hem=.25))
    skirt = np.linalg.norm(rig.positions[:, [0, 2]], axis=1) > .15
    assert f.cloth[skirt].mean() > 0.95
    assert not f.cloth[~skirt].any()
    assert not f.pelvis and not f.long_closed


def test_a_cape_round_a_skirt_does_not_make_it_a_pelvis(tmp_path):
    rig, f = found(dressed(tmp_path, hem=.25, cape=True))
    legs = np.linalg.norm(np.abs(rig.positions[:, [0, 2]]) - [.08, 0], axis=1) < .05
    below = (rig.positions[:, 1] < f.top) & np.isin(np.arange(len(legs)), rig.faces)  # some of the cape's are of no triangle
    assert not f.pelvis
    assert f.cloth[~legs & below].mean() > 0.95 and not f.cloth[legs].any()


def test_a_cape_from_above_the_waist_hangs_from_the_hips_and_a_skirt_does_not(tmp_path):
    """Bound to the thighs behind it, the cape's edge was pulled apart with each step."""
    path = dressed(tmp_path, hem=.25, cape=True)
    model = skinlib.Model(path)
    rig, where = found(path)
    assert not clothfind.find_cape(rig, welded(rig.positions), where.cloth).any()  # it begins below the waist here

    # the same cape, a leg touching it (they were taken for the coat of a pirate, whose feet came off), taken up to the shoulders
    lifted = rig.positions[:, 1].copy()
    back = np.zeros(len(lifted), bool)
    back[-38 * 32:] = True  # the cape's own vertices come last
    model.pos[back, 1] = .12 + (lifted[back] - .12) * (.85 - .12) / (.49 - .12)
    rig.positions = model.rig.positions = model.pos.copy()
    leg = np.nonzero(rig.weights[:, model.rig.names.index("LeftUpLeg")] > .5)[0][:2]
    low = np.nonzero(back & (model.pos[:, 1] < .4) & (model.pos[:, 2] < -.1))[0][:1]
    rig.faces = np.concatenate([rig.faces, [[leg[0], leg[1], low[0]]]])
    cape = clothfind.find_cape(rig, welded(rig.positions), where.cloth | back)
    assert cape[back & (model.pos[:, 1] < .5) & np.isin(np.arange(len(back)), rig.faces)].all() and not cape[~back].any()

    names = model.rig.names
    legs = [k for k, name in enumerate(names) if name.endswith(("UpLeg", "Leg"))]
    before = model.weights.copy()
    clothes.hang_from_hips(model, cape)
    for weights in (model.weights, model.rig.weights):
        assert np.allclose(weights[cape][:, legs], 0) and np.allclose(weights[cape].sum(axis=1), 1)
        assert np.allclose(weights[~cape], before[~cape])


def test_nedo_gets_the_cape_and_the_skirt_under_it_keeps_its_springs(tmp_path):
    """Simulated together they tangled, and the thighs came out between the folds of the skirt."""
    model = skinlib.Model(dressed(tmp_path, hem=.25, cape=True, cape_top=.75))
    before = len(model.rig.names)
    made = clothes.dress(model, 8)
    far = np.linalg.norm(model.pos[:, [0, 2]], axis=1)
    front = np.isclose(far, .16, atol=1e-4) & (model.pos[:, 2] > .1)  # where the cape is open, only the skirt
    skirt = front & (model.pos[:, 1] < .3)
    surface = made["_surface"]
    assert surface.any() and skirt.any() and not surface[front].any()
    assert made["cape_vertices"] > 0
    # no bone holds both, and each has some
    held_cape, held_skirt = (model.weights[rows][:, before:].sum(axis=0) > 0 for rows in (surface, skirt))
    assert held_cape.any() and held_skirt.any() and not (held_cape & held_skirt).any()
    names = model.rig.names
    thighs = [names.index("LeftUpLeg"), names.index("RightUpLeg")]
    top = front & (model.pos[:, 1] > .47)
    assert model.weights[top][:, thighs].sum(axis=1).min() > .5  # the skirt still goes with the thighs


def test_a_fold_of_a_skirt_with_few_points_is_cloth(tmp_path):
    """A light mesh gives a fold points only at the hips and the hem: dropped as too small, it stayed on the thigh."""
    rig, _ = found(dressed(tmp_path, hem=.25))
    count = len(rig.positions)
    fold = np.array([[x, y, .19] for y in (.52, .28, .26) for x in (.02, .06, .10)])
    rig.positions = np.concatenate([rig.positions, fold])
    rig.weights = np.concatenate([rig.weights, np.tile(np.eye(len(rig.names))[rig.names.index("LeftUpLeg")], (9, 1))])
    squares = count + np.array([[r * 3 + c, r * 3 + 3 + c, r * 3 + c + 1, r * 3 + c + 4] for r in range(2) for c in range(2)])
    rig.faces = np.concatenate([rig.faces, squares[:, [0, 1, 2]], squares[:, [2, 1, 3]]])
    cloth = clothfind.classify(rig, welded(rig.positions)).cloth
    assert cloth[count + 3:count + 6].all() and not cloth[count:count + 3].any()  # above the hips' joints nothing is called cloth


def test_legs_alone_have_no_cloth(tmp_path):
    _, f = found(dressed(tmp_path))
    assert not f.cloth.any() and f.run == 0


def test_a_skirt_the_hips_hold_is_a_round_body(tmp_path):
    _, f = found(dressed(tmp_path, hem=.25, held_by_hips=True))
    assert f.pelvis and not f.cloth.any()


def test_a_dress_to_the_floor_is_closed_and_takes_the_legs_below_the_knees(tmp_path):
    model = skinlib.Model(dressed(tmp_path, hem=.04))
    made = clothes.dress(model, 8)
    assert made["long_closed"] and made["max_angle"] == clothes.LONG_SWING and made["carry"] == clothes.LONG_CARRY
    cloth = made["_cloth"]
    knees = (.48 + .05) / 2
    shins = (np.linalg.norm(np.abs(model.pos[:, [0, 2]]) - [.08, 0], axis=1) < .05) & (model.pos[:, 1] < knees - .01)
    assert cloth[shins].all()


def test_a_robe_that_goes_in_between_the_boots_is_no_pelvis(tmp_path):
    _, f = found(dressed(tmp_path, hem=.04, drawn_in=True))
    assert not f.pelvis and f.long_closed and f.cloth.sum() > 500


@pytest.mark.parametrize("hem", (.25, .22))
def test_trousers_in_one_piece_to_below_the_knees_are_no_skirt(tmp_path, hem):
    _, f = found(dressed(tmp_path, hem=hem, in_one_piece=True))
    assert f.run > clothfind.PELVIS_BANDS and f.pelvis and not f.cloth.any()


def test_chains_hang_all_round_a_skirt_and_the_binding_is_whole(tmp_path):
    model = skinlib.Model(dressed(tmp_path, hem=.25))
    before = len(model.rig.names)
    made = clothes.dress(model, 8)
    assert made["chains"] == 8 and made["directions"] == [0, 45, 90, 135, 180, 225, 270, 315]
    assert not made["long_closed"] and made["max_angle"] == clothes.SWING
    skinlib.write(model, tmp_path / "clothed.glb")
    rig = Rig(tmp_path / "clothed.glb")
    hips = rig.names.index("Hips")
    new = rig.names[before:]
    assert new[0] == "cloth_01_01" and all(n.startswith("cloth_") for n in new)
    roots = [k for k in range(before, len(rig.names)) if rig.parents[k] == hips]
    assert len(roots) == 8
    assert np.allclose(rig.weights.sum(axis=1), 1, atol=1e-5)
    # the skirt's hem follows the cloth bones; the legs keep their own
    hem = rig.positions[:, 1] < .27
    skirt = np.linalg.norm(rig.positions[:, [0, 2]], axis=1) > .15
    assert rig.weights[skirt & hem][:, before:].sum(axis=1).min() > 0.99
    assert not rig.weights[~skirt][:, before:].any()
    extras = rig.doc["nodes"][rig.joint_nodes[roots[0]]]["extras"]
    # the legs as wide as their skin; the feet hold none of their own here, so they are no wider than half the hips
    assert [c[:2] for c in extras["colliders"]] == [[f"{s}{a}", f"{s}{b}"] for s in ("Left", "Right")
                                                    for a, b in (("UpLeg", "Leg"), ("Leg", "Foot"), ("Foot", "ToeBase"))]
    radius = {(c[0], c[1]): c[2] for c in extras["colliders"]}
    assert all(.035 < radius[(f"{s}{a}", f"{s}{b}")] < .05 for s in ("Left", "Right") for a, b in (("UpLeg", "Leg"), ("Leg", "Foot")))
    assert all(r <= .08 + 1e-6 for r in radius.values())
    carried = extras["carried"]
    assert abs(sum(w for _, w in carried) - 1) < 0.02 and "Hips" in [b for b, _ in carried]


def test_no_legs_no_clothes(tmp_path):
    names = [b[0].replace("UpLeg", "Thigh") for b in FIGURE]
    model = skinlib.Model(write_figure(tmp_path / "figure.glb", names=names))
    assert "reason" in clothes.dress(model, 8)


def test_the_hem_is_cut_from_the_ankles_below_the_knees_only():
    class Mesh:
        pass

    # a strip of two squares one above the other: the upper one above the knees, the lower below; the cloth is the
    # right-hand column, joined to the left-hand one
    mesh = Mesh()
    mesh.pos = np.array([[0, 1.0, 0], [1, 1.0, 0], [0, .5, 0], [1, .5, 0], [0, 0, 0], [1, 0, 0]], float)
    mesh.faces = np.array([[0, 2, 1], [1, 2, 3], [2, 4, 3], [3, 4, 5]])
    mesh.weights = np.eye(6)
    mesh.normals, mesh.tangents, mesh.uv = np.zeros((6, 3)), None, np.zeros((6, 2))
    cloth = np.array([False, True, False, True, False, True])
    assert clothes.cut_hem(mesh, cloth, below=.4) == 1  # the left-hand vertex at the bottom
    assert len(mesh.pos) == 7 and len(mesh.weights) == 7 and len(mesh.uv) == 7
    assert np.allclose(mesh.pos[6], mesh.pos[4])
    # the triangles holding cloth use the copy below the knees; above them the cloth is still joined to the rest
    assert mesh.faces[2].tolist() == [2, 6, 3] and mesh.faces[3].tolist() == [3, 6, 5]
    assert mesh.faces[:2].tolist() == [[0, 2, 1], [1, 2, 3]]


# -- what the springs do with it -------------------------------------------------------------------------------------


SKIRT = [("Cloth1", "Hips", (0, .48, .12), (0, .36, .12)), ("Cloth2", "Cloth1", (0, .36, .12), (0, .22, .12))]


def skirted(tmp_path, root_extras=None, carried=None):
    path = write_figure(tmp_path / "skirted.glb", FIGURE + SKIRT)
    rig = Rig(path)
    for name, extras in (("Cloth1", root_extras), ("Cloth2", carried)):
        if extras:
            rig.doc["nodes"][rig.joint_nodes[rig.names.index(name)]]["extras"] = extras
    return rig


def still_clip(rig, hips, turns=None):
    tracks = {k: np.tile([0.0, 0.0, 0.0, 1.0], (len(hips), 1)) for k, name in enumerate(rig.names) if not name.startswith("Cloth")}
    for name, q in (turns or {}).items():
        tracks[rig.names.index(name)] = q
    return {"frames": len(hips), "tracks": tracks, "place": {rig.names.index("Hips"): np.asarray(hips, float)}}


def cloth_end(rig, made):
    tip = rig.names.index("Cloth2")
    local = np.linalg.inv(rig.rest_world[tip]) @ [*springs._reach(rig, tip), 1.0]
    return np.einsum("fij,j->fi", springs._posed(rig, made)[:, tip], local)[:, :3]


def run_back(frames):
    """The hips run backwards and stop: the cloth in front flies forward, then settles."""
    z = np.r_[np.linspace(0.0, -0.3, frames // 3), np.full(frames - frames // 3, -0.3)]
    return np.stack([np.zeros(frames), np.full(frames, .5), z], axis=1)


def test_the_swing_is_held_to_the_largest_angle(tmp_path):
    hips = run_back(FRAMES)
    free = skirted(tmp_path)
    made = still_clip(free, hips)
    springs.swing(free, made, springs.loose_bones(free, [made]), looped=False)
    held = skirted(tmp_path, {"max_angle": 4})
    made_held = still_clip(held, hips)
    springs.swing(held, made_held, springs.loose_bones(held, [made_held]), looped=False)

    def widest(rig, made):
        q = np.array(made["tracks"][rig.names.index("Cloth1")])
        return np.degrees(2 * np.arccos(np.clip(np.abs(q[:, 3]), 0, 1))).max()

    assert widest(free, made) > 8
    assert widest(held, made_held) < 4.2
    # the limit is the whole chain's, not only its first bone's
    q = np.array(made_held["tracks"][held.names.index("Cloth2")])
    assert np.degrees(2 * np.arccos(np.clip(np.abs(q[:, 3]), 0, 1))).max() < 8.4


def test_the_cloth_is_kept_out_of_the_legs(tmp_path):
    # the left thigh swings forward into the cloth hanging in front of it
    rig = skirted(tmp_path, {"colliders": [["LeftUpLeg", "LeftLeg", .1]]})
    angle = np.radians(np.r_[np.linspace(0, 80, 20), np.full(FRAMES - 20, 80)])
    lift = np.stack([np.sin(-angle / 2), np.zeros(FRAMES), np.zeros(FRAMES), np.cos(angle / 2)], axis=1)
    made = still_clip(rig, [(0.0, .5, 0.0)] * FRAMES, {"LeftUpLeg": lift})
    springs.swing(rig, made, springs.loose_bones(rig, [made]), looped=False)
    posed = springs._posed(rig, made)
    a, b = posed[:, rig.names.index("LeftUpLeg"), :3, 3], posed[:, rig.names.index("LeftLeg"), :3, 3]
    for p in (posed[:, rig.names.index("Cloth2"), :3, 3], cloth_end(rig, made)):
        u = np.clip(((p - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1), 0, 1)
        gap = np.linalg.norm(p - (a + u[:, None] * (b - a)), axis=1)
        assert gap.min() > .1 - 1e-3


def test_carried_cloth_goes_where_the_leg_takes_it(tmp_path):
    # the cloth's end, carried wholly by the left thigh, goes with it when it lifts; without, it stays down
    angle = np.radians(np.full(FRAMES, 60.0))
    lift = np.stack([np.sin(-angle / 2), np.zeros(FRAMES), np.zeros(FRAMES), np.cos(angle / 2)], axis=1)
    ends = []
    for carried in (None, {"carried": [["LeftUpLeg", 1.0]]}):
        rig = skirted(tmp_path, None, carried)
        made = still_clip(rig, [(0.0, .5, 0.0)] * FRAMES, {"LeftUpLeg": lift})
        springs.swing(rig, made, springs.loose_bones(rig, [made]), looped=True)
        ends.append(cloth_end(rig, made)[-1])
    rest = springs._reach(rig, rig.names.index("Cloth2"))
    assert np.linalg.norm(ends[0] - rest) < .02
    assert ends[1][2] - rest[2] > .03 and ends[1][1] > rest[1] + .02
