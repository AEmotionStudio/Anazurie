"""Telling a two-legged character by where its bones are."""

import numpy as np
import pytest
from conftest import FIGURE, write_figure

import limbless
from riglib import BONES, Rig, humanoid, name_by_place, sides_by_place, two_legged

NAMES = [bone[0] for bone in FIGURE]


def test_right_names_hold_and_agree_with_the_places(figure):
    rig = Rig(figure)
    assert humanoid(rig, "mixamo")[0]
    assert not name_by_place(rig, "mixamo")
    roles = two_legged(rig)
    assert len(roles) == 21  # all but the middle one of three spine bones
    assert {rig.names[k] for k in roles} == {BONES["mixamo"][joint] for joint in roles.values()} == set(NAMES)
    assert all(rig.names[k] == BONES["mixamo"][joint] for k, joint in roles.items())


def test_wrong_names_are_repaired_and_written(tmp_path):
    rig = Rig(write_figure(tmp_path / "a.glb", names=["Spine"] + [f"bone_{k}" for k in range(1, len(FIGURE))]))
    assert not humanoid(rig, "mixamo")[0]
    for convention in ("mixamo", "ue5", "vroid"):
        assert name_by_place(rig, convention) and humanoid(rig, convention)[0]
    assert name_by_place(rig, "mixamo")
    rig.save(tmp_path / "b.glb", rig.weights)
    assert Rig(tmp_path / "b.glb").names == NAMES


def test_a_spare_joint_at_the_hips_is_noticed(tmp_path):
    """It puts every name along the leg one joint off, though all the names are there."""
    bones, names = [], []
    for name, above, at, end in FIGURE:
        if name.endswith("UpLeg"):
            bones.append((name + "_spare", "Hips", (0, .5, 0), (0, .49, 0)))
            above = name + "_spare"
        bones.append((name, above, at, end))
    shifted = {"UpLeg_spare": "UpLeg", "UpLeg": "Leg", "Leg": "Foot", "Foot": "ToeBase", "ToeBase": "End"}
    for name, *_ in bones:
        side = next((s for s in ("Left", "Right") if name.startswith(s)), "")
        names.append(side + shifted.get(name[len(side):], name[len(side):]))
    rig = Rig(write_figure(tmp_path / "a.glb", bones, names=names))
    assert not humanoid(rig, "mixamo")[0]
    assert name_by_place(rig, "mixamo")
    assert [n for n in rig.names if not n.startswith("bone_")] == NAMES


def test_an_animal_on_four_legs_is_not_a_person(tmp_path):
    bones = [("Hips", None, (0, .5, -.3), (0, .5, -.1)), ("Spine", "Hips", (0, .5, 0), (0, .5, .2)), ("Head", "Spine", (0, .6, .4), (0, .7, .5))]
    for side, sign in (("Left", 1), ("Right", -1)):
        for part, above, z in (("Arm", "Spine", .25), ("UpLeg", "Hips", -.3)):
            bones += [(side + part, above, (sign * .1, .45, z), (sign * .1, .3, z)), (side + part + "2", side + part, (sign * .1, .25, z), (sign * .1, .1, z)),
                      (side + part + "3", side + part + "2", (sign * .1, .03, z), (sign * .1, .02, z + .05))]
    rig = Rig(write_figure(tmp_path / "dog.glb", bones))
    assert two_legged(rig) == {} and not name_by_place(rig, "mixamo")


def tube(line, radius=.05, around=12):
    """A closed tube along a line in the XZ plane."""
    ahead = np.gradient(line, axis=0)
    side = np.stack([ahead[:, 2], np.zeros(len(line)), -ahead[:, 0]], axis=1) / np.linalg.norm(ahead, axis=1)[:, None]
    turn = np.linspace(0, 2 * np.pi, around, endpoint=False)
    rings = line[:, None] + radius * (np.cos(turn)[None, :, None] * side[:, None] + np.sin(turn)[None, :, None] * np.array([0, 1.0, 0]))
    points = np.concatenate([rings.reshape(-1, 3), line[:1], line[-1:]])
    faces, last = [], (len(line) - 1) * around
    for k in range(around):
        n = (k + 1) % around
        faces += [(len(points) - 2, k, n), (len(points) - 1, last + n, last + k)]
        for i in range(0, last, around):
            faces += [(i + k, i + around + k, i + n), (i + n, i + around + k, i + around + n)]
    return points, np.array(faces)


def test_a_coil_that_touches_itself_is_noticed():
    t = np.linspace(0, 1, 80)
    points, faces = tube(np.stack([.15 * np.sin(2 * np.pi * t), 0 * t, 1.6 * t], axis=1))
    assert limbless.body_of(points, faces, sure=True).astray < .01
    # A wide loop whose two ends have grown together (small ones straighten out by themselves): a bridge joins the skin where they pass each other.
    t = np.linspace(.12, 1, 120)
    ring = np.stack([1.0 * np.sin(2 * np.pi * t), 0 * t, 1.0 * np.cos(2 * np.pi * t)], axis=1)
    tail = ring[:1] + np.linspace(1, 0, 40, endpoint=False)[:, None] * np.array([[2.0, 0, .4]])
    head = ring[-1:] + np.linspace(0, 1, 41)[1:, None] * np.array([[-2.0, 0, .4]])
    points, faces = tube(np.concatenate([tail, ring, head]))
    a, b = 38 * 12, (40 + 120 + 1) * 12
    faces = np.concatenate([faces, [(a + k, b + k, b + (k + 1) % 12) for k in range(12)]])
    assert limbless.body_of(points, faces, sure=True).astray > .2


@pytest.mark.parametrize("convention", ["mixamo", "ue5", "vroid"])
def test_arms_named_for_the_other_side_are_put_right(tmp_path, convention):
    rig = Rig(write_figure(tmp_path / "figure.glb"))
    named = dict(zip(BONES["mixamo"], BONES[convention]))
    good = [named[n] for n in rig.names]
    other = {s + b: t + b for s, t in (("Left", "Right"), ("Right", "Left")) for b in ("Shoulder", "Arm", "ForeArm", "Hand")}
    rig.names = [named[other.get(n, n)] for n in rig.names]
    assert rig.names != good and sides_by_place(rig, convention) == ["arms"] and rig.names == good
    assert sides_by_place(rig, convention) == []


@pytest.mark.parametrize("angle", [0, 40, 90, -90])
def test_the_way_a_model_faces_is_found(angle):
    import trimesh
    from facing import facing, turned

    def block(size, at):
        return trimesh.creation.box(size, trimesh.transformations.translation_matrix(at))

    legs = [block((.08, .4, .08), (x, .2, z)) for x in (-.1, .1) for z in (-.35, .3)]
    dog = trimesh.util.concatenate([*legs, block((.3, .3, .9), (0, .5, 0)), block((.2, .25, .35), (0, .8, .5)), block((.05, .05, .4), (0, .5, -.6))])
    found, _ = facing(turned(np.asarray(dog.vertices), -angle), np.asarray(dog.faces))
    assert found == pytest.approx(angle, abs=3)


def test_a_joint_of_a_snake_can_be_moved_along_it():
    points, faces = tube(np.stack([0 * np.linspace(0, 1, 120), 0 * np.linspace(0, 1, 120), 2.0 * np.linspace(0, 1, 120)], axis=1))
    body = limbless.body_of(points, faces, sure=True)
    names, parents, heads, weights = limbless.skeleton(body, "mixamo")
    half = (len(heads) - 1) // 2
    step = float(body.run[-1]) / (2 * half + 1)
    k = 2 * half - 1  # the second joint from the tail tip
    _, same = limbless.moved(body, heads, {k: heads[k]}, points)
    assert np.allclose(same, weights, atol=0.02)
    _, after = limbless.moved(body, heads, {k: heads[k] + (heads[1] - heads[k]) / np.linalg.norm(heads[1] - heads[k]) * 0.5 * step}, points)
    # The joint moved half a stretch towards the head: its bone, which reaches from it to the tail, carries more, and the one above it less.
    assert after[:, k].sum() > weights[:, k].sum() + 15 and after[:, k - 1].sum() < weights[:, k - 1].sum() - 15
    far = np.abs(body.along - body.run[-1] / 2) < body.run[-1] / 4  # the middle of the body was not touched
    assert np.allclose(after[far], weights[far])
    assert np.allclose(after.sum(axis=1), 1.0)


def beast(wings=False):
    """A dog named as SkinTokens named one: the neck an arm, the right front leg on the "Head"."""
    bones = [("bone_0", None, (0, .6, -.45), (0, .6, -.4)), ("Hips", "bone_0", (0, .6, -.35), (0, .6, -.2)), ("Spine", "Hips", (0, .6, -.1), (0, .6, .1)), ("Spine1", "Spine", (0, .6, .2), (0, .65, .3)),
             ("RightShoulder", "Spine1", (0, .7, .35), (0, .75, .4)), ("RightArm", "RightShoulder", (0, .8, .45), (0, .85, .5)),
             ("RightForeArm", "RightArm", (0, .9, .55), (0, .9, .7)), ("RightHand", "RightForeArm", (0, .9, .75), (0, .9, .8)),
             ("ear", "RightForeArm", (.05, .97, .52), (.06, 1.0, .52)), ("tail_a", "bone_0", (0, .55, -.6), (0, .5, -.7)), ("tail_b", "tail_a", (0, .45, -.75), (0, .4, -.8))]
    for x, first, rest, above, z in ((.1, "LeftShoulder", "LeftArm", "Spine1", .25), (-.1, "Head", "x", "Spine1", .25), (.1, "LeftUpLeg", "LeftLeg", "Hips", -.35), (-.1, "RightUpLeg", "RightLeg", "Hips", -.35)):
        for i, (y, out) in enumerate(((.58, .4), (.5, 1), (.3, 1), (.1, 1), (.03, 1))):
            name = first if i == 0 else f"{rest}{i}"
            bones.append((name, above, (x * out, y, z), (x, y - .02, z + .03)))
            above = name
    if wings:
        for side, x in (("a", 1), ("b", -1)):
            above = "Spine1"
            for i in range(1, 4):
                bones.append((f"wing_{side}{i}", above, (x * .25 * i, .7, .15), (x * (.25 * i + .1), .7, .15)))
                above = f"wing_{side}{i}"
    return bones


def test_an_animals_bones_are_named_by_their_places(tmp_path):
    from beastnames import name_beast

    path = write_figure(tmp_path / "dog.glb", beast())
    rig = Rig(path)
    was = {k: name for k, name in enumerate(rig.names)}
    assert name_beast(rig, "mixamo") and not name_beast(rig, "mixamo")  # the second time there is nothing to change
    now = {was[k]: name for k, name in enumerate(rig.names)}
    assert [now[n] for n in ("Hips", "Spine", "Spine1", "RightShoulder", "RightArm", "RightForeArm")] == ["Hips", "Spine", "Spine1", "Neck", "Neck1", "Head"]
    assert [now[n] for n in ("Head", "x1", "x2", "x3")] == ["RightShoulder", "RightArm", "RightForeArm", "RightHand"]
    assert [now[n] for n in ("LeftUpLeg", "LeftLeg1", "LeftLeg2", "LeftLeg3")] == ["LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"]
    assert now["tail_a"] == "Tail1" and now["tail_b"] == "Tail2" and now["bone_0"] == "bone_0"
    assert len(set(rig.names)) == len(rig.names) and not humanoid(rig, "mixamo")[0]
    rig.save(tmp_path / "named.glb", rig.weights)
    assert Rig(tmp_path / "named.glb").names == rig.names
    for convention in ("ue5", "vroid"):
        other = Rig(path)
        assert name_beast(other, convention) and len(set(other.names)) == len(other.names) and not humanoid(other, convention)[0]


def test_hind_legs_that_share_a_joint_at_the_hips(tmp_path):
    """Both legs of a dog hung from one more joint in the middle, and one of them from a second at the same place: the names went to those."""
    from beastnames import four_legged

    bones = []
    for name, parent, *line in beast():
        if name in ("LeftUpLeg", "RightUpLeg"):
            if name == "LeftUpLeg":
                hips = next(b for b in beast() if b[0] == parent)
                bones.append(("shared", parent, hips[2], hips[2]))
                bones.append(("again", "shared", hips[2], hips[2]))
            parent = "shared" if name == "LeftUpLeg" else "again"
        bones.append((name, parent, *line))
    rig = Rig(write_figure(tmp_path / "dog.glb", bones))
    names = {rig.names[k]: name for k, name in four_legged(rig).items()}
    assert "shared" not in names and "again" not in names and len(set(names.values())) == len(names)
    for side in ("Left", "Right"):
        assert names[f"{side}UpLeg"] == f"{side}UpLeg"
        assert {f"{side}{part}" for part in ("UpLeg", "Leg", "Foot", "Arm", "ForeArm", "Hand")} <= set(names.values())


def test_hips_near_the_limit_do_not_shift_the_names_of_one_side(tmp_path):
    from beastnames import four_legged

    bones = []
    for name, parent, head, tail in beast():
        if name in ("LeftUpLeg", "RightUpLeg"):
            head = (.028 if name == "LeftUpLeg" else -.032, *head[1:])
        bones.append((name, parent, head, tail))
    names = four_legged(Rig(write_figure(tmp_path / "dog.glb", bones)))
    rig = Rig(tmp_path / "dog.glb")
    where = {name: rig.names[k] for k, name in names.items()}
    for part in ("UpLeg", "Leg", "Foot"):
        assert where[f"Left{part}"].removeprefix("Left") == where[f"Right{part}"].removeprefix("Right")


def test_only_a_clear_animal_on_four_legs_is_named(tmp_path, figure):
    from beastnames import name_beast

    dragon, person = Rig(write_figure(tmp_path / "dragon.glb", beast(wings=True))), Rig(figure)
    for rig in (dragon, person):
        before = list(rig.names)
        assert not name_beast(rig, "mixamo") and rig.names == before
    assert not name_beast(Rig(write_figure(tmp_path / "dog.glb", beast())), "articulated")


def test_the_motion_model_is_told_the_animals_parts(tmp_path):
    import creature
    from beastnames import name_beast

    rig = Rig(write_figure(tmp_path / "dog.glb", beast()))
    assert not creature.names_hold(rig, rig.names)
    name_beast(rig, "mixamo")
    assert creature.names_hold(rig, rig.names)
    labels = dict(zip(rig.names, creature.limb_labels(rig, rig.names, False)[0]))
    assert labels["Tail1"] == labels["Tail2"] == "Tail" and labels["Neck1"] == "Neck" and labels["RightArm"] == "Right Upper Arm" and labels["LeftToeBase"] == "Left Toe"


def test_a_loose_limb_bends_and_a_button_stays_whole(figure):
    """A skeleton's leg is a piece of its own from hip to ankle: tied to one bone it swung loose of the hip. A button moves as one block,
    with the cloth under it, and long hair stays on the head."""
    from conftest import load

    rig = Rig(figure)
    bone = {name: k for k, name in enumerate(rig.names)}

    def piece(line, radius, weigh):
        points, faces = tube(np.asarray(line, float), radius)
        weights = np.zeros((len(points), len(rig.names)))
        for name, share in weigh(points).items():
            weights[:, bone[name]] = share
        return points, faces, weights

    def upper(points):
        return np.clip((points[:, 2] - .22) / .1, 0, 1)

    # Lines run along Z, as tube() draws in the XZ plane; only their length and weights matter here.
    body = piece([(0, .5, z) for z in np.linspace(-.5, .5, 120)], .1, lambda p: {"Hips": 1.0})
    leg = piece([(.08, .3, z) for z in np.linspace(.05, .48, 9)], .02, lambda p: {"LeftUpLeg": upper(p), "LeftLeg": 1 - upper(p)})
    hair = piece([(0, .9, z) for z in np.linspace(0, .3, 9)], .02, lambda p: {"Head": .8, "Neck": .2})
    button = piece([(.1, .7, z) for z in np.linspace(0, .02, 3)], .01, lambda p: {"Spine": .4 + 5 * (p[:, 2] - .01), "Spine2": .6 - 5 * (p[:, 2] - .01)})
    pieces, starts = [body, leg, hair, button], np.cumsum([0] + [len(p[0]) for p in (body, leg, hair, button)])
    rig.positions, rig.weights = np.concatenate([p[0] for p in pieces]), np.concatenate([p[2] for p in pieces])
    rig.faces = np.concatenate([p[1] + at for p, at in zip(pieces, starts)])
    weights, told = load("rig").tidy(rig, 2)
    _, leg, hair, button = (weights[a:b] for a, b in zip(starts, starts[1:]))
    assert leg[:, bone["LeftUpLeg"]].max() > .95 and leg[:, bone["LeftLeg"]].max() > .95
    assert np.allclose(hair[:, bone["Head"]], 1)
    assert np.allclose(button, button[0]) and button[0, bone["Spine"]] == pytest.approx(.4, abs=.05)
    assert (told["parts_that_bend"], told["parts_made_rigid"]) == (1, 2)
