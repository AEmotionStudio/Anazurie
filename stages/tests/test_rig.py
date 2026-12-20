"""Telling a two-legged character by where its bones are."""

from conftest import FIGURE, write_figure
from riglib import BONES, Rig, humanoid, name_by_place, two_legged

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
