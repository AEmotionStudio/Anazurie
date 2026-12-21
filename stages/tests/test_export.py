"""The packages for game engines: what the notes say, and that an FBX is written."""

import json
import zipfile

import numpy as np
from conftest import load

run = load("export")


def note(stage_of, figure, engine, humanoid):
    stage = stage_of("export", {}, {"rig": {"metrics": {"humanoid": humanoid}}})
    target = stage.out_dir / f"{engine}.zip"
    run.package(stage, engine, figure, "rigged", target, 1.7)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        if engine != "godot":
            assert archive.read("character.fbx").startswith(b"Kaydara FBX Binary")
        return archive.read("README.txt").decode(), names


def test_a_person_is_set_up_as_a_humanoid(stage_of, figure):
    text, _ = note(stage_of, figure, "unity", True)
    assert "Humanoid" in text and "Enforce T-Pose" in text
    assert "SkeletonProfileHumanoid" in note(stage_of, figure, "godot", True)[0]


def test_an_animal_is_not(stage_of, figure):
    text, _ = note(stage_of, figure, "unity", False)
    assert "at Generic" in text and "set to Humanoid" not in text
    assert "SkeletonProfileHumanoid" not in note(stage_of, figure, "godot", False)[0]
    assert "mannequin" not in note(stage_of, figure, "unreal", False)[0]


def test_the_note_for_unreal_admits_it_was_not_tried_and_keeps_the_normals(stage_of, figure):
    text, _ = note(stage_of, figure, "unreal", True)
    assert "have not been tried" in text and "Import Normals and Tangents" in text
    assert "have not been tried" not in note(stage_of, figure, "unity", True)[0]


def test_unity_is_told_which_bone_is_which(figure):
    import unity
    from character import Character

    character = Character(figure)
    assert unity.human_bones(["Hips", "Head"]) == {}  # not enough for a person: Unity has to guess
    character.bones = list(unity.HUMAN_NAMES.values())
    character.parents = [-1, *range(len(character.bones) - 1)]
    character.local = np.tile(np.eye(4), (len(character.bones), 1, 1))
    character.local[0, :3, 3] = (10.0, 90.0, 5.0)
    human = unity.human_bones(character.bones)
    text = unity.model_meta("job/character.fbx", character, human).decode()
    assert "- boneName: RightFoot\n      humanName: RightFoot" in text and "- boneName: LeftHandPinky1\n      humanName: Left Little Proximal" in text
    assert "position: {x: -0.10000000, y: 0.90000000, z: 0.05000000}" in text  # metres, x the other way round
    assert "animationType" not in unity.model_meta("job/character.fbx", character, {}).decode()
    assert text == unity.model_meta("job/character.fbx", character, human).decode()  # the same number every time


def test_the_licences_come_along(tmp_path):
    import licences

    used = lambda title, terms: {"id": title.lower(), "title": title, "terms": terms, "licence": "L", "url": "https://example.org"}
    (tmp_path / "job.json").write_text(json.dumps({"stages": {
        "texture": {"status": "done", "models": [used("Painter", "noncommercial"), used("Eyes", "conditions")]},
        "bake": {"status": "done"}, "animate": {"status": "done", "skipped": True, "models": [used("Mover", "noncommercial")]},
        "rig": {"status": "done", "models": [used("Eyes", "conditions")]}}}))
    models = licences.models_of(tmp_path)
    assert [(m["title"], m["stages"]) for m in models] == [("Painter", ["texture"]), ("Eyes", ["texture", "rig"])]
    assert licences.verdict(models) .startswith("Made with models that may only be used non-commercially: Painter.")
    assert "allow commercial use" in licences.verdict([used("Free", "open")]) and "not recorded" in licences.verdict([])
    assert "Mover" not in licences.text(models)


def test_a_skeleton_without_a_node_above_it_can_be_resized(figure, tmp_path):
    from character import Character, resized_glb
    from glblib import read_glb

    from bakelib import write_glb

    doc, blob = read_glb(figure)
    joints = doc["skins"][0]["joints"]
    above = {c: i for i, node in enumerate(doc["nodes"]) for c in node.get("children", [])}
    top = next(j for j in joints if above.get(j) not in joints)
    if top in above:  # put the first bone straight into the scene, as limbless.py does with a snake's
        doc["nodes"][above[top]]["children"].remove(top)
        doc["nodes"][above[top]].pop("children") if not doc["nodes"][above[top]]["children"] else None
        doc["scenes"][0]["nodes"].append(top)
    figure = tmp_path / "bare.glb"
    write_glb(figure, doc, bytes(blob))
    resized_glb(figure, tmp_path / "big.glb", 2.0, np.zeros(3), about={"commercialUse": "yes"})
    assert read_glb(tmp_path / "big.glb")[0]["asset"]["extras"]["commercialUse"] == "yes"
    assert np.allclose(np.ptp(Character(tmp_path / "big.glb").positions, axis=0), 2 * np.ptp(Character(figure).positions, axis=0), atol=1e-4)


def test_glass_goes_into_every_package_as_a_second_material(stage_of, figure, tmp_path):
    import glasslib
    from riglib import Rig

    rig = Rig(figure)
    top, middle = rig.positions.max(axis=0), rig.positions.mean(axis=0)
    turn = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ring = np.stack([np.sin(turn), np.zeros(8), np.cos(turn)], axis=1) * 0.1
    points = np.concatenate([[[middle[0], top[1] + 0.2, middle[2]]], ring + [middle[0], top[1], middle[2]]])
    faces = np.array([(0, 1 + (k + 1) % 8, 1 + k) for k in range(8)])
    glasslib.put_back(figure, glasslib.Shell(points, points * 0 + [0, 1, 0], points[:, :2] * 0, faces, (0.8, 0.9, 1.0, 0.35)))
    text, _ = note(stage_of, figure, "unity", True)
    assert "Surface Type to Transparent" in text
    with zipfile.ZipFile(stage_of("export", {}, {}).out_dir / "unity.zip") as archive:
        fbx = archive.read("character.fbx")
    assert b"glass\x00\x01Material" in fbx and b"Opacity" in fbx
    character = run.Character(figure)
    assert character.glass is not None and character.glass["bone"] is not None
    run.export_fbx(figure, tmp_path / "out.fbx", 1.7)
    assert b"glass\x00\x01Material" in (tmp_path / "out.fbx").read_bytes()
    assert "Transparent" not in note(stage_of, figure, "godot", True)[0]  # Godot reads it from the GLB
