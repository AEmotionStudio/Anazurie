"""The packages for game engines: what the notes say, and that an FBX is written."""

import zipfile

import pytest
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
    assert "Animation Type to Humanoid" in text and "Enforce T-Pose" in text
    assert "SkeletonProfileHumanoid" in note(stage_of, figure, "godot", True)[0]


def test_an_animal_is_not(stage_of, figure):
    text, _ = note(stage_of, figure, "unity", False)
    assert "at Generic" in text and "to Humanoid" not in text
    assert "SkeletonProfileHumanoid" not in note(stage_of, figure, "godot", False)[0]
    assert "mannequin" not in note(stage_of, figure, "unreal", False)[0]


@pytest.mark.parametrize("engine", ["unity", "unreal"])
def test_the_notes_admit_what_was_not_tried_and_keep_the_normals(stage_of, figure, engine):
    text, _ = note(stage_of, figure, engine, True)
    assert "have not been tried" in text
    assert ("Normals and Tangents to Import" if engine == "unity" else "Import Normals and Tangents") in text
