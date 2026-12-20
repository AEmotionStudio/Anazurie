"""The packages for game engines: what the notes say, and that an FBX is written."""

import json
import zipfile

import numpy as np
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
