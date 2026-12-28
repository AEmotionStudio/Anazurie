"""The geometry stage's own way from a picture to a rough shape. Small stand-ins take the place of the models."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import load
from PIL import Image

torch = pytest.importorskip("torch")
trimesh = pytest.importorskip("trimesh")


@pytest.fixture
def geometry():
    return load("geometry")


@pytest.mark.parametrize("count", [1, 2])
def test_every_rough_shape_is_closed_and_written(geometry, stage_of, monkeypatch, capsys, count):
    import native.mesh

    asked = []

    class Model:
        def __init__(self, stage_name, picture, where):
            asked.append((stage_name, picture.size, where))

        def shape(self, seed, report):
            asked.append(seed)
            report("Shaping: step 1/20", 0.5)
            solid = trimesh.creation.icosphere(subdivisions=3)
            return SimpleNamespace(points=torch.tensor(solid.vertices).float(), faces=torch.tensor(solid.faces))

        def close(self):
            asked.append("closed")

    monkeypatch.setattr(geometry.trellislib, "Trellis", Model)
    monkeypatch.setattr(geometry.trellislib, "files", lambda name, pixal3d: "the files")
    monkeypatch.setattr(native.mesh, "remesh", lambda mesh, report: report(1.0) or mesh)
    monkeypatch.setattr(geometry, "TRELLIS_FACES", 500)
    stage = stage_of("geometry", {"candidates": count, "seed": 5, "image": "input/a.png"})
    (stage.job_dir / "input").mkdir()
    picture = Image.new("RGBA", (40, 60))
    picture.paste((255, 0, 0, 255), (10, 10, 30, 50))
    picture.save(stage.job_dir / "input" / "a.png")
    (stage.out_dir / "coarse_4.glb").write_bytes(b"from another day")

    geometry.step_coarse_trellis(stage)
    assert asked == [("geometry", (1024, 1024), "the files"), *range(5, 5 + count), "closed"]
    assert sorted(path.name for path in stage.out_dir.glob("*.glb")) == ["coarse.glb", "coarse_2.glb"][:count]
    made = json.loads((stage.out_dir / "coarse.json").read_text())
    assert made["model"] == "trellis2-int8" and made["seeds"] == [5, 6][:count] and made["faces_extracted"] == 1280
    assert made["faces"] == len(trimesh.load(stage.out_dir / "coarse.glb", force="mesh").faces) <= 500
    said = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    shares = [line["fraction"] for line in said if line["event"] == "progress"]
    assert shares == sorted(shares) and shares[-1] <= 0.38
    assert any(line["message"] == ("" if count == 1 else "Rough shape 2 of 2: ") + "Closing the mesh" for line in said)


def test_a_mesh_is_reduced_only_when_it_has_too_many_triangles(geometry):
    solid = trimesh.creation.icosphere(subdivisions=3)
    vertices, faces = torch.tensor(solid.vertices).float(), torch.tensor(solid.faces).int()
    assert len(geometry.reduced(vertices, faces, 0).faces) == len(geometry.reduced(vertices, faces, 1280).faces) == 1280
    assert np.array_equal(geometry.reduced(vertices, faces, 0).faces, solid.faces)
    assert len(geometry.reduced(vertices, faces, 300).faces) <= 300


def test_missing_weights_are_named_before_anything_runs(geometry, stage_of, monkeypatch):
    monkeypatch.setattr(geometry, "find_model_path", lambda kind, name: None if kind == "vae" else name)
    assert geometry.trellis_missing() == "the TRELLIS.2 shape decoder"
    with pytest.raises(SystemExit, match="TRELLIS.2 is not set up .the TRELLIS.2 shape decoder not found"):
        geometry.orchestrate(stage_of("geometry", {"steps_to_run": "coarse"}))
    monkeypatch.setattr(geometry.hi3dlib, "missing", lambda: ["the Hi3D code"])
    with pytest.raises(SystemExit, match="Hi3D is not set up .the Hi3D code not found"):
        geometry.orchestrate(stage_of("geometry", {"steps_to_run": "refine", "detail_model": "hi3d"}))
