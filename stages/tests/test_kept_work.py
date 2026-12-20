"""What is kept from the last run: a new texture must not make the skeleton and the motion run again."""

import io
import json

import numpy as np
from bakelib import Appender, keep_note, shape_of, take_over, with_look, write_glb
from glblib import accessor, image_bytes, read_glb


def model(path, colour, size=1.0):
    from PIL import Image

    doc = {"asset": {"version": "2.0"}, "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "bufferViews": [], "accessors": []}
    out = Appender(doc, b"")
    place = out.attribute(np.eye(3) * size, "VEC3")
    doc["accessors"].append({"bufferView": out.view(np.arange(3, dtype=np.uint16).tobytes(), 34963), "componentType": 5123, "count": 3, "type": "SCALAR"})
    made = io.BytesIO()
    Image.new("RGB", (4, 4), colour).save(made, "PNG")
    doc["images"] = [{"bufferView": out.view(made.getvalue()), "mimeType": "image/png"}]
    doc["textures"] = [{"source": 0}]
    doc["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
    doc["meshes"] = [{"primitives": [{"attributes": {"POSITION": place}, "indices": 1, "material": 0}]}]
    write_glb(path, doc, out.blob())
    return path


def test_a_new_look_keeps_the_shape(tmp_path):
    red, blue = model(tmp_path / "red.glb", "red"), model(tmp_path / "blue.glb", "blue")
    assert shape_of(red) == shape_of(blue) != shape_of(model(tmp_path / "big.glb", "red", 2.0))
    with_look(red, None, tmp_path / "bare.glb")
    doc, _ = read_glb(tmp_path / "bare.glb")
    assert "images" not in doc and shape_of(tmp_path / "bare.glb") == shape_of(red)
    with_look(tmp_path / "bare.glb", blue, tmp_path / "made.glb")
    doc, blob = read_glb(tmp_path / "made.glb")
    assert image_bytes(doc, blob, 0) == image_bytes(*read_glb(blue), 0)
    assert np.allclose(accessor(doc, blob, 0), np.eye(3)) and doc["meshes"][0]["primitives"][0]["material"] == 0


def test_work_is_taken_over_only_when_made_from_the_same(tmp_path):
    old = tmp_path / "previous" / "rig" / "_tries"
    old.mkdir(parents=True)
    (old / "seed_0.glb").write_text("x")
    keep_note(old, {"seed": 0, "clips": [("walk", "a person walks")]})
    assert not take_over(tmp_path, "rig", "_tries", {"seed": 1})
    assert take_over(tmp_path, "rig", "_tries", {"seed": 0, "clips": [("walk", "a person walks")]})
    assert (tmp_path / "rig" / "_tries" / "seed_0.glb").is_file()
    assert json.loads((tmp_path / "rig" / "_tries" / "made_from.json").read_text())["seed"] == 0
