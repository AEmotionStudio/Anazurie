"""The neutral pose, and which picture the later stages read."""

import json

import numpy as np
import pytest
from conftest import load
from PIL import Image

import drawlib


@pytest.mark.parametrize("text, animal", [("a small brown dog", True), ("Two Foxes", True), ("a tall knight in armour", False),
                                          ("a hotdog seller", False)])
def test_animals_are_recognised_in_a_description(text, animal):
    assert drawlib.names_animal(text) is animal


def test_the_picture_is_centred_on_white(tmp_path):
    photo = Image.new("RGBA", (400, 300), (0, 0, 0, 0))
    photo.paste((200, 0, 0, 255), (300, 50, 340, 250))
    photo.save(tmp_path / "a.png")
    pose = load("pose")
    square = pose.squared(tmp_path / "a.png")
    assert square.size == (pose.SIZE, pose.SIZE)
    assert square.getpixel((0, 0)) == (255, 255, 255)
    middle = square.getpixel((pose.SIZE // 2, pose.SIZE // 2))
    assert middle[0] > 150 and middle[1] < 30


def test_later_stages_read_the_redrawn_picture(stage_of, tmp_path):
    drawn = {"pose": {"outputs": {"image": "pose/image.png"}, "metrics": {"source": "input/image.png"}}}
    (tmp_path / "job" / "pose").mkdir(parents=True)
    Image.new("RGB", (4, 4)).save(tmp_path / "job" / "pose" / "image.png")
    assert stage_of("geometry", {"image": "input/image.png"}, drawn).params["image"] == "pose/image.png"
    assert stage_of("geometry", {"image": "input/other.png"}).params["image"] == "input/other.png"


def test_the_texture_follows_the_drawn_sides(stage_of, tmp_path):
    texture = load("texture")
    made = {"turnaround": {"outputs": {"sheet": "turnaround/sheet.png", "view_back": "turnaround/view_back.png", "view_left": "turnaround/gone.png"}}}
    (tmp_path / "job" / "turnaround").mkdir(parents=True)
    Image.new("RGB", (4, 4)).save(tmp_path / "job" / "turnaround" / "view_back.png")
    assert texture.drawn_views(stage_of("texture")) == {}
    assert list(texture.drawn_views(stage_of("texture", {}, made))) == ["back"]


def test_side_pictures_reach_the_camera_on_their_side():
    """UltraTex ties a picture to a camera by its place in the orbit: front, "right", back, "left". The orbit turns from +Z
    towards +X, which is the own left of an object that faces +Z."""
    texture = load("texture")
    p = {"view_resolution": 1024, "texture_size": 2048, "seed": 1, "front_yaw": 0, "camera_distance": 2, "camera_fov": 35, "fill_unseen": True,
         "metallic_roughness": False, "steps_albedo": 4}
    graph = texture.build_workflow(p, "mesh.glb", "front.png", {view: f"{view}.png" for view in texture.EXTRA_VIEWS})
    assert graph["rig"]["inputs"]["yaw"] == 360.0
    slots = graph["conditioning"]["inputs"]
    shown = {slot: graph[f"{slots[f'extra_views.{slot}'][0]}_load"]["inputs"]["image"] for slot in texture.EXTRA_VIEWS}
    assert shown == {"right": "left.png", "left": "right.png", "back": "back.png", "top": "top.png", "bottom": "bottom.png"}


def test_the_views_are_compared_before_they_are_baked():
    texture = load("texture")
    p = {"view_resolution": 1024, "texture_size": 2048, "seed": 1, "front_yaw": 0, "camera_distance": 2, "camera_fov": 35, "fill_unseen": True,
         "metallic_roughness": True, "steps_albedo": 4, "steps_metallic_roughness": 8}
    first = texture.build_workflow(p, "mesh.glb", "front.png", {})
    assert "bake_albedo" not in first and not any(n["class_type"] == "SaveGLB" for n in first.values())
    second = texture.build_workflow(p, "mesh.glb", "front.png", {}, pole_masks=["top.png", "bottom.png"])
    # What was painted is the same node with the same inputs, so ComfyUI does not paint it again.
    assert all(second[n] == first[n] for n in first if n in second)
    assert "decode_albedo" in first and "decode_albedo" in second
    assert second["with_pole_1"]["inputs"] == {"image1": ["with_pole_0", 0], "image2": ["pole_mask_1", 0]}
    for graph in (first, second):
        links = [v[0] for n in graph.values() for v in n["inputs"].values() if isinstance(v, list)]
        assert set(links) <= set(graph)
    names = [{n["inputs"]["filename_prefix"] for n in graph.values() if "filename_prefix" in n["inputs"]} for graph in
             (first, texture.build_workflow({**p, "seed": 2}, "mesh.glb", "front.png", {}))]
    assert not names[0] & names[1]  # another seed's pictures are not taken for this one's
    for bake in (n for n in second.values() if n["class_type"] == "BakeTextureFromViews"):
        assert bake["inputs"]["mask"] == ["masks", 0]


def test_the_detail_pass_stays_within_the_graphics_memory():
    geometry = load("geometry")
    assert 75000 < geometry.tokens_that_fit(10800, 1024, released=True) < 78000
    assert geometry.tokens_that_fit(10800, 1536, released=True) < 75000
    assert geometry.tokens_that_fit(23000, 1024, released=True) > 120000
    # Measured through lean_forward.py: tokens, and the most memory they took.
    for tokens, peak in ((45977, 2704), (68668, 4676), (106802, 6910)):
        assert geometry.tokens_that_fit(peak + 350, 1536) < tokens
    assert geometry.tokens_that_fit(9500, 1536) > 120000  # what the stage asks to be free


@pytest.mark.parametrize("prompt, rig, wanted", [
    ("a tall knight", {"enabled": True}, "POSE"), ("a tall knight", {"enabled": False}, ""), ("a brown horse", {"enabled": True}, ""),
    ("a green snake", {"enabled": True}, "STRETCHED"), ("a green snake", {"enabled": False}, ""),
    ("a long dragon", {"enabled": True, "body": "limbless"}, "STRETCHED"),
])
def test_the_pose_suits_the_skeleton(stage_of, tmp_path, prompt, rig, wanted):
    concept = load("concept")
    stage = stage_of("concept", {"pose": "auto", "framing": True, "prompt": prompt})
    (tmp_path / "job" / "job.json").write_text(json.dumps({"params": {"rig": rig}}))
    assert concept.wanted_pose(stage) == (getattr(concept, wanted) if wanted else "")


def test_a_cropped_figure_is_noticed():
    alpha = np.zeros((100, 100))
    alpha[10:95, 30:70] = 1
    cutout = load("cutout")
    assert cutout.cut_off(alpha) == []
    alpha[10:, 30:70] = 1
    assert cutout.cut_off(alpha) == ["bottom"]


def test_too_few_triangles_are_refused_before_anything_runs(stage_of):
    geometry = load("geometry")
    with pytest.raises(SystemExit, match="at least 10000"):
        geometry.orchestrate(stage_of("geometry", {"target_faces": 5000}))
    assert geometry.plan_steps(stage_of("geometry")) == ["coarse_trellis", "refine"]
