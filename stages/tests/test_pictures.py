"""The neutral pose, and which picture the later stages read."""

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


def test_the_detail_pass_stays_within_the_graphics_memory():
    geometry = load("geometry")
    assert 75000 < geometry.tokens_that_fit(10800, 1024) < 78000
    assert geometry.tokens_that_fit(10800, 1536) < 75000
    assert geometry.tokens_that_fit(23000, 1024) > 120000
