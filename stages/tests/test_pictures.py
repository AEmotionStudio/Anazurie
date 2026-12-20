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
