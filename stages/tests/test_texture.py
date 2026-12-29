"""The texture stage without its models: small networks with made-up numbers, a ball for a mesh, and painters that only pretend."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import load, made_up, wave
from PIL import Image

torch = pytest.importorskip("torch")
import trellislib  # noqa: E402
import ultratexlib  # noqa: E402
from native import flux2, lora, packed, visiting  # noqa: E402
from native import mesh as tools  # noqa: E402
from trellis_paint import fit  # noqa: E402

SIDE = 64


def ball(rings=12, around=24, uvs=True):
    """A ball, higher than wide, with the seam of its texture at the back."""
    v, u = np.mgrid[:rings + 1, :around + 1]
    up, turn = np.pi * v / rings, 2 * np.pi * u / around - np.pi
    points = np.stack([0.3 * np.sin(up) * np.sin(turn), 0.5 * np.cos(up), 0.3 * np.sin(up) * np.cos(turn)], -1).reshape(-1, 3)
    corner = (v[:-1, :-1] * (around + 1) + u[:-1, :-1]).reshape(-1)
    faces = np.concatenate([np.stack([corner, corner + around + 1, corner + 1], 1), np.stack([corner + 1, corner + around + 1, corner + around + 2], 1)])
    places = np.stack([0.05 + 0.9 * u / around, 0.05 + 0.9 * v / rings], -1).reshape(-1, 2)
    return tools.Mesh(torch.from_numpy(points).float(), torch.from_numpy(faces), torch.from_numpy(places).float() if uvs else None)


@pytest.fixture
def on_the_processor(monkeypatch):
    """The mesh tools work on the graphics card unless they are told otherwise."""
    for name in ("render", "bake_from_views", "bake_from_voxels", "unwrap"):
        tool = getattr(tools, name)
        monkeypatch.setattr(tools, name, lambda *a, tool=tool, **k: tool(*a, **{**k, "device": "cpu"}))


# -- UltraTex -----------------------------------------------------------------------


def test_the_steps_are_comfyuis():
    # Made with ComfyUI 0.48.2: ModelSamplingFlux with shift 2.02, simple_scheduler
    assert ultratexlib.levels(4) == pytest.approx([1.0, 0.957660, 0.882882, 0.715326, 0.0], abs=1e-5)
    assert len(ultratexlib.levels(8)) == 9


def test_views_are_laid_out_and_taken_apart_again():
    views = torch.arange(6.0).view(6, 1, 1, 1).expand(-1, 2, 3, 4)
    picture = ultratexlib.tiled(views)
    assert picture.shape == (1, 2, 6, 12)
    # front, left and right; then back, top and bottom
    assert picture[0, 0, ::3, ::4].tolist() == [[0, 3, 1], [2, 4, 5]]
    assert torch.equal(ultratexlib.untiled(picture), views)


def test_a_token_counts_when_it_or_the_one_before_shows_the_object():
    masks = torch.zeros(1, 80, 80)
    masks[0, 40, 40] = 1
    found = ultratexlib.with_object(masks)[0, 0]
    assert found[2:4, 2:4].all() and not found[0].any() and not found[:, 0].any() and not found[4].any()


class Shrunk(torch.nn.Module):
    """Stands for the VAE's encoder."""

    def forward(self, x):
        return torch.nn.functional.avg_pool2d(x, 16).repeat(1, 43, 1, 1)[:, :128]


@pytest.fixture
def painter(monkeypatch):
    """UltraTex with a small network, for a figure that fills part of each view."""
    monkeypatch.setattr(ultratexlib.picturelib, "vae", lambda stage, kind, *_: Shrunk() if kind is flux2.Encoder else lambda x: x[:, :3].repeat_interleave(16, 2).repeat_interleave(16, 3))
    monkeypatch.setattr(ultratexlib.UltraTex, "_words", lambda self: wave(1, 5, 64, k=0.7))
    masks = torch.zeros(6, SIDE, SIDE)
    masks[:, 8:40, 24:40] = 1

    def made(**views):
        shown = {name: torch.full((SIDE, SIDE, 3), 0.5) for name in ("front", *views)}
        one = ultratexlib.UltraTex("texture", {"vae": None}, wave(6, SIDE, SIDE, 3, k=0.01) * 0.5 + 0.5, masks, shown, masks[0], device="cpu")
        with torch.no_grad():
            one.network = made_up(flux2.Klein(channels=128, doubles=1, singles=1, width=256, text=64)).requires_grad_(False)
        monkeypatch.setattr(one, "_wear", lambda *_: None)
        return one

    return made


def test_pictures_lie_at_the_place_of_their_view(painter):
    size = SIDE // 16
    one = painter()
    drawn, normals, front = one.places.split([len(one.kept), *(seen.shape[1] for seen in one.seen)])
    assert set(drawn[:, 0].tolist()) == {0} and torch.equal(normals[:, 1:], drawn[:, 1:]) and set(normals[:, 0].tolist()) == {10}
    assert set(front[:, 0].tolist()) == {20} and front[:, 1:3].max() < size
    # "left" is the tile in the middle of the upper row, "bottom" the last one below
    *_, left, bottom = painter(left=1, bottom=1).places.split([len(one.kept), *(seen.shape[1] for seen in painter(left=1, bottom=1).seen)])
    assert torch.equal(left - front, torch.tensor([0, 0, size, 0]).expand_as(front))
    assert torch.equal(bottom - front, torch.tensor([0, size, 2 * size, 0]).expand_as(front))


def test_only_the_object_is_painted(painter):
    said = []
    views = painter().paint("albedo", 1, 2, lambda word, share: said.append((word, share)))
    assert views.shape == (6, SIDE, SIDE, 3) and 0 <= views.min() and views.max() <= 1
    assert (views[:, :, :16] == 0).all() and views[:, 16:32, 16:48].std() > 0  # black around it
    assert [word for word, _ in said] == ["step 1/2", "step 2/2", ""]
    assert torch.equal(views, painter().paint("albedo", 1, 2)) and not torch.equal(views, painter().paint("albedo", 2, 2))


def test_a_few_rows_at_a_time_give_the_same(painter):
    one = painter()
    whole = one.paint("albedo", 1, 1)
    flux2.for_long(one.network, 7)
    assert torch.allclose(whole, one.paint("albedo", 1, 1), atol=1e-5)


def test_the_network_makes_way_for_large_views(painter, monkeypatch):
    one = painter()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    one.device, one.wearing = "cuda", "albedo"
    needed = ultratexlib.DECODING * SIDE**2
    for free, stays in ((needed, True), (needed - 1, False)):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda free=free: (free, 0))
        one._clear_for_decoding()
        assert (one.network is not None) == (one.wearing == "albedo") == stays


# -- what lets a large network work ---------------------------------------------------


def test_a_waiting_block_comes_and_goes(monkeypatch):
    block = torch.nn.Sequential(torch.nn.Linear(3, 2))
    block.register_buffer("more", torch.ones(1))
    before, seen = block(torch.ones(1, 3)), []
    homes = [value.data_ptr() for value in visiting.numbers(block)]
    monkeypatch.setattr(torch.Tensor, "to", lambda value, device, **_: value.clone())  # the card, for once
    visiting.visit([block], "card")
    block[0].register_forward_pre_hook(lambda *_: seen.extend(value.data_ptr() for value in visiting.numbers(block)))
    assert torch.equal(block(torch.ones(1, 3)), before)
    assert len(seen) == 3 and not set(seen) & set(homes) and [value.data_ptr() for value in visiting.numbers(block)] == homes


def test_two_loras_are_put_on_at_once(tmp_path):
    from safetensors.torch import save_file

    matrix, norm = wave(6, 256, k=0.37), torch.ones(4)
    scale = matrix.abs().amax(1) / 127
    network = torch.nn.ModuleDict({"one": packed.Packed(packed.INT8, (packed.turned(matrix) / scale[:, None]).round().clamp(-128, 127).to(torch.int8), scale, turn=256),
                                   "norm": flux2.Scaled(4)}).requires_grad_(False)
    network["norm"].scale.data = norm
    up, down = wave(6, 2, k=0.9), wave(2, 256, k=0.21)
    save_file({"diffusion_model.one.lora_up.weight": up, "diffusion_model.one.lora_down.weight": down, "diffusion_model.one.alpha": torch.tensor(1.0),
               "diffusion_model.norm.diff": torch.ones(4)}, tmp_path / "a.safetensors")
    save_file({"base_model.model.one.lora_A.default.weight": down.flip(1), "base_model.model.one.lora_B.default.weight": up}, tmp_path / "b.safetensors")
    before = network["one"](torch.eye(256)).T
    lora.put_on("texture", network, [(tmp_path / "a.safetensors", 0.5), (tmp_path / "b.safetensors", 1.0)])
    assert torch.allclose(network["one"](torch.eye(256)).T, before + 0.25 * up @ down + up @ down.flip(1), atol=0.05)
    assert network["norm"].scale.tolist() == [1.5] * 4


# -- the stage ----------------------------------------------------------------------


def test_a_picture_is_put_on_a_white_square(tmp_path):
    Image.new("RGB", (40, 20), (255, 0, 0)).save(tmp_path / "a.png")
    square = load("texture").squared(tmp_path / "a.png", 80)
    assert square[20:60].unique(dim=0).shape[0] == 1 and square[40, 40].tolist() == [1, 0, 0]
    assert (square[:20] == 1).all() and (square[60:] == 1).all()


def test_another_seed_is_tried_while_colours_are_made_up(stage_of, monkeypatch):
    texture = load("texture")
    tried = []

    def paint(what, seed, steps, report):
        tried.append((what, seed, steps))
        return torch.full((6, 8, 8, 3), seed / 10)

    monkeypatch.setattr(texture, "invented", lambda sides, models, known: [0.2 if sides[0][0, 0, 0] < 60 else 0.0] + [0.0] * 3)
    seed, views, shares = texture.paint_views(stage_of("texture", {"seed": 1}), SimpleNamespace(paint=paint), torch.ones(6, 8, 8), {"front": 0})
    assert tried == [("albedo", 1, 4), ("albedo", 2, 4), ("albedo", 3, 4)]
    assert seed == 3 and views[0, 0, 0, 0] == pytest.approx(0.3) and shares == {1: 0.2, 2: 0.2, 3: 0.0}


@pytest.fixture
def job(stage_of, tmp_path):
    """A job with a ball to texture and a picture of it."""
    (tmp_path / "job" / "bridge").mkdir(parents=True)
    tools.save_glb(ball(), tmp_path / "job" / "bridge" / "prepared.glb")

    def made(given, previous=None):
        stage = stage_of("texture", given, {"bridge": {"outputs": {"mesh": "bridge/prepared.glb"}}, **(previous or {})})
        (tmp_path / "job" / "input").mkdir(exist_ok=True)
        Image.new("RGB", (32, 32), "white").save(tmp_path / "job" / "input" / "image.png")
        stage.require_free_gpu = lambda *_: None
        return stage

    return made


def run(monkeypatch, stage):
    texture = load("texture")
    monkeypatch.setattr(texture, "Stage", lambda _: stage)
    texture.main()
    return json.loads((stage.out_dir / "result.json").read_text())


def test_ultratex_paints_a_model(monkeypatch, on_the_processor, job):
    """Each side in its own colour: they have to arrive on that side of the model, and the drawn views at the right camera."""
    texture = load("texture")
    colours = {"front": (1, 0, 0), "right": (0, 1, 0), "back": (0, 0, 1), "left": (1, 1, 0), "top": (0, 1, 1), "bottom": (1, 0, 1)}
    told = {}

    class Painter:
        def __init__(self, stage_name, where, normals, masks, shown, front_mask, report):
            told["shown"], self.masks = {name: picture[0, 0].tolist() for name, picture in shown.items()}, masks

        def paint(self, what, seed, steps, report):
            told[what] = seed
            tints = torch.tensor([colours[view] for view in ultratexlib.VIEWS]).float() if what == "albedo" else torch.tensor([[0, 0.25, 0.75]]).expand(6, -1)
            return self.masks[..., None] * tints[:, None, None]

        def close(self):
            told["closed"] = True

    monkeypatch.setattr(ultratexlib, "UltraTex", Painter)
    monkeypatch.setattr(ultratexlib, "files", lambda _: {})
    monkeypatch.setattr(texture.birefnetlib, "file", lambda _: None)
    monkeypatch.setattr(texture.birefnetlib, "BiRefNet", lambda *_: SimpleNamespace(solid=lambda shown: torch.ones(shown.shape[:2])))
    monkeypatch.setattr(texture, "invented", lambda *_: [0.0])
    stage = job({"painter": "ultratex", "view_resolution": 768, "texture_size": 1024, "view_right": "input/right.png", "seed": 5})
    Image.new("RGB", (32, 32), "black").save(stage.job_dir / "input" / "right.png")
    result = run(monkeypatch, stage)
    # The object's own right is what UltraTex calls left.
    assert told["shown"] == {"front": [1, 1, 1], "left": [0, 0, 0]} and told["closed"] and (told["albedo"], told["surface"]) == (5, 8)
    assert result["metrics"]["extra_views"] == ["right"] and result["metrics"]["seed"] == 5 and result["metrics"]["model"] == "ultratex"
    assert set(result["outputs"]) == {"mesh", "albedo", "roughness", "metallic"}
    albedo = np.asarray(Image.open(stage.out_dir / "albedo.png")) / 255
    for x, view in ((0.5, "front"), (0.725, "right"), (0.275, "left"), (0.06, "back")):  # +X is what it calls right
        assert albedo[512, int(1024 * x)] == pytest.approx(colours[view], abs=0.02), view
    for name, wanted in (("roughness", 0.25), ("metallic", 0.75)):
        assert np.asarray(Image.open(stage.out_dir / f"{name}.png"))[512, 512] / 255 == pytest.approx(wanted, abs=0.01)
    assert tools.load_mesh(stage.out_dir / "textured.glb").texture.shape == (1024, 1024, 3)


def test_trellis_colours_are_laid_onto_the_model(monkeypatch, on_the_processor, job):
    """The model is moved and scaled against the rough shape; the colours have to follow it, and the model stay where it was."""
    stage = job({"painter": "trellis2", "texture_size": 1024},
                {"geometry": {"params": {"pick": 1}}})
    rough = ball(uvs=False)
    rough.vertices = rough.vertices * 0.9 + torch.tensor([0.0, 0.03, 0.0])
    tools.save_glb(rough, stage.job_dir / "geometry" / "coarse.glb")
    (stage.job_dir / "geometry" / "coarse.json").write_text(json.dumps({"model": "trellis2-int8", "seeds": [7], "candidates": 1}))
    (stage.job_dir / "cutout").mkdir()
    Image.new("RGBA", (32, 32), (0, 0, 0, 0)).save(stage.job_dir / "cutout" / "cutout.png")
    told = {}

    class Trellis:
        def __init__(self, stage_name, picture, where, report):
            pass

        def shape(self, seed, report):
            told["seed"] = seed
            return SimpleNamespace(points=rough.vertices, faces=rough.faces)

        def colours(self, shape, seed, report):
            cells = torch.cartesian_prod(*[torch.arange(64)] * 3)
            height = cells[:, 1:2].float() / 64
            return trellislib.Colours(cells, torch.cat([height, 1 - height, torch.zeros_like(height), torch.full_like(height, 0.75), torch.full_like(height, 0.25), height], 1), 64)

        def close(self):
            told["closed"] = True

    monkeypatch.setattr(trellislib, "Trellis", Trellis)
    monkeypatch.setattr(trellislib, "files", lambda *_, **__: {})
    monkeypatch.setattr(trellislib, "trellis_frame", lambda *_: "picture")
    result = run(monkeypatch, stage)
    assert told == {"seed": 7, "closed": True} and result["metrics"]["fit"] < 0.01 and result["metrics"]["seed"] == 7
    albedo = np.asarray(Image.open(stage.out_dir / "albedo.png")) / 255
    for v in (0.2, 0.5, 0.8):
        height = 0.5 + 0.03 + 0.9 * 0.5 * np.cos(np.pi * (v - 0.05) / 0.9)
        assert albedo[int(1024 * v), 512, :2] == pytest.approx([height, 1 - height], abs=0.03)
    assert np.asarray(Image.open(stage.out_dir / "roughness.png"))[512, 512] / 255 == pytest.approx(0.25, abs=0.01)
    assert torch.allclose(tools.load_mesh(stage.out_dir / "textured.glb").vertices, ball().vertices)


def test_a_mesh_of_something_else_does_not_fit():
    one = ball(uvs=False)
    corners = torch.tensor([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) * 2
    other = tools.Mesh(torch.cat([one.vertices + corner for corner in corners]), torch.cat([one.faces + i * len(one.vertices) for i in range(4)]))
    assert fit(ball(), ball())[2] < 0.01 < 0.02 < fit(ball(), other)[2]
