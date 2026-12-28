"""Hi3D without its weights: the networks that read the picture, what its own code is lent instead of ComfyUI, and the way
through the passes. What needs Hi3D's code, which is not part of this repository, is left out where setup has not put it."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

import hi3dlib  # noqa: E402
from native import dinov2, hi3d, packed  # noqa: E402
from native.mesh import Mesh  # noqa: E402

needs_pack = pytest.mark.skipif(not (hi3dlib.PACK / "nodes_hi3d.py").is_file(), reason="Hi3D's code is not on this computer")


def random(network, size: float = 0.05):
    dice = torch.Generator().manual_seed(1)
    for value in network.parameters():
        value.data = torch.randn(value.shape, generator=dice) * size
    return network.eval().requires_grad_(False)


def ball(rings: int = 12):
    """A closed shape, wider than high."""
    down, round_ = np.linspace(0, np.pi, rings), np.linspace(0, 2 * np.pi, 2 * rings, endpoint=False)
    points = np.array([(np.sin(a) * np.cos(b), 0.6 * np.cos(a), np.sin(a) * np.sin(b)) for a in down for b in round_]) * 0.4 + (0.1, 0.2, 0)
    many = len(round_)
    faces = [face for r in range(rings - 1) for c in range(many) for d in [(c + 1) % many]
             for face in ((r * many + c, r * many + d, r * many + many + c), (r * many + d, r * many + many + d, r * many + many + c))]
    return Mesh(torch.tensor(points, dtype=torch.float32), torch.tensor(faces, dtype=torch.int32))


def test_the_readers_give_a_row_for_each_piece_and_one_for_the_whole():
    dino = random(dinov2.Dino(width=32, heads=4, layers=2, side=4))
    picture = torch.rand(1, 3, 6 * 14, 6 * 14)
    assert dino(picture).shape == (1, 37, 32)
    assert torch.equal(dino.places(4), dino.embeddings.position_embeddings)
    assert torch.equal(dino.places(6)[:, 0], dino.embeddings.position_embeddings[:, 0])
    clip = random(dinov2.Clip(width=32, heads=4, layers=2, side=6))
    assert clip(picture).shape == (1, 32)
    assert not torch.equal(clip(picture), clip(1 - picture))


def test_the_readers_have_the_names_of_the_files():
    with torch.device("meta"):
        dino, clip = dinov2.Dino().state_dict(), dinov2.Clip().state_dict()
    assert dino["encoder.layer.23.attention.attention.query.weight"].shape == (1024, 1024)
    assert dino["encoder.layer.0.attention.output.dense.bias"].shape == (1024,) and dino["embeddings.position_embeddings"].shape == (1, 1370, 1024)
    assert clip["encoder.layers.23.self_attn.out_proj.weight"].shape == (1024, 1024) and clip["pre_layrnorm.weight"].shape == (1024,)
    assert len(dino) == 4 + 24 * 18 + 2 and len(clip) == 3 + 24 * 16 + 4


def test_comfyui_is_only_lent_while_the_code_is_opened(tmp_path, monkeypatch):
    for name in [name for name in sys.modules if name.partition(".")[0] in ("comfy", hi3d.NAME)]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "folder_paths", kept := object())
    (tmp_path / "hi3d").mkdir()
    for name in ("voxelize", "model", "loader", "vae"):
        (tmp_path / "hi3d" / f"{name}.py").write_text("")
    (tmp_path / "nodes_hi3d.py").write_text(
        "import folder_paths, comfy.ldm.flux.math\nfrom comfy_api.latest import IO\nfrom comfy.ops import cast_to\n"
        "from .hi3d import voxelize, model, loader, vae\n"
        "class Box(IO.ComfyNode):\n    def run(self) -> IO.NodeOutput: return comfy.ldm.flux.math.apply_rope\n")
    try:
        assert hi3d.opened("geometry", tmp_path).steps.Box().run() is hi3d.turned
        assert "comfy" not in sys.modules and sys.modules["folder_paths"] is kept
        assert hi3d.opened("geometry", tmp_path / "elsewhere").steps.Box  # once is enough
    finally:
        for name in [name for name in sys.modules if name.partition(".")[0] == hi3d.NAME]:
            del sys.modules[name]


def test_code_that_does_not_open_is_named(tmp_path, monkeypatch):
    for name in [name for name in sys.modules if name.partition(".")[0] == hi3d.NAME]:
        monkeypatch.delitem(sys.modules, name)
    with pytest.raises(SystemExit, match="geometry: Hi3D's code in .* could not be opened: .*studio.sh models"):
        hi3d.opened("geometry", tmp_path)
    assert hi3d.NAME not in sys.modules and "comfy" not in sys.modules


def test_pairs_are_turned():
    angle = torch.rand(1, 5, 1, 4) * 6
    turn = torch.stack([torch.stack([angle.cos(), -angle.sin()], -1), torch.stack([angle.sin(), angle.cos()], -1)], -2)
    q = torch.randn(1, 5, 2, 8)
    there, _ = hi3d.turned(q, q, turn)
    back, _ = hi3d.turned(there, there, turn.transpose(-1, -2))
    assert torch.allclose(back, q, atol=1e-5) and torch.allclose(there.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    a, b = q.unflatten(-1, (4, 2)).unbind(-1)
    assert torch.allclose(there[..., 0], (angle.cos() * a - angle.sin() * b)[..., 0], atol=1e-6)


def test_the_picture_is_left_out_only_where_it_should_push():
    asked = []

    def network(x, level, about):
        asked.append(about)
        return torch.full_like(x, about)

    assert hi3d.guided(network, torch.zeros(1), 0, 1.0, 3.0, 4.0) == 9.0 and asked == [3.0, 1.0]
    assert hi3d.guided(network, torch.zeros(1), 0, 1.0, 3.0, 1.0) == 3.0 and asked == [3.0, 1.0, 3.0]


@needs_pack
def test_the_way_through_the_passes(monkeypatch):
    """With small networks of Hi3D's own kind that say nothing, on the processor."""
    pack = hi3d.opened("geometry", hi3dlib.PACK)
    asked, noises = [], []

    class File:
        def __init__(self, _stage, path, device, dtype):
            pass

        def part(self, build, prefix=""):
            asked.append(prefix)
            if prefix == "":
                return lambda x: torch.ones(1, 5, 1024)
            if prefix == "vision_model.":
                return lambda x: torch.ones(1, 1024)
            if prefix == "vae.":
                return SimpleNamespace(decode=lambda numbers, coords, side: (noises.append(numbers), (ball().vertices * 7 + 3, ball().faces))[1])
            network = pack.network.SparseFlowTransformer(io_channels=32, model_channels=48, cond_channels=2048, num_blocks=1, num_heads=2, operations=torch.nn)
            return random(network).half()

    monkeypatch.setattr(packed, "File", File)
    monkeypatch.setattr(pack.steps, "PASSES", {"512": (16, 4000), "1024": (24, 4000)})
    rough, said = ball(), []
    picture = Image.new("RGB", (60, 60), (200, 90, 40))
    monkeypatch.setattr(hi3dlib.picturelib, "start", lambda *_: None)
    vertices, faces = hi3dlib.refined("geometry", dict.fromkeys(hi3dlib.FILES), picture, rough.vertices, rough.faces, [512, 1024], 7, 2,
                                      lambda label, share: said.append((label, share)), device="cpu")
    assert asked == ["", "vision_model.", "model.diffusion_model.transformer_512.", "vae.", "model.diffusion_model.transformer_512.", "vae."]
    # Whatever comes out is put where the rough shape was.
    assert torch.allclose(vertices.amin(0), rough.vertices.amin(0), atol=1e-3) and torch.allclose(vertices.amax(0), rough.vertices.amax(0), atol=1e-3)
    assert faces.shape[1] == 3 and vertices.dtype == torch.float32
    assert [label for label, _ in said] == ["Reading the photo", "Pass 512", "Pass 512: step 1/2", "Pass 512: step 2/2", "Building the 512 mesh",
                                            "Pass 1024", "Pass 1024: step 1/2", "Pass 1024: step 2/2", "Building the 1024 mesh"]
    assert [share for _, share in said] == sorted(share for _, share in said) and said[-1][1] < 1
    assert all(numbers.isfinite().all() and numbers.shape[1] == 32 for numbers in noises)


@needs_pack
def test_a_convolution_of_hi3d_sees_its_neighbours():
    pack = hi3d.opened("geometry", hi3dlib.PACK)
    filled = torch.rand(6, 6, 6, generator=torch.Generator().manual_seed(2)) < 0.5
    coords = torch.nn.functional.pad(filled.nonzero(), (1, 0)).int()
    layer = random(pack.vae.SparseConv3d(3, 4), 1.0)
    feats = torch.randn(len(coords), 3)
    grid = torch.zeros(1, 3, 6, 6, 6)
    grid[0, :, *coords[:, 1:].T.long()] = feats.T
    dense = torch.nn.functional.conv3d(grid, layer.weight.permute(0, 4, 1, 2, 3), layer.bias, padding=1)
    made = layer(pack.vae.sparse_tensor(feats, coords, 6)).feats
    assert torch.allclose(made, dense[0, :, *coords[:, 1:].T.long()].T, atol=1e-4)


def test_what_is_not_there_is_named(tmp_path, monkeypatch):
    monkeypatch.setattr(hi3dlib, "PACK", tmp_path)
    monkeypatch.setattr(hi3dlib, "find_model_path", lambda kind, name: None if name.startswith("hi3d") else tmp_path)
    assert hi3dlib.missing() == ["the Hi3D code", "the Hi3D INT8 weights"]


def test_a_shape_that_cannot_be_worked_on_is_said_plainly():
    with pytest.raises(SystemExit, match="geometry: Hi3D could not work on this shape: mesh must have non-zero extent"):
        with hi3dlib.plainly("geometry"):
            raise ValueError("mesh must have non-zero extent")
