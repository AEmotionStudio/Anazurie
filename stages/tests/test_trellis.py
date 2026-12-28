"""TRELLIS.2 and Pixal3D without their weights: the way from noise to a shape, the cells, and what the views show."""

import math

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

import trellislib  # noqa: E402
from native import dinov3, trellis2, trellis2_sparse, trellis2_vae  # noqa: E402


def random(network):
    for value in network.parameters():
        value.data = torch.randn_like(value) * 0.15
    return network.eval().requires_grad_(False)


def some_cells(side: int = 6, share: float = 0.4) -> torch.Tensor:
    filled = torch.rand(1, side, side, side, generator=torch.Generator().manual_seed(3)) < share
    return filled.nonzero().int()


def test_the_levels_are_those_of_the_models():
    first = trellislib.STRUCTURE.levels()
    assert len(first) == 13 and first[0] == 1.0 and first[-1] == 0.0
    assert first[11] == pytest.approx(5 * (0.005 / 1.004) / (1 + 4 * (0.005 / 1.004)))  # the line was shifted once already
    table = trellislib.REFINE.levels()
    assert table[1] == pytest.approx(trellislib.shifted(3.0, 0.917)) and len(table) == 13
    for way in (trellislib.STRUCTURE, trellislib.SHAPE, trellislib.REFINE, trellislib.PAINT):
        levels = way.levels()
        assert all(a > b for a, b in zip(levels, levels[1:]))


def test_a_network_that_knows_the_shape_leads_to_it():
    wanted, now = torch.randn(20, 32), torch.randn(20, 32)
    asked = []

    def network(x, level, pictured):
        asked.append((level, pictured))
        return (x - wanted) / level

    made = trellislib.solve(trellislib.SHAPE, now, network)
    assert torch.allclose(made, wanted, atol=1e-5)
    alone = {level for level, pictured in asked if pictured} - {level for level, pictured in asked if not pictured}
    assert alone and max(alone) <= trellislib.SHAPE.until  # near the end nothing pushes any more
    asked.clear()
    trellislib.solve(trellislib.PAINT, now, network)
    assert len(asked) == 12 and all(pictured for _, pictured in asked)


def test_noise_is_drawn_number_by_number():
    drawn = torch.randn(1, 32, 7, 1, generator=torch.Generator().manual_seed(5))
    assert torch.equal(trellislib.noise(5, 7), drawn[0, :, :, 0].T)


@pytest.mark.parametrize("keep", [True, False])
def test_the_sparse_convolution_is_a_full_one_with_zeros(monkeypatch, keep):
    coords, feats = some_cells(), None
    feats = torch.randn(len(coords), 4)
    layer = random(trellis2_sparse.SparseConv3d(4, 5, keep))
    full = torch.zeros(1, 4, 6, 6, 6)
    b, x, y, z = coords.long().T
    full[b, :, x, y, z] = feats
    wanted = torch.nn.functional.conv3d(full, layer.weight.movedim(-1, 1), layer.bias, padding=1)[b, :, x, y, z]
    monkeypatch.setattr(trellis2_sparse, "AT_ONCE", 27 * 4 * 4 * 10)  # ten cells at once
    x = trellis2_sparse.SparseTensor(feats, coords)
    assert torch.allclose(layer(x).feats, wanted, atol=1e-5)
    assert torch.allclose(layer(x).feats, wanted, atol=1e-5)  # with what the cache has now


def test_models_of_a_batch_do_not_see_each_other():
    cells = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 2]], dtype=torch.int32)
    x = trellis2_sparse.SparseTensor(torch.zeros(3, 1), cells)
    near = trellis2_sparse.neighbour_map(trellis2_sparse.HashMap(trellis2_sparse.keys_of(cells, x.spatial_shape)), cells, x.spatial_shape)
    assert [sorted(row[row >= 0].tolist()) for row in near] == [[0], [1, 2], [1, 2]]
    assert x.layout == [slice(0, 1), slice(1, 3)]


def test_colours_get_the_cells_of_the_shape():
    size = {"inside": 8, "widths": (64, 32, 16), "depths": (1, 1, 0)}
    shape, colour = random(trellis2_vae.Decoder(7, True, **size)), random(trellis2_vae.Decoder(6, False, **size))
    coords = some_cells()
    feats = torch.randn(len(coords), 8)
    numbers, cells, stayed = shape(feats, coords)
    assert numbers.shape == (len(cells), 7) and torch.equal(shape.cells(feats, coords), cells)
    assert set(map(tuple, (cells[:, 1:] // 4).tolist())) <= set(map(tuple, coords[:, 1:].tolist()))
    numbers, same, _ = colour(feats, coords, stayed)
    assert numbers.shape == (len(cells), 6) and torch.equal(same, cells)


def test_a_crossed_edge_makes_two_triangles():
    cells = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 2], [0, 1, 2, 2], [0, 1, 2, 1], [0, 3, 3, 3]], dtype=torch.int32)
    numbers = torch.zeros(5, 7)
    numbers[:, 3:6] = -1
    numbers[0, 3] = numbers[4, 3] = 1  # the last has no cells around it
    points, faces = trellis2_vae.mesh(numbers, cells, 4)
    assert torch.allclose(points[0], torch.tensor([1.5, 1.5, 1.5]) / 4 - 0.5)
    assert faces.tolist() == [[0, 1, 3], [3, 1, 2]]
    numbers[[0, 2], 6] = 3
    assert trellis2_vae.mesh(numbers, cells, 4)[1].tolist() == [[0, 1, 2], [0, 2, 3]]


def test_the_cameras_go_round_to_the_left_of_the_object():
    angle = math.radians(20)
    cameras = trellis2.cameras([0.0, 90.0, 180.0, 270.0], 1.1 * 0.5 / math.tan(angle / 2))
    middle, side, top, front = (torch.tensor([cell]) for cell in ([8, 8, 8], [16, 8, 8], [8, 16, 8], [8, 8, 16]))

    def seen(cell, view):
        return trellis2.in_view(trellis2.in_world(cell, 17), cameras[view], angle)[0]

    for view in range(4):
        assert seen(middle, view).abs().max() < 1e-5
        assert seen(top, view)[1] < -0.8  # up in the picture
    assert seen(side, 0)[0] > 0.8 and seen(side, 2)[0] < -0.8
    assert seen(front, 1)[0] < -0.8 and seen(front, 3)[0] > 0.8


def test_a_plain_reading_stays_plain_when_drawn_finer():
    network = random(dinov3.NAF(64))
    network.image_encoder.rope.periods = torch.rand(4) + 0.5
    drawn = network(torch.rand(1, 3, 192, 192), torch.ones(1, 8, 12, 12), 48)
    assert drawn.shape == (1, 8, 48, 48)
    assert torch.allclose(drawn[:, :, 16:32, 16:32], torch.ones(1))  # at the edge the empty border mixes in


def test_the_eye_gives_a_row_for_each_patch():
    assert random(dinov3.Dino(64, 4, 1))(torch.rand(1, 3, 64, 96)).shape == (1, dinov3.FIRST + 4 * 6, 64)


def test_the_finer_grid_holds_the_finest_cells():
    cells = torch.tensor([[0, 0, 7, 8], [0, 1, 0, 15], [0, 511, 511, 511]])
    assert trellislib.coarser(cells, False).tolist() == [[0, 0, 0, 1], [0, 63, 63, 63]]
    assert trellislib.coarser(cells, True).tolist() == [[0, 0, 0, 2], [0, 0, 1, 1], [0, 63, 63, 63]]


@pytest.mark.parametrize("pixal3d", [False, True])
def test_from_pictures_to_colours(monkeypatch, pixal3d):
    """The whole way with small networks in place of the large ones."""
    from native import packed

    asked = []

    class Flow(torch.nn.Module):
        def __init__(self, large):
            super().__init__()
            self.inside, self.outside = large.input_layer.in_features, large.out_layer.out_features
            views = large.blocks[0].cross_attn
            self.at_cells = views.proj_linear.in_features if hasattr(views, "proj_linear") else None

        def forward(self, x, turn, level, seen, at_cells=None):
            assert x.shape == (len(turn), self.inside) and (at_cells is None) == (self.at_cells is None)
            if at_cells is not None:
                assert at_cells.shape == (len(x), self.at_cells)
            return x[:, :self.outside]

    class Eye(torch.nn.Module):
        def forward(self, picture):
            return torch.ones(1, dinov3.FIRST + (picture.shape[-1] // 16) ** 2, 1024)

    class File:
        def __init__(self, stage_name, path, device, dtype):
            self.dtype = dtype

        def part(self, build, prefix=""):
            asked.append(prefix)
            if prefix.startswith("model."):
                with torch.device("meta"):
                    return Flow(build())
            if prefix == "":
                return Eye()
            if prefix == "naf.":
                return lambda picture, read, side: torch.ones(1, 1024, 8, 8, dtype=read.dtype)
            if prefix == "struct_dec.":
                full = -torch.ones(1, 1, 64, 64, 64)
                full[..., 20:24, 30:34, 40:42] = 1
                return lambda x: full
            size = {"widths": (64, 32, 16, 8, 8), "depths": (0, 0, 0, 0, 0)}
            network = random(trellis2_vae.Decoder(7 if prefix == "shape_dec." else 6, prefix == "shape_dec.", **size))
            for blocks in network.blocks:
                for block in blocks:
                    if hasattr(block, "to_subdiv"):
                        block.to_subdiv.weight.data.zero_()
                        block.to_subdiv.bias.data = torch.tensor([1.0, -1, -1, -1, -1, -1, -1, 1])
            return network.half()

    monkeypatch.setattr(packed, "File", File)
    picture = Image.fromarray(np.zeros((1024, 1024, 3), np.uint8))
    pictures = {name: picture for name in ("front", "back")} if pixal3d else picture
    model = trellislib.Trellis("geometry", pictures, dict.fromkeys(("unet", "vae", "eye", "paint")), device="cpu")
    said = []
    shape = model.shape(7, lambda label, share: said.append((label, share)))
    assert said[0][0] == "Laying out the shape: step 1/12" and said[-1][0] == "Building the mesh"
    assert [share for _, share in said] == sorted(share for _, share in said)
    assert shape.points.dtype == torch.float32 and shape.faces.shape[1] == 3 and shape.points.abs().max() < 0.6
    colours = model.colours(shape, 7)
    assert colours.side == 1024 and colours.numbers.shape == (len(shape.points), 6)
    # The cell of each point, both with y up.
    assert (shape.points - ((colours.coords + 0.5) / 1024 - 0.5)).abs().max() < 1.01 / 1024
    assert asked.count("model.shape2txt.") == 1 and ("naf." in asked) is pixal3d


def test_rounding_as_comfyui_does_stays_near_the_exact_product():
    from native import packed

    matrix = torch.randn(64, 512)
    scale = matrix.abs().amax(1) / 127
    bias = torch.randn(64)
    layer = packed.Packed(packed.INT8, (matrix / scale[:, None]).round().to(torch.int8), scale, None, 256, bias)
    x = torch.randn(2, 40, 512)
    exact = packed.turned(x) @ (layer.weight.float() * scale[:, None]).T + bias
    network = torch.nn.Sequential(layer)
    assert packed.closely(network) is network and layer.close
    made = layer(x.bfloat16())
    assert made.dtype == torch.bfloat16 and made.shape == (2, 40, 64)
    assert (made.float() - exact).std() < 0.03 * exact.std()
