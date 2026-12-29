"""The mesh tools that stand for ComfyUI's mesh nodes: files, cameras, pictures, baking, remeshing and unwrapping."""

import dataclasses
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import trimesh  # noqa: E402
from scipy import sparse  # noqa: E402

from native.mesh import (Mesh, apply_textures, bake_from_views, bake_from_voxels, load_mesh, orbit_camera, remesh, render,  # noqa: E402
                         rig, save_glb, unwrap)
from native.mesh import baking, raster, solid, topology  # noqa: E402
from native.mesh.nearest import Tree, point_triangle  # noqa: E402


def dice(seed: int = 5) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def as_mesh(shape: trimesh.Trimesh) -> Mesh:
    return Mesh(torch.from_numpy(np.array(shape.vertices, np.float32)), torch.from_numpy(np.array(shape.faces, np.int32)))


def ball(size: float = 0.4) -> Mesh:
    return as_mesh(trimesh.creation.icosphere(subdivisions=3, radius=size))


def volume(mesh: Mesh) -> float:
    return trimesh.Trimesh(mesh.vertices.numpy(), mesh.faces.numpy(), process=False).volume


def closed(mesh: Mesh) -> bool:
    return trimesh.Trimesh(mesh.vertices.numpy(), mesh.faces.numpy(), process=False).is_watertight


@pytest.fixture(scope="module")
def laid_ball() -> Mesh:
    return unwrap(ball(), 256, 2, "cpu")


def test_a_glb_comes_back_as_it_was_written(laid_ball, tmp_path):
    shades = torch.randint(0, 256, (16, 16, 3), generator=dice()).float() / 255
    mesh = apply_textures(laid_ball, shades, metallic=shades[..., 0], roughness=shades[..., 1])
    save_glb(mesh, tmp_path / "ball.glb")
    back = load_mesh(tmp_path / "ball.glb")
    assert torch.equal(back.vertices, mesh.vertices) and torch.equal(back.faces, mesh.faces) and torch.equal(back.uvs, mesh.uvs)
    assert torch.allclose(back.texture, shades, atol=1e-6)
    assert torch.allclose(back.metallic_roughness[..., 2], shades[..., 0], atol=1e-6)
    assert torch.allclose(back.metallic_roughness[..., 1], shades[..., 1], atol=1e-6)


@pytest.mark.parametrize("kind", ["obj", "stl"])
def test_other_files_open_too(kind, tmp_path):
    shape = trimesh.creation.box((1, 2, 3))
    shape.export(tmp_path / f"box.{kind}")
    mesh = load_mesh(tmp_path / f"box.{kind}")
    assert len(mesh.faces) == 12 and abs(volume(mesh)) == pytest.approx(6, rel=1e-4)


def test_a_broken_file_says_so(tmp_path):
    (tmp_path / "bad.glb").write_bytes(b"glTF" + bytes(40))
    with pytest.raises(ValueError):
        load_mesh(tmp_path / "bad.glb")


def test_cameras_stand_around_the_mesh():
    mesh = ball(0.5)
    first = orbit_camera(mesh, 0.0, 2.0, 40.0)
    assert first.position == pytest.approx((0, 0, 2 * 2 * 0.5), abs=1e-2)
    assert orbit_camera(mesh, 90.0, 2.0, 40.0).position[0] == pytest.approx(2, abs=1e-2)
    around = rig(first, 4, poles=True)
    assert len(around) == 6
    assert all(math.dist(c.position, c.target) == pytest.approx(math.dist(first.position, first.target), rel=1e-5) for c in around)
    assert around[4].position[1] > 1.9 and around[5].position[1] < -1.9


def test_the_nearest_place_is_the_one_a_full_search_finds():
    triangles = torch.rand(700, 1, 3, generator=dice()) + 0.1 * torch.rand(700, 3, 3, generator=dice(6))
    points = torch.rand(400, 3, generator=dice(7)) * 2 - 0.5
    distance, place, triangle = Tree(triangles).nearest(points)
    spots, squared = point_triangle(points.repeat_interleave(700, 0), triangles.repeat(400, 1, 1))
    best = squared.view(400, 700).min(1)
    assert torch.allclose(distance, best.values.sqrt(), atol=1e-6)
    assert torch.allclose((points - place).norm(dim=1), distance, atol=1e-6)
    assert torch.allclose(squared.view(400, 700)[torch.arange(400), triangle].sqrt(), distance, atol=1e-6)
    near = Tree(triangles).nearest(points, within=0.1)
    assert torch.equal(near[2] >= 0, distance <= 0.1) and torch.isinf(near[0][near[2] < 0]).all()


def test_a_camera_sees_the_first_triangle_along_each_ray():
    triangles = torch.rand(60, 1, 3, generator=dice()) - 0.5 + 0.4 * (torch.rand(60, 3, 3, generator=dice(6)) - 0.5)
    camera = orbit_camera(Mesh(triangles.reshape(-1, 3), torch.arange(180).view(-1, 3)), 30.0, 1.2, 40.0)
    distance, face = raster.seen_from(triangles, camera, 40, 30)
    eye, ways = raster.rays(camera, 40, 30, torch.device("cpu"))
    a, b, c = triangles.double().unbind(1)
    # each ray against each triangle, as three equations for the distance and two weights
    sides = torch.stack([-ways.reshape(-1, 1, 3).double().expand(-1, 60, 3), (b - a).expand(1200, 60, 3), (c - a).expand(1200, 60, 3)], -1)
    far, u, v = torch.linalg.solve(sides, (eye.double() - a).expand(1200, 60, 3)).unbind(-1)
    far = torch.where((u >= 0) & (v >= 0) & (u + v <= 1) & (far > 0), far, float("inf"))
    best = far.min(1)
    seen = torch.isfinite(best.values)
    assert 100 < int(seen.sum()) < 1200
    assert torch.equal(face.reshape(-1), torch.where(seen, best.indices, -1))
    assert torch.allclose(distance.reshape(-1)[seen], best.values[seen].float(), atol=1e-5)


def test_the_pictures_show_the_mesh():
    mesh = ball()
    cameras = rig(orbit_camera(mesh, 0.0, 1.5, 40.0), 4)
    normals, mask = render(mesh, cameras, 65, 65, "world normal", "#ffffff", device="cpu")
    assert torch.allclose(normals[0, 32, 32], torch.tensor([0.5, 0.5, 1.0]), atol=0.06)  # the front looks at the first camera
    assert torch.allclose(normals[2, 32, 32], torch.tensor([0.5, 0.5, 0.0]), atol=0.06)  # and the back away from it
    assert (normals[mask == 0] == 1).all() and 0.2 < float(mask.mean()) < 0.8
    places, mask = render(mesh, cameras, 65, 65, "position", device="cpu")
    assert torch.allclose(places[mask > 0].norm(dim=1), torch.tensor(0.4), atol=0.01)
    with pytest.raises(ValueError):
        render(mesh, cameras, 8, 8, "texture", device="cpu")


def test_unwrapping_gives_each_face_a_place_of_its_own(laid_ball):
    before = ball()
    assert len(laid_ball.faces) == len(before.faces)
    assert torch.allclose(laid_ball.vertices[laid_ball.faces.long()], before.vertices[before.faces.long()])
    uvs = laid_ball.uvs
    assert uvs.min() >= 0 and uvs.max() <= 1
    a, b, c = uvs[laid_ball.faces.long()].double().unbind(1)
    areas = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).abs() / 2
    covered = raster.laid_out(uvs, laid_ball.faces.long(), 1024)[2]
    assert float(areas.min()) > 0
    assert float(covered.float().mean()) == pytest.approx(float(areas.sum()), rel=0.03)  # less if faces lay over each other


def test_painted_views_come_back_from_the_texture(laid_ball):
    cameras = rig(orbit_camera(laid_ball, 0.0, 1.5, 40.0), 4, poles=True)
    places, mask = render(laid_ball, cameras, 256, 256, "position", device="cpu")
    paint = torch.where(mask[..., None] > 0, places + 0.5, 1.0)  # a colour for each place
    texture, seen = bake_from_views(laid_ball, paint, cameras, 256, device="cpu")
    worn = apply_textures(laid_ball, texture)
    shown, mask = render(worn, [orbit_camera(laid_ball, 45.0, 1.5, 40.0)], 128, 128, "texture", device="cpu")
    where = render(laid_ball, [orbit_camera(laid_ball, 45.0, 1.5, 40.0)], 128, 128, "position", device="cpu")[0]
    assert float((shown - where - 0.5).abs()[mask > 0].mean()) < 0.01
    assert float(seen.max()) <= 1 and float((seen > 0).float().mean()) > 0.3


def test_a_colour_spreads_to_the_places_nearest_to_it():
    picture, known = torch.zeros(1500, 40, 1), torch.zeros(1500, 40, dtype=torch.bool)  # more rows than are coloured at once
    for row, colour in ((100, 1.0), (1300, 2.0)):
        picture[row], known[row] = colour, True
    spread = baking.spread(picture, known)
    assert (spread[:700] == 1.0).all() and (spread[701:] == 2.0).all()


def test_a_masked_view_paints_nothing(laid_ball):
    cameras = [orbit_camera(laid_ball, 0.0, 1.5, 40.0)]
    red = torch.tensor([1.0, 0.0, 0.0]).expand(1, 64, 64, 3)
    worn = apply_textures(laid_ball, torch.full((64, 64, 3), 0.25))
    kept, seen = bake_from_views(worn, red, cameras, 64, fill_unseen=False, masks=torch.zeros(1, 64, 64), device="cpu")
    assert not seen.any() and torch.allclose(kept, torch.tensor(0.25), atol=1e-4)


def test_only_the_outer_outline_loses_paint_like_the_background():
    view, outside = torch.ones(100, 100, 3), torch.ones(100, 100, dtype=torch.bool)
    outside[20:80, 20:80] = False
    view[21:80, 20:80] = 0.2  # the figure was painted one row too low
    view[45:50, 45:50] = 1.0  # the white of an eye
    gaps = baking._gaps(view, outside)
    assert gaps[20, 30:70].all()
    assert not gaps[44:51, 44:51].any()


def test_voxels_colour_the_surface(laid_ball):
    side = 32
    cells = torch.stack(torch.meshgrid(*[torch.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3)
    middle = (cells + 0.5) / side - 0.5
    near = (middle.norm(dim=1) - 0.4).abs() < 0.08
    colours = torch.cat([middle + 0.5, torch.full((len(cells), 1), 0.25), torch.full((len(cells), 1), 0.75), torch.ones(len(cells), 1)], 1)
    colour, metal, rough = bake_from_voxels(laid_ball, cells[near].int(), colours[near], side, 128, device="cpu")
    assert torch.allclose(metal, torch.tensor(0.25), atol=1e-3) and torch.allclose(rough, torch.tensor(0.75), atol=1e-3)
    face, parts, covered = raster.laid_out(laid_ball.uvs, laid_ball.faces.long(), 128)
    places = (laid_ball.vertices[laid_ball.faces.long()][face] * parts[..., None]).sum(2)
    assert float((colour - places - 0.5).abs()[covered].max()) < 0.03


def test_places_without_a_voxel_take_the_colour_of_one_near_them():
    cells = torch.tensor([[10, 10, 10], [10, 10, 14], [30, 30, 30]])
    voxels = baking._Voxels(cells, torch.eye(3), 32)
    points = (torch.tensor([[10.0, 10.0, 11.4], [10.0, 10.0, 12.6], [20.0, 25.0, 25.0]]) + 0.5) / 32 - 0.5
    assert voxels.nearest(points).argmax(1).tolist() == [0, 1, 2]
    assert voxels.blended(points)[1].tolist() == [False, False, False]


def test_the_cheapest_border_costs_as_much_as_all_that_flows():
    n = 300
    chance = np.random.default_rng(4)
    pairs = set()
    for k in range(4):  # four rounds of partners, so that nobody has more than four neighbours
        order = chance.permutation(n)
        pairs |= {(min(a, b), max(a, b)) for a, b in order.reshape(-1, 2).tolist()}
    beside, pipes = -torch.ones(n, 4, dtype=torch.long), torch.zeros(n, 4)
    for a, b in sorted(pairs):
        price = float(chance.integers(1, 100))
        for one, two in ((a, b), (b, a)):
            slot = int((beside[one] >= 0).sum())
            beside[one, slot], pipes[one, slot] = two, price
    source = torch.from_numpy(chance.integers(0, 200, n) * (chance.random(n) < 0.2)).float()
    sink = torch.from_numpy(chance.integers(0, 200, n) * (chance.random(n) < 0.2)).float()
    kept = solid.smallest_cut(beside, pipes, source, sink)
    cut = sum(pipes[i, k] for i in range(n) for k in range(4) if beside[i, k] >= 0 and kept[i] and not kept[beside[i, k]])
    cost = float(source[~kept].sum() + sink[kept].sum() + cut)
    flow = np.zeros((n + 2, n + 2), np.int32)
    for i in range(n):
        for k in range(4):
            if beside[i, k] >= 0:
                flow[i, beside[i, k]] = pipes[i, k]
    flow[n, :n], flow[:n, n + 1] = source, sink
    assert cost == pytest.approx(sparse.csgraph.maximum_flow(sparse.csr_matrix(flow), n, n + 1).flow_value)


def test_remeshing_keeps_the_form_and_closes_it():
    before = ball()
    after = remesh(before, resolution=32, device="cpu")
    assert closed(after)
    assert volume(after) == pytest.approx(4 / 3 * math.pi * (0.4 + 0.5 / 32) ** 3, rel=0.03)  # half a cell larger


def test_remeshing_drops_inner_walls_and_small_holes():
    outer, inner = ball(0.4), ball(0.3)
    outer = dataclasses.replace(outer, faces=outer.faces[4:])  # a small hole
    both = Mesh(torch.cat([outer.vertices, inner.vertices]), torch.cat([outer.faces, inner.faces + len(outer.vertices)]))
    after = remesh(both, resolution=32, device="cpu")
    assert closed(after)
    assert float(after.vertices.norm(dim=1).min()) > 0.33
    assert volume(after) == pytest.approx(volume(ball(0.4 + 0.5 / 32)), rel=0.05)


def test_remeshing_gives_the_mesh_back_where_it_was():
    far = ball()
    far = dataclasses.replace(far, vertices=far.vertices * 7 + torch.tensor([30.0, 0.0, -4.0]))
    after = remesh(far, resolution=32, device="cpu")
    middle = (after.vertices.amin(0) + after.vertices.amax(0)) / 2
    assert torch.allclose(middle, torch.tensor([30.0, 0.0, -4.0]), atol=0.1)
    assert volume(after) == pytest.approx(volume(far), rel=0.12)


def test_parts_are_found_and_small_ones_dropped():
    labels = topology.components(torch.tensor([[5, 4], [4, 3], [1, 0]]), 7)
    assert labels.tolist() == [0, 0, 2, 3, 3, 3, 6]
    big, small = ball(), torch.tensor([[0, 1, 2]]) + len(ball().vertices)
    assert len(topology.large_parts(torch.cat([big.faces.long(), small]), len(big.vertices) + 3, 0.01)) == len(big.faces)
