"""Low-poly textures: carry the look of the textured model onto the low-poly mesh.

The textured model is turned into a dense cloud of surface points, one for every
texel of its own texture, so each point has an exact colour, metallic and
roughness value, and a surface direction that includes the detail of its normal
map. Every texel of the low-poly mesh's UV layout then takes its values from the
nearest of those points that faces the same way. Several places inside each
texel are looked up and averaged, so the maps are not jagged.

Ambient occlusion is measured on the detailed surface: the cloud is looked at
from many directions, and a point is in the open for a direction when nothing
nearer to the viewer covers it.

Nothing is cast as a ray: matching is by nearest point. The low-poly mesh lies
within a fraction of a percent of the detailed one, where the two give nearly
the same answer.

CPU only: numpy, scipy and pillow from the bridge stage's environment.
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bakelib import Appender, rasterise, smooth_normals, tangents, texel_weights, unit, write_glb  # noqa: E402
from glblib import accessor, image_bytes, read_glb  # noqa: E402
import glasslib  # noqa: E402
from stagelib import Stage  # noqa: E402

SOURCE_GRID = 4096  # the textured model is sampled on a grid this size at most
CHUNK = 1_000_000
NEIGHBOURS = 6
FACING = 0.1  # a point matches when its surface direction agrees at least this much (cosine)
LAYER_DEPTH = 0.012  # how far outside the low-poly surface the outermost layer is looked for, as a share of the model's size
SEEN_SAMPLES, SEEN_GRID, SEEN_VIEWS = 1_000_000, 192, 40  # for telling which side of each triangle is looked at
SEEN_LEAST = 4  # seen from behind at fewer places than this, a triangle stays as it is
AO_DIRECTIONS = 128
AO_GRID = 640  # depth pictures used for occlusion
AO_SIZE = 2048  # occlusion is worked out at this size at most, then enlarged
VIEW = 512  # one picture of the comparison
VIEWS = ((0.0, "front"), (90.0, "side"), (180.0, "back"))
LIGHT = np.array([0.35, 0.5, 0.8]) / np.linalg.norm([0.35, 0.5, 0.8])


def outputs_of(stage: Stage, name: str) -> dict:
    path = stage.job_dir / name / "result.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text()).get("outputs", {})


def existing(stage: Stage, relative: str | None) -> Path | None:
    if not relative:
        return None
    path = stage.job_path(relative)
    return path if path.is_file() else None


def single_primitive(doc: dict, name: str) -> dict:
    primitives = [prim for mesh in doc.get("meshes", []) for prim in mesh.get("primitives", [])]
    if len(primitives) != 1 or "TEXCOORD_0" not in primitives[0]["attributes"] or "indices" not in primitives[0]:
        raise SystemExit(f"lowbake: expected {name} to have one mesh with one UV set")
    return primitives[0]


def clear_shell(stage: Stage, positions: np.ndarray) -> glasslib.Shell | None:
    """The glass the cut-out left out, as a clear shell over the model; None when there was none."""
    from PIL import Image

    folder = stage.job_dir / "cutout"
    if not (folder / "glass.png").is_file() or not (folder / "cutout.png").is_file():
        return None
    with Image.open(folder / "glass.png") as a, Image.open(folder / "cutout.png") as b:
        glass_rgba, alpha = np.asarray(a.convert("RGBA")), np.asarray(b.convert("RGBA"))[:, :, 3].astype(np.float32) / 255.0
    shell = glasslib.shell(glass_rgba, alpha, positions)
    stage.log("glass: a clear shell over the model" if shell else "glass: not round enough for a shell; left out")
    return shell


def to_linear(values: np.ndarray) -> np.ndarray:
    v = values.astype(np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(values: np.ndarray) -> np.ndarray:
    v = np.clip(values, 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


class Model:
    """A GLB's mesh with the frame its normal map is defined in."""

    def __init__(self, path: Path, name: str) -> None:
        self.doc, self.blob = read_glb(path)
        self.prim = single_primitive(self.doc, name)
        attributes = self.prim["attributes"]
        self.positions = accessor(self.doc, self.blob, attributes["POSITION"]).astype(np.float32)
        self.uv = accessor(self.doc, self.blob, attributes["TEXCOORD_0"]).astype(np.float32)
        self.faces = accessor(self.doc, self.blob, self.prim["indices"]).reshape(-1, 3).astype(np.int64)
        # The detail bake writes the normals and tangents its map was made against; use those when present.
        if "NORMAL" in attributes and "TANGENT" in attributes:
            self.normals = accessor(self.doc, self.blob, attributes["NORMAL"]).astype(np.float32)
            self.tangent = accessor(self.doc, self.blob, attributes["TANGENT"]).astype(np.float32)
        else:
            self.normals = smooth_normals(self.positions, self.faces)
            self.tangent = tangents(self.positions, self.uv, self.faces, self.normals)

    def material(self) -> dict:
        return self.doc["materials"][self.prim["material"]] if "material" in self.prim else {}

    def picture(self, texture: dict | None):
        from PIL import Image

        if not texture:
            return None
        return Image.open(io.BytesIO(image_bytes(self.doc, self.blob, texture["index"])))


def surface(model: Model, owner: np.ndarray, y: np.ndarray, x: np.ndarray, grid: int):
    """Position, normal and tangent frame at texels (x, y) of a model's UV layout.
    The normal and tangent are the blended vertex values, not made unit length, as a renderer has them."""
    f = model.faces[owner[y, x]]
    w = texel_weights(model.uv, f, x, y, grid)

    def mix(values: np.ndarray) -> np.ndarray:
        return sum(values[f[:, k]] * w[:, k : k + 1] for k in range(3))

    return mix(model.positions), mix(model.normals), mix(model.tangent[:, :3]), model.tangent[f[:, 0], 3]


def detail_direction(n: np.ndarray, t: np.ndarray, sign: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """Surface direction in space from a normal-map colour, the way the detail bake stored it."""
    n = unit(n)
    t = unit(t - n * np.sum(n * t, axis=1, keepdims=True))
    b = np.cross(n, t) * sign[:, None]
    local = colour.astype(np.float32) / 127.5 - 1.0
    return unit(local[:, 0:1] * t + local[:, 1:2] * b + local[:, 2:3] * n).astype(np.float32)


def into_frame(direction: np.ndarray, n: np.ndarray, t: np.ndarray, sign: np.ndarray) -> np.ndarray:
    """A direction in space written in the frame a renderer builds from blended normals and tangents
    (bitangent = cross(normal, tangent) * sign), so that the renderer gets the same direction back."""
    b = np.cross(n, t) * sign[:, None]
    det = np.sum(t * np.cross(b, n), axis=1)
    flat = np.abs(det) < 1e-12
    side = np.where(det < 0, -1.0, 1.0)[:, None]
    local = np.stack(
        [np.sum(direction * np.cross(b, n), axis=1), np.sum(direction * np.cross(n, t), axis=1), np.sum(direction * np.cross(t, b), axis=1)],
        axis=1,
    ) * side
    local[flat] = (0.0, 0.0, 1.0)
    local = unit(local)
    local[:, 2] = np.maximum(local[:, 2], 0.05)  # a stored direction never points into the surface
    return unit(local)


# -- pictures of a point cloud ------------------------------------------------


def camera(yaw_degrees: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right, up and towards-the-viewer directions for a view turned round the upright axis."""
    a = np.radians(yaw_degrees)
    return np.array([np.cos(a), 0.0, -np.sin(a)]), np.array([0.0, 1.0, 0.0]), np.array([np.sin(a), 0.0, np.cos(a)])


class Pictures:
    """Paints points into several views, nearest to the viewer on top."""

    def __init__(self, centre: np.ndarray, radius: float) -> None:
        self.centre, self.scale = centre, VIEW / (2.0 * radius * 1.04)
        self.depth = [np.full(VIEW * VIEW, -np.inf, dtype=np.float32) for _ in VIEWS]
        self.colour = [np.full((VIEW * VIEW, 3), 255, dtype=np.uint8) for _ in VIEWS]

    def add(self, points: np.ndarray, facing: np.ndarray, shading: np.ndarray, base: np.ndarray) -> None:
        """facing: the surface's own direction, to leave out points seen from behind.
        shading: the direction used for light. base: colour in linear light."""
        light = 0.25 + 0.75 * np.clip(shading @ LIGHT.astype(np.float32), 0.0, 1.0)
        shown = np.round(to_srgb(base * light[:, None]) * 255.0).astype(np.uint8)
        p = points - self.centre.astype(np.float32)
        for k, (yaw, _) in enumerate(VIEWS):
            right, up, toward = (v.astype(np.float32) for v in camera(yaw))
            keep = facing @ toward > 0.0
            px = np.floor(p[keep] @ right * self.scale + VIEW / 2).astype(np.int64)
            py = np.floor(VIEW / 2 - p[keep] @ up * self.scale).astype(np.int64)
            inside = (px >= 0) & (px < VIEW) & (py >= 0) & (py < VIEW)
            cell = (py * VIEW + px)[inside]
            z = (p[keep] @ toward)[inside]
            np.maximum.at(self.depth[k], cell, z)
            top = z >= self.depth[k][cell]
            self.colour[k][cell[top]] = shown[keep][inside][top]

    def row(self) -> np.ndarray:
        return np.hstack([c.reshape(VIEW, VIEW, 3) for c in self.colour])

    def covered(self) -> np.ndarray:
        return np.hstack([np.isfinite(d).reshape(VIEW, VIEW) for d in self.depth])


# -- ambient occlusion ---------------------------------------------------------


def sphere_directions(count: int) -> np.ndarray:
    i = np.arange(count) + 0.5
    z = 1.0 - 2.0 * i / count
    angle = i * np.pi * (3.0 - np.sqrt(5.0))
    r = np.sqrt(1.0 - z * z)
    return np.stack([r * np.cos(angle), r * np.sin(angle), z], axis=1).astype(np.float32)


def occlusion(points: np.ndarray, normals: np.ndarray, cloud: np.ndarray, reach: float, report) -> np.ndarray:
    """Share of the soft light from all round that reaches each point (1 is fully in the open).

    For each direction the cloud is drawn as a depth picture seen from there. A point is covered for that
    direction when the surface drawn at its place is nearer to the viewer by more than a tolerance, and
    within reach. Only the nearest surface is known per place, so a near cover hidden behind a far one is missed.
    """
    centre = (cloud.min(axis=0) + cloud.max(axis=0)) / 2
    radius = float(np.linalg.norm(cloud - centre, axis=1).max()) * 1.02
    cell = 2.0 * radius / AO_GRID
    cloud = cloud - centre
    points = points - centre
    lit = np.zeros(len(points), dtype=np.float32)
    total = np.zeros(len(points), dtype=np.float32)
    directions = sphere_directions(AO_DIRECTIONS)
    for number, d in enumerate(directions):
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        u = np.cross(d, helper)
        u /= np.linalg.norm(u)
        v = np.cross(d, u)

        def place(p: np.ndarray) -> np.ndarray:
            col = np.clip(((p @ u + radius) / cell).astype(np.int64), 0, AO_GRID - 1)
            row = np.clip(((p @ v + radius) / cell).astype(np.int64), 0, AO_GRID - 1)
            return row * AO_GRID + col

        depth = np.full(AO_GRID * AO_GRID, -np.inf, dtype=np.float32)
        np.maximum.at(depth, place(cloud), cloud @ d)
        cosine = normals @ d
        towards = cosine > 0.02
        p = points[towards]
        c = cosine[towards]
        gap = depth[place(p)] - p @ d
        # A sloping surface covers a range of depths inside one cell of the picture; allow for it.
        slope = np.sqrt(np.clip(1.0 - c * c, 0.0, 1.0)) / c
        covered = (gap > cell * (1.5 + np.minimum(slope, 8.0))) & (gap < reach)
        lit[towards] += c * ~covered
        total[towards] += c
        if number % 16 == 15:
            report((number + 1) / len(directions))
    return np.where(total > 0, lit / np.maximum(total, 1e-9), 1.0)


# -- finishing a map -----------------------------------------------------------


def spread(image: np.ndarray, covered: np.ndarray, reach: int) -> np.ndarray:
    """Copy edge values outwards so texture filtering never pulls in the background."""
    from scipy import ndimage

    distance, (near_y, near_x) = ndimage.distance_transform_edt(~covered, return_indices=True)
    fill = ~covered & (distance <= reach)
    image[fill] = image[near_y[fill], near_x[fill]]
    return image


def outermost(position: np.ndarray, direction: np.ndarray, tree, cloud_normal: np.ndarray, depth: float, near: float) -> np.ndarray:
    """For each place on the low-poly surface, the first point of the textured model met on the way in from `depth`
    outside to `depth` inside that faces the same way; -1 where there is none.

    Cloth, glasses and teeth lie closer to what is under them than the low-poly surface follows either, so the nearest
    point is often one of the layer below. Seen from outside, the outermost layer is the one that shows.
    """
    chosen = np.full(len(position), -1, dtype=np.int64)
    height = np.full(len(position), depth, dtype=np.float32)
    left = np.arange(len(position))
    while len(left):
        distance, index = tree.query(position[left] + height[left, None] * direction[left], workers=-1)
        met = (distance <= near) & (np.einsum("nk,nk->n", cloud_normal[index], direction[left]) > FACING)
        chosen[left[met]] = index[met]
        height[left] -= np.maximum(distance, near)  # nothing lies closer than the nearest point, so go that far at once
        left = left[~met & (height[left] > -depth)]
    return chosen


def seen_sides(positions: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each triangle, at how many places its front and its back are seen from outside, over views from all round."""
    corners = positions[faces].astype(np.float64)
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(0)
    face = rng.choice(len(faces), SEEN_SAMPLES, p=size / size.sum())
    u, v = rng.random((2, SEEN_SAMPLES))
    over = u + v > 1
    u[over], v[over] = 1 - u[over], 1 - v[over]
    a, b, c = (corners[face, k] for k in range(3))
    points = a + u[:, None] * (b - a) + v[:, None] * (c - a)
    middle = (positions.min(axis=0) + positions.max(axis=0)) / 2
    points -= middle
    points *= 0.5 / max(float(np.linalg.norm(positions - middle, axis=1).max()), 1e-9)
    normal = cross / np.maximum(size, 1e-20)[:, None]
    front, back = np.zeros(len(faces), dtype=np.int64), np.zeros(len(faces), dtype=np.int64)
    for d in sphere_directions(SEEN_VIEWS).astype(np.float64):
        side = np.cross(d, [1.0, 0.0, 0.0] if abs(d[0]) < 0.9 else [0.0, 1.0, 0.0])
        side /= np.linalg.norm(side)
        x, y = ((points @ axis + 0.5) * (SEEN_GRID - 1) + 0.5 for axis in (side, np.cross(d, side)))
        cell = y.astype(np.int64) * SEEN_GRID + x.astype(np.int64)
        order = np.argsort(points @ d)
        top = np.full(SEEN_GRID * SEEN_GRID, -1, dtype=np.int64)
        top[cell[order]] = face[order]  # written from far to near, so the nearest stays
        shown = top[top >= 0]
        facing = normal[shown] @ d
        front += np.bincount(shown[facing > 0.15], minlength=len(faces))
        back += np.bincount(shown[facing < -0.15], minlength=len(faces))
    return front, back


def turn_outwards(positions: np.ndarray, uv: np.ndarray, faces: np.ndarray):
    """Turn over the triangles that are mostly seen from behind. A game engine does not draw those, which leaves holes.

    Where neighbours then face opposite ways, the surface changes sides. The two sides get vertices of their own, or
    their shared normals would cancel out. Returns positions, uv, faces, the side of each vertex and how many turned.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    front, back = seen_sides(positions, faces)
    wrong = (back > 1.15 * front) & (back >= SEEN_LEAST)  # a sheet seen from both sides has no right way round
    faces = faces.copy()
    faces[wrong] = faces[wrong][:, ::-1]

    _, weld = np.unique(positions, axis=0, return_inverse=True)
    corner = weld.reshape(-1)[faces]
    start, end = corner.reshape(-1), corner[:, [1, 2, 0]].reshape(-1)
    owner = np.repeat(np.arange(len(faces)), 3)
    key = np.minimum(start, end) * len(positions) + np.maximum(start, end)
    order = np.argsort(key, kind="stable")
    pair = np.flatnonzero(key[order][1:] == key[order][:-1])
    i, j = order[pair], order[pair + 1]
    agree = start[i] != start[j]
    links = coo_matrix((np.ones(int(agree.sum())), (owner[i][agree], owner[j][agree])), shape=(len(faces),) * 2)
    _, side = connected_components(links, directed=False)

    split, index = np.unique(np.column_stack([faces.reshape(-1), np.repeat(side, 3)]), axis=0, return_inverse=True)
    vertex = split[:, 0]
    return positions[vertex], uv[vertex], index.reshape(-1, 3), split[:, 1], int(wrong.sum())


def main() -> None:
    stage = Stage(Path(__file__).resolve().parent)
    p = stage.params
    low_path = existing(stage, outputs_of(stage, "unwrap").get("mesh"))
    if not p["enabled"] or low_path is None:
        stage.log("not enabled" if not p["enabled"] else "there is no low-poly mesh with UVs to texture")
        stage.finish({}, {"skipped": True})
        return
    source_stage = "bake"
    source_path = existing(stage, outputs_of(stage, "bake").get("mesh"))
    if source_path is None:
        source_stage, source_path = "texture", existing(stage, outputs_of(stage, "texture").get("mesh"))
    if source_path is None:
        raise SystemExit("lowbake: there is no textured model to take the look from; run the Texture stage first")

    from PIL import Image
    from scipy.spatial import cKDTree

    size = int(p["size"])
    timings: dict[str, float] = {}

    # -- the textured model as a cloud of points ------------------------------
    stage.progress("source", 0.0, f"Loading {source_path.name}")
    t = time.monotonic()
    high = Model(source_path, "the textured model")
    material = high.material()
    pbr = material.get("pbrMetallicRoughness", {})
    albedo_picture = high.picture(pbr.get("baseColorTexture"))
    if albedo_picture is None:
        raise SystemExit("lowbake: the textured model has no colour texture")
    grid = min(SOURCE_GRID, max(albedo_picture.size))

    def as_grid(picture, mode: str = "RGB") -> np.ndarray:
        picture = picture.convert(mode)
        if picture.size != (grid, grid):
            picture = picture.resize((grid, grid), Image.BILINEAR if max(picture.size) < grid else Image.BOX)
        return np.asarray(picture)

    albedo_map = as_grid(albedo_picture)
    mr_picture = high.picture(pbr.get("metallicRoughnessTexture"))
    mr_map = as_grid(mr_picture) if mr_picture is not None else None
    normal_picture = high.picture(material.get("normalTexture"))
    normal_map = as_grid(normal_picture) if normal_picture is not None else None
    base_factor = np.asarray(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3], dtype=np.float32)
    rough_factor, metal_factor = float(pbr.get("roughnessFactor", 1.0)), float(pbr.get("metallicFactor", 1.0))

    stage.progress("source", 0.04, "Sampling the textured model")
    owner = rasterise(high.uv, high.faces, grid)
    hy, hx = np.nonzero(owner >= 0)
    if len(hy) == 0:
        raise SystemExit("lowbake: the textured model's UV layout covers no texels")
    cloud = np.empty((len(hy), 3), dtype=np.float32)
    cloud_normal = np.empty((len(hy), 3), dtype=np.float32)
    cloud_detail = np.empty((len(hy), 3), dtype=np.float32)
    for start in range(0, len(hy), CHUNK):
        part = slice(start, start + CHUNK)
        position, n, tan, sign = surface(high, owner, hy[part], hx[part], grid)
        cloud[part] = position
        cloud_normal[part] = unit(n)
        cloud_detail[part] = detail_direction(n, tan, sign, normal_map[hy[part], hx[part]]) if normal_map is not None else cloud_normal[part]
    del owner
    stage.progress("source", 0.12, f"Indexing {len(cloud):,} surface points")
    tree = cKDTree(cloud)
    timings["source"] = time.monotonic() - t

    # -- the low-poly mesh ------------------------------------------------------
    stage.progress("layout", 0.2, "Mapping the low-poly mesh onto the texture")
    t = time.monotonic()
    low = Model(low_path, "the low-poly mesh")
    low.positions, low.uv, low.faces, side, turned = turn_outwards(low.positions, low.uv, low.faces)
    low.normals = smooth_normals(low.positions, low.faces, side)
    low.tangent = tangents(low.positions, low.uv, low.faces, low.normals)
    # Several places are looked up inside each texel, about as many as the textured model has points to give.
    fine = int(np.clip(round(grid / size), 1, 4))
    fine_grid = size * fine
    low_owner = rasterise(low.uv, low.faces, fine_grid)
    ly, lx = np.nonzero(low_owner >= 0)
    if len(ly) == 0:
        raise SystemExit("lowbake: the low-poly mesh's UV layout covers no texels")
    texel = (ly // fine) * size + lx // fine
    extent = float((low.positions.max(axis=0) - low.positions.min(axis=0)).max())
    reach = float(p["max_distance"]) * extent
    corners = high.positions[high.faces]
    area = float(np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum()) / 2
    spacing = (area / len(cloud)) ** 0.5  # how far apart the textured model's points lie
    timings["layout"] = time.monotonic() - t
    stage.log(f"textured model: {len(high.faces):,} faces, {len(cloud):,} points; low-poly: {len(low.faces):,} faces, {len(ly):,} places in {size} x {size}")

    # -- matching ---------------------------------------------------------------
    t = time.monotonic()
    ao_size = min(size, AO_SIZE)
    ao_texel = (ly // fine // (size // ao_size)) * ao_size + lx // fine // (size // ao_size)
    count = np.zeros(size * size)
    colour_sum = np.zeros((size * size, 3))
    surface_sum = np.zeros((size * size, 2))  # roughness, metallic
    normal_sum = np.zeros((size * size, 3))
    place_sum = np.zeros((ao_size * ao_size, 3))
    facing_sum = np.zeros((ao_size * ao_size, 3))
    ao_count = np.zeros(ao_size * ao_size)
    matched = np.full(len(ly), -1, dtype=np.int64)
    unsure = unmatched = 0
    distances = []
    for start in range(0, len(ly), CHUNK):
        part = slice(start, start + CHUNK)
        position, n, tan, sign = surface(low, low_owner, ly[part], lx[part], fine_grid)
        direction = unit(n)
        outer = outermost(position, direction, tree, cloud_normal, LAYER_DEPTH * extent, 1.4 * spacing)
        distance, index = tree.query(position, k=NEIGHBOURS, distance_upper_bound=reach, workers=-1)
        found = np.isfinite(distance)
        index = np.where(found, index, 0)
        agrees = found & (np.einsum("nkj,nj->nk", cloud_normal[index], direction) > FACING)
        # The outermost layer; failing that, the nearest point that faces the same way; failing that, the nearest of
        # any (the back of a thin part can be all there is within reach, or the low-poly surface may be turned over here).
        first = np.where(agrees.any(axis=1), np.argmax(agrees, axis=1), 0)
        rows = np.arange(len(first))
        layered = outer >= 0
        ok = layered | found[rows, first]
        unsure += int((ok & ~layered & ~agrees.any(axis=1)).sum())
        unmatched += int((~ok).sum())
        chosen = np.where(layered, outer, index[rows, first])[ok]
        matched[start : start + len(first)][ok] = chosen
        distances.append(np.linalg.norm(cloud[chosen[::16]] - position[ok][::16], axis=1))

        cell = texel[part][ok]
        sy, sx = hy[chosen], hx[chosen]
        colour = to_linear(albedo_map[sy, sx]) * base_factor
        local = into_frame(cloud_detail[chosen], n[ok], tan[ok], sign[ok])
        if mr_map is not None:
            rough = mr_map[sy, sx, 1].astype(np.float32) / 255.0 * rough_factor
            metal = mr_map[sy, sx, 2].astype(np.float32) / 255.0 * metal_factor
        else:
            rough = np.full(len(chosen), rough_factor, dtype=np.float32)
            metal = np.full(len(chosen), metal_factor, dtype=np.float32)
        count += np.bincount(cell, minlength=size * size)
        for k in range(3):
            colour_sum[:, k] += np.bincount(cell, weights=colour[:, k], minlength=size * size)
            normal_sum[:, k] += np.bincount(cell, weights=local[:, k], minlength=size * size)
        surface_sum[:, 0] += np.bincount(cell, weights=rough, minlength=size * size)
        surface_sum[:, 1] += np.bincount(cell, weights=metal, minlength=size * size)
        ao_cell = ao_texel[part][ok]
        ao_count += np.bincount(ao_cell, minlength=ao_size * ao_size)
        for k in range(3):
            place_sum[:, k] += np.bincount(ao_cell, weights=cloud[chosen, k], minlength=ao_size * ao_size)
            facing_sum[:, k] += np.bincount(ao_cell, weights=cloud_normal[chosen, k], minlength=ao_size * ao_size)
        stage.progress("match", 0.25 + 0.4 * min(1.0, (start + CHUNK) / len(ly)), f"Matching {len(ly):,} places to the textured model")
    del tree
    covered = (count > 0).reshape(size, size)
    if not covered.any():
        raise SystemExit("lowbake: nothing of the textured model lies within the search distance of the low-poly mesh")
    share = np.maximum(count, 1.0)[:, None]
    albedo = to_srgb(colour_sum / share).reshape(size, size, 3)
    rough_metal = (surface_sum / share).reshape(size, size, 2)
    flat = np.linalg.norm(normal_sum, axis=1) < 1e-9
    normal_sum[flat] = (0.0, 0.0, 1.0)
    normal = unit(normal_sum).reshape(size, size, 3)
    distances = np.concatenate(distances)
    timings["match"] = time.monotonic() - t

    # -- ambient occlusion -------------------------------------------------------
    t = time.monotonic()
    ao = np.ones((size, size), dtype=np.float32)
    if p["ambient_occlusion"]:
        stage.progress("occlusion", 0.66, "Measuring ambient occlusion")
        has = ao_count > 0
        points = (place_sum[has] / ao_count[has, None]).astype(np.float32)
        directions = unit(facing_sum[has]).astype(np.float32)
        value = occlusion(
            points, directions, cloud[:: max(1, len(cloud) // 3_000_000)], float(p["occlusion_distance"]) * extent,
            lambda done: stage.progress("occlusion", 0.66 + 0.2 * done, "Measuring ambient occlusion"),
        )
        small = np.ones(ao_size * ao_size, dtype=np.float32)
        small[has] = value
        small = spread(small.reshape(ao_size, ao_size), has.reshape(ao_size, ao_size), ao_size)
        if ao_size != size:
            small = np.asarray(Image.fromarray(small, "F").resize((size, size), Image.BILINEAR))
        ao = np.clip(small, 0.0, 1.0)
    timings["occlusion"] = time.monotonic() - t

    # -- the maps ------------------------------------------------------------------
    stage.progress("write", 0.88, "Writing the maps")
    t = time.monotonic()
    edge = max(8, size // 64)
    albedo_image = spread(np.round(albedo * 255.0).astype(np.uint8), covered, edge)
    normal_image = np.full((size, size, 3), (128, 128, 255), dtype=np.uint8)
    normal_image[covered] = np.round(normal[covered] * 127.5 + 127.5).clip(0, 255).astype(np.uint8)
    normal_image = spread(normal_image, covered, edge)
    orm = np.concatenate([ao[..., None], rough_metal], axis=2)
    orm_image = np.full((size, size, 3), (255, 255, 0), dtype=np.uint8)
    orm_image[covered] = np.round(np.clip(orm[covered], 0.0, 1.0) * 255.0).astype(np.uint8)
    orm_image = spread(orm_image, covered, edge)
    encoded = {}
    files = {}
    for name, image in (("albedo", albedo_image), ("normal", normal_image), ("orm", orm_image)):
        picture = Image.fromarray(image, "RGB")
        files[name] = stage.out_dir / f"{name}.png"
        picture.save(files[name], compress_level=6)
        encoded[name] = files[name].read_bytes()

    # -- the model -------------------------------------------------------------------
    doc: dict = {
        "asset": {"version": "2.0", "generator": "Anazurie"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "model"}],
        "bufferViews": [], "accessors": [],
    }
    out = Appender(doc, b"")
    attributes = {
        "POSITION": out.attribute(low.positions, "VEC3"),
        "NORMAL": out.attribute(low.normals, "VEC3"),
        "TANGENT": out.attribute(low.tangent, "VEC4"),
        "TEXCOORD_0": out.attribute(low.uv, "VEC2"),
    }
    doc["accessors"][attributes["POSITION"]].update(min=low.positions.min(axis=0).tolist(), max=low.positions.max(axis=0).tolist())
    wide = len(low.positions) > 65535
    indices = low.faces.astype(np.uint32 if wide else np.uint16).reshape(-1)
    doc["accessors"].append({"bufferView": out.view(indices.tobytes(), 34963), "componentType": 5125 if wide else 5123, "count": len(indices), "type": "SCALAR"})
    doc["images"] = [{"bufferView": out.view(encoded[name]), "mimeType": "image/png", "name": name} for name in ("albedo", "orm", "normal")]
    doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    doc["textures"] = [{"source": k, "sampler": 0} for k in range(3)]
    look = {
        "name": "baked",
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1},
            "metallicFactor": 1.0, "roughnessFactor": 1.0,
        },
        "normalTexture": {"index": 2},
        # As on the textured model. A sheet without thickness, such as a thin hem, then shows from both sides.
        "doubleSided": True,
    }
    if p["ambient_occlusion"]:
        look["occlusionTexture"] = {"index": 1}
    doc["materials"] = [look]
    doc["meshes"] = [{"name": "model", "primitives": [{"attributes": attributes, "indices": len(doc["accessors"]) - 1, "material": 0, "mode": 4}]}]
    glass = clear_shell(stage, low.positions)
    if glass:
        glasslib.add(doc, out, glass)
    model_path = stage.out_dir / "game_model.glb"
    write_glb(model_path, doc, out.blob())
    timings["write"] = time.monotonic() - t

    # -- side by side -------------------------------------------------------------------
    stage.progress("compare", 0.93, "Comparing with the textured model")
    t = time.monotonic()
    centre = (cloud.min(axis=0) + cloud.max(axis=0)) / 2
    radius = float(np.linalg.norm(cloud - centre, axis=1).max())
    before, after = Pictures(centre, radius), Pictures(centre, radius)
    for start in range(0, len(cloud), CHUNK):
        part = slice(start, start + CHUNK)
        before.add(cloud[part], cloud_normal[part], cloud_detail[part], to_linear(albedo_map[hy[part], hx[part]]) * base_factor)
    for start in range(0, len(ly), CHUNK):
        part = slice(start, start + CHUNK)
        position, n, tan, sign = surface(low, low_owner, ly[part], lx[part], fine_grid)
        ty, tx = ly[part] // fine, lx[part] // fine
        # Read the finished maps back the way a renderer would.
        local = normal_image[ty, tx].astype(np.float32) / 127.5 - 1.0
        b = np.cross(n, tan) * sign[:, None]
        shading = unit(local[:, 0:1] * tan + local[:, 1:2] * b + local[:, 2:3] * n)
        after.add(position, unit(n), shading, to_linear(albedo_image[ty, tx]))
    top, bottom = before.row(), after.row()
    both = before.covered() & after.covered()
    either = before.covered() | after.covered()
    difference = float(np.abs(top[both].astype(np.float32) - bottom[both].astype(np.float32)).mean() / 255.0) if both.any() else 1.0
    outline = float((either & ~both).sum() / max(1, either.sum()))
    comparison_path = stage.out_dir / "comparison.png"
    # Cut away the empty margins, the same from both rows so the two stay lined up.
    rows = np.nonzero(either.any(axis=1))[0]
    keep_rows = slice(max(0, rows[0] - 8), rows[-1] + 9) if len(rows) else slice(0, VIEW)
    keep_columns = np.zeros(either.shape[1], dtype=bool)
    for k in range(len(VIEWS)):
        columns = np.nonzero(either[:, k * VIEW : (k + 1) * VIEW].any(axis=0))[0]
        if len(columns):
            keep_columns[k * VIEW + max(0, columns[0] - 8) : k * VIEW + min(VIEW, columns[-1] + 9)] = True
    Image.fromarray(np.vstack([top[keep_rows][:, keep_columns], bottom[keep_rows][:, keep_columns]]), "RGB").save(comparison_path, compress_level=6)
    timings["compare"] = time.monotonic() - t

    places = len(ly)
    stage.log(
        f"{size} x {size}: {int(covered.sum()):,} texels; matched {100 * (1 - unmatched / places):.2f}% of places "
        f"({100 * unsure / places:.2f}% without a surface facing the same way); mean distance {distances.mean() / extent:.4f} of the size; "
        f"pictures differ by {100 * difference:.1f}%"
    )
    stage.finish(
        outputs={
            "mesh": stage.relative(model_path),
            "albedo": stage.relative(files["albedo"]),
            "normal": stage.relative(files["normal"]),
            "orm": stage.relative(files["orm"]),
            "comparison": stage.relative(comparison_path),
        },
        metrics={
            "size": size,
            "source": source_stage,
            "source_has": {"normal_map": normal_map is not None, "metallic_roughness": mr_map is not None},
            "source_points": int(len(cloud)),
            "faces": int(len(low.faces)),
            "vertices": int(len(low.positions)),
            "faces_turned": turned,
            "texels": int(covered.sum()),
            "coverage": round(float(covered.mean()), 3),
            "places_per_texel": fine * fine,
            "places": places,
            "unmatched_share": round(unmatched / places, 5),
            "unsure_share": round(unsure / places, 5),
            "distance": {
                "mean": round(float(distances.mean() / extent), 5),
                "p99": round(float(np.percentile(distances, 99) / extent), 5),
            },
            "occlusion": {"mean": round(float(ao[covered].mean()), 3), "darkest": round(float(ao[covered].min()), 3)},
            "comparison": {"colour_difference": round(difference, 4), "outline_difference": round(outline, 4)},
            "bytes": model_path.stat().st_size,
            "timings": {k: round(v, 1) for k, v in timings.items()},
        },
    )


if __name__ == "__main__":
    main()
