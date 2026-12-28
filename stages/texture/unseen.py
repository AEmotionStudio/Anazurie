"""Colours for the places that none of the painted views shows well.

Inside sleeves, under a coat or between the legs, the bake grows the colour of the last seen place outwards ring by
ring, which leaves hard bands, and places seen only at a glancing angle pick up streaks from the edge of the drawing.
Here both are replaced: the colour runs smoothly along the surface between the places around that were seen well.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from bakelib import rasterise, texel_weights, with_pictures
from glblib import accessor, image_bytes, read_glb

SEEN = 0.04  # the confidence of the bake (cosine of the viewing angle, less near outlines) from which a place keeps its own colour
UNSEEN = 0.005  # and below which nothing of it is used; higher limits blur hems and teeth that can be seen


def smooth_fill(places: np.ndarray, faces: np.ndarray, colours: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Colours [N, C] for all places: the known ones keep theirs, and each other one gets the mean of its neighbours
    along the mesh. A piece without any known place takes the colour of the nearest known place in space."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu
    from scipy.spatial import cKDTree

    out = colours.astype(np.float64).copy()
    if known.all() or not known.any():
        return out
    count = len(places)
    pairs = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    near = coo_matrix((np.ones(2 * len(pairs)), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])), shape=(count, count)).tocsr()
    _, piece = connected_components(near, directed=False)
    reached = np.bincount(piece, weights=known, minlength=piece.max() + 1)[piece] > 0
    lost = ~known & ~reached
    if lost.any():
        out[lost] = out[known][cKDTree(places[known]).query(places[lost])[1]]
    free = np.flatnonzero(~known & reached)
    if len(free):
        rows = near[free]
        system = (diags(np.asarray(rows.sum(axis=1)).ravel()) - rows[:, free]).tocsc()
        fixed = np.where(known[:, None], out, 0.0)
        out[free] = splu(system, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}).solve(rows @ fixed)
    return out


def refill(model: Path, confidence: np.ndarray) -> tuple[dict[str, np.ndarray], float]:
    """Redo the poorly seen places of the model's colour and metal-roughness pictures, in the file itself.
    Returns the pictures by name and the share of the texture that changed."""
    from PIL import Image
    from scipy import ndimage

    doc, blob = read_glb(model)
    prim = doc["meshes"][0]["primitives"][0]
    positions = accessor(doc, blob, prim["attributes"]["POSITION"]).astype(np.float64)
    uv = accessor(doc, blob, prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
    faces = accessor(doc, blob, prim["indices"]).reshape(-1, 3).astype(np.int64)
    look = doc["materials"][prim["material"]]["pbrMetallicRoughness"]
    textures = {name: look[key]["index"] for name, key in (("albedo", "baseColorTexture"), ("surface", "metallicRoughnessTexture")) if key in look}
    size = confidence.shape[0]

    _, first, weld = np.unique(positions, axis=0, return_index=True, return_inverse=True)
    weld = weld.reshape(-1)
    x, y = (np.clip((uv[:, k] * size).astype(np.int64), 0, size - 1) for k in range(2))
    # Copies of a vertex along UV seams: the one that was seen best speaks for the place.
    order = np.argsort(confidence[y, x], kind="stable")
    best = np.zeros(len(first), dtype=np.int64)
    best[weld[order]] = order
    known = confidence[y[best], x[best]] >= SEEN

    owner = rasterise(uv, faces, size)
    covered = owner >= 0
    ty, tx = np.nonzero(covered & (confidence < SEEN))
    corners = faces[owner[ty, tx]]
    weights = texel_weights(uv, corners, tx, ty, size)
    own = np.clip((confidence[ty, tx] - UNSEEN) / (SEEN - UNSEEN), 0.0, 1.0)[:, None]
    own = own * own * (3.0 - 2.0 * own)
    redone = np.zeros_like(covered)
    redone[ty, tx] = True
    # The margin around each piece of the layout repeats its edge, so it has to follow.
    reach = max(4, size // 256)
    margin = ndimage.binary_dilation(redone, iterations=reach) & ~covered
    nearest = ndimage.distance_transform_edt(~covered, return_distances=False, return_indices=True)[:, margin] if margin.any() else None

    pictures, files = {}, {}
    for name, texture in textures.items():
        picture = Image.open(io.BytesIO(image_bytes(doc, blob, texture))).convert("RGB")
        if picture.size != (size, size):
            raise SystemExit(f"texture: the {name} picture is {picture.size}, not {size} pixels wide and high")
        image = np.array(picture)
        colours = smooth_fill(positions[first], weld[faces], image[y[best], x[best]], known)
        smooth = sum(colours[weld[corners[:, k]]] * weights[:, k:k + 1] for k in range(3))
        image[ty, tx] = np.round(own * image[ty, tx] + (1.0 - own) * smooth).clip(0, 255).astype(np.uint8)
        if nearest is not None:
            image[margin] = image[nearest[0], nearest[1]]
        made = io.BytesIO()
        Image.fromarray(image, "RGB").save(made, "PNG", compress_level=6)
        pictures[name], files[doc["textures"][texture]["source"]] = image, made.getvalue()
    with_pictures(model, files, model)
    return pictures, float(redone.sum() / max(1, covered.sum()))
