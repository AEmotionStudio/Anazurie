"""Texture coordinates that reach outside the picture.

Written after ComfyUI v0.48.2 (comfy_extras/nodes_mesh_postprocess.py, GPL-3.0).
"""

from __future__ import annotations

import logging

import torch


def within_square(uvs: torch.Tensor) -> torch.Tensor:
    """The UVs, shrunk evenly to lie from 0 to 1 if some of them do not. Baking, rendering and writing all go through here, so
    that they agree on where a colour belongs."""
    uvs = uvs.float()
    low, high = uvs.amin(0), uvs.amax(0)
    if float(low.min()) >= -1e-4 and float(high.max()) <= 1.0001:
        return uvs
    size = float((high - low).max())
    if size > 1.5:
        logging.warning("the UVs span %.2f pictures, as for a tiled texture; the tiles will lie over each other", size)
    return (uvs - low) / size if size > 0 else uvs
