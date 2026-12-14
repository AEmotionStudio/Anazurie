"""Reading GLB files with numpy only. Shared by the stages that work on finished models."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}




def read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if data[:4] != b"glTF":
        raise SystemExit(f"{path.name} is not a GLB file")
    json_len = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + json_len])
    rest = 20 + json_len
    if rest >= len(data):
        raise SystemExit(f"{path.name} has no binary part")
    bin_len = struct.unpack_from("<I", data, rest)[0]
    return doc, data[rest + 8 : rest + 8 + bin_len]


def accessor(doc: dict, blob: bytes, index: int) -> np.ndarray:
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    width = COMPONENTS[acc["type"]]
    dtype = np.dtype(DTYPES[acc["componentType"]])
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride") or dtype.itemsize * width
    if stride == dtype.itemsize * width:
        flat = np.frombuffer(blob, dtype=dtype, count=acc["count"] * width, offset=start)
        return flat.reshape(acc["count"], width)
    raw = np.frombuffer(blob, dtype=np.uint8, count=acc["count"] * stride, offset=start).reshape(acc["count"], stride)
    return raw[:, : dtype.itemsize * width].copy().view(dtype).reshape(acc["count"], width)


def image_bytes(doc: dict, blob: bytes, texture_index: int) -> bytes:
    """The encoded picture behind a texture."""
    view = doc["bufferViews"][doc["images"][doc["textures"][texture_index]["source"]]["bufferView"]]
    start = view.get("byteOffset", 0)
    return blob[start : start + view["byteLength"]]
