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
    """An accessor's values, one row per element. Sparse accessors (as morph targets use) are filled in."""
    acc = doc["accessors"][index]
    sparse = acc.get("sparse")
    if sparse is None:
        return _dense(doc, blob, acc)
    width = COMPONENTS[acc["type"]]
    if "bufferView" in acc:
        values = _dense(doc, blob, {k: v for k, v in acc.items() if k != "sparse"}).copy()
    else:
        values = np.zeros((acc["count"], width), DTYPES[acc["componentType"]])
    n = sparse["count"]
    rows = _dense(doc, blob, {**sparse["indices"], "count": n, "type": "SCALAR"})[:, 0]
    given = _dense(doc, blob, {**sparse["values"], "count": n, "type": acc["type"], "componentType": acc["componentType"]})
    values[rows.astype(np.int64)] = given
    return values


def _dense(doc: dict, blob: bytes, acc: dict) -> np.ndarray:
    if "bufferView" not in acc:
        return np.zeros((acc["count"], COMPONENTS[acc["type"]]), DTYPES[acc["componentType"]])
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
