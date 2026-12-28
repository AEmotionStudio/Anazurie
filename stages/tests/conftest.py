"""Tests for the stages' own code. They need no graphics card and no models:

    uv run --no-project --with-requirements stages/tests/requirements.txt pytest stages/tests
"""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

STAGES = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(STAGES), *(str(STAGES / name) for name in ("animate", "rig", "parts", "texture", "export", "cutout"))]


def load(stage: str):
    """A stage's run.py as a module of its own; they all have the same name."""
    name = f"{stage}_run"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, STAGES / stage / "run.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def made_up(network):
    """Fills a network with the same numbers for the same names, on every computer."""
    import torch

    out = {}
    for i, (name, value) in enumerate(sorted(network.state_dict().items())):
        wave = torch.sin(torch.arange(value.numel(), dtype=torch.float64) * (1.7 + i * 0.01) + i).float().reshape(value.shape)
        out[name] = wave + (not name.endswith("bias")) if value.dim() == 1 else wave * (3.5 / math.sqrt(value.shape[-1]))
    network.load_state_dict(out)
    return network


def wave(*shape, k):
    import torch

    return torch.sin(torch.arange(math.prod(shape)) * k).reshape(shape)


# A block figure, one box for each bone: name, the bone above it, its joint, and the far end of its box.
FIGURE = [
    ("Hips", None, (0, .50, 0), (0, .60, 0)), ("Spine", "Hips", (0, .60, 0), (0, .70, 0)), ("Spine2", "Spine", (0, .70, 0), (0, .82, 0)),
    ("Neck", "Spine2", (0, .82, 0), (0, .86, 0)), ("Head", "Neck", (0, .86, 0), (0, 1.0, 0)),
    *((side + name, (side + above) if above not in ("Hips", "Spine2") else above, (sign * a[0], *a[1:]), (sign * b[0], *b[1:]))
      for side, sign in (("Left", 1), ("Right", -1)) for name, above, a, b in (
          ("Shoulder", "Spine2", (.03, .80, 0), (.10, .80, 0)), ("Arm", "Shoulder", (.12, .80, 0), (.26, .76, 0)),
          ("ForeArm", "Arm", (.27, .76, 0), (.40, .72, 0)), ("Hand", "ForeArm", (.41, .72, 0), (.47, .70, 0)),
          ("UpLeg", "Hips", (.08, .48, 0), (.08, .28, 0)), ("Leg", "UpLeg", (.08, .27, .01), (.08, .07, 0)),
          ("Foot", "Leg", (.08, .05, 0), (.08, .01, .05)), ("ToeBase", "Foot", (.08, .01, .06), (.08, .01, .10)))),
]


def box(a, b, thick):
    low, high = np.minimum(a, b) - thick, np.maximum(a, b) + thick
    corners = np.array([[(low, high)[(i >> k) & 1][k] for k in range(3)] for i in range(8)])
    faces = [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5)]
    return corners, np.array(faces)


def write_figure(path: Path, bones=FIGURE, belly: float = .07, names=None) -> Path:
    from bakelib import Appender, write_glb

    index = {bone[0]: k for k, bone in enumerate(bones)}
    positions, faces, owner = [], [], []
    for k, (name, _, a, b) in enumerate(bones):
        thick = np.array([belly, .01, belly]) if name in ("Hips", "Spine", "Spine2") else .02
        p, f = box(np.array(a, float), np.array(b, float), thick)
        faces.append(f + 8 * k)
        positions.append(p)
        owner += [k] * 8
    positions = np.concatenate(positions).astype(np.float32)
    nodes = []
    for k, (name, above, at, _) in enumerate(bones):
        origin = np.array(bones[index[above]][2], float) if above else np.zeros(3)
        children = [i for i, bone in enumerate(bones) if bone[1] == name]
        nodes.append({"name": names[k] if names else name, "translation": (np.array(at, float) - origin).tolist(), **({"children": children} if children else {})})
    nodes += [{"mesh": 0, "skin": 0}, {"name": "figure", "children": [0, len(bones)]}]
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [len(bones) + 1]}], "nodes": nodes, "accessors": [], "bufferViews": [], "buffers": [{"byteLength": 0}]}
    add = Appender(doc, b"")

    def stored(values, component, kind, **more):
        doc["accessors"].append({"bufferView": add.view(values.tobytes()), "componentType": component, "count": len(values), "type": kind, **more})
        return len(doc["accessors"]) - 1

    weights = np.tile(np.array([1, 0, 0, 0], np.float32), (len(positions), 1))
    joints = np.zeros((len(positions), 4), np.uint16)
    joints[:, 0] = owner
    inverse = np.tile(np.eye(4, dtype=np.float32), (len(bones), 1, 1))
    inverse[:, 3, :3] = -np.array([bone[2] for bone in bones])  # column by column, as the file wants it
    normals = positions - np.repeat(positions.reshape(-1, 8, 3).mean(axis=1), 8, axis=0)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    doc["meshes"] = [{"primitives": [{"attributes": {
        "POSITION": stored(positions, 5126, "VEC3", min=positions.min(0).tolist(), max=positions.max(0).tolist()),
        "NORMAL": stored(normals.astype(np.float32), 5126, "VEC3"), "TEXCOORD_0": stored(positions[:, :2] % 1.0, 5126, "VEC2"),
        "JOINTS_0": stored(joints, 5123, "VEC4"), "WEIGHTS_0": stored(weights, 5126, "VEC4")},
        "indices": stored(np.concatenate(faces).astype(np.uint32).reshape(-1), 5125, "SCALAR"), "material": 0}]}]
    doc["materials"] = [{"name": "plain", "pbrMetallicRoughness": {"baseColorFactor": [.5, .5, .5, 1]}}]
    doc["skins"] = [{"joints": list(range(len(bones))), "inverseBindMatrices": stored(inverse.reshape(-1, 16), 5126, "MAT4"), "skeleton": 0}]
    write_glb(path, doc, add.blob())
    return path


@pytest.fixture
def figure(tmp_path):
    return write_figure(tmp_path / "figure.glb")


@pytest.fixture
def stage_of(tmp_path, monkeypatch):
    """A stage as the server starts it: a job folder with the results of earlier stages, and this one's settings."""
    from stagelib import Stage

    def make(name: str, params: dict | None = None, results: dict | None = None):
        job = tmp_path / "job"
        for other, result in (results or {}).items():
            (job / other).mkdir(parents=True, exist_ok=True)
            (job / other / "result.json").write_text(json.dumps(result))
        (job / name).mkdir(parents=True, exist_ok=True)
        (job / name / "params.json").write_text(json.dumps(params or {}))
        return Stage(STAGES / name, ["--job", str(job)])

    return make
