"""Pack the ICT-FaceKit Light template (MIT) for the face stage: run by scripts/setup-face.sh.

    python pack_ict.py <folder with generic_neutral_mesh.obj, the expression OBJs and vertex_indices.json> <out.npz>

Keeps the face area the template is fitted with: its places, its triangles, the 68 landmark vertices and the offsets
of the 53 expressions there (about 5 MB, from 143 MB of OBJ files).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    points, faces = [], []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            points.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            corners = [int(x.split("/")[0]) - 1 for x in line.split()[1:]]
            faces += [[corners[0], corners[k], corners[k + 1]] for k in range(1, len(corners) - 1)]
    return np.array(points), np.array(faces, np.int64)


def main() -> None:
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    neutral, faces = read_obj(folder / "generic_neutral_mesh.obj")
    index = json.loads((folder / "vertex_indices.json").read_text())
    landmarks = np.array(index["idx_to_landmark_verts"], np.int64)
    region = np.zeros(len(neutral), bool)
    region[np.array(index["idx_to_fitting_verts"], np.int64)] = True
    region[landmarks] = True
    kept_faces = faces[region[faces].all(axis=1)]
    keep = np.unique(np.concatenate([kept_faces.reshape(-1), landmarks]))
    new = np.full(len(neutral), -1, np.int64)
    new[keep] = np.arange(len(keep))
    names = list(index["expressions"])
    deltas = np.zeros((len(names), len(keep), 3), np.float32)
    for k, name in enumerate(names):
        moved, _ = read_obj(folder / f"{name}.obj")
        if len(moved) != len(neutral):
            raise SystemExit(f"pack_ict: {name}.obj has {len(moved)} vertices, the neutral face {len(neutral)}")
        deltas[k] = (moved - neutral)[keep]
    np.savez_compressed(out, neutral=neutral[keep].astype(np.float32), faces=new[kept_faces].astype(np.int32),
                        landmarks=new[landmarks].astype(np.int32), deltas=deltas, names=np.array(names))
    print(f"packed {len(keep)} vertices, {len(kept_faces)} triangles, {len(names)} expressions into {out}")


if __name__ == "__main__":
    main()
