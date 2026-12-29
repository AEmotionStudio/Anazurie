#!/usr/bin/env bash
# Set up NeDO for the clothes stage: a Python environment with PyTorch and Warp, and NeDO's code with its checkpoint.
# Safe to re-run; finished steps are skipped. The clothes stage itself needs none of this: only its NeDO motion does,
# which the animate stage runs.
#
# What it fetches, and under which terms:
#   NeDO's code and checkpoint (NVIDIA and Dalian University of Technology),
#     read at the commit below; the checkpoint ships in the repository     Apache-2.0
#     https://github.com/zhojyu/nedo
#   PyMeshLab, to remesh the garment evenly for the solver                    GPL-3.0
# PyMeshLab uses the system libraries libGL and libOpenGL (libgl1 and libopengl0 on Ubuntu), which a server may lack.
# About 4 MB kept, plus the PyTorch environment (shared files with the other stages) and PyMeshLab (about 300 MB).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$ROOT/.programs/bin:$PATH" # uv, when install.sh got it
VENDOR=$ROOT/stages/clothes/vendor
PY=$VENDOR/venv/bin/python
CODE=$VENDOR/nedo

# Pinned sources. Change them deliberately, then re-run. The stage runs NeDO's inference code (nedo/, infer.py and
# examples/scenes.py, which infer.py imports) and loads the checkpoint with torch.load(weights_only=True).
CODE_REPO=https://github.com/zhojyu/nedo.git
CODE_COMMIT=7fdfb8c074c44d8257089f992e37cb431ed58933
CHECKPOINT=checkpoints/2026-12-08.pt
CHECKPOINT_SHA256=5df65e05d5b5f9247aa3b35abc78bd22505d395375afcaa14f8263476f85762a

# The same PyTorch as the other stages, so uv links the files it already has.
TORCH_VERSION=2.14.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130

say() { printf '\n== %s\n' "$*"; }

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$VENDOR/venv"
uv pip install --python "$PY" -q --constraint "$ROOT/scripts/versions/nedo.txt" "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
uv pip install --python "$PY" -q --constraint "$ROOT/scripts/versions/nedo.txt" "torch==$TORCH_VERSION" --extra-index-url "$TORCH_INDEX" \
  numpy scipy pyyaml warp-lang trimesh pymeshlab

say "NeDO's code and checkpoint"
if [ ! -d "$CODE/.git" ]; then
  mkdir -p "$CODE"
  git -C "$CODE" init --quiet
  git -C "$CODE" remote add origin "$CODE_REPO"
fi
if [ "$(git -C "$CODE" rev-parse HEAD 2>/dev/null)" != "$CODE_COMMIT" ]; then
  git -C "$CODE" fetch --quiet --depth 1 origin "$CODE_COMMIT"
  git -C "$CODE" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
fi
echo "$CHECKPOINT_SHA256  $CODE/$CHECKPOINT" | sha256sum --check --quiet

"$PY" - <<'EOF'
import sys
try:
    import pymeshlab
    # A real remesh, not only the import: with libGL but no libOpenGL it loads without the very filter that is needed.
    meshes = pymeshlab.MeshSet()
    meshes.create_sphere()
    meshes.meshing_isotropic_explicit_remeshing(iterations=1, targetlen=pymeshlab.PureValue(0.2))
except Exception as error:
    print(f"{type(error).__name__}: {error}", file=sys.stderr)
    sys.exit("PyMeshLab, which NeDO needs, does not work here. It uses the system libraries libGL and libOpenGL; on Ubuntu or "
             "Debian, run: sudo apt install libgl1 libopengl0 (on Fedora: sudo dnf install libglvnd-glx libglvnd-opengl). Then try again.")
import torch, trimesh, warp, yaml  # noqa: E401,F401
print(f"NeDO is ready (torch {torch.__version__}, CUDA {torch.cuda.is_available()}, Warp {warp.__version__})")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
