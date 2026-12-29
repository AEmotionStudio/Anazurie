#!/usr/bin/env bash
# Set up the Python environment of the steps that draw, paint and rig: Picture, Pose, Four views, Detail, Texture and
# Rig. It is kept in stages/texture/.venv; the other steps have a link to it. scripts/get-model.py runs in it as well.
# Safe to re-run; what is there already is kept.
#
# The networks themselves are part of Anazurie (stages/native), so these are only libraries. Weights are fetched by
# `scripts/studio.sh models`, after their licences were accepted.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$ROOT/.programs/bin:$PATH" # uv, when install.sh got it
STAGE=$ROOT/stages/texture
PY=$STAGE/.venv/bin/python

TORCH_VERSION=2.14.1
TORCHVISION_VERSION=0.29.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130

say() { printf '\n== %s\n' "$*"; }

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/texture.txt" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"
# huggingface_hub is for scripts/fetch.py.
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/texture.txt" numpy scipy pillow safetensors tokenizers huggingface_hub
ln -sfn ../texture/.venv "$ROOT/stages/enhance/.venv"

say "Check"
"$PY" -c "import huggingface_hub, numpy, PIL, safetensors, scipy, tokenizers, torch, torchvision; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
echo "The environment for drawing, painting and rigging is ready"
# Anazurie ran these steps on a ComfyUI of its own before.
for old in "$STAGE/ComfyUI" "$STAGE/extra_model_paths.yaml"; do
  if [ -e "$old" ]; then echo "No longer used, and can be deleted: $old"; fi
done
"$ROOT/scripts/setup-done.sh" "$0" "$@"
