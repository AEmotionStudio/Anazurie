#!/usr/bin/env bash
# Set up the texture stage: a second, minimal ComfyUI with core nodes only,
# in its own uv environment. The main ComfyUI install is never written to;
# its models folder is only read.
#
# Weights are fetched by `scripts/studio.sh models`, after their licences were accepted.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/texture
COMFY=$STAGE/ComfyUI
PY=$STAGE/.venv/bin/python
MODELS=$ROOT/models/comfy
MAIN_COMFY_MODELS=${MAIN_COMFY_MODELS:-$HOME/ComfyUI/models}

COMFY_REPO=https://github.com/comfyanonymous/ComfyUI.git
COMFY_TAG=v0.48.2
TORCH_VERSION=2.14.1
TORCHVISION_VERSION=0.29.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130

say() { printf '\n== %s\n' "$*"; }

say "ComfyUI $COMFY_TAG"
[ -d "$COMFY/.git" ] || git clone --depth 1 --branch "$COMFY_TAG" "$COMFY_REPO" "$COMFY"
echo "ComfyUI at $(git -C "$COMFY" describe --tags --always)"
# The projection drops paint in the background's colour next to every step in depth. White paint beside an eyelid is
# an eye, though, so here it does that only along the outer outline.
PROJECTION=$COMFY/comfy_extras/nodes_mesh_postprocess.py
sed -i 's/_background_rim_keep(view, ~torch.isfinite(depth\[i\]), edges\[i\])/_background_rim_keep(view, ~torch.isfinite(depth[i]), ~torch.isfinite(depth[i]))/' "$PROJECTION"
grep -q '_background_rim_keep(view, ~torch.isfinite(depth\[i\]), ~torch.isfinite(depth\[i\]))' "$PROJECTION" ||
  { echo "the texture projection in ComfyUI $COMFY_TAG is not the one this script changes" >&2; exit 1; }

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/texture.txt" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/texture.txt" -r "$COMFY/requirements.txt" \
  "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --extra-index-url "$TORCH_INDEX"

say "Model search paths"
mkdir -p "$MODELS"/{diffusion_models,loras,embeddings,vae,text_encoders,background_removal}
{
  echo "# Written by scripts/setup-texture.sh"
  echo "studio:"
  echo "  base_path: $MODELS"
  echo "  is_default: true"
  for d in diffusion_models loras embeddings vae text_encoders background_removal; do echo "  $d: $d"; done
  if [ -d "$MAIN_COMFY_MODELS" ]; then
    echo "main_comfyui:   # read only; nothing is written here"
    echo "  base_path: $MAIN_COMFY_MODELS"
    for d in diffusion_models loras embeddings vae text_encoders background_removal; do echo "  $d: $d"; done
  fi
} > "$STAGE/extra_model_paths.yaml"
echo "wrote $STAGE/extra_model_paths.yaml"
# The enhance stage runs on the same ComfyUI and Python environment.
ln -sfn ../texture/.venv "$ROOT/stages/enhance/.venv"

say "Check"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
echo "texture stage environment is ready"
"$ROOT/scripts/setup-done.sh" "$0" "$@"
