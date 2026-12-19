#!/usr/bin/env bash
# Set up the texture stage: a second, minimal ComfyUI with core nodes only,
# in its own uv environment. The main ComfyUI install is never written to;
# its models folder is only read.
#
#   scripts/setup-texture.sh              environment only
#   scripts/setup-texture.sh --models     also download the UltraTex weights
#
# The weights include FLUX.2 klein 9B, under the FLUX Non-Commercial License:
# https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B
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

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"
uv pip install --python "$PY" -r "$COMFY/requirements.txt" \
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

if [ "${1:-}" = "--models" ]; then
  say "UltraTex weights (about 12.7 GB; files already present are skipped)"
  base=https://huggingface.co/Comfy-Org/UltraTex/resolve/main
  files=(
    diffusion_models/flux-2-klein-base-9b_int8_convrot.safetensors
    loras/flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors
    loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors
    loras/ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors
    embeddings/flux-2-klein-9b_empty_prompt.safetensors
    vae/ultratex_flux2_vae_fp32.safetensors
  )
  for f in "${files[@]}"; do
    if [ -s "$MODELS/$f" ]; then echo "have $f"; continue; fi
    curl --fail --location --continue-at - --output "$MODELS/$f.part" "$base/$f"
    mv "$MODELS/$f.part" "$MODELS/$f"
  done
  if [ ! -s "$MODELS/background_removal/birefnet.safetensors" ] && \
     [ ! -s "$MAIN_COMFY_MODELS/background_removal/birefnet.safetensors" ]; then
    curl --fail --location --continue-at - --output "$MODELS/background_removal/birefnet.safetensors.part" \
      https://huggingface.co/Comfy-Org/BiRefNet/resolve/main/background_removal/birefnet.safetensors
    mv "$MODELS/background_removal/birefnet.safetensors.part" "$MODELS/background_removal/birefnet.safetensors"
  fi
fi

say "Check"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
echo "texture stage environment is ready"
