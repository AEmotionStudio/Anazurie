#!/usr/bin/env bash
# Set up Pixal3D multi-view, the geometry stage's rough-shape model for jobs
# with a turnaround (front, left, back and right views).
# Safe to re-run; finished steps are skipped.
#
# Pixal3D is a TRELLIS.2 fine-tune that runs on the project's private ComfyUI
# with ComfyUI's own nodes, so only weights are fetched: the INT8 multi-view
# model (5.6 GB) and the DINOv3 encoder with its NAF upsampler (1.2 GB). The
# shape decoder is TRELLIS.2's (scripts/setup-trellis.sh).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
COMFY=$ROOT/stages/texture/ComfyUI
COMFY_PY=$ROOT/stages/texture/.venv/bin/python
MODELS=$ROOT/models/comfy
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned source. Change it deliberately, then re-run.
REPO=Comfy-Org/Pixal3D
REVISION=18e1dedea2294d98e81a74897e6e760fb268ac07

say() { printf '\n== %s\n' "$*"; }

[ -x "$COMFY_PY" ] && [ -f "$COMFY/main.py" ] || { echo "The private ComfyUI is missing; run scripts/setup-texture.sh first." >&2; exit 1; }
grep -q Pixal3DMultiViewConditioning "$COMFY/comfy_extras/nodes_trellis2.py" 2>/dev/null \
  || { echo "This ComfyUI is too old to have the Pixal3D multi-view node." >&2; exit 1; }
[ -e "$MODELS/vae/trellis_2_shape_vae_bf16.safetensors" ] \
  || { echo "The TRELLIS.2 shape decoder is missing; run scripts/setup-trellis.sh first." >&2; exit 1; }

say "Weights"
FILES="diffusion_models/pixal3d_multiview_int8_convrot.safetensors clip_vision/dino_v3_L_naf_fp32.safetensors"
for file in $FILES; do
  if [ ! -e "$MODELS/$file" ]; then
    mkdir -p "$(dirname "$MODELS/$file")"
    got=$("$COMFY_PY" -c 'import sys; from huggingface_hub import hf_hub_download as get; print(get(sys.argv[1], sys.argv[2], revision=sys.argv[3]))' "$REPO" "$file" "$REVISION")
    ln -sfn "$got" "$MODELS/$file"
  fi
  echo "$file"
done

say "Check"
size=0
for file in $FILES; do
  [ -f "$MODELS/$file" ] || { echo "missing: $MODELS/$file" >&2; exit 1; }
  size=$((size + $(stat -L -c %s "$MODELS/$file")))
done
echo "Pixal3D multi-view is ready ($((size / 1073741824)) GB of weights)"
