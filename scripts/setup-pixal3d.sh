#!/usr/bin/env bash
# Set up Pixal3D multi-view, the geometry stage's rough-shape model for jobs
# with a turnaround (front, left, back and right views).
# Safe to re-run; finished steps are skipped.
#
# Pixal3D is a TRELLIS.2 fine-tune. Its networks are part of Anazurie
# (stages/native/trellis2.py), so only weights are fetched: the INT8 multi-view
# model (5.6 GB) and the DINOv3 encoder with its NAF upsampler (1.2 GB). The
# shape decoder is TRELLIS.2's (scripts/setup-trellis.sh).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/stages/geometry/.venv/bin/python
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned source. Change it deliberately, then re-run.
REPO=Comfy-Org/Pixal3D
REVISION=18e1dedea2294d98e81a74897e6e760fb268ac07

say() { printf '\n== %s\n' "$*"; }

[ -x "$PY" ] || { echo "The geometry environment is missing; run scripts/setup-geometry.sh first." >&2; exit 1; }
"$PY" -c 'import sys; sys.path.append(sys.argv[1]); import modelfiles; sys.exit(not modelfiles.find_model_path("vae", "trellis_2_shape_vae_bf16.safetensors"))' "$ROOT/stages" \
  || { echo "The TRELLIS.2 shape decoder is missing; run scripts/setup-trellis.sh first." >&2; exit 1; }

say "Weights"
size=0
for file in diffusion_models/pixal3d_multiview_int8_convrot.safetensors clip_vision/dino_v3_L_naf_fp32.safetensors; do
  place=$("$PY" "$ROOT/scripts/fetch.py" --model "$file" "$REPO" "$file" "$REVISION")
  size=$((size + $(stat -L -c %s "$place")))
  echo "$file"
done
echo "Pixal3D multi-view is ready ($((size / 1073741824)) GB of weights)"
"$ROOT/scripts/setup-done.sh" "$0" "$@"
