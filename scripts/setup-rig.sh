#!/usr/bin/env bash
# Set up the rig stage: SkinTokens, which gives a mesh a skeleton and skin
# weights. Safe to re-run; finished steps are skipped.
#
# Its networks are part of Anazurie (stages/native/skintokens) and run in the
# environment of scripts/setup-texture.sh, so only weights are fetched:
#   SkinTokens weights, converted   MIT   https://huggingface.co/Aero-Ex/ComfyUI-SkinToken
#     (from VAST-AI/SkinTokens, MIT; 1.1 GB, or 0.7 GB for the INT8 file)
#
#   scripts/setup-rig.sh          # the full-precision weights (the stage's default)
#   scripts/setup-rig.sh --int8   # also the smaller INT8 weights
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/stages/rig/.venv/bin/python
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned source. Change it deliberately, then re-run.
WEIGHTS_REPO=Aero-Ex/ComfyUI-SkinToken
WEIGHTS_REVISION=7dc9fa35c5255f485b3681e837d8dac827709cda

FILES=(skintokens_bf16.safetensors)
[ "${1:-}" = "--int8" ] && FILES+=(skintokens_int8_convrot.safetensors)

say() { printf '\n== %s\n' "$*"; }

[ -x "$PY" ] || { echo "The rig stage's Python environment is missing; run scripts/setup-texture.sh first." >&2; exit 1; }

say "Weights"
for file in "${FILES[@]}"; do
  "$PY" "$ROOT/scripts/fetch.py" --model "checkpoints/$file" "$WEIGHTS_REPO" "checkpoints/$file" "$WEIGHTS_REVISION"
done

say "Check"
"$PY" -c "import numpy, PIL, safetensors, scipy, torch; print('The rig stage is ready')"
old=$ROOT/stages/rig/vendor/comfy_nodes  # the node pack this ran on before
if [ -e "$old" ]; then echo "No longer used, and can be deleted: $old"; fi
"$ROOT/scripts/setup-done.sh" "$0" "$@"
