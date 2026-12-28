#!/usr/bin/env bash
# Set up Hi3D v1.0, the optional second detail model of the geometry stage.
# Safe to re-run; finished steps are skipped.
#
# Hi3D runs in the geometry stage's Python environment, with INT8 weights. Its
# licence does not let its code be part of Anazurie, so that is fetched, in the
# form of the Aero-Ex/ComfyUI-Hi3D node pack; stages/native/hi3d.py opens the
# networks in it. ComfyUI itself is not needed.
#
# What it fetches, and under which terms:
#   Hi3D's code                 Hi3D Open License 1.0   https://github.com/Aero-Ex/ComfyUI-Hi3D
#   INT8 weights, 4.3 GB        Hi3D Open License 1.0   from our mirror; made from
#     https://huggingface.co/hi3d-official/Hi3Dv1.0 with the converter in the pack
#   DINOv2 ViT-L/14, 1.2 GB     Apache-2.0              https://huggingface.co/facebook/dinov2-large
#   CLIP ViT-L/14, 1.7 GB       MIT                     https://huggingface.co/openai/clip-vit-large-patch14
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/geometry
PACK=$STAGE/vendor/comfy_nodes/ComfyUI-Hi3D
PY=$STAGE/.venv/bin/python
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned source. Change it deliberately, then re-run. The code was read at this commit.
PACK_REPO=https://github.com/Aero-Ex/ComfyUI-Hi3D.git
PACK_COMMIT=d1ad696c461893e55e1069bcf956e488c80d2463

say() { printf '\n== %s\n' "$*"; }

[ -x "$PY" ] || { echo "The geometry environment is missing; run scripts/setup-geometry.sh first." >&2; exit 1; }

say "Hi3D's code"
if [ ! -d "$PACK/.git" ]; then
  mkdir -p "$(dirname "$PACK")"
  git clone --quiet "$PACK_REPO" "$PACK"
fi
if [ "$(git -C "$PACK" rev-parse HEAD)" != "$PACK_COMMIT" ]; then
  git -C "$PACK" fetch --quiet origin "$PACK_COMMIT"
  git -C "$PACK" -c advice.detachedHead=false checkout --quiet "$PACK_COMMIT"
fi
echo "ComfyUI-Hi3D at $(git -C "$PACK" rev-parse --short HEAD)"

say "Weights (7.3 GB; files already present are skipped)"
model() {  # model <kind/name> <what fetch.py needs to get it>...
  "$PY" "$ROOT/scripts/fetch.py" --model "$@"
}
model clip_vision/dinov2-large.safetensors facebook/dinov2-large model.safetensors
model clip_vision/clip-vit-large-patch14.safetensors openai/clip-vit-large-patch14 model.safetensors
model checkpoints/hi3d_v1_int8.safetensors --mirror hi3d/checkpoints/hi3d_v1_int8.safetensors

say "Check"
"$PY" - "$ROOT/stages" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import pyfqmr, safetensors, scipy, torch, trimesh  # noqa: F401
import hi3dlib
missing = hi3dlib.missing()
assert not missing, f"missing: {', '.join(missing)}"
print("Hi3D is ready")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
