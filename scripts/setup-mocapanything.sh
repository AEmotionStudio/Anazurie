#!/usr/bin/env bash
# Set up MoCapAnything V2 for the animate stage: reads the motion from a video.
# Safe to re-run; finished steps are skipped. It runs in the geometry stage's
# Python environment, beside BEN3, which cuts the subject out of every frame;
# run scripts/setup-geometry.sh and scripts/setup-ben3.sh first.
#
# What it fetches, and under which terms:
#   MoCapAnything's code           https://github.com/phongdaot/MocapAnything (MIT)
#   MoCapAnything V2, 0.5 GB       https://huggingface.co/kehong/MoCapAnythingV2-weights (MIT)
#   DINOv2 ViT-L/14, 1.2 GB        https://huggingface.co/facebook/dinov2-large (Apache-2.0)
#     Reads the pictures. Shared with Hi3D when that is set up.
#   T5 base, 0.9 GB                https://huggingface.co/google-t5/t5-base (Apache-2.0)
#     Reads the names of the joints.
# About 2.6 GB in all. Its own background remover, RMBG-1.4, which may not be
# used commercially, is not fetched and not used; neither is Blender.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/animate
PY=$ROOT/stages/cutout/.venv/bin/python
CODE=$STAGE/vendor/mocapanything
MODELS=$STAGE/vendor/mocapanything_models
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned sources. Change these deliberately, then re-run. Only the network of the
# second version is used; it was read at this commit.
CODE_REPO=https://github.com/phongdaot/MocapAnything.git
CODE_COMMIT=c99fb22c2f6001958c73c197065322b98ca0b93b
MOTION_REPO=kehong/MoCapAnythingV2-weights
MOTION_REVISION=4b8c28e69aea9e39610264818d83153d59219bd6
MOTION_SHA256=f201f553225e937c743486db05c1edf10af37dce096d0c0e8722dda90de0b28f
PICTURE_REPO=facebook/dinov2-large
PICTURE_REVISION=47b73eefe95e8d44ec3623f8890bd894b6ea2d6c
TEXT_REPO=google-t5/t5-base
TEXT_REVISION=a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1

say() { printf '\n== %s\n' "$*"; }

[ -x "$PY" ] || { echo "The geometry stage's Python environment is missing; run scripts/setup-geometry.sh first" >&2; exit 1; }
[ -e "$ROOT/stages/cutout/vendor/ben3_model/ben3.safetensors" ] || { echo "BEN3 is missing; run scripts/setup-ben3.sh first" >&2; exit 1; }

say "MoCapAnything's code"
if [ ! -d "$CODE/.git" ]; then
  mkdir -p "$CODE"
  git -C "$CODE" init --quiet
  git -C "$CODE" remote add origin "$CODE_REPO"
fi
if [ "$(git -C "$CODE" rev-parse HEAD 2>/dev/null)" != "$CODE_COMMIT" ]; then
  git -C "$CODE" fetch --quiet --depth 1 origin "$CODE_COMMIT"
  git -C "$CODE" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
fi
echo "mocapanything at $(git -C "$CODE" rev-parse --short HEAD)"

say "Weights (about 2.6 GB; files already present are skipped)"
link() {  # link <repo> <version> <folder under $MODELS> <file>...
  local repo=$1 revision=$2 folder=$MODELS/$3 file got
  shift 3
  for file in "$@"; do
    if [ ! -e "$folder/$file" ]; then
      got=$("$PY" "$ROOT/scripts/fetch.py" "$repo" "$file" "$revision")
      mkdir -p "$(dirname "$folder/$file")"
      ln -sfn "$got" "$folder/$file"
    fi
  done
  echo "$folder"
}
link "$MOTION_REPO" "$MOTION_REVISION" . video2pos2rot_epoch60.pt
echo "$MOTION_SHA256  $MODELS/video2pos2rot_epoch60.pt" | sha256sum --check --quiet
link "$PICTURE_REPO" "$PICTURE_REVISION" dinov2-large config.json model.safetensors
link "$TEXT_REPO" "$TEXT_REVISION" t5-base config.json model.safetensors tokenizer.json

say "Check"
"$PY" - "$STAGE" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import video_motion
net, _ = video_motion.load("cpu")
print(f"MoCapAnything V2 is ready ({sum(p.numel() for p in net.parameters()) / 1e6:.0f} million parameters; {video_motion.words_read(['leg left 01']).shape[1]} numbers a word)")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
