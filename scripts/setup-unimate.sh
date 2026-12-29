#!/usr/bin/env bash
# Set up UniMate for the animate stage: motion from text for any skeleton, such
# as a bird's or a snake's. Safe to re-run; finished steps are skipped. It
# shares the stage's Python environment (stages/animate/.venv) with the other
# motion models.
#
# What it fetches, and under which terms:
#   UniMate's code                  https://github.com/Friedrich-M/UniMate (MIT)
#   UniMate's weights, 2.0 GB       https://huggingface.co/Linzhan/UniMate
#     CC BY-NC 4.0: NOT for commercial use.
#   FLAN-T5 base, 1.0 GB            https://huggingface.co/google/flan-t5-base (Apache-2.0)
#     Reads the descriptions and the names of the joints.
# About 3.0 GB in all, plus PyTorch when no other motion model is set up.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$ROOT/.programs/bin:$PATH" # uv, when install.sh got it
STAGE=$ROOT/stages/animate
PY=$STAGE/.venv/bin/python
CODE=$STAGE/vendor/unimate
MODELS=$STAGE/vendor/unimate_models
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned sources. Change these deliberately, then re-run. Only the network, two
# helpers and the rules that label a skeleton are used; they were read at this
# commit. The rest of the program, and the libraries it needs, are not.
CODE_REPO=https://github.com/Friedrich-M/UniMate.git
CODE_COMMIT=b78c7807df7cf4231d4e67f8d0ece29c5e11025b
MOTION_REPO=Linzhan/UniMate
MOTION_REVISION=12bbb516dea4216c4b3576f78fb5b459593061cd
MOTION=unimate_uniml3d_f60_v3
ANIMALS=unimate_truebones_f60_v2  # learnt from animals only; used for snakes
TEXT_REPO=google/flan-t5-base
TEXT_REVISION=7bcac572ce56db69c1ea7c8af255c5d7c9672fc2

# The same PyTorch as the texture stage, so uv links the files it already has.
TORCH_VERSION=2.14.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130

say() { printf '\n== %s\n' "$*"; }

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/animate.txt" "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
# The same limit on transformers as scripts/setup-kimodo.sh, so the two can share the environment.
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/animate.txt" "torch==$TORCH_VERSION" --extra-index-url "$TORCH_INDEX" "transformers>=4.50.3,<5" \
  einops numpy scipy pillow safetensors huggingface_hub

say "UniMate's code"
if [ ! -d "$CODE/.git" ]; then
  mkdir -p "$CODE"
  git -C "$CODE" init --quiet
  git -C "$CODE" remote add origin "$CODE_REPO"
fi
if [ "$(git -C "$CODE" rev-parse HEAD 2>/dev/null)" != "$CODE_COMMIT" ]; then
  git -C "$CODE" fetch --quiet --depth 1 origin "$CODE_COMMIT"
  git -C "$CODE" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
fi
echo "unimate at $(git -C "$CODE" rev-parse --short HEAD)"

say "Weights (about 3.0 GB; files already present are skipped)"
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
link "$MOTION_REPO" "$MOTION_REVISION" . LICENSE \
  "$MOTION"/{config.json,dataset_stats.npy,checkpoints/checkpoint_step_150000.pt} \
  "$ANIMALS"/{config.json,dataset_stats.npy,checkpoints/checkpoint_step_80000.pt}
link "$TEXT_REPO" "$TEXT_REVISION" flan-t5-base config.json model.safetensors tokenizer.json tokenizer_config.json \
  special_tokens_map.json spiece.model

say "Check"
"$PY" - "$STAGE" <<'EOF'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import unimate_motion
for which in unimate_motion.MODELS:
    net, _, joints = unimate_motion.load("cpu", which)
    print(f"UniMate's {which} model is ready ({sum(p.numel() for p in net.parameters()) / 1e6:.0f} million parameters, up to {joints} joints)")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
