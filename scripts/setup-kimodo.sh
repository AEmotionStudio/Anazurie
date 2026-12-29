#!/usr/bin/env bash
# Set up Kimodo for the animate stage: NVIDIA's text-to-motion model. Safe to
# re-run; finished steps are skipped. It shares the
# stage's Python environment (stages/animate/.venv) with HY-Motion.
#
# What it fetches, and under which terms:
#   Kimodo's code                   https://github.com/nv-tlabs/kimodo (Apache-2.0)
#   Kimodo-SOMA-RP-v1.2, 1.1 GB     https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2
#     NVIDIA Open Model License: commercial use allowed.
#   Qwen3-Embedding-0.6B, 1.2 GB    https://huggingface.co/Qwen/Qwen3-Embedding-0.6B (Apache-2.0)
#   An adapter for it, 70 MB        https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter (Apache-2.0)
#     The two stand in for the Llama 3 text model Kimodo was trained with,
#     which needs 17 GB of graphics memory.
# About 2.5 GB in all, plus PyTorch when HY-Motion is not set up.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$ROOT/.programs/bin:$PATH" # uv, when install.sh got it
STAGE=$ROOT/stages/animate
PY=$STAGE/.venv/bin/python
CODE=$STAGE/vendor/kimodo
MODELS=$STAGE/vendor/kimodo_models
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned sources. Change these deliberately, then re-run. The code that runs
# was read at this commit. Its text model and its C++ foot correction are not used.
CODE_REPO=https://github.com/nv-tlabs/kimodo.git
CODE_COMMIT=e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954
MOTION_REPO=nvidia/Kimodo-SOMA-RP-v1.2
TEXT_REPO=Qwen/Qwen3-Embedding-0.6B
ADAPTER_REPO=ubaada/kimodo-qwen3-0.6b-adapter

# The same PyTorch as the texture stage, so uv links the files it already has.
TORCH_VERSION=2.14.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130

say() { printf '\n== %s\n' "$*"; }

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/animate.txt" "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
# The same limit on transformers as scripts/setup-unimate.sh, so the two can share the environment.
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/animate.txt" "torch==$TORCH_VERSION" --extra-index-url "$TORCH_INDEX" "transformers>=4.50.3,<5" \
  "hydra-core>=1.3,<1.4" "omegaconf>=2.3" einops numpy scipy pillow pydantic safetensors filelock packaging tqdm huggingface_hub

say "Kimodo's code"
if [ ! -d "$CODE/.git" ]; then
  mkdir -p "$CODE"
  git -C "$CODE" init --quiet
  git -C "$CODE" remote add origin "$CODE_REPO"
fi
if [ "$(git -C "$CODE" rev-parse HEAD 2>/dev/null)" != "$CODE_COMMIT" ]; then
  git -C "$CODE" fetch --quiet --depth 1 origin "$CODE_COMMIT"
  git -C "$CODE" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
fi
echo "kimodo at $(git -C "$CODE" rev-parse --short HEAD)"

say "Weights (about 2.4 GB; files already present are skipped)"
link() {  # link <repo> <folder under $MODELS> <file>...
  local repo=$1 folder=$MODELS/$2 file got
  shift 2
  for file in "$@"; do
    if [ ! -e "$folder/$file" ]; then
      got=$("$PY" "$ROOT/scripts/fetch.py" "$repo" "$file")
      mkdir -p "$(dirname "$folder/$file")"
      ln -sfn "$got" "$folder/$file"
    fi
  done
  echo "$folder"
}
link "$MOTION_REPO" Kimodo-SOMA-RP-v1.2 LICENSE config.yaml model.safetensors \
  stats/motion/{body,global_root,local_root}/{mean,std}.npy
link "$TEXT_REPO" Qwen3-Embedding-0.6B config.json tokenizer_config.json tokenizer.json vocab.json merges.txt model.safetensors
link "$ADAPTER_REPO" text-adapter config.json adapter.safetensors

say "Check"
"$PY" - "$STAGE" <<'EOF'
import sys
from pathlib import Path
stage = Path(sys.argv[1])
sys.path.insert(0, str(stage))
import kimodo_motion
model = kimodo_motion.load("cpu")
print(f"Kimodo is ready ({sum(p.numel() for p in model.denoiser.parameters()) / 1e6:.0f} million parameters, {model.fps} frames a second)")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
