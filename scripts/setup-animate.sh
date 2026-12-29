#!/usr/bin/env bash
# Set up the animate stage: HY-Motion 1.0, which writes a human motion from a
# line of text. Safe to re-run; finished steps are skipped.
#
# stages/animate/hymotion.py runs it, in the stage's own Python environment
# (stages/animate/.venv), which Kimodo and UniMate share. The motion network is
# opened from Tencent's own files, which are part of the node pack below;
# ComfyUI itself is not needed.
#
# What it fetches, and under which terms:
#   ComfyUI-HyMotion node pack      https://github.com/Aero-Ex/ComfyUI-HyMotion
#   HY-Motion 1.0 weights, 4.2 GB   https://huggingface.co/tencent/HY-Motion-1.0
#     Tencent HY-Motion Community Licence: not for use in the EU, the UK or
#     South Korea; other limits apply. Read it before using the results.
#   Qwen3-8B text model, FP8, 9.4 GB, and CLIP ViT-L/14, 1.7 GB
#                                   https://huggingface.co/Aero-Ex/Hy-Motion1.0
#   The pack's body skeleton files (a few MB), same place.
# About 15.5 GB in all.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$ROOT/.programs/bin:$PATH" # uv, when install.sh got it
STAGE=$ROOT/stages/animate
PY=$STAGE/.venv/bin/python
PACK=$STAGE/vendor/comfy_nodes/ComfyUI-HyMotion
MODELS=$STAGE/vendor/comfy_models
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned sources. Change these deliberately, then re-run. The pack's code was
# read at this commit.
PACK_REPO=https://github.com/Aero-Ex/ComfyUI-HyMotion.git
PACK_COMMIT=898dd8bf3af3b12d82e514729524eb586f256531
MOTION_REPO=tencent/HY-Motion-1.0
MOTION_REVISION=620dd559f8d964aac2f82f1204fe6a35ad8ad14d
EXTRAS_REPO=Aero-Ex/Hy-Motion1.0
EXTRAS_REVISION=7d81be2d8f85c06f60ca2f90fbbf6bff1db82b6a

# The same PyTorch as the texture stage, so uv links the files it already has.
TORCH_VERSION=2.14.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130

say() { printf '\n== %s\n' "$*"; }

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/animate.txt" "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/animate.txt" \
  numpy scipy pillow safetensors tokenizers einops torchdiffeq tqdm huggingface_hub

say "HY-Motion's code"
if [ ! -d "$PACK/.git" ]; then
  mkdir -p "$PACK"
  git -C "$PACK" init --quiet
  git -C "$PACK" remote add origin "$PACK_REPO"
fi
if [ "$(git -C "$PACK" rev-parse HEAD 2>/dev/null)" != "$PACK_COMMIT" ]; then
  git -C "$PACK" fetch --quiet --depth 1 origin "$PACK_COMMIT"
  git -C "$PACK" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
fi
echo "ComfyUI-HyMotion at $(git -C "$PACK" rev-parse --short HEAD)"

fetch() {  # fetch <repo> <revision> <file in repo>; prints where the file is
  "$PY" "$ROOT/scripts/fetch.py" "$1" "$3" "$2"
}

say "Body skeleton files"
mkdir -p "$PACK/assets/dump_wooden"
for file in j_template.bin kintree.bin joint_names.json v_template.bin faces.bin skinWeights.bin skinIndice.bin; do
  [ -s "$PACK/assets/dump_wooden/$file" ] || cp "$(fetch "$EXTRAS_REPO" "$EXTRAS_REVISION" "assets/dump_wooden/$file")" "$PACK/assets/dump_wooden/$file"
done
echo "in $PACK/assets/dump_wooden"

say "Weights (about 15.3 GB; files already present are skipped)"
mkdir -p "$MODELS/hymotion/HY-Motion-1.0" "$MODELS/text_encoders"
link() {  # link <repo> <revision> <file in repo> <place under $MODELS>
  [ -e "$MODELS/$4" ] || ln -sfn "$(fetch "$1" "$2" "$3")" "$MODELS/$4"
  echo "$4"
}
link "$MOTION_REPO" "$MOTION_REVISION" HY-Motion-1.0/latest.ckpt hymotion/HY-Motion-1.0/latest.ckpt
link "$EXTRAS_REPO" "$EXTRAS_REVISION" text_encoders/clip-vit-large-patch14.safetensors text_encoders/clip-vit-large-patch14.safetensors
link "$EXTRAS_REPO" "$EXTRAS_REVISION" text_encoders/Qwen3-8B_fp8.safetensors text_encoders/Qwen3-8B_fp8.safetensors

say "Check"
"$PY" - "$MODELS" "$PACK" <<'EOF'
import sys
from pathlib import Path
import einops, numpy, PIL, safetensors, scipy, tokenizers, torch, torchdiffeq  # noqa: F401
models, pack = Path(sys.argv[1]), Path(sys.argv[2])
files = ["hymotion/HY-Motion-1.0/latest.ckpt", "text_encoders/clip-vit-large-patch14.safetensors", "text_encoders/Qwen3-8B_fp8.safetensors"]
for name in files:
    assert (models / name).is_file(), f"missing: {models / name}"
assert (pack / "hymotion/network/hymotion_mmdit.py").is_file() and (pack / "assets/dump_wooden/j_template.bin").is_file(), f"incomplete: {pack}"
assert tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 6), "PyTorch 2.6 or newer is needed to load the checkpoint safely"
size = sum((models / n).stat().st_size for n in files) / 2**30
print(f"The animate stage is ready (torch {torch.__version__}, CUDA {torch.cuda.is_available()}, weights {size:.1f} GB)")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
