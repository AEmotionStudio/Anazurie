#!/usr/bin/env bash
# Set up the animate stage: HY-Motion 1.0, which writes a human motion from a
# line of text. Safe to re-run; finished steps are skipped.
#
# HY-Motion runs on the project's private ComfyUI checkout
# (scripts/setup-texture.sh) through the Aero-Ex/ComfyUI-HyMotion node pack.
# The pack needs a few Python packages ComfyUI does not have, so this stage
# gets its own environment (stages/animate/.venv) and starts ComfyUI with it;
# the texture environment and the ComfyUI folder are not written to.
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
STAGE=$ROOT/stages/animate
PY=$STAGE/.venv/bin/python
NODES=$STAGE/vendor/comfy_nodes
PACK=$NODES/ComfyUI-HyMotion
MODELS=$STAGE/vendor/comfy_models
COMFY=$ROOT/stages/texture/ComfyUI
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned sources. Change these deliberately, then re-run. The pack's code was
# read at this commit. Nothing in it runs or downloads on its own at start-up;
# the stage uses five of its nodes (model loader, text model loader, text
# encode, sampler, save NPZ). Its FBX parts need the Autodesk FBX SDK, which is
# deliberately not installed.
PACK_REPO=https://github.com/Aero-Ex/ComfyUI-HyMotion.git
PACK_COMMIT=898dd8bf3af3b12d82e514729524eb586f256531
MOTION_REPO=tencent/HY-Motion-1.0
MOTION_REVISION=620dd559f8d964aac2f82f1204fe6a35ad8ad14d
EXTRAS_REPO=Aero-Ex/Hy-Motion1.0
EXTRAS_REVISION=7d81be2d8f85c06f60ca2f90fbbf6bff1db82b6a

# The same PyTorch as the texture stage, so uv links the files it already has.
TORCH_VERSION=2.14.1
TORCHVISION_VERSION=0.29.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130

say() { printf '\n== %s\n' "$*"; }

[ -f "$COMFY/main.py" ] || { echo "The private ComfyUI is missing; run scripts/setup-texture.sh first." >&2; exit 1; }
[ -f "$COMFY/comfy/quant_ops.py" ] || { echo "This ComfyUI is too old for the HY-Motion node pack." >&2; exit 1; }

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/animate.txt" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/animate.txt" -r "$COMFY/requirements.txt" \
  "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --extra-index-url "$TORCH_INDEX" \
  "torchdiffeq>=0.2.5" "accelerate>=0.30" "smplx>=0.1.28" matplotlib requests tqdm huggingface_hub \
  "transformers>=4.50.3,<5"   # the pack's text model loader was written for the 4 series; with 5 its CLIP half gets no weights

say "Node pack"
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

# One line of the pack is changed. It asks the text model for its next-word scores, which it never uses, and the
# weight file leaves that layer out, so the call fails. Asking the model's body
# instead gives the same hidden states without that layer.
ENCODER=$PACK/hymotion/network/text_encoders/text_encoder.py
if grep -q 'out = self.llm_text_encoder(\*\*enc, output_hidden_states=True, return_dict=True)' "$ENCODER"; then
  sed -i 's/out = self.llm_text_encoder(\*\*enc, output_hidden_states=True, return_dict=True)/out = self.llm_text_encoder.model(**enc, output_hidden_states=True, return_dict=True)/' "$ENCODER"
fi
grep -q 'out = self.llm_text_encoder.model(\*\*enc, output_hidden_states=True, return_dict=True)' "$ENCODER" \
  || { echo "The pack's text encoder is not as expected; the fix could not be applied." >&2; exit 1; }

fetch() {  # fetch <repo> <revision> <file in repo>; prints where the file is
  "$PY" "$ROOT/scripts/fetch.py" "$1" "$3" "$2"
}

say "Body skeleton files"
mkdir -p "$PACK/assets/dump_wooden"
for file in j_template.bin kintree.bin joint_names.json v_template.bin faces.bin skinWeights.bin skinIndice.bin keypoints.bin uvs.bin; do
  [ -s "$PACK/assets/dump_wooden/$file" ] || cp "$(fetch "$EXTRAS_REPO" "$EXTRAS_REVISION" "assets/dump_wooden/$file")" "$PACK/assets/dump_wooden/$file"
done
echo "in $PACK/assets/dump_wooden"

say "Weights (about 15.3 GB; files already present are skipped)"
# The pack looks for its models only inside ComfyUI's models folder, so the stage gives ComfyUI this one.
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
import accelerate, matplotlib, numpy, scipy, smplx, torch, torchdiffeq, PIL  # noqa: F401
models, pack = Path(sys.argv[1]), Path(sys.argv[2])
files = ["hymotion/HY-Motion-1.0/latest.ckpt", "text_encoders/clip-vit-large-patch14.safetensors", "text_encoders/Qwen3-8B_fp8.safetensors"]
for name in files:
    assert (models / name).is_file(), f"missing: {models / name}"
assert (pack / "nodes_modular.py").is_file() and (pack / "assets/dump_wooden/j_template.bin").is_file(), f"incomplete: {pack}"
assert tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 6), "PyTorch 2.6 or newer is needed to load the checkpoint safely"
size = sum((models / n).stat().st_size for n in files) / 2**30
print(f"The animate stage is ready (torch {torch.__version__}, CUDA {torch.cuda.is_available()}, weights {size:.1f} GB)")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
