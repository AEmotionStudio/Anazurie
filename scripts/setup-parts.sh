#!/usr/bin/env bash
# Set up the parts stage: PartLLM, in its own uv environment. Nothing is
# compiled. Safe to re-run; finished steps are skipped.
#
# What it fetches, and under which terms:
#   PartLLM code     Apache-2.0   https://github.com/czvvd/PartLLM
#   PartLLM weights  Apache-2.0; the Utonia encoder inside CC BY-NC 4.0   https://huggingface.co/Czvvd/PartLLM   (9.8 GB, kept as 4.8 GB)
#
# Knobs (environment variables):
#   STUDIO_PARTLLM_MODELS   where the weights go (default models/partllm)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$ROOT/.programs/bin:$PATH" # uv, when install.sh got it
STAGE=$ROOT/stages/parts
CODE=$STAGE/vendor/PartLLM
ENV=$STAGE/vendor/.venv
PY=$ENV/bin/python
MODELS=${STUDIO_PARTLLM_MODELS:-$ROOT/models/partllm}

# Pinned sources. Change these deliberately, then re-run.
CODE_REPO=https://github.com/czvvd/PartLLM.git
CODE_COMMIT=e17509bc6d3e45a0b8641df9052085b97232346c
WEIGHTS_REPO=Czvvd/PartLLM
WEIGHTS_REVISION=0c546a88ca52cced296200e173c8961b8f2ca0ba
# The newest versions PartLLM supports that also have ready-made torch-scatter and torch-cluster.
TORCH_VERSION=2.8.0
TORCHVISION_VERSION=0.23.0
TORCH_INDEX=https://download.pytorch.org/whl/cu128
PYG_WHEELS=https://data.pyg.org/whl/torch-2.8.0+cu128.html

say() { printf '\n== %s\n' "$*"; }

say "PartLLM code"
if [ ! -d "$CODE/.git" ]; then
  mkdir -p "$CODE"
  git -C "$CODE" init --quiet
  git -C "$CODE" remote add origin "$CODE_REPO"
fi
if [ "$(git -C "$CODE" rev-parse HEAD 2>/dev/null)" != "$CODE_COMMIT" ]; then
  git -C "$CODE" fetch --quiet --depth 1 origin "$CODE_COMMIT"
  git -C "$CODE" checkout --quiet "$CODE_COMMIT"
fi
git -C "$CODE" log -1 --format='%h %cs %s'

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.11 "$ENV"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/parts.txt" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"
# One step, so that nothing here replaces the transformers version PartLLM's own files are made for.
# Copied, not linked: those files go inside the package, which must not be shared with uv's cache.
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/parts.txt" --link-mode=copy --find-links "$PYG_WHEELS" --only-binary torch-scatter,torch-cluster \
  "torch==$TORCH_VERSION" "torch-scatter==2.1.2+pt28cu128" "torch-cluster==1.6.3+pt28cu128" "spconv-cu126==2.3.8" \
  "transformers==4.57.3" "numpy<2" accelerate addict "diffusers<0.37" einops huggingface-hub python-igraph safetensors scipy timm trimesh pillow
# Attention through PyTorch itself; compiling the real flash-attn takes hours (see the file).
uv pip install --python "$PY" --no-deps "$ROOT/stages/geometry/shims/flash-attn"
"$PY" "$CODE/scripts/patch_transformers.py"

say "PartLLM weights -> $MODELS"
# The download is 9.8 GB and what is kept is 4.8 GB, in 8 bits. Each of its two files is deleted once it is converted.
if [ "$(cat "$MODELS/.revision" 2>/dev/null)" != "$WEIGHTS_REVISION" ] || [ ! -f "$MODELS/partllm_int8.safetensors" ]; then
  HF_HUB_OFFLINE=0 "$PY" "$STAGE/partllm.py" --convert "$MODELS/download" --models "$MODELS" --download "$WEIGHTS_REPO@$WEIGHTS_REVISION"
  rm -rf "$MODELS/download"
  echo "$WEIGHTS_REVISION" > "$MODELS/.revision"
else
  echo "weights already at $WEIGHTS_REVISION"
fi

say "Check"
QWEN3VL_DISABLE_VISUAL=1 "$PY" - "$MODELS" <<'EOF'
import sys
from pathlib import Path
import torch, torch_cluster, torch_scatter, spconv.pytorch, transformers  # noqa: F401
from transformers.models.qwen3_vl import mask_decoder, utonia  # noqa: F401  (PartLLM's own additions)
assert torch.cuda.is_available(), "PyTorch does not see a CUDA GPU"
assert transformers.__version__ == "4.57.3", f"transformers is {transformers.__version__}; PartLLM needs 4.57.3"
missing = [n for n in ("partllm_int8.safetensors", "config.json", "tokenizer.json") if not (Path(sys.argv[1]) / n).is_file()]
assert not missing, f"missing weights: {missing}"
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
print("parts stage environment is ready")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
