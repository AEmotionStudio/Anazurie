#!/usr/bin/env bash
# Set up the retopology stage: LATO.2 run through the ComfyUI-LATO2 runners,
# in its own uv environment. Nothing is compiled. Safe to re-run; finished
# steps are skipped.
#
# What it fetches, and under which terms:
#   ComfyUI-LATO2 runners  GPL-3.0   https://github.com/sakalond/ComfyUI-LATO2
#   LATO.2 code            MIT       https://github.com/LoHhhha/LATO.2
#   LATO.2 weights         MIT       https://huggingface.co/0x4c48/LATO.2   (about 3.6 GB)
#   DINOv2 ViT-L/14 reg    Apache-2.0 https://github.com/facebookresearch/dinov2 (about 1.1 GB)
#
# Knobs (environment variables):
#   STUDIO_LATO2_MODELS   where the weights go (default models/lato2)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$ROOT/.programs/bin:$PATH" # uv, when install.sh got it
STAGE=$ROOT/stages/retopo
PORT=$STAGE/vendor/ComfyUI-LATO2
LATO=$STAGE/vendor/LATO.2
PY=$STAGE/.venv/bin/python
MODELS=${STUDIO_LATO2_MODELS:-$ROOT/models/lato2}

# Pinned sources. Change these deliberately, then re-run.
PORT_REPO=https://github.com/sakalond/ComfyUI-LATO2.git
PORT_COMMIT=b9056ca27e6dbdfe546de4700f98afe8c1e7bcf5
LATO_REPO=https://github.com/LoHhhha/LATO.2.git
LATO_COMMIT=fbb1f5a5755e6db8700cf6922fd506830b7cdccd   # the code the runners were tested with
WEIGHTS_REPO=0x4c48/LATO.2
WEIGHTS_REVISION=c6d7893da011f279325d81d63ac30820f6706f80   # v1.0+rl: vflow and tflow refined after training; fewer folds and loose parts than a91090e in our test
# The versions the runners were tested on.
TORCH_VERSION=2.8.0
TORCHVISION_VERSION=0.23.0
TORCH_INDEX=https://download.pytorch.org/whl/cu128

say() { printf '\n== %s\n' "$*"; }

# Fetch one pinned commit of a repository, without its history.
checkout() {  # <dir> <repo> <commit>
  local dir=$1 repo=$2 commit=$3
  if [ ! -d "$dir/.git" ]; then
    mkdir -p "$dir"
    git -C "$dir" init --quiet
    git -C "$dir" remote add origin "$repo"
  fi
  if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" != "$commit" ]; then
    git -C "$dir" fetch --quiet --depth 1 origin "$commit"
    git -C "$dir" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
  fi
  echo "$(basename "$dir") at $(git -C "$dir" rev-parse --short HEAD)"
}

say "Source checkouts"
checkout "$PORT" "$PORT_REPO" "$PORT_COMMIT"
checkout "$LATO" "$LATO_REPO" "$LATO_COMMIT"

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/retopo.txt" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/retopo.txt" "numpy<2.3" scipy trimesh pillow tqdm psutil easydict huggingface_hub safetensors \
  "spconv-cu126==2.3.8"

say "LATO.2 weights -> $MODELS"
mkdir -p "$MODELS"
have=$(cat "$MODELS/.revision" 2>/dev/null || true)
for file in vflow.pt vvae.pt offset_head.pt tflow.pt tvae.pt voxel_encoder.pt; do
  # A link can lead nowhere: when the folder was moved, or the cache cleared.
  if [ "$have" = "$WEIGHTS_REVISION" ] && [ -e "$MODELS/$file" ]; then continue; fi
  from=$("$PY" "$ROOT/scripts/fetch.py" "$WEIGHTS_REPO" "$file" "$WEIGHTS_REVISION")
  ln -sfn "$from" "$MODELS/$file"
  echo "$file"
done
echo "$WEIGHTS_REVISION" > "$MODELS/.revision"
echo "weights at $WEIGHTS_REVISION"

say "DINOv2 -> $MODELS/dinov2"
# LATO.2 loads DINOv2 through torch.hub; fetch its code and weights now, not on the first job.
if ! compgen -G "$MODELS/dinov2/checkpoints/dinov2_vitl14_reg4*" >/dev/null; then
  "$PY" - "$MODELS/dinov2" "$ROOT/scripts" <<'EOF'
import shutil, sys, torch
from pathlib import Path
home, scripts = Path(sys.argv[1]), sys.argv[2]
torch.hub.set_dir(str(home))
sys.path.insert(0, scripts)
from fetch import from_mirror
try:
    got = from_mirror("lato2/dinov2/dinov2_vitl14_reg4_pretrain.pth")
    target = home / "checkpoints" / "dinov2_vitl14_reg4_pretrain.pth"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(got, target)
except (Exception, SystemExit) as error:
    print(f"the mirror could not be used ({type(error).__name__}: {error}); fetching the weights from Meta's server", file=sys.stderr)
# Finds the weights in place, or fetches them from Meta.
torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg", pretrained=True)
EOF
else
  echo "DINOv2 already downloaded"
fi

say "Check"
"$PY" - "$MODELS" <<'EOF'
import sys
from pathlib import Path
import torch, spconv.pytorch, trimesh, scipy  # noqa: F401
assert torch.cuda.is_available(), "PyTorch does not see a CUDA GPU"
need = ["vflow.pt", "vvae.pt", "offset_head.pt", "tflow.pt", "tvae.pt", "voxel_encoder.pt"]
missing = [n for n in need if not (Path(sys.argv[1]) / n).is_file()]
assert not missing, f"missing weights: {missing}"
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
print("retopo stage environment is ready")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
