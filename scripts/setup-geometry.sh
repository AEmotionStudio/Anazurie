#!/usr/bin/env bash
# Set up the geometry stage: Direct3D-V3 from the official code, in its own uv
# environment. No weights are fetched; `scripts/studio.sh models` does that. Safe to re-run; finished steps are skipped.
#
#   scripts/setup-geometry.sh --vecshape   also install VecShape, the older rough-shape model.
#     Parts of its code are under Tencent's FlashVDM licence: not for the EU, the UK or South Korea.
#
# No CUDA toolkit is needed: the two compiled extensions come ready-made in stages/geometry/prebuilt.
#
# Build knobs (environment variables), only for compiling them yourself:
#   BUILD_EXTENSIONS     1 = compile the extensions here instead of using the ready-made ones
#   MAX_JOBS             parallel compile jobs (default 2)
#   USE_REAL_FLASH_ATTN  1 = build the real flash-attn (hours, RAM-hungry) instead of the stand-in
#   CC / CXX      host compiler, if the system one is too new for nvcc
#   CUDA_HOME     CUDA toolkit 13 (default: where nvcc is, or /opt/cuda)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$ROOT/.programs/bin:$PATH" # uv, when install.sh got it
STAGE=$ROOT/stages/geometry
VENDOR=$STAGE/vendor/Direct3D-V3
WHEELS=$STAGE/wheels
PY=$STAGE/.venv/bin/python

# Pinned sources. Change these deliberately, then re-run.
D3D_REPO=https://github.com/DreamTechAI/Direct3D-V3.git
D3D_COMMIT=9429fd8d11ceaea421c8d80f233a675115764431
VECSHAPE_REPO=https://github.com/DreamTechAI/VecShape.git
VECSHAPE_COMMIT=d92b1cb522ff1b5979ffd671cdbc343807f21bc4
FLASH_ATTN_REPO=https://github.com/Dao-AILab/flash-attention.git
FLASH_ATTN_COMMIT=edb5c76ee329b18ed95d1f7ea9aa522a1331ab7d
TORCH_VERSION=2.14.1
TORCHVISION_VERSION=0.29.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130

if [ -n "${CUDA_HOME:-}" ]; then
  export PATH=$CUDA_HOME/bin:$PATH
elif command -v nvcc >/dev/null; then
  CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
else
  CUDA_HOME=/opt/cuda
  export PATH=$CUDA_HOME/bin:$PATH
fi
export CUDA_HOME
export MAX_JOBS=${MAX_JOBS:-2}
[ -n "${CXX:-}" ] && export CUDAHOSTCXX=$CXX

say() { printf '\n== %s\n' "$*"; }
have() { "$PY" -c "import torch, $1" 2>/dev/null; }  # PyTorch first: the extensions use its libraries

say "Source checkout"
# The repository carries gigabytes of example assets and history, so only the
# pinned commit is fetched, without assets (except the prompt files) or docs.
if [ ! -d "$VENDOR/.git" ]; then
  mkdir -p "$VENDOR"
  git -C "$VENDOR" init --quiet
  git -C "$VENDOR" remote add origin "$D3D_REPO"
  git -C "$VENDOR" config remote.origin.promisor true
  git -C "$VENDOR" config remote.origin.partialclonefilter blob:none
  git -C "$VENDOR" sparse-checkout init --no-cone
  git -C "$VENDOR" sparse-checkout set '/*' '!/assets/*' '/assets/*.txt' '!/docs/'
fi
if [ "$(git -C "$VENDOR" rev-parse HEAD 2>/dev/null)" != "$D3D_COMMIT" ]; then
  git -C "$VENDOR" fetch --quiet --depth 1 --filter=blob:none origin "$D3D_COMMIT"
  git -C "$VENDOR" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
fi
echo "Direct3D-V3 at $(git -C "$VENDOR" rev-parse --short HEAD)"

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/geometry.txt" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"

say "Python requirements"
# gradio (the upstream demo UI) is left out on purpose.
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/geometry.txt" -r "$VENDOR/requirements.txt" setuptools wheel packaging psutil ninja \
  "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --extra-index-url "$TORCH_INDEX"

mkdir -p "$WHEELS"

# Compile a wheel once, keep it in wheels/, install from there afterwards.
build_and_install() {  # <import name> <wheel glob> <pip source>
  local module=$1 pattern=$2 source=$3
  if ! compgen -G "$WHEELS/$pattern" >/dev/null; then
    command -v nvcc >/dev/null || { echo "$module has to be compiled on this computer, and that needs NVIDIA's CUDA toolkit 13 (nvcc). Install it, or set CUDA_HOME to where it is, and run this again." >&2; exit 1; }
    "$PY" -m pip --version >/dev/null 2>&1 || uv pip install --python "$PY" pip
    CXXFLAGS="${CXXFLAGS:-} -std=c++20" "$ROOT/scripts/capped.sh" "$PY" -m pip wheel --no-build-isolation --no-deps -w "$WHEELS" "$source"
  fi
  uv pip install --python "$PY" --no-deps --reinstall "$WHEELS"/$pattern
}

# The ready-made extension from prebuilt/ (made by scripts/build-wheels.sh); compiled here only where that one does not load.
ready_made() {  # <import name> <wheel glob> <pip source>
  local module=$1 pattern=$2
  if [ "${BUILD_EXTENSIONS:-0}" != "1" ]; then
    uv pip install --python "$PY" --no-deps --reinstall "$STAGE/prebuilt"/$pattern
    if have "$module"; then return; fi
    echo "The ready-made $module does not load on this computer, so it is compiled here."
  fi
  build_and_install "$@"
}

say "Attention library"
# The real flash-attn compiles 96 large CUDA files: many hours and tens of GB
# of RAM on a desktop. Direct3D-V3 and VecShape only need plain attention at
# inference time, so a PyTorch-native stand-in is installed by default
# (stages/geometry/shims/flash-attn). Set USE_REAL_FLASH_ATTN=1 to build the
# real library instead; it then replaces the stand-in.
if [ "${USE_REAL_FLASH_ATTN:-0}" = "1" ]; then
  export NVCC_THREADS=${NVCC_THREADS:-1}
  if ! "$PY" -c "import flash_attn, sys; sys.exit(getattr(flash_attn, 'IS_TORCH_SHIM', False))" 2>/dev/null; then
    uv pip uninstall --python "$PY" flash-attn 2>/dev/null || true
    build_and_install flash_attn "flash_attn-*.whl" "git+$FLASH_ATTN_REPO@$FLASH_ATTN_COMMIT"
  fi
else
  uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/geometry.txt" "$STAGE/shims/flash-attn"
fi

say "Direct3D-V3 CUDA extensions"
ready_made cudavoxelize "cudavoxelize-*.whl" "$VENDOR/third_party/voxelization"
ready_made fillhole_cpp "fillhole_cpp-*.whl" "$VENDOR/third_party/fill_holes"

if [ "${1:-}" = "--vecshape" ]; then
say "VecShape"
# opencv is VecShape's only requirement not already present.
have vecshape || uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/geometry.txt" "git+$VECSHAPE_REPO@$VECSHAPE_COMMIT" \
  "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --extra-index-url "$TORCH_INDEX"
fi

say "Check"
"$PY" - <<'EOF'
import torch, flash_attn, cudavoxelize, fillhole_cpp  # noqa: F401
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
print("geometry stage environment is ready")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
