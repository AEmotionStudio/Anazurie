#!/usr/bin/env bash
# Set up the hair stage: a Python environment with PyTorch, HairDeck's code, and the
# weights its point-cloud route needs. Safe to re-run; finished steps are skipped.
# The stage also uses the face stage's MediaPipe and face parsing files: run
# scripts/setup-face.sh and scripts/setup-face.sh parsing as well.
#
# What it fetches, and under which terms:
#   HairDeck's code (Yuze He and others), read at the commit below      Apache-2.0
#     https://github.com/hyz317/HairDeck
#   HairDeck's point-cloud card model, chain model and card decoder,
#     and three small files of statistics (0.9 GB)                      Apache-2.0
#     https://huggingface.co/hyz317/HairDeck
#   Dora-VAE 1.1, its shape encoder (0.77 GB; 2.2 GB without our mirror) Apache-2.0
#     https://huggingface.co/Seed3D/Dora-VAE-1.1
# About 1.7 GB kept, plus the PyTorch environment (shared files with the other stages).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$ROOT/.programs/bin:$PATH" # uv, when install.sh got it
STAGE=$ROOT/stages/hair
PY=$STAGE/.venv/bin/python
VENDOR=$STAGE/vendor
CODE=$VENDOR/HairDeck
DATA=$VENDOR/root

# Pinned sources. Change them deliberately, then re-run. The code was read at this commit; the stage runs only its
# model code (encoders/dora.py, models, cards, sampling, spring/chaindit.py), which imports torch, numpy, scipy and
# trimesh, and the one-off checkpoint conversion below, which unpickles nothing but tensors.
CODE_REPO=https://github.com/hyz317/HairDeck.git
CODE_COMMIT=2f954d5cc13185709af45dfa0940d4b9310b838c
WEIGHTS=https://huggingface.co/hyz317/HairDeck/resolve/7d2e07c5b4b22fbffa2df58d20b242db035ed69c
DORA=https://huggingface.co/Seed3D/Dora-VAE-1.1/resolve/7187b01c78e1bd4a2ddf8301f145f5dc98ac2c22/dora_vae_1_1.ckpt
DORA_SHA256=13e1d66f690c9c3f8e2a584af0966060a06175aa63525a6e3f33d1f00ad9ce84
DORA_KEPT_SHA256=8ff217e936c8ba3cf8164b7715785ca4d197b0425f1239ee0ad9f65b8ba7cd95  # the converted file
FILES="
4c7efe989455f80c183057c29b96a2ffbdf6293148f204c5d4488904247a77cf ckpt/pointcloud_model/model.safetensors
4d2b44ea9c9b81fb5c9973e050ffecd32b5dc13a7e47c5ca6ecf903cd83d31bf ckpt/chain_model/model.safetensors
c19a8149ca07ea0710729475543cdc21f2bc35fbac684b21adb23671cd2c6fd8 ckpt/card_vae/model.safetensors
a59083fbeff3151e9bbb24b029f0e520e59226adc0861706922893162dc6bd28 ckpt/card_vae/stats.json
eeed9ec672142d1a2a1dff511c13821abf531db3cf52af042b3ff4d533ed46d6 ckpt/card_vae/latent_stats.json
85a8470491342675c5fd2b026d060efb8c2fa1cc67a0ee2a158d5244d92f0263 ckpt/card_vae/latent_stats_head.json
77426ed6f3e6fe8a97e356e8eb299bdab3abbb507e22a167876f07ea17f153c2 data/token_stats.json
c7a1babaac873afd989f25c0f2b8b2d178499df31a4b70653973be3aaab070e2 data/token_stats_head.json
059b051ef2f3e9dd8980f95f08c3c7d067c05fcf3e705b2294beb77171f5b70b data/spring/chain_stats_head.json
"

# The same PyTorch as the other stages, so uv links the files it already has.
TORCH_VERSION=2.14.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130

say() { printf '\n== %s\n' "$*"; }
fetch() {  # fetch <file in our mirror> <url of the original> <file> <sha256>: from the mirror, or else from the original
  [ -s "$3" ] && return 0
  mkdir -p "$(dirname "$3")"
  local from
  for from in "$([ -z "$1" ] || "$PY" "$ROOT/scripts/fetch.py" --url "$1")" "$2"; do
    [ -n "$from" ] || continue
    if curl -fsSL --retry 3 -C - -o "$3.part" "$from"; then
      if echo "$4  $3.part" | sha256sum --check --quiet; then mv "$3.part" "$3"; return 0; fi
      rm -f "$3.part"
    fi
    echo "could not use $from" >&2
  done
  return 1
}

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" -q --constraint "$ROOT/scripts/versions/hair.txt" "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
uv pip install --python "$PY" -q --constraint "$ROOT/scripts/versions/hair.txt" "torch==$TORCH_VERSION" --extra-index-url "$TORCH_INDEX" \
  numpy scipy pillow onnxruntime trimesh safetensors tqdm

say "HairDeck's code"
if [ ! -d "$CODE/.git" ]; then
  mkdir -p "$CODE"
  git -C "$CODE" init --quiet
  git -C "$CODE" remote add origin "$CODE_REPO"
fi
if [ "$(git -C "$CODE" rev-parse HEAD 2>/dev/null)" != "$CODE_COMMIT" ]; then
  git -C "$CODE" fetch --quiet --depth 1 origin "$CODE_COMMIT"
  git -C "$CODE" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
fi

say "HairDeck's weights (0.9 GB)"
echo "$FILES" | while read -r sha path; do
  [ -n "$path" ] || continue
  fetch "hairdeck/$path" "$WEIGHTS/$path" "$DATA/$path" "$sha"
done

KEPT=$DATA/third_party/weights/dora_vae_1_1/dora_vae_1_1_shape_model.safetensors
say "Dora-VAE 1.1's shape encoder (0.8 GB)"
# Ready-made from our mirror. Without it, the whole checkpoint comes from the original page and is converted here.
if ! fetch hairdeck/dora_vae_1_1_shape_model.safetensors "" "$KEPT" "$DORA_KEPT_SHA256"; then
  say "Dora-VAE 1.1 (2.2 GB fetched, its shape encoder kept)"
  CKPT=$DATA/third_party/weights/dora_vae_1_1/dora_vae_1_1.ckpt
  fetch "" "$DORA" "$CKPT" "$DORA_SHA256"
  # HairDeck's converter checks the sha256 again and unpickles with every class outside torch replaced by a stand-in
  HAIRDECK_ROOT=$DATA "$PY" "$CODE/scripts/setup/convert_dora_ckpt.py" --src "$CKPT" --dst "$KEPT"
  rm -f "$CKPT"
fi
echo "$DORA_KEPT_SHA256  $KEPT" | sha256sum --check --quiet

"$PY" -c "import torch, numpy, scipy, trimesh, onnxruntime; print(f'The hair stage is ready (torch {torch.__version__}, CUDA {torch.cuda.is_available()})')"
"$ROOT/scripts/setup-done.sh" "$0" "$@"
