#!/usr/bin/env bash
# Set up the rig stage: SkinTokens, which gives a mesh a skeleton and skin
# weights. Safe to re-run; finished steps are skipped.
#
# SkinTokens runs on the project's private ComfyUI (scripts/setup-texture.sh)
# through the Aero-Ex/ComfyUI-SkinTokens node pack. The pack is kept in
# stages/rig/vendor/comfy_nodes and handed to ComfyUI by the rig stage; nothing
# is added to the ComfyUI folder or its Python environment, and nothing is
# compiled.
#
# What it fetches, and under which terms:
#   ComfyUI-SkinTokens node pack  MIT  https://github.com/Aero-Ex/ComfyUI-SkinTokens
#   SkinTokens weights, converted MIT  https://huggingface.co/Aero-Ex/ComfyUI-SkinToken
#     (from VAST-AI/SkinTokens, MIT; 1.1 GB, or 0.7 GB for the INT8 file)
#
#   scripts/setup-rig.sh          # the full-precision weights (the stage's default)
#   scripts/setup-rig.sh --int8   # also the smaller INT8 weights
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/rig
NODES=$STAGE/vendor/comfy_nodes
PACK=$NODES/ComfyUI-SkinTokens
COMFY=$ROOT/stages/texture/ComfyUI
COMFY_PY=$ROOT/stages/texture/.venv/bin/python
BRIDGE_PY=$ROOT/stages/bridge/.venv/bin/python
MODELS=$ROOT/models/comfy
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned sources. Change these deliberately, then re-run. The pack's code was
# read at this commit: it imports only numpy, scipy, PyTorch and ComfyUI modules.
PACK_REPO=https://github.com/Aero-Ex/ComfyUI-SkinTokens.git
PACK_COMMIT=c02e93548cc39fd09e5156e551d171b62e9c225f
WEIGHTS_REPO=Aero-Ex/ComfyUI-SkinToken
WEIGHTS_REVISION=7dc9fa35c5255f485b3681e837d8dac827709cda

FILES=(skintokens_bf16.safetensors)
[ "${1:-}" = "--int8" ] && FILES+=(skintokens_int8_convrot.safetensors)

say() { printf '\n== %s\n' "$*"; }

[ -x "$COMFY_PY" ] && [ -f "$COMFY/main.py" ] || { echo "The private ComfyUI is missing; run scripts/setup-texture.sh first." >&2; exit 1; }
[ -x "$BRIDGE_PY" ] || { echo "The bridge environment is missing; set up the bridge stage first." >&2; exit 1; }
[ -f "$COMFY/comfy_extras/mesh3d/fileio/gltf_read.py" ] || { echo "This ComfyUI is too old for the SkinTokens node pack." >&2; exit 1; }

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
echo "ComfyUI-SkinTokens at $(git -C "$PACK" rev-parse --short HEAD)"

say "Weights"
mkdir -p "$MODELS/checkpoints"
for file in "${FILES[@]}"; do
  if [ ! -e "$MODELS/checkpoints/$file" ]; then
    source=$("$COMFY_PY" -c 'import sys; from huggingface_hub import hf_hub_download as get; print(get(sys.argv[1], "checkpoints/" + sys.argv[2], revision=sys.argv[3]))' "$WEIGHTS_REPO" "$file" "$WEIGHTS_REVISION")
    ln -sfn "$source" "$MODELS/checkpoints/$file"
  fi
  echo "$file"
done

say "Check"
"$BRIDGE_PY" - "$MODELS/checkpoints" "$PACK" "${FILES[@]}" <<'EOF'
import sys
from pathlib import Path
import numpy, scipy, PIL  # noqa: F401
folder, pack = Path(sys.argv[1]), Path(sys.argv[2])
assert (pack / "nodes_skintokens.py").is_file(), f"missing: {pack}"
for name in sys.argv[3:]:
    assert (folder / name).is_file(), f"missing: {folder / name}"
print("The rig stage is ready (" + ", ".join(f"{n}: {(folder / n).stat().st_size / 2**30:.2f} GB" for n in sys.argv[3:]) + ")")
EOF
