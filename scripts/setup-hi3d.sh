#!/usr/bin/env bash
# Set up Hi3D v1.0, the optional second detail model of the geometry stage.
# Safe to re-run; finished steps are skipped.
#
# Hi3D runs on the project's private ComfyUI (scripts/setup-texture.sh) through
# the Aero-Ex/ComfyUI-Hi3D node pack, with INT8 weights. The pack is kept in
# stages/geometry/vendor/comfy_nodes and handed to ComfyUI by the geometry
# stage; nothing is added to the ComfyUI folder or its Python environment.
#
# The INT8 weights (4.3 GB) come ready-made from our mirror. They were made from
# the official release with the pack's own converter; --convert does that here
# instead, which needs the official weights once (7.7 GB download) and a few GB of
# free graphics memory for under a minute. It is also done when the mirror fails.
#
#   scripts/setup-hi3d.sh               # ready-made
#   scripts/setup-hi3d.sh --convert     # make them here and keep the official weights
#   scripts/setup-hi3d.sh --drop-source # delete the official weights if they are there
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/geometry
NODES=$STAGE/vendor/comfy_nodes
PACK=$NODES/ComfyUI-Hi3D
COMFY=$ROOT/stages/texture/ComfyUI
COMFY_PY=$ROOT/stages/texture/.venv/bin/python
GEOMETRY_PY=$STAGE/.venv/bin/python
MODELS=$ROOT/models/comfy
CHECKPOINT=$MODELS/checkpoints/hi3d_v1_int8.safetensors
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned sources. Change these deliberately, then re-run. The pack's code was
# read at this commit: it imports only PyTorch and ComfyUI modules.
PACK_REPO=https://github.com/Aero-Ex/ComfyUI-Hi3D.git
PACK_COMMIT=d1ad696c461893e55e1069bcf956e488c80d2463
HI3D_REPO=hi3d-official/Hi3Dv1.0
HI3D_REVISION=23d1bace196f618265b4b0b9c90d95fa9a9b1df5

DROP_SOURCE=0
[ "${1:-}" = "--drop-source" ] && DROP_SOURCE=1
CONVERT=0
[ "${1:-}" = "--convert" ] && CONVERT=1

say() { printf '\n== %s\n' "$*"; }

[ -x "$COMFY_PY" ] && [ -f "$COMFY/main.py" ] || { echo "The private ComfyUI is missing; run scripts/setup-texture.sh first." >&2; exit 1; }
[ -x "$GEOMETRY_PY" ] || { echo "The geometry environment is missing; run scripts/setup-geometry.sh first." >&2; exit 1; }

say "Node pack"
if [ ! -d "$PACK/.git" ]; then
  mkdir -p "$NODES"
  git clone --quiet "$PACK_REPO" "$PACK"
fi
if [ "$(git -C "$PACK" rev-parse HEAD)" != "$PACK_COMMIT" ]; then
  git -C "$PACK" fetch --quiet origin "$PACK_COMMIT"
  git -C "$PACK" -c advice.detachedHead=false checkout --quiet "$PACK_COMMIT"
fi
echo "ComfyUI-Hi3D at $(git -C "$PACK" rev-parse --short HEAD)"

say "Live progress for the geometry stage"
# The geometry stage follows ComfyUI's progress over a websocket.
"$GEOMETRY_PY" -c "import aiohttp" 2>/dev/null || uv pip install --python "$GEOMETRY_PY" --constraint "$ROOT/scripts/versions/geometry.txt" aiohttp

# Print the local path of one file of a Hub repository, downloading it if needed.
hub_file() {  # <repo> <file> [revision]
  "$COMFY_PY" "$ROOT/scripts/fetch.py" "$@"
}

say "Image encoders"
mkdir -p "$MODELS/clip_vision" "$MODELS/checkpoints"
link_encoder() {  # <repo> <name in clip_vision>
  if [ ! -e "$MODELS/clip_vision/$2" ]; then
    ln -sfn "$(hub_file "$1" model.safetensors)" "$MODELS/clip_vision/$2"
  fi
  echo "$2"
}
link_encoder facebook/dinov2-large dinov2-large.safetensors
link_encoder openai/clip-vit-large-patch14 clip-vit-large-patch14.safetensors

say "INT8 weights"
if [ -f "$CHECKPOINT" ]; then
  echo "already there: $CHECKPOINT"
elif [ "$CONVERT" = 0 ] && READY=$("$COMFY_PY" "$ROOT/scripts/fetch.py" --mirror hi3d/checkpoints/hi3d_v1_int8.safetensors); then
  ln -sfn "$READY" "$CHECKPOINT"
  echo "$CHECKPOINT"
else
  for part in transformer_512 transformer_1024 vae; do
    SOURCE=$(dirname "$(dirname "$(hub_file "$HI3D_REPO" "$part/model.safetensors" "$HI3D_REVISION")")")
  done
  # Written under another name first, so a stopped run does not leave half a file behind.
  (cd "$COMFY" && "$ROOT/scripts/capped.sh" "$COMFY_PY" "$PACK/convert_hi3d.py" --int8 "$SOURCE" "$CHECKPOINT.part")
  mv "$CHECKPOINT.part" "$CHECKPOINT"
  echo "wrote $CHECKPOINT"
fi

SOURCE_CACHE=$HF_HUB_CACHE/models--hi3d-official--Hi3Dv1.0
if [ -d "$SOURCE_CACHE" ]; then
  if [ "$DROP_SOURCE" = 1 ]; then
    rm -rf "$SOURCE_CACHE"
    echo "deleted the official weights: $SOURCE_CACHE"
  else
    echo "The official weights are no longer needed ($(du -sh "$SOURCE_CACHE" | cut -f1)): $SOURCE_CACHE"
    echo "Re-run with --drop-source to delete them."
  fi
fi

say "Check"
"$GEOMETRY_PY" - "$CHECKPOINT" "$MODELS/clip_vision" <<'EOF'
import sys
from pathlib import Path
import aiohttp, pyfqmr, trimesh  # noqa: F401
checkpoint, encoders = Path(sys.argv[1]), Path(sys.argv[2])
for path in (checkpoint, encoders / "dinov2-large.safetensors", encoders / "clip-vit-large-patch14.safetensors"):
    assert path.is_file(), f"missing: {path}"
print(f"Hi3D is ready ({checkpoint.stat().st_size / 2**30:.1f} GB of INT8 weights)")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
