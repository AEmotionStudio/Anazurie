#!/usr/bin/env bash
# Set up TRELLIS.2, the optional second rough-shape model of the geometry stage.
# Safe to re-run; finished steps are skipped.
#
# TRELLIS.2 runs on the project's private ComfyUI (scripts/setup-texture.sh)
# with ComfyUI's own nodes, so only weights are fetched: the INT8 model
# (5.3 GB), its shape decoder (1.1 GB) and the DINOv3 image encoder (1.2 GB).
# Nothing is added to the ComfyUI folder or its Python environment.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
COMFY=$ROOT/stages/texture/ComfyUI
COMFY_PY=$ROOT/stages/texture/.venv/bin/python
GEOMETRY_PY=$ROOT/stages/geometry/.venv/bin/python
MODELS=$ROOT/models/comfy
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned source. Change it deliberately, then re-run.
REPO=Comfy-Org/TRELLIS.2
REVISION=430a9d09b2416687018c8fe8edced2ad4858a439

say() { printf '\n== %s\n' "$*"; }

[ -x "$COMFY_PY" ] && [ -f "$COMFY/main.py" ] || { echo "The private ComfyUI is missing; run scripts/setup-texture.sh first." >&2; exit 1; }
[ -x "$GEOMETRY_PY" ] || { echo "The geometry environment is missing; run scripts/setup-geometry.sh first." >&2; exit 1; }
[ -f "$COMFY/comfy_extras/nodes_trellis2.py" ] || { echo "This ComfyUI is too old to have TRELLIS.2 nodes." >&2; exit 1; }

say "Live progress for the geometry stage"
# The geometry stage follows ComfyUI's progress over a websocket.
"$GEOMETRY_PY" -c "import aiohttp" 2>/dev/null || uv pip install --python "$GEOMETRY_PY" aiohttp

say "Weights"
FILES="diffusion_models/trellis_2_int8_convrot.safetensors vae/trellis_2_shape_vae_bf16.safetensors clip_vision/dino_v3_vit_l.safetensors"
for file in $FILES; do
  if [ ! -e "$MODELS/$file" ]; then
    mkdir -p "$(dirname "$MODELS/$file")"
    got=$("$COMFY_PY" -c 'import sys; from huggingface_hub import hf_hub_download as get; print(get(sys.argv[1], sys.argv[2], revision=sys.argv[3]))' "$REPO" "$file" "$REVISION")
    ln -sfn "$got" "$MODELS/$file"
  fi
  echo "$file"
done

say "Check"
"$GEOMETRY_PY" - "$MODELS" $FILES <<'EOF'
import sys
from pathlib import Path
import aiohttp, pyfqmr, trimesh  # noqa: F401
models, *files = sys.argv[1:]
size = 0
for name in files:
    path = Path(models) / name
    assert path.is_file(), f"missing: {path}"
    size += path.stat().st_size
print(f"TRELLIS.2 is ready ({size / 2**30:.1f} GB of weights)")
EOF
