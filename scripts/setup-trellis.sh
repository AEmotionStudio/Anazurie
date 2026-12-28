#!/usr/bin/env bash
# Set up TRELLIS.2, the default rough-shape model of the geometry stage.
# Safe to re-run; finished steps are skipped.
#
# Its networks are part of Anazurie (stages/native/trellis2.py) and run in the
# geometry stage's Python environment, so only weights are fetched: the INT8 model
# (5.3 GB), its shape decoder (1.1 GB) and the DINOv3 image encoder (1.2 GB).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/stages/geometry/.venv/bin/python
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned source. Change it deliberately, then re-run.
REPO=Comfy-Org/TRELLIS.2
REVISION=430a9d09b2416687018c8fe8edced2ad4858a439

say() { printf '\n== %s\n' "$*"; }

[ -x "$PY" ] || { echo "The geometry environment is missing; run scripts/setup-geometry.sh first." >&2; exit 1; }

say "Weights"
FOUND=()
for file in diffusion_models/trellis_2_int8_convrot.safetensors vae/trellis_2_shape_vae_bf16.safetensors clip_vision/dino_v3_vit_l.safetensors; do
  place=$("$PY" "$ROOT/scripts/fetch.py" --model "$file" "$REPO" "$file" "$REVISION")
  FOUND+=("$place")
  echo "$file"
done

say "Check"
"$PY" - "${FOUND[@]}" <<'EOF'
import sys
from pathlib import Path
import pyfqmr, safetensors, scipy, torch, trimesh  # noqa: F401
size = sum(Path(file).stat().st_size for file in sys.argv[1:])
print(f"TRELLIS.2 is ready ({size / 2**30:.1f} GB of weights)")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
