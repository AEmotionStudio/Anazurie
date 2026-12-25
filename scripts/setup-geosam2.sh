#!/usr/bin/env bash
# Set up GeoSAM2 for the parts stage: finds the part you click on. Safe to
# re-run; finished steps are skipped. It runs in the geometry stage's Python
# environment; run scripts/setup-geometry.sh first. Nothing is compiled.
#
# What it fetches, and under which terms:
#   GeoSAM2's code           Apache-2.0   https://github.com/VAST-AI-Research/GeoSAM2
#   GeoSAM2's weights, 0.3 GB   Apache-2.0   https://huggingface.co/VAST-AI/GeoSAM2
# Its renderer, which needs Blender, is not used.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/parts
PY=$ROOT/stages/geometry/.venv/bin/python
CODE=$STAGE/vendor/GeoSAM2
WEIGHTS=$STAGE/vendor/geosam2-bf16.pt
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned sources. Change these deliberately, then re-run.
CODE_REPO=https://github.com/VAST-AI-Research/GeoSAM2.git
CODE_COMMIT=b5de23c60ab487d407b623d394a1614f9714761c
WEIGHTS_REPO=VAST-AI/GeoSAM2
WEIGHTS_REVISION=ba92f5f50418f2fe9af1078448b63176df13b1ee
WEIGHTS_SHA256=0d169ad2a4ee273646bd44685fdfb72d565dd775a89ec6c13a06bb93a2d4ea84

say() { printf '\n== %s\n' "$*"; }

[ -x "$PY" ] || { echo "The geometry stage's Python environment is missing; run scripts/setup-geometry.sh first" >&2; exit 1; }

say "GeoSAM2's code"
if [ ! -d "$CODE/.git" ]; then
  mkdir -p "$CODE"
  git -C "$CODE" init --quiet
  git -C "$CODE" remote add origin "$CODE_REPO"
fi
if [ "$(git -C "$CODE" rev-parse HEAD 2>/dev/null)" != "$CODE_COMMIT" ]; then
  git -C "$CODE" fetch --quiet --depth 1 origin "$CODE_COMMIT"
  git -C "$CODE" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
fi
echo "GeoSAM2 at $(git -C "$CODE" rev-parse --short HEAD)"

say "Weights (0.3 GB)"
[ -e "$WEIGHTS" ] || ln -sfn "$("$PY" "$ROOT/scripts/fetch.py" "$WEIGHTS_REPO" geosam2-bf16.pt "$WEIGHTS_REVISION")" "$WEIGHTS"
echo "$WEIGHTS_SHA256  $WEIGHTS" | sha256sum --check --quiet
echo "$WEIGHTS"

say "Check"
"$PY" - "$STAGE" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import pick
print(f"GeoSAM2 is ready ({sum(p.numel() for p in pick.network('cpu').parameters()) / 1e6:.0f} million parameters)")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
