#!/usr/bin/env bash
# Set up BiRefNet-V2 for the cut-out stage: cuts the object out of its background.
# Safe to re-run; finished steps are skipped. It runs in the geometry stage's
# Python environment, so run scripts/setup-geometry.sh first.
#
# What it fetches, and under which terms:
#   Code and weights, 0.6 GB   https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K
#     MIT. The weights contain Meta's DINOv3, which has a licence of its own.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/cutout
PY=$STAGE/.venv/bin/python
HOME_DIR=$STAGE/vendor/birefnet_v2
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned source. Change it deliberately, with the checksums, then re-run. The code was read at this version.
MODEL_REPO=ZhengPeng7/BiRefNet-V2-DIS5K
MODEL_REVISION=aac41a2f9b42a1a43b6b386f938c8dfbad41e91f
SUMS="
fd43efe8b6be4ae6fc100a1546bb1427aa082a63e8d06037302988cee7ab5328 LICENSE
25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e LICENSE-DINOv3.md
320ff7394b2d1ebd27792ee8fabdb2ea848feaae5c29ae3b4b445c84dc8f03ea config.json
9dcc33d6479cc5b042bed83d982617b767bcf83504ace23a4585df521f1e8980 configuration_birefnet_v2.py
bfe17ce796945e0d85d5d50a3e8fdcfd2768cc50d3579e3a070ef79d7c401b9d blocks_birefnet_v2.py
1afcd0debec86f2df4e6ee8df7802773be7d56be85f8d8e47ba72af6d89a3e5e modeling_birefnet_v2.py
abf71017d322046558ef1422880b6da4044a6f9d7cda4a623cd678df312e2c51 model.safetensors
"

say() { printf '\n== %s\n' "$*"; }

[ -x "$PY" ] || { echo "The geometry stage's Python environment is missing; run scripts/setup-geometry.sh first" >&2; exit 1; }

say "Code and weights (0.6 GB; skipped when already present)"
mkdir -p "$HOME_DIR"
while read -r sum file; do
  [ -n "$file" ] || continue
  if [ ! -e "$HOME_DIR/$file" ]; then
    got=$("$PY" "$ROOT/scripts/fetch.py" "$MODEL_REPO" "$file" "$MODEL_REVISION")
    echo "$sum  $got" | sha256sum --check --quiet - || { echo "$file is not the file Anazurie was tested with; delete $(readlink -f "$got") and try again" >&2; exit 1; }
    ln -sfn "$got" "$HOME_DIR/$file"
  fi
done <<< "$SUMS"
echo "$HOME_DIR"

say "Check"
"$PY" - "$STAGE" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import run
run.load_birefnet_v2("cpu")
print("BiRefNet-V2 is ready")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
