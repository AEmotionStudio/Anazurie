#!/usr/bin/env bash
# Set up the bridge stage (mesh preparation). No GPU libraries.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT/stages/bridge"
uv sync --locked
.venv/bin/python -c "import trimesh, pyfqmr, xatlas; print('bridge stage environment is ready')"
"$ROOT/scripts/setup-done.sh" "$0" "$@"
