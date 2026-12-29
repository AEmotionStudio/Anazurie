#!/usr/bin/env bash
# Set up the bridge stage (mesh preparation), and the export stage that shares its
# environment. No GPU libraries.
#
# Also builds meshoptimizer's simplifier, for the export's levels of detail:
#   meshoptimizer 1.3   MIT   https://github.com/zeux/meshoptimizer   (source, about 0.5 MB; needs a C++ compiler)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$ROOT/.programs/bin:$PATH" # uv, when install.sh got it
cd "$ROOT/stages/bridge"
uv sync --locked
.venv/bin/python -c "import trimesh, pyfqmr, xatlas; print('bridge stage environment is ready')"

# Pinned release. Change it deliberately, then re-run.
MESHOPT=1.3
MESHOPT_SHA256=ca4f47d451201593904b9e3067fa54b65db94bc34ab5173864950862b748a145
LIB=$ROOT/stages/export/vendor/meshoptimizer
if [ ! -f "$LIB/libmeshoptimizer.so" ] || [ "$(cat "$LIB/version.txt" 2>/dev/null)" != "$MESHOPT" ]; then
  command -v c++ >/dev/null || { echo "meshoptimizer: a C++ compiler (c++) is needed; install your system's g++ or clang" >&2; exit 1; }
  WORK=$(mktemp -d)
  trap 'rm -rf "$WORK"' EXIT
  curl -fsSL --retry 3 -o "$WORK/meshoptimizer.tar.gz" "https://github.com/zeux/meshoptimizer/archive/refs/tags/v$MESHOPT.tar.gz"
  echo "$MESHOPT_SHA256  $WORK/meshoptimizer.tar.gz" | sha256sum --check --quiet
  tar xzf "$WORK/meshoptimizer.tar.gz" -C "$WORK" --strip-components=1
  mkdir -p "$LIB"
  c++ -O2 -shared -fPIC -o "$LIB/libmeshoptimizer.so" "$WORK/src/simplifier.cpp" "$WORK/src/allocator.cpp"
  cp "$WORK/LICENSE.md" "$LIB/LICENSE.md"
  echo "$MESHOPT" > "$LIB/version.txt"
fi
echo "meshoptimizer $MESHOPT is ready"
"$ROOT/scripts/setup-done.sh" "$0" "$@"
