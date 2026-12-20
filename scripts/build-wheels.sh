#!/usr/bin/env bash
# Build the two CUDA extensions of Direct3D-V3 (MIT) that stages/geometry/prebuilt/ ships, so that nobody else needs a
# CUDA toolkit. Only for whoever changes TORCH_VERSION or D3D_COMMIT in setup-geometry.sh. Needs CUDA 13 (CUDA_HOME,
# default /opt/cuda) and the finished geometry environment.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/geometry
VENDOR=$STAGE/vendor/Direct3D-V3
PY=$STAGE/.venv/bin/python
OUT=$STAGE/prebuilt
export CUDA_HOME=${CUDA_HOME:-/opt/cuda}
export PATH=$CUDA_HOME/bin:$PATH MAX_JOBS=${MAX_JOBS:-2}
# From the RTX 20 series (7.5) and 16 series to the RTX 50 series (12.0).
export TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;12.0+PTX"

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
"$PY" -m pip --version >/dev/null 2>&1 || uv pip install --python "$PY" pip
# Without the paths of this computer in the files. nvcc takes no spaces in an option, so it goes through links without any.
ln -s "$STAGE/.venv" "$WORK/venv"
BASE=$("$PY" -c 'import sys; print(sys.base_prefix)')
cat > "$WORK/cxx" <<EOF
#!/usr/bin/env bash
# the last one that fits counts
exec ${CXX:-g++} "\$@" "-ffile-prefix-map=$HOME=." "-ffile-prefix-map=$BASE=python" "-ffile-prefix-map=$ROOT=." "-ffile-prefix-map=$STAGE/.venv=venv" "-ffile-prefix-map=$WORK=."
EOF
cp "$WORK/cxx" "$WORK/cc"
chmod +x "$WORK/cxx" "$WORK/cc"
export CC=$WORK/cc CXX=$WORK/cxx CUDAHOSTCXX=$WORK/cxx CXXFLAGS="-std=c++20 -O2 -g0" CFLAGS="-O2 -g0"
# GCC 14 and later call a function that only their own libstdc++ has. With one of our own, the files also load on Ubuntu 22.04.
echo '#include <exception>
extern "C" __attribute__((visibility("hidden"))) void __cxa_call_terminate(void*) noexcept { std::terminate(); }' > "$WORK/terminate.cpp"
"$WORK/cxx" -O2 -fPIC -c "$WORK/terminate.cpp" -o "$WORK/terminate.o"
export LDFLAGS="-Wl,-s $WORK/terminate.o"

mkdir -p "$OUT"
rm -f "$OUT"/*.whl
for source in voxelization fill_holes; do
  cp -r "$VENDOR/third_party/$source" "$WORK/$source"
  rm -rf "$WORK/$source"/build
  "$ROOT/scripts/capped.sh" "$PY" -m pip wheel --quiet --no-build-isolation --no-deps -w "$OUT" "$WORK/$source"
done
cp "$VENDOR/LICENSE" "$OUT/LICENSE"

for wheel in "$OUT"/*.whl; do
  if "$PY" - "$wheel" "${ROOT#"$HOME"/}" "$HOME" <<'EOF'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    sys.exit(any(word.encode() in z.read(n) for word in sys.argv[2:] for n in z.namelist()))
EOF
  then echo "$wheel"; else echo "$wheel still holds a path of this computer; do not ship it" >&2; exit 1; fi
done
