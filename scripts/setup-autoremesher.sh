#!/usr/bin/env bash
# Set up AutoRemesher for the retopology stage (method = autoremesher): its
# Linux AppImage, checked against the copy we tested and unpacked, so FUSE is
# not needed. Nothing is compiled. Safe to re-run.
#
# What it fetches, and under which terms:
#   AutoRemesher 1.2.0   MIT (since 1.0.0)   https://github.com/huxingyi/autoremesher   (about 29 MB)
#     It carries Qt's libraries, under the LGPL-3.0, as separate files.
#
# It needs a display (X or XWayland) when it runs, or xvfb-run without one.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$ROOT/stages/retopo/vendor/autoremesher

# Pinned release. Change it deliberately, then re-run.
VERSION=1.2.0
URL=https://github.com/huxingyi/autoremesher/releases/download/$VERSION/autoremesher-$VERSION.AppImage
SHA256=7696394466412abef3eb06f1877bf28e7a670b99f241b384591ca04d2808e625

if [ -x "$OUT/AppRun" ] && [ "$(cat "$OUT/version.txt" 2>/dev/null)" = "$VERSION" ]; then
  echo "AutoRemesher $VERSION already set up"
  "$ROOT/scripts/setup-done.sh" "$0" "$@"
  exit 0
fi

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
echo "AutoRemesher $VERSION -> $OUT"
curl -fsSL --retry 3 -o "$WORK/autoremesher.AppImage" "$URL"
echo "$SHA256  $WORK/autoremesher.AppImage" | sha256sum --check --quiet
chmod +x "$WORK/autoremesher.AppImage"
(cd "$WORK" && ./autoremesher.AppImage --appimage-extract >/dev/null)
rm -rf "$OUT"
mkdir -p "$(dirname "$OUT")"
mv "$WORK/squashfs-root" "$OUT"
echo "$VERSION" > "$OUT/version.txt"
"$OUT/AppRun" --version 2>/dev/null || true
"$ROOT/scripts/setup-done.sh" "$0" "$@"
