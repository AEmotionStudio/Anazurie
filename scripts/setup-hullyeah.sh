#!/usr/bin/env bash
# Set up Hullyeah for the export stage (collision shapes = hulls or hull): its
# Linux program, checked against the copy we tested. Nothing is compiled. Safe
# to re-run.
#
# What it fetches, and under which terms:
#   Hullyeah 0.4.0   MIT or Apache-2.0   https://github.com/wrong-nebula/hullyeah   (about 2 MB)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$ROOT/stages/export/vendor/hullyeah

# Pinned release. Change it deliberately, then re-run.
VERSION=0.4.0
NAME=hullyeah-v$VERSION-linux-x86_64
URL=https://github.com/wrong-nebula/hullyeah/releases/download/v$VERSION/$NAME.tar.gz
SHA256=772c232a56312ce4855d66f5ea34df7d39a2e8681815933a3aedc187dc7eaf94

if [ "$(uname -m)" != x86_64 ]; then
  echo "Hullyeah: this script fetches the x86_64 program; on $(uname -m), build it from $URL's source with cargo" >&2
  exit 1
fi
if [ -x "$OUT/hullyeah" ] && [ "$(cat "$OUT/version.txt" 2>/dev/null)" = "$VERSION" ]; then
  echo "Hullyeah $VERSION already set up"
  "$ROOT/scripts/setup-done.sh" "$0" "$@"
  exit 0
fi

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
echo "Hullyeah $VERSION -> $OUT"
curl -fsSL --retry 3 -o "$WORK/hullyeah.tar.gz" "$URL"
echo "$SHA256  $WORK/hullyeah.tar.gz" | sha256sum --check --quiet
tar xzf "$WORK/hullyeah.tar.gz" -C "$WORK"
rm -rf "$OUT"
mkdir -p "$OUT"
install -m 755 "$WORK/$NAME/hullyeah" "$OUT/hullyeah"
cp "$WORK/$NAME/LICENSE" "$OUT/LICENSE"
echo "$VERSION" > "$OUT/version.txt"
"$OUT/hullyeah" --version
"$ROOT/scripts/setup-done.sh" "$0" "$@"
