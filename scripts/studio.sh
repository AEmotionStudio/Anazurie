#!/usr/bin/env bash
# Build what is missing, then start 3DStudio.
#
#   scripts/studio.sh                 serve the browser UI (default)
#   scripts/studio.sh run photo.png   make one model from the command line
#   scripts/studio.sh --help
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

if [ ! -f app/ui/dist/index.html ] || [ -n "$(find app/ui/src app/ui/index.html -newer app/ui/dist/index.html -print -quit)" ]; then
  echo "Building the UI…" >&2
  (cd app/ui && pnpm install --frozen-lockfile --silent && pnpm build >&2)
fi
cargo build --release --quiet --manifest-path app/server/Cargo.toml

[ $# -eq 0 ] && set -- serve
exec app/server/target/release/studio --root "$root" "$@"
