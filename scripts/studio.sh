#!/usr/bin/env bash
# Build what is missing, then start Anazurie. ./install.sh does the rest: it gets the programs this needs.
#
#   scripts/studio.sh                 serve the browser UI (default)
#   scripts/studio.sh run photo.png   make one model from the command line
#   scripts/studio.sh --help
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

# From the applications menu: open the page, and keep the window when something goes wrong, so that it can be read.
if [ "${1:-}" = window ]; then
  scripts/studio.sh serve --open && exit
  read -rp "Anazurie did not start. Press Enter to close this window. " _ || true
  exit 1
fi

ROOT=$root
source scripts/programs.sh
missing=$(lacks_system; lacks_ours)
if [ -n "$missing" ]; then
  echo "Anazurie still needs: $(echo $missing). ./install.sh gets what is missing." >&2
  exit 1
fi

scripts/menu.sh moved || true # this folder may be somewhere else now

# The model folder of a ComfyUI that is somewhere else has to be named only once. An older Anazurie wrote it into the second file.
kept=models/.comfy-models
old=stages/texture/extra_model_paths.yaml
if [ -n "${MAIN_COMFY_MODELS:-}" ]; then
  mkdir -p models
  printf '%s\n' "$MAIN_COMFY_MODELS" > "$kept"
elif [ ! -f "$kept" ] && [ -f "$old" ]; then
  mkdir -p models
  sed -n '/^main_comfyui:/,$ s/^  base_path: //p' "$old" > "$kept"
fi
if [ -s "$kept" ]; then export MAIN_COMFY_MODELS=$(cat "$kept"); fi

if [ ! -f app/ui/dist/index.html ] || [ -n "$(find app/ui \( -name node_modules -o -name dist \) -prune -o -type f -newer app/ui/dist/index.html -print -quit)" ]; then
  if [ -t 2 ] && [ -z "${NO_COLOR:-}" ]; then printf '\033[1;36m━━\033[0m Building the page…\n' >&2; else echo "Building the page…" >&2; fi
  (cd app/ui && pnpm install --frozen-lockfile --silent && pnpm build >&2)
fi
cargo build --release --quiet --manifest-path app/server/Cargo.toml

[ $# -eq 0 ] && set -- serve
exec app/server/target/release/studio --root "$root" "$@"
