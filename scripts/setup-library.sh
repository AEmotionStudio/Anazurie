#!/usr/bin/env bash
# Set up the clip library for the animate stage: ready-made motion for people
# from Mesh2Motion. Safe to re-run; files already present are skipped.
#
# What it fetches, and under which terms:
#   Mesh2Motion's clips, 250 for people, 37 MB    https://github.com/Mesh2Motion/mesh2motion-app
#   and 90 for animals (fox, horse, bird, dragon, kaiju, shark, snake, spider), about 4 MB, and a short video of each
#   (about 9 MB)
#     The clips and videos: CC0 1.0, free for any use, also commercial. The app's code (MIT) is not used.
# Each clip is unpacked once (EXT_meshopt_compression) with the meshoptimizer
# package (MIT) in a throwaway environment, into the form the stage reads. The
# GLB files are kept beside them; about 45 MB in all.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$ROOT/.programs/bin:$PATH" # uv, when install.sh got it
STAGE=$ROOT/stages/animate
OUT=$STAGE/vendor/mesh2motion

# Pinned source. Change it deliberately, then re-run.
COMMIT=342da14956893dab0d2a4687588c2ce09f423e01
REPO=https://github.com/Mesh2Motion/mesh2motion-app
ARCHIVE_SHA256=06fa5c1b7c6607fe98b43160505e991e485cad9aa4ec33e6819a85c2da33e079  # the same files in our mirror, in one
MESHOPT=meshoptimizer==0.2.30a0

say() { printf '\n== %s\n' "$*"; }
# One transfer for all files: asked for one by one, GitHub starts refusing them (503).
checkout() {  # checkout <repository> <commit> <empty folder> <path in it>...
  local folder=$3
  git init --quiet "$folder"
  git -C "$folder" remote add origin "$1"
  git -C "$folder" config remote.origin.promisor true
  git -C "$folder" config remote.origin.partialclonefilter blob:none
  git -C "$folder" sparse-checkout init --no-cone
  git -C "$folder" sparse-checkout set "${@:4}"
  local try
  for try in 1 2 3 4; do
    git -C "$folder" fetch --quiet --depth 1 --filter=blob:none origin "$2" \
      && git -C "$folder" -c advice.detachedHead=false checkout --quiet FETCH_HEAD && return 0
    [ "$try" = 4 ] || sleep $((try * 10))
  done
  return 1
}

if [ "$(cat "$OUT/commit.txt" 2>/dev/null)" != "$COMMIT" ] || [ ! -f "$OUT/fetched" ]; then
  say "Clips (about 41 MB) and their videos"
  WORK=$(mktemp -d)
  trap 'rm -rf "$WORK"' EXIT
  rm -f "$OUT/fetched"
  mkdir -p "$OUT"
  if from=$(uv run --no-project --python 3.12 python "$ROOT/scripts/fetch.py" --url "mesh2motion/mesh2motion-${COMMIT:0:12}.tar") \
    && curl -fsSL --retry 3 -o "$WORK/clips.tar" "$from" && echo "$ARCHIVE_SHA256  $WORK/clips.tar" | sha256sum --check --quiet; then
    tar xf "$WORK/clips.tar" -C "$OUT"
  else
    echo "our mirror could not be used; fetching the clips from their own page" >&2
    checkout "$REPO" "$COMMIT" "$WORK/repo" /LICENSE-CC0.MD /static/assets/manifest.json \
      '/static/assets/*/animations/*.glb' '/static/animpreviews/*/dark_*.mp4'
    cp "$WORK/repo/static/assets/manifest.json" "$OUT/manifest.json"
    cp "$WORK/repo/LICENSE-CC0.MD" "$OUT/LICENSE-CC0.md"
    uv run --no-project --python 3.12 python -I - "$OUT/manifest.json" <<'PY' > "$OUT/files.txt"
import json, sys
rigs = json.load(open(sys.argv[1]))["rigs"]
for skeleton in ("human", "fox", "horse", "bird", "dragon", "kaiju", "shark", "snake", "spider"):
    for clip in rigs[skeleton]["animations"]:
        # People's files go straight in, as before; an animal's under its skeleton's name.
        print(skeleton, clip["file"], "." if skeleton == "human" else skeleton, clip["name"], sep="\t")
PY
    while IFS=$'\t' read -r skeleton file under name; do
      mkdir -p "$OUT/glb/$under" "$OUT/videos/$under"
      cp "$WORK/repo/static/assets/$file" "$OUT/glb/$under/"
      cp "$WORK/repo/static/animpreviews/$skeleton/dark_$name.mp4" "$OUT/videos/$under/$(basename "$file" .glb).mp4" || echo "no video for $skeleton $name"
    done < "$OUT/files.txt"
  fi
  echo "$COMMIT" > "$OUT/commit.txt"
  touch "$OUT/fetched"
fi
for f in "$OUT"/glb/*.glb; do
  [ "$(head -c 4 "$f")" = "glTF" ] || { echo "not a GLB file: $f" >&2; exit 1; }
done

say "Unpacking"
uv run --no-project --python 3.12 --with "$MESHOPT" --with numpy python -I "$STAGE/library.py" "$OUT/glb" "$OUT/clips"
for animal in fox horse bird dragon kaiju shark snake spider; do
  uv run --no-project --python 3.12 --with "$MESHOPT" --with numpy python -I "$STAGE/library.py" "$OUT/glb/$animal" "$OUT/clips/$animal" --animal
done
echo "The clip library is ready: $(find "$OUT/clips" -name '*.npz' | wc -l) clips in $OUT"
"$ROOT/scripts/setup-done.sh" "$0" "$@"
