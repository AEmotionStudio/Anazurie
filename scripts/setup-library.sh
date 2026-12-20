#!/usr/bin/env bash
# Set up the clip library for the animate stage: ready-made motion for people
# from Mesh2Motion. Safe to re-run; files already present are skipped.
#
# What it fetches, and under which terms:
#   Mesh2Motion's clips, 250 for people, 37 MB    https://github.com/Mesh2Motion/mesh2motion-app
#   and a short video of each, 5 MB
#     The clips and videos: CC0 1.0, free for any use, also commercial. The app's code (MIT) is not used.
# Each clip is unpacked once (EXT_meshopt_compression) with the meshoptimizer
# package (MIT) in a throwaway environment, into the form the stage reads. The
# GLB files are kept beside them; about 45 MB in all.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/animate
OUT=$STAGE/vendor/mesh2motion

# Pinned source. Change it deliberately, then re-run.
COMMIT=342da14956893dab0d2a4687588c2ce09f423e01
RAW=https://raw.githubusercontent.com/Mesh2Motion/mesh2motion-app/$COMMIT
MESHOPT=meshoptimizer==0.2.30a0

say() { printf '\n== %s\n' "$*"; }
fetch() {  # fetch <path in the repository> <file>
  [ -s "$2" ] && return 0
  mkdir -p "$(dirname "$2")"
  curl -fsSL --retry 3 -o "$2.part" "$RAW/$(printf '%s' "$1" | sed 's/ /%20/g')"
  mv "$2.part" "$2"
}

say "List of clips and licence"
fetch static/assets/manifest.json "$OUT/manifest.json.new"
mv "$OUT/manifest.json.new" "$OUT/manifest.json"
fetch LICENSE-CC0.MD "$OUT/LICENSE-CC0.md"
echo "$COMMIT" > "$OUT/commit.txt"

say "Clips for people (about 37 MB) and their videos (about 5 MB)"
python3 -I - "$OUT/manifest.json" <<'PY' > "$OUT/files.txt"
import json, sys
for clip in json.load(open(sys.argv[1]))["rigs"]["human"]["animations"]:
    print(clip["file"], clip["name"], sep="\t")
PY
count=0
while IFS=$'\t' read -r file name; do
  fetch "static/assets/$file" "$OUT/glb/$(basename "$file")"
  fetch "static/animpreviews/human/dark_$name.mp4" "$OUT/videos/$(basename "$file" .glb).mp4" || echo "no video for $name"
  count=$((count + 1))
  [ $((count % 50)) -eq 0 ] && echo "$count clips"
done < "$OUT/files.txt"
for f in "$OUT"/glb/*.glb; do
  [ "$(head -c 4 "$f")" = "glTF" ] || { echo "not a GLB file: $f" >&2; exit 1; }
done

say "Unpacking"
uv run --no-project --python 3.12 --with "$MESHOPT" --with numpy python -I "$STAGE/library.py" "$OUT/glb" "$OUT/clips"
echo "The clip library is ready: $(ls "$OUT/clips" | wc -l) clips in $OUT"
