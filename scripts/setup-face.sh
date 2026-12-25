#!/usr/bin/env bash
# Set up the face stage: a small Python environment, the ICT-FaceKit Light face
# template, and MediaPipe's face models in ONNX. With the argument "parsing", face
# parsing as well. Safe to re-run; finished steps are skipped. Nothing here needs
# a graphics card.
#
#   scripts/setup-face.sh            the template and MediaPipe (about 10 MB kept)
#   scripts/setup-face.sh parsing    face parsing, SegFormer-B2 (111 MB)
#
# What it fetches, and under which terms:
#   ICT-FaceKit, the Light model's neutral face and 53 expressions (143 MB of OBJ
#     files, packed into 5 MB and then deleted)          MIT
#     https://github.com/ICT-VGL/ICT-FaceKit
#   MediaPipe Face Landmarker (478 points) and BlazeFace short-range, Google's
#     models in ONNX as converted by Yakhyokhuja Valikhujaev (5 MB)   Apache-2.0
#     https://github.com/yakhyo/mediapipe-face-mesh-onnx
#   Face parsing, SegFormer-B2 (111 MB)                    MIT
#     https://github.com/yakhyo/face-parsing
#     Trained on CelebAMask-HQ, whose own terms allow non-commercial research only.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/face
PY=$STAGE/.venv/bin/python
OUT=$STAGE/vendor

# Pinned sources. Change them deliberately, then re-run.
ICT_COMMIT=da5f95a607f5e6b37755b38d3385d7f2853732e5
ICT_REPO=https://github.com/ICT-VGL/ICT-FaceKit
MP_RELEASE=https://github.com/yakhyo/mediapipe-face-mesh-onnx/releases/download/weights
MP_LICENSE=https://raw.githubusercontent.com/yakhyo/mediapipe-face-mesh-onnx/main/LICENSE
PARSE_RELEASE=https://github.com/yakhyo/face-parsing/releases/download/weights
PARSE_LICENSE=https://raw.githubusercontent.com/yakhyo/face-parsing/main/LICENSE
DETECTOR_SHA256=2f2689b040becf555706d2cb978d2f0e3296ea82413734fba9a856c66c5f2b17
LANDMARKER_SHA256=111795f8703cdeb6d0c68a9f3cc966a0f23f8786bb00f4577a11f461fc4276ac
PARSER_SHA256=4df095146219eea64b344ac0fe1820dcaf8cc80a544d2b0e74ba09d3bd31af44
EXPRESSIONS="browDown_L browDown_R browInnerUp_L browInnerUp_R browOuterUp_L browOuterUp_R cheekPuff_L cheekPuff_R
cheekSquint_L cheekSquint_R eyeBlink_L eyeBlink_R eyeLookDown_L eyeLookDown_R eyeLookIn_L eyeLookIn_R eyeLookOut_L
eyeLookOut_R eyeLookUp_L eyeLookUp_R eyeSquint_L eyeSquint_R eyeWide_L eyeWide_R jawForward jawLeft jawOpen jawRight
mouthClose mouthDimple_L mouthDimple_R mouthFrown_L mouthFrown_R mouthFunnel mouthLeft mouthLowerDown_L mouthLowerDown_R
mouthPress_L mouthPress_R mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper
mouthSmile_L mouthSmile_R mouthStretch_L mouthStretch_R mouthUpperUp_L mouthUpperUp_R noseSneer_L noseSneer_R"

say() { printf '\n== %s\n' "$*"; }
fetch() {  # fetch <url> <file> [sha256]
  [ -s "$2" ] && return 0
  mkdir -p "$(dirname "$2")"
  curl -fsSL --retry 6 -o "$2.part" "$1"
  if [ -n "${3:-}" ]; then echo "$3  $2.part" | sha256sum --check --quiet; fi
  mv "$2.part" "$2"
}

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

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" -q -r "$ROOT/scripts/versions/face.txt"

if [ "${1:-}" = parsing ]; then
  say "Face parsing, SegFormer-B2 (111 MB)"
  fetch "$PARSE_RELEASE/segformer_b2.onnx" "$OUT/face-parsing/segformer_b2.onnx" "$PARSER_SHA256"
  fetch "$PARSE_LICENSE" "$OUT/face-parsing/LICENSE"
  "$ROOT/scripts/setup-done.sh" "$0" "$@"
  exit 0
fi

say "MediaPipe's face models in ONNX (5 MB)"
fetch "$MP_RELEASE/face_detection_short_range.onnx" "$OUT/mediapipe/face_detection_short_range.onnx" "$DETECTOR_SHA256"
fetch "$MP_RELEASE/face_landmarker_Nx3x256x256.onnx" "$OUT/mediapipe/face_landmarker_Nx3x256x256.onnx" "$LANDMARKER_SHA256"
fetch "$MP_LICENSE" "$OUT/mediapipe/LICENSE"

if [ ! -s "$OUT/ict/ict_light.npz" ]; then
  say "ICT-FaceKit Light: the face template (143 MB fetched, 5 MB kept)"
  WORK=$(mktemp -d)
  trap 'rm -rf "$WORK"' EXIT
  paths=(/LICENSE /FaceXModel/generic_neutral_mesh.obj /FaceXModel/vertex_indices.json)
  for name in $EXPRESSIONS; do paths+=("/FaceXModel/$name.obj"); done
  checkout "$ICT_REPO" "$ICT_COMMIT" "$WORK/repo" "${paths[@]}"
  mkdir -p "$OUT/ict"
  cp "$WORK/repo/LICENSE" "$OUT/ict/LICENSE"
  "$PY" -I "$STAGE/pack_ict.py" "$WORK/repo/FaceXModel" "$OUT/ict/ict_light.npz"
fi
"$ROOT/scripts/setup-done.sh" "$0" "$@"
