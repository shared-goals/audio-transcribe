#!/usr/bin/env bash
# Install the local ONNX models for sherpa-onnx diarization (issue #113).
#
#   scripts/install-sherpa-diar-models.sh
#   scripts/install-sherpa-diar-models.sh --check
#   scripts/install-sherpa-diar-models.sh --dir /path/to/models \
#       --seg-archive /path/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 \
#       --wespeaker /path/wespeaker_en_voxceleb_resnet34_LM.onnx   # offline
#
# Runtime never touches the network: `audio-transcribe` only reads the installed files.
set -euo pipefail

DIR="${AUDIO_TRANSCRIBE_SHERPA_MODEL_DIR:-$HOME/.audio-transcribe/models/sherpa-diar}"
CHECK_ONLY=0
SEG_ARCHIVE=""
WESPEAKER_SRC=""

SEG_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
SEG_TAR_SHA256="24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488"
SEG_MODEL_SHA256="220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079"
WESPEAKER_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"
WESPEAKER_SHA256="ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"

usage() {
  sed -n '2,12p' "$0"
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) DIR="${2:?missing dir}"; shift 2 ;;
    --seg-archive) SEG_ARCHIVE="${2:?missing archive}"; shift 2 ;;
    --wespeaker) WESPEAKER_SRC="${2:?missing onnx}"; shift 2 ;;
    --check) CHECK_ONLY=1; shift ;;
    -h|--help) usage ;;
    *) echo "unknown argument: $1" >&2; usage ;;
  esac
done

sha256_of() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

verify_sha() {
  local file="$1" expected="$2"
  [[ -f "$file" ]] || return 1
  [[ "$(sha256_of "$file")" == "$expected" ]]
}

SEG_DEST="$DIR/segmentation-3.0.onnx"
WESPEAKER_DEST="$DIR/wespeaker_resnet34_LM.onnx"

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  verify_sha "$SEG_DEST" "$SEG_MODEL_SHA256" || { echo "missing or bad sha256: $SEG_DEST" >&2; exit 1; }
  verify_sha "$WESPEAKER_DEST" "$WESPEAKER_SHA256" || { echo "missing or bad sha256: $WESPEAKER_DEST" >&2; exit 1; }
  echo "sherpa diarization models ok in $DIR"
  exit 0
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$DIR"

if ! verify_sha "$SEG_DEST" "$SEG_MODEL_SHA256"; then
  ARCHIVE="$SEG_ARCHIVE"
  if [[ -z "$ARCHIVE" ]]; then
    ARCHIVE="$WORK/seg.tar.bz2"
    echo "Downloading $SEG_URL"
    curl -fsSL --retry 3 -o "$ARCHIVE" "$SEG_URL"
  fi
  [[ -f "$ARCHIVE" ]] || { echo "segmentation archive not found: $ARCHIVE" >&2; exit 1; }
  verify_sha "$ARCHIVE" "$SEG_TAR_SHA256" || { echo "sha256 mismatch for $ARCHIVE" >&2; exit 1; }
  tar -xjf "$ARCHIVE" -C "$WORK" sherpa-onnx-pyannote-segmentation-3-0/model.onnx
  verify_sha "$WORK/sherpa-onnx-pyannote-segmentation-3-0/model.onnx" "$SEG_MODEL_SHA256" \
    || { echo "extracted model.onnx sha256 mismatch" >&2; exit 1; }
  cp "$WORK/sherpa-onnx-pyannote-segmentation-3-0/model.onnx" "$SEG_DEST.new"
  mv -f "$SEG_DEST.new" "$SEG_DEST"
fi

if ! verify_sha "$WESPEAKER_DEST" "$WESPEAKER_SHA256"; then
  SRC="$WESPEAKER_SRC"
  if [[ -z "$SRC" ]]; then
    SRC="$WORK/wespeaker.onnx"
    echo "Downloading $WESPEAKER_URL"
    curl -fsSL --retry 3 -o "$SRC" "$WESPEAKER_URL"
  fi
  verify_sha "$SRC" "$WESPEAKER_SHA256" || { echo "sha256 mismatch for $SRC" >&2; exit 1; }
  cp "$SRC" "$WESPEAKER_DEST.new"
  mv -f "$WESPEAKER_DEST.new" "$WESPEAKER_DEST"
fi

chmod 644 "$SEG_DEST" "$WESPEAKER_DEST"
"$0" --dir "$DIR" --check
