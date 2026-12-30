#!/usr/bin/env bash
# Install the local GGUF model for GigaAM Multilingual v2 ru+en ASR (issue #116).
#
#   scripts/install-gigaam-ml-model.sh
#   scripts/install-gigaam-ml-model.sh --check
#   scripts/install-gigaam-ml-model.sh --dir /path/to/dir --from /local/model.gguf  # offline
#
# Runtime never touches the network: `audio-transcribe` mmaps the local GGUF only.
set -euo pipefail

DIR="${AUDIO_TRANSCRIBE_GIGAAM_ML_DIR:-$HOME/.audio-transcribe/models/gigaam-multilingual-v2-ruen}"
FROM=""
CHECK_ONLY=0

REVISION="fef088b3ab4c5195f60d20fd4341e9a6bd616aac"
FILENAME="gigaam-multilingual-v2-ruen-e2e-rnnt-Q8_0.gguf"
URL="https://huggingface.co/egorsok/gigaam-multilingual-v2-ruen-e2e-rnnt-gguf/resolve/${REVISION}/${FILENAME}"
EXPECTED_SIZE=827548800
EXPECTED_SHA256="93b4e2af6c5c11222fcd2c57995c69536620676ea08df73f1d48275ab732d6a3"

usage() {
  sed -n '2,9p' "$0"
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) DIR="${2:?missing dir}"; shift 2 ;;
    --from) FROM="${2:?missing gguf path}"; shift 2 ;;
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

size_of() {
  if stat -f %z "$1" >/dev/null 2>&1; then
    stat -f %z "$1"
  else
    stat -c %s "$1"
  fi
}

verify_model() {
  local file="$1"
  [[ -f "$file" ]] || return 1
  [[ "$(size_of "$file")" == "$EXPECTED_SIZE" ]] || return 1
  [[ "$(sha256_of "$file")" == "$EXPECTED_SHA256" ]]
}

DEST="$DIR/$FILENAME"

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  verify_model "$DEST" || { echo "missing, wrong size or bad sha256: $DEST" >&2; exit 1; }
  echo "GigaAM Multilingual v2 ru+en model ok: $DEST"
  exit 0
fi

if verify_model "$DEST"; then
  echo "GigaAM Multilingual v2 ru+en model already installed and verified: $DEST"
  exit 0
fi

mkdir -p "$DIR"
WORK="$(mktemp -d "$DIR/.dl.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
SRC="$WORK/$FILENAME.part"

if [[ -n "$FROM" ]]; then
  [[ -f "$FROM" ]] || { echo "source model not found: $FROM" >&2; exit 1; }
  cp "$FROM" "$SRC"
else
  echo "Downloading $URL"
  curl -fL --retry 3 --retry-delay 2 -o "$SRC" "$URL"
fi

verify_model "$SRC" || { echo "sha256 or size mismatch for downloaded model" >&2; exit 1; }
chmod 644 "$SRC"
mv -f "$SRC" "$DEST"
"$0" --dir "$DIR" --check
