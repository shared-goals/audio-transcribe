#!/usr/bin/env bash
# Install the Rust audio-transcribe CLI from a GitHub release tarball or a local file.
#
# Usage:
#   scripts/install-rust.sh                        # latest GitHub release
#   scripts/install-rust.sh --version 0.21.0
#   scripts/install-rust.sh --from audio-transcribe-0.21.0-aarch64-apple-darwin.tar.gz
#   scripts/install-rust.sh --from rust/target/release/audio-transcribe --version 0.21.0
#
# Environment:
#   AUDIO_TRANSCRIBE_INSTALL_DIR   target directory (default ~/.local/bin)
#   AUDIO_TRANSCRIBE_VERSION       version when --version is omitted
#   AUDIO_TRANSCRIBE_RELEASE_BASE  release download base URL
set -euo pipefail

REPO_SLUG="${AUDIO_TRANSCRIBE_REPO:-shared-goals/audio-transcribe}"
RELEASE_BASE="${AUDIO_TRANSCRIBE_RELEASE_BASE:-https://github.com/${REPO_SLUG}/releases/download}"
VERSION="${AUDIO_TRANSCRIBE_VERSION:-}"
INSTALL_DIR="${AUDIO_TRANSCRIBE_INSTALL_DIR:-$HOME/.local/bin}"
FROM=""
FORCE=0

usage() {
  sed -n '2,12p' "$0"
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --from) FROM="$2"; shift 2 ;;
    --dir) INSTALL_DIR="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    -h|--help) usage ;;
    *) echo "unknown argument: $1" >&2; usage ;;
  esac
done

die() { echo "✗ $1" >&2; exit 1; }
info() { echo "==> $1"; }
ok() { echo "✓ $1"; }

if [[ -z "$VERSION" && -z "$FROM" ]]; then
  info "Resolving the latest release of ${REPO_SLUG}"
  VERSION="$(curl -fsSL "https://api.github.com/repos/${REPO_SLUG}/releases/latest" \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"v\([^"]*\)".*/\1/p' | head -1)"
  [[ -n "$VERSION" ]] || die "could not resolve the latest release version"
fi

case "$(uname -m)" in
  arm64|aarch64) ARCH="aarch64" ;;
  x86_64) ARCH="x86_64" ;;
  *) die "unsupported architecture: $(uname -m)" ;;
esac

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

if [[ -n "$FROM" ]]; then
  [[ -e "$FROM" ]] || die "file not found: $FROM"
  if [[ "$FROM" == *.tar.gz || "$FROM" == *.tgz ]]; then
    mkdir -p "$WORK/extract"
    tar -xzf "$FROM" -C "$WORK/extract"
    CANDIDATE="$(find "$WORK/extract" -type f -name audio-transcribe | head -1)"
    [[ -n "$CANDIDATE" ]] || die "no audio-transcribe binary in $FROM"
  else
    CANDIDATE="$FROM"
  fi
else
  ARCHIVE="audio-transcribe-${VERSION}-${ARCH}-apple-darwin.tar.gz"
  info "Downloading v${VERSION} (${ARCH})"
  curl -fsSL -o "$WORK/$ARCHIVE" "${RELEASE_BASE}/v${VERSION}/$ARCHIVE" \
    || die "download failed: ${RELEASE_BASE}/v${VERSION}/$ARCHIVE"
  curl -fsSL -o "$WORK/$ARCHIVE.sha256" "${RELEASE_BASE}/v${VERSION}/$ARCHIVE.sha256" \
    || die "checksum download failed"
  (cd "$WORK" && shasum -a 256 -c "$ARCHIVE.sha256") || die "checksum mismatch"
  mkdir -p "$WORK/extract"
  tar -xzf "$WORK/$ARCHIVE" -C "$WORK/extract"
  CANDIDATE="$WORK/extract/audio-transcribe"
  [[ -f "$CANDIDATE" ]] || die "no audio-transcribe binary in release archive"
fi

chmod +x "$CANDIDATE"
ACTUAL="$("$CANDIDATE" --version 2>/dev/null | awk '{print $2}')"
[[ -n "$ACTUAL" ]] || die "cannot read binary version from $CANDIDATE"
if [[ -n "$VERSION" && "$ACTUAL" != "$VERSION" ]]; then
  die "binary version ${ACTUAL} does not match requested ${VERSION}"
fi
VERSION="$ACTUAL"

TARGET="$INSTALL_DIR/audio-transcribe"
mkdir -p "$INSTALL_DIR"
if [[ -x "$TARGET" && "$FORCE" -eq 0 ]] \
  && [[ "$("$TARGET" --version 2>/dev/null | awk '{print $2}')" == "$VERSION" ]]; then
  ok "audio-transcribe ${VERSION} is already installed at ${TARGET}"
  exit 0
fi

STAGED="$INSTALL_DIR/.audio-transcribe.$$"
cp "$CANDIDATE" "$STAGED"
chmod +x "$STAGED"
if command -v codesign >/dev/null 2>&1; then
  codesign --force --sign - "$STAGED" >/dev/null || die "codesign failed"
fi
mv -f "$STAGED" "$TARGET"
xattr -dr com.apple.quarantine "$TARGET" 2>/dev/null || true
"$TARGET" --version >/dev/null || die "installed binary does not run"
ok "installed audio-transcribe ${VERSION} at ${TARGET}"
