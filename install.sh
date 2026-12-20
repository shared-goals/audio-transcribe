#!/bin/zsh
# Installer for audio-transcribe
# Usage: curl -fsSL https://raw.githubusercontent.com/shared-goals/audio-transcribe/main/install.sh | zsh
#
# Environment variables:
#   AUDIO_TRANSCRIBE_VERSION  Install a specific release (default: 0.24.3)
#   FORCE=1                   Force reinstall even if already installed
#   QUIET=1                   Suppress informational messages
#
# When piped via curl, re-exec from a temp file to avoid stdin interleaving.
if [[ ! -f "$0" || "$0" == "zsh" ]]; then
    _tmp=$(mktemp)
    cat > "$_tmp"
    exec zsh "$_tmp"
fi
[[ "$0" == /tmp/* ]] && trap 'rm -f "$0"' EXIT INT TERM
set -eo pipefail

REPO_URL="https://github.com/shared-goals/audio-transcribe.git"
QUIET="${QUIET:-}"

info()  { [[ -n "$QUIET" ]] && return; printf '\033[1;34m==>\033[0m %s\n' "$1" }
ok()    { [[ -n "$QUIET" ]] && return; printf '\033[1;32m✓\033[0m %s\n' "$1" }
warn()  { printf '\033[1;33m!\033[0m %s\n' "$1" }
error() { printf '\033[1;31m✗\033[0m %s\n' "$1" >&2 }

need_cmd() {
    if ! command -v "$1" &>/dev/null; then
        error "$1 is required but not found. $2"
        exit 1
    fi
}

need_cmd curl "Install with: brew install curl"
need_cmd git  "Install with: brew install git"

# --- 1. Homebrew ---
info "Checking Homebrew..."
if command -v brew &>/dev/null; then
    ok "Homebrew found"
else
    info "Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    # Source brew env for Apple Silicon
    if [[ -f /opt/homebrew/bin/brew ]]; then
        eval "$(/opt/homebrew/bin/brew shellenv)"
    fi
    ok "Homebrew installed"
fi

# --- 2. ffmpeg ---
info "Checking ffmpeg..."
if command -v ffmpeg &>/dev/null; then
    ok "ffmpeg found"
else
    info "Installing ffmpeg..."
    brew install ffmpeg
    ok "ffmpeg installed"
fi

info "Checking coherent FFmpeg 7 ML runtime..."
brew install ffmpeg@7 pkgconf
FFMPEG7_PREFIX="$(brew --prefix ffmpeg@7)"
ok "ffmpeg@7 and pkgconf found"

# --- 3. uv ---
info "Checking uv..."
if command -v uv &>/dev/null; then
    ok "uv found"
else
    info "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source "$HOME/.local/bin/env" 2>/dev/null || true
    ok "uv installed"
fi

# --- 4. Install audio-transcribe ---
FORCE="${FORCE:-}"
VERSION="${AUDIO_TRANSCRIBE_VERSION:-0.24.3}"
INSTALL_SPEC="audio-transcribe[ml] @ git+${REPO_URL}@v${VERSION}"

_should_install=1
if [[ -z "$FORCE" ]] && command -v audio-transcribe &>/dev/null; then
    _installed=$(audio-transcribe --version 2>/dev/null || echo "")
    if [[ -n "$VERSION" && "$_installed" == *"$VERSION"* ]]; then
        ok "audio-transcribe $VERSION already installed"
        _should_install=0
    fi
fi

if (( _should_install )); then
    info "Installing audio-transcribe${VERSION:+ v$VERSION}..."
    env \
        UV_NO_BINARY_PACKAGE=av \
        PKG_CONFIG_PATH="$FFMPEG7_PREFIX/lib/pkgconfig" \
        CPPFLAGS="-I$FFMPEG7_PREFIX/include" \
        LDFLAGS="-L$FFMPEG7_PREFIX/lib" \
        uv tool install --python 3.12 --force "$INSTALL_SPEC"
    TOOL_ROOT="$(uv tool dir)/audio-transcribe"
    "$TOOL_ROOT/bin/python" -m audio_transcribe.macos_ffmpeg "$FFMPEG7_PREFIX"
    ok "audio-transcribe installed"
fi

# --- 5. PATH setup ---
ZSHRC="${ZDOTDIR:-$HOME}/.zshrc"
PATH_LINE='export PATH="$HOME/.local/bin:$PATH"'

info "Checking PATH..."
if [[ ":$PATH:" == *":$HOME/.local/bin:"* ]]; then
    ok "\$HOME/.local/bin already in PATH"
elif grep -qF "$PATH_LINE" "$ZSHRC" 2>/dev/null; then
    ok "PATH entry already in $ZSHRC (will apply on next shell)"
    export PATH="$HOME/.local/bin:$PATH"
else
    info "Adding ~/.local/bin to PATH in $ZSHRC..."
    echo "$PATH_LINE" >> "$ZSHRC"
    export PATH="$HOME/.local/bin:$PATH"
    ok "PATH updated"
fi

# --- 6. HF_TOKEN wizard ---
info "Checking HF_TOKEN..."
if [[ -n "${HF_TOKEN:-}" ]] || grep -q '^export HF_TOKEN=' "$ZSHRC" 2>/dev/null; then
    ok "HF_TOKEN already configured"
else
    echo ""
    warn "HuggingFace token is required for speaker diarization."
    echo "  You need to:"
    echo "  1. Create a token at https://huggingface.co/settings/tokens"
    echo "  2. Accept licenses for the pyannote models"
    echo ""
    info "Opening browser tabs for token creation and license acceptance..."
    open "https://huggingface.co/settings/tokens" 2>/dev/null || true
    sleep 1
    open "https://huggingface.co/pyannote/speaker-diarization-3.1" 2>/dev/null || true
    open "https://huggingface.co/pyannote/segmentation-3.0" 2>/dev/null || true
    open "https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM" 2>/dev/null || true
    echo ""

    while true; do
        printf "Paste your HuggingFace token (or 'skip' to set up later): "
        read -r hf_token

        if [[ "$hf_token" == "skip" ]]; then
            warn "Skipping HF_TOKEN setup. Diarization will not work until configured."
            warn "Add 'export HF_TOKEN=\"hf_...\"' to $ZSHRC when ready."
            break
        fi

        # Validate token
        status=$(curl -sS -o /dev/null -w '%{http_code}' \
            -H "Authorization: Bearer $hf_token" \
            "https://huggingface.co/api/whoami")

        if [[ "$status" == "200" ]]; then
            echo "export HF_TOKEN=\"$hf_token\"" >> "$ZSHRC"
            export HF_TOKEN="$hf_token"
            ok "HF_TOKEN saved to $ZSHRC"
            break
        else
            error "Token validation failed (HTTP $status). Please try again."
        fi
    done
fi

# --- 7. Verify ---
echo ""
info "Verifying installation..."
if audio-transcribe --help &>/dev/null; then
    ok "audio-transcribe is ready!"

    # Check for shadowed binary
    _actual=$(command -v audio-transcribe 2>/dev/null || echo "")
    _expected="$HOME/.local/bin/audio-transcribe"
    if [[ -n "$_actual" && "$_actual" != "$_expected" ]]; then
        warn "audio-transcribe resolves to $_actual (expected $_expected)"
        warn "Another installation may shadow the one just installed."
    fi

    echo ""
    echo "  Usage:  audio-transcribe process recording.m4a -o meetings/"
    echo "  Help:   audio-transcribe --help"
    echo ""
    echo "  Restart your terminal or run: source $ZSHRC"
    echo ""
else
    error "Installation verification failed. Restart your terminal and try: audio-transcribe --help"
    exit 1
fi
