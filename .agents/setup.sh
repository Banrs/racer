#!/usr/bin/env bash
set -euo pipefail

# Blender is linked into ~/.local/bin. The script does not modify shell startup files: the calling
# environment must already have ~/.local/bin on PATH.
export PATH="$HOME/.local/bin:$PATH"

# Install Blender 5.3.0 into ~/.local on Linux x86_64 (persists across VM restarts).
BLENDER_VERSION="5.3.0"
BLENDER_MINOR="5.3"
BLENDER_DIR="$HOME/.local/blender-${BLENDER_VERSION}"
if [ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ]; then
  mkdir -p "$HOME/.local/bin"
  if [ ! -x "$BLENDER_DIR/blender" ]; then
    TMP_TAR="$(mktemp /tmp/blender-${BLENDER_VERSION}-XXXXXX.tar.xz)"
    trap 'rm -f "$TMP_TAR"; rm -rf "${BLENDER_DIR}.tmp"' EXIT
    curl -fsSL \
      "https://download.blender.org/release/Blender${BLENDER_MINOR}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
      -o "$TMP_TAR"
    rm -rf "${BLENDER_DIR}.tmp"
    mkdir -p "${BLENDER_DIR}.tmp"
    tar -xJf "$TMP_TAR" -C "${BLENDER_DIR}.tmp" --strip-components=1
    rm -rf "$BLENDER_DIR"
    mv "${BLENDER_DIR}.tmp" "$BLENDER_DIR"
    rm -f "$TMP_TAR"
    trap - EXIT
  fi
  ln -sfn "$BLENDER_DIR/blender" "$HOME/.local/bin/blender"
fi

# Install Python dependencies for RB17 modeling, analysis, Rhino export, and Playwright checks.
python3 -m pip install --no-input --quiet \
  numpy \
  rhino3dm \
  pillow \
  scipy \
  matplotlib \
  playwright

# Ensure Playwright Chromium is available for headless Alpenglow.html checks.
python3 -m playwright install chromium
