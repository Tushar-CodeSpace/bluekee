#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 4 ]; then
    echo "Usage: $0 <version> <arch: amd64|arm64> <binary-path> <output-dir>" >&2
    exit 1
fi

RAW_VERSION="$1"
VERSION="${RAW_VERSION#v}"
ARCH="$2"
BINARY_PATH="$3"
OUT_DIR="$4"

if [ ! -f "$BINARY_PATH" ]; then
    echo "Error: binary not found at $BINARY_PATH" >&2
    exit 1
fi

PKG_NAME="bluekee"
DEB_FILE="${OUT_DIR}/${PKG_NAME}_${VERSION}_${ARCH}.deb"
STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT

mkdir -p \
    "$OUT_DIR" \
    "$STAGE_DIR/DEBIAN" \
    "$STAGE_DIR/usr/bin" \
    "$STAGE_DIR/lib/systemd/system" \
    "$STAGE_DIR/usr/share/doc/${PKG_NAME}"

install -m 0755 "$BINARY_PATH" "$STAGE_DIR/usr/bin/${PKG_NAME}"
install -m 0644 packaging/systemd/bluekee.service "$STAGE_DIR/lib/systemd/system/bluekee.service"
install -m 0644 README.md "$STAGE_DIR/usr/share/doc/${PKG_NAME}/README.md"
install -m 0644 LICENSE "$STAGE_DIR/usr/share/doc/${PKG_NAME}/copyright"

INSTALLED_SIZE_KB="$(du -sk "$STAGE_DIR/usr" "$STAGE_DIR/lib" | awk '{sum += $1} END {print sum}')"

cat > "$STAGE_DIR/DEBIAN/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_SIZE_KB}
Depends: libc6
Maintainer: Tushar Kanti Acharyya <tushar.codespace@gmail.com>
Homepage: https://github.com/Tushar-CodeSpace/bluekee
Description: Pure-Rust, CPU-first local LLM runtime and Ollama replacement
 Single-binary local LLM runtime powered by Candle with zero C++/CMake
 dependencies, Ollama and OpenAI compatible HTTP APIs, live memory
 planning (bluekee doctor), MoE support, and layer-by-layer disk streaming.
EOF

find "$STAGE_DIR" -type d -exec chmod 0755 {} +

dpkg-deb --root-owner-group --build "$STAGE_DIR" "$DEB_FILE"
echo "Built Debian package: $DEB_FILE"
