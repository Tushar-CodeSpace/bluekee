#!/usr/bin/env bash
set -euo pipefail

APT_BASE_URL="${BLUEKEE_APT_URL:-https://tushar-codespace.github.io/bluekee}"
KEYRING_PATH="/etc/apt/keyrings/bluekee.gpg"
LIST_PATH="/etc/apt/sources.list.d/bluekee.list"

if [ "$(id -u)" -ne 0 ]; then
  echo "Please run as root (e.g. curl -fsSL ${APT_BASE_URL}/install-apt.sh | sudo bash)" >&2
  exit 1
fi

command -v curl >/dev/null 2>&1 || { echo "curl is required" >&2; exit 1; }
command -v apt-get >/dev/null 2>&1 || { echo "apt-get is required (Debian/Ubuntu)" >&2; exit 1; }

echo "[bluekee-apt] Installing repository signing key to ${KEYRING_PATH}..."
mkdir -p /etc/apt/keyrings /etc/apt/sources.list.d
curl -fsSL "${APT_BASE_URL}/bluekee-archive-keyring.gpg" -o "$KEYRING_PATH"
chmod 0644 "$KEYRING_PATH"

echo "[bluekee-apt] Configuring ${LIST_PATH}..."
echo "deb [signed-by=${KEYRING_PATH}] ${APT_BASE_URL} stable main" > "$LIST_PATH"

echo "[bluekee-apt] Updating apt cache and installing bluekee..."
apt-get update
apt-get install -y bluekee

echo ""
echo "[bluekee-apt] Installed successfully!"
echo "  Binary : /usr/bin/bluekee"
echo "  Service: /lib/systemd/system/bluekee.service"
echo "  CLI    : bluekee doctor  |  bluekee run qwen2.5:0.5b  |  bluekee serve"
echo "  Upgrade: sudo apt update && sudo apt upgrade"
