#!/usr/bin/env bash
# Runs the Alpenglow race server on this Mac as a login agent: it starts when you log in, restarts if it stops, and
# keeps the Mac from idle-sleeping while it runs. It listens on 127.0.0.1 for `tailscale serve` to put HTTPS in front
# (docs/MULTIPLAYER.md, "Hosting on a Mac").
#
#   server/macos/install.sh              install or update, and start
#   server/macos/install.sh uninstall    stop and remove
set -euo pipefail
LABEL=com.alpenglow.server
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
LOGS="$HOME/Library/Logs/Alpenglow"
DOMAIN="gui/$(id -u)"

if [ "${1:-}" = uninstall ]; then
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"
  echo "Alpenglow server removed."
  exit 0
fi

NODE="$(command -v node)" || { echo "Node.js not found: install Node 22 or later (brew install node)."; exit 1; }
[ -f "$REPO/Alpenglow.html" ] || { echo "Alpenglow.html not found in $REPO: run npm run build first."; exit 1; }
xml_escape() { local s="$1"; s="${s//&/&amp;}"; s="${s//</&lt;}"; s="${s//>/&gt;}"; printf '%s' "$s"; }
NODE_XML="$(xml_escape "$NODE")"
REPO_XML="$(xml_escape "$REPO")"
LOGS_XML="$(xml_escape "$LOGS")"

mkdir -p "$LOGS" "$(dirname "$PLIST")"
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array>
    <string>/usr/bin/caffeinate</string><string>-i</string>
    <string>$NODE_XML</string><string>$REPO_XML/server/main.mjs</string><string>--tailscale</string>
  </array>
  <key>WorkingDirectory</key><string>$REPO_XML</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>$LOGS_XML/server.log</string>
  <key>StandardErrorPath</key><string>$LOGS_XML/server.log</string>
</dict></plist>
EOF
launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "Alpenglow server running on http://127.0.0.1:8642 (log: $LOGS/server.log)."
echo "Now give it HTTPS on your tailnet:  tailscale serve --bg 8642"
