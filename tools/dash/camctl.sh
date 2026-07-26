#!/usr/bin/env bash
# camctl.sh — run the live spectator cam for as long as this process lives.
#
# This is the ONLY thing that touches docker on behalf of the dashboard, and it
# takes no arguments from anyone: every value below is fixed or comes from the
# environment of the systemd unit (tools/dash/emil-cam.service). The dashboard
# can start and stop that unit; it cannot influence what this script does.
#
# Lifecycle:
#   * brings up a ViaProxy container (mineflayer speaks 1.21.4, the server is
#     26.2) on 127.0.0.1:$PROXY_PORT — loopback-bound, like everything else
#   * runs tools/speccam/livecam.js in the foreground, which writes a rolling
#     frame.jpg into $CAM_DIR
#   * on exit — including systemd's RuntimeMaxSec timeout — tears the proxy
#     back down, so an idle camera cannot be left burning CPU
set -uo pipefail
cd "$(dirname "$0")/.."   # tools/
ROOT="$(cd .. && pwd)"

# systemd hands a user unit a minimal PATH (/usr/bin:/bin), and node lives in
# ~/.local/bin on this box — same place cloudflared does. Without this the unit
# dies with "exec: node: not found".
export PATH="$HOME/.local/bin:$PATH"
NODE="${NODE_BIN:-$(command -v node || true)}"
if [[ -z "$NODE" ]]; then
  echo "[cam] no node on PATH ($PATH) — set NODE_BIN in emil-cam.service" >&2
  exit 127
fi

CAM_DIR="${CAM_DIR:-${XDG_RUNTIME_DIR:-/tmp}/emil-cam}"
PROXY_PORT="${PROXY_PORT:-25570}"
PROXY_NAME="${PROXY_NAME:-viaproxy-live}"
TARGET_PORT="${TARGET_PORT:-25565}"
TARGET_VERSION="${TARGET_VERSION:-26.2}"
export CAM_DIR PROXY_PORT
export RCON_CONTAINER="${RCON_CONTAINER:-minecraft}"
export TARGET="${TARGET:-Emil}"
export FPS="${FPS:-1}"

mkdir -p "$CAM_DIR"
echo '{"state":"starting"}' > "$CAM_DIR/status.json"

cleanup() {
  echo "[cam] stopping"
  docker rm -f "$PROXY_NAME" >/dev/null 2>&1 || true
  rm -f "$CAM_DIR/frame.jpg"
  echo '{"state":"stopped"}' > "$CAM_DIR/status.json"
}
trap cleanup EXIT TERM INT

# The proxy: reuse it if it is already up (a previous run, or speccam.js), else
# start it. --network host so it can reach the server on loopback; it binds
# 127.0.0.1 only, so it is not reachable from the LAN.
if ! docker ps --format '{{.Names}}' | grep -qx "$PROXY_NAME"; then
  docker rm -f "$PROXY_NAME" >/dev/null 2>&1 || true
  echo "[cam] starting $PROXY_NAME on 127.0.0.1:$PROXY_PORT -> :$TARGET_PORT ($TARGET_VERSION)"
  docker run -d --name "$PROXY_NAME" --network host \
    -v "$ROOT/tools/speccam/viaproxy":/app -w /app \
    eclipse-temurin:21-jre java -jar ViaProxy.jar cli \
    --bind-address "127.0.0.1:$PROXY_PORT" \
    --target-address "127.0.0.1:$TARGET_PORT" \
    --target-version "$TARGET_VERSION" --auth-method NONE >/dev/null
  # ViaProxy needs a moment before it accepts connections.
  for _ in $(seq 1 30); do
    timeout 1 bash -c "exec 3<>/dev/tcp/127.0.0.1/$PROXY_PORT" 2>/dev/null && break
    sleep 1
  done
fi

echo "[cam] filming $TARGET at ${FPS}fps -> $CAM_DIR"
# NOT `exec`: exec would replace this shell and the EXIT trap above would never
# run, leaking the ViaProxy JVM (~780 MB) forever after the camera stopped.
# Stay alive as the supervisor, forward the stop signal, and clean up on the
# way out. emil-cam.service also has an ExecStopPost as a second line of
# defence for the case where this process is SIGKILLed and never gets to.
"$NODE" "$ROOT/tools/speccam/livecam.js" &
NODE_PID=$!
trap 'kill -TERM "$NODE_PID" 2>/dev/null' TERM INT
wait "$NODE_PID"; rc=$?
if (( rc > 128 )); then
  # `wait` was interrupted by the signal we trapped, not by the child exiting.
  # Give livecam its shutdown (browser close, bot quit) and report success —
  # a requested stop is not a failure, and systemd would otherwise park the
  # unit in `failed` and show the camera as broken in the dashboard forever.
  for _ in $(seq 1 60); do kill -0 "$NODE_PID" 2>/dev/null || break; sleep 0.5; done
  rc=0
fi
exit "$rc"
