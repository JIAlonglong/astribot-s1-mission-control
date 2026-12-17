#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$DIR/tunnel.pid"
LOG_FILE="$DIR/tunnel.log"
LOCAL_PORT="${LOCAL_PORT:-18080}"
REMOTE_PORT="${REMOTE_PORT:-18080}"
VQVLA_CLOUD_HOST="${VQVLA_CLOUD_HOST:-36.103.197.36}"
VQVLA_CLOUD_USER="${VQVLA_CLOUD_USER:-root}"
VQVLA_SSH_PORT="${VQVLA_SSH_PORT:-1}"
VQVLA_SSH_KEY="${VQVLA_SSH_KEY:-$HOME/.ssh/vqvla_tunnel_ed25519}"
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Direct tunnel already running (PID $(cat "$PID_FILE"))"
  exit 0
fi
nohup ssh -p "${VQVLA_SSH_PORT}" -i "${VQVLA_SSH_KEY}" -o IdentitiesOnly=yes -N -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes "${VQVLA_CLOUD_USER}@${VQVLA_CLOUD_HOST}" > "$LOG_FILE" 2>&1 < /dev/null &
echo $! > "$PID_FILE"
sleep 1
if kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Started direct tunnel PID $(cat "$PID_FILE"): http://127.0.0.1:${LOCAL_PORT} -> ${VQVLA_CLOUD_HOST}:${REMOTE_PORT}"
else
  echo 'Tunnel failed to start:'
  cat "$LOG_FILE"
  exit 1
fi
