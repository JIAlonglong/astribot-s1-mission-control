#!/usr/bin/env bash
set -euo pipefail
# Direct SSH port forward from robot host -> cloud VQ-VLA server
# Maps cloud VQ-VLA server to http://127.0.0.1:${LOCAL_PORT} on this host.
LOCAL_PORT="${LOCAL_PORT:-18080}"
REMOTE_PORT="${REMOTE_PORT:-18080}"
VQVLA_CLOUD_HOST="${VQVLA_CLOUD_HOST:-36.103.197.36}"
VQVLA_CLOUD_USER="${VQVLA_CLOUD_USER:-root}"
VQVLA_SSH_PORT="${VQVLA_SSH_PORT:-1}"
VQVLA_SSH_KEY="${VQVLA_SSH_KEY:-$HOME/.ssh/vqvla_tunnel_ed25519}"
echo "Opening SSH tunnel 127.0.0.1:${LOCAL_PORT} -> ${VQVLA_CLOUD_HOST}:${REMOTE_PORT} (via port ${VQVLA_SSH_PORT})..."
exec ssh -p "${VQVLA_SSH_PORT}" -i "${VQVLA_SSH_KEY}" -o IdentitiesOnly=yes -N -L "${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes "${VQVLA_CLOUD_USER}@${VQVLA_CLOUD_HOST}"
