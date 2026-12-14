#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
ROBOT_ENV_ACTIVATE="${ROBOT_ENV_ACTIVATE:-/home/astribot/core-wam/activate.sh}"

if [[ -n "$ROBOT_ENV_ACTIVATE" ]]; then
  if [[ -f "$ROBOT_ENV_ACTIVATE" ]]; then
    set +u
    # shellcheck disable=SC1090
    source "$ROBOT_ENV_ACTIVATE"
    set -u
  else
    echo "[WARN] ROBOT_ENV_ACTIVATE not found at $ROBOT_ENV_ACTIVATE; continuing with PYTHON_BIN=${PYTHON_BIN}."
  fi
fi

unset ROS_HOSTNAME
export ROS_MASTER_URI="${ROS_MASTER_URI:-http://192.168.0.10:11311}"
ROS_MASTER_NO_SCHEME="${ROS_MASTER_URI#*://}"
ROS_MASTER_HOSTPORT="${ROS_MASTER_NO_SCHEME%%/*}"
ROS_MASTER_HOSTPORT="${ROS_MASTER_HOSTPORT##*@}"
ROS_MASTER_HOST="${ROS_MASTER_HOSTPORT%%:*}"
ROS_MASTER_HOST="${ROS_MASTER_HOST:-192.168.0.10}"

DETECTED_IP="$(ip route get "$ROS_MASTER_HOST" 2>/dev/null | sed -n 's/.*src \([0-9.]*\).*/\1/p' | head -n1 || true)"
export ROS_IP="${ROS_IP:-${DETECTED_IP:-192.168.0.75}}"

SERVER_URL="${SERVER_URL:-http://127.0.0.1:8095}"
CONSOLE_HOST="${CONSOLE_HOST:-0.0.0.0}"
CONSOLE_PORT="${CONSOLE_PORT:-8099}"
HEALTH_URL="${SERVER_URL%/}/health"

if ! curl -s -m 2 "$HEALTH_URL" >/dev/null 2>&1; then
  echo "[WARN] Inference server ${HEALTH_URL} not reachable yet."
  echo "       Ensure the policy server or SSH tunnel for ${SERVER_URL} is running."
fi

echo "[MissionControl] Starting on http://${CONSOLE_HOST}:${CONSOLE_PORT} (ROS_IP=${ROS_IP}, SERVER_URL=${SERVER_URL})"
exec "$PYTHON_BIN" "$DIR/mission_control/app.py" --host "$CONSOLE_HOST" --port "$CONSOLE_PORT" --server-url "$SERVER_URL"
