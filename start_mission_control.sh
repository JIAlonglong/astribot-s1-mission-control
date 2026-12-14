#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
set +u
source /home/astribot/core-wam/activate.sh
set -u
unset ROS_HOSTNAME
export ROS_MASTER_URI="${ROS_MASTER_URI:-http://192.168.0.10:11311}"
DETECTED_IP="$(ip route get 192.168.0.10 2>/dev/null | sed -n 's/.*src \([0-9.]*\).*/\1/p' | head -n1 || true)"
export ROS_IP="${ROS_IP:-${DETECTED_IP:-192.168.0.75}}"

if ! curl -s -m 2 http://127.0.0.1:8095/health >/dev/null 2>&1; then
  echo "[WARN] Inference server http://127.0.0.1:8095/health not reachable yet."
  echo "       Make sure SSH tunnel (port 8095) is running if using remote GPU."
fi

echo "[MissionControl] Starting on http://0.0.0.0:8099 (ROS_IP=${ROS_IP})"
exec python "$DIR/mission_control/app.py" --host 0.0.0.0 --port 8099 --server-url "${SERVER_URL:-http://127.0.0.1:8095}"
