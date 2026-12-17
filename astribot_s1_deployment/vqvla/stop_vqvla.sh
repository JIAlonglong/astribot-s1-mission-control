#!/usr/bin/env bash
set -euo pipefail
# Safe stop helper for jialong_vqvla sessions.
# Usage:
#   bash stop_vqvla.sh             # request graceful stop + wait + clean lingering client
#   bash stop_vqvla.sh --sdk-stop  # also send explicit SDK stop_robot()
#   bash stop_vqvla.sh --reset     # stop then smoothly return to init pose
#   bash stop_vqvla.sh --home      # stop then move to SDK home pose

DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STOP_FILE="$DIR/.stop_requested"
DO_SDK_STOP=0
DO_RESET=0
DO_HOME=0
TAKE_CONTROL=()

for arg in "$@"; do
  case "$arg" in
    --sdk-stop) DO_SDK_STOP=1 ;;
    --reset) DO_RESET=1 ;;
    --home) DO_HOME=1 ;;
    --take-control) TAKE_CONTROL=(--take-control) ;;
    -h|--help)
      echo "Usage: bash stop_vqvla.sh [--sdk-stop] [--reset] [--home] [--take-control]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

touch "$STOP_FILE"
echo "已写入停止信号: $STOP_FILE"

# Wait up to 10s for running vqvla_client.py (execute/replay) to unwind cleanly.
for _ in $(seq 1 50); do
  if ! pgrep -f "$DIR/vqvla_client.py" >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done

if pgrep -f "$DIR/vqvla_client.py" >/dev/null 2>&1; then
  echo "等待超时，发送 SIGTERM 清理残留 vqvla_client.py 进程..." >&2
  pkill -TERM -f "$DIR/vqvla_client.py" || true
  sleep 1.5
  pkill -KILL -f "$DIR/vqvla_client.py" || true
fi
echo "VQ-VLA 会话已停止。"

if (( DO_SDK_STOP )); then
  bash "$DIR/run_vqvla.sh" sdk-stop "${TAKE_CONTROL[@]}"
fi
if (( DO_RESET )); then
  bash "$DIR/run_vqvla.sh" reset-pose "${TAKE_CONTROL[@]}"
elif (( DO_HOME )); then
  bash "$DIR/run_vqvla.sh" home "${TAKE_CONTROL[@]}"
fi
