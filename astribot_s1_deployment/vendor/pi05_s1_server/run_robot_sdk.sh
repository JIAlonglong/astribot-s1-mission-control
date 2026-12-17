#!/usr/bin/env bash
set -eo pipefail
HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
ROLLOUT_ARGS=("$@")
set --
source /opt/ros/noetic/setup.bash
SDK_ROOT="${PI05_SDK_ROOT:-/home/baifuhuang/ref/astribot_sdk_ros1}"
[[ -f "$SDK_ROOT/env.sh" ]] || { echo "SDK not found: $SDK_ROOT" >&2; exit 1; }
source "$SDK_ROOT/env.sh"
export PYTHONPATH="$SDK_ROOT:$HERE${PYTHONPATH:+:$PYTHONPATH}"
export ROBOT_TYPE=S1
exec "${ROS_PYTHON:-/usr/bin/python3}" "$HERE/robot_rollout.py" "${ROLLOUT_ARGS[@]}"
