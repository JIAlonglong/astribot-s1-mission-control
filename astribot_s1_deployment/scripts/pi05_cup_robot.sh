#!/usr/bin/env bash
set -eo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "$script_dir/.." && pwd)"
robot_args=("$@")
set --
export ROBOT_TYPE="${ROBOT_TYPE:-S1}"
source /opt/ros/noetic/setup.bash
sdk_root="${PI05_SDK_ROOT:-${ASTRIBOT_SDK_ROOT:-/home/baifuhuang/ref/astribot_sdk_ros1}}"
source "$sdk_root/env.sh"
if [[ -n "${PI05_S1_SERVER_DIR:-}" ]]; then
  deployment_dir="$PI05_S1_SERVER_DIR"
elif [[ -d "$project_dir/vendor/pi05_s1_server" ]]; then
  deployment_dir="$project_dir/vendor/pi05_s1_server"
else
  deployment_dir=/home/baifuhuang/suheng/pi05_s1_server
fi
export PYTHONPATH="$script_dir:$sdk_root:$deployment_dir${PYTHONPATH:+:$PYTHONPATH}"
exec "${ROS_PYTHON:-/usr/bin/python3}" "$script_dir/pi05_cup_robot.py" "${robot_args[@]}"
