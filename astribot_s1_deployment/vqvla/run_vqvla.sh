#!/usr/bin/env bash
set -euo pipefail
# Unified entrypoint for VQ-VLA cloud inference, S1 SDK control, RFT data collection,
# VLM/human success judging, action replay, and read-only VR teleop recording.
#
# Common commands:
#   bash run_vqvla.sh health
#   bash run_vqvla.sh smoke
#   bash run_vqvla.sh check
#   bash run_vqvla.sh reset-pose
#   bash run_vqvla.sh dry-run --prompt "put the purple mug in round woven basket"
#   bash run_vqvla.sh execute --prompt "put the purple mug in round woven basket"
#   bash run_vqvla.sh label 0 --success true --notes "放入编织篮"
#   bash run_vqvla.sh replay 0 --dry-run
#   bash run_vqvla.sh replay 0 --execute --speed 1.0
#   bash run_vqvla.sh reload <cloud_adapter_path>
#   bash run_vqvla.sh record-teleop --prompt "put the purple mug in round woven basket"

DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CMD="${1:-health}"
shift || true

export PYTHONUNBUFFERED=1

if [[ "$CMD" == "health" || "$CMD" == "smoke" || "$CMD" == "reset" || "$CMD" == "reset-server" || "$CMD" == "reload" || "$CMD" == "judge" || "$CMD" == "label" ]]; then
  exec /usr/bin/python3 "$DIR/vqvla_client.py" "$CMD" "$@"
fi

# ROS1 Noetic + Astribot S1 SDK environment (verified on 192.168.0.20)
unset ROS_HOSTNAME
export ROBOT_TYPE=S1
export ROS_MASTER_URI="${ROS_MASTER_URI:-http://192.168.0.10:11311}"
export ROS_IP="${ROS_IP:-192.168.0.20}"

set +u
source /opt/ros/noetic/setup.bash
sdk_root="${PI05_SDK_ROOT:-${ASTRIBOT_SDK_ROOT:-}}"
if [[ -n "$sdk_root" && -f "$sdk_root/env.sh" ]]; then
  source "$sdk_root/env.sh"
elif [[ -f /home/baifuhuang/ref/astribot_sdk_ros1/env.sh ]]; then
  source /home/baifuhuang/ref/astribot_sdk_ros1/env.sh
elif [[ -f /home/baifuhuang/jialong/ref/astribot_sdk_ros1/env.sh ]]; then
  source /home/baifuhuang/jialong/ref/astribot_sdk_ros1/env.sh
elif [[ -f /home/baifuhuang/bys_projects/astribot_sdk/env.sh ]]; then
  source /home/baifuhuang/bys_projects/astribot_sdk/env.sh
fi
set -u

exec /usr/bin/python3 "$DIR/vqvla_client.py" "$CMD" "$@"
