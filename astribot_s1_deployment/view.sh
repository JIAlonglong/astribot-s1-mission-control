#!/usr/bin/env bash
set -eo pipefail

mode="${1:-live}"
if [[ "$mode" == report || "$mode" == align ]]; then
  project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  shift
  if [[ "$mode" == align ]]; then
    exec /usr/bin/python3 "$project_dir/scripts/align_s1_rollout.py" "$@"
  fi
  exec /usr/bin/python3 "$project_dir/scripts/plot_pi05_rollout.py" "$@"
fi

source /opt/ros/noetic/setup.bash
source "${PI05_SDK_ROOT:-${ASTRIBOT_SDK_ROOT:-/home/baifuhuang/ref/astribot_sdk_ros1}}/env.sh"
export ROS_MASTER_URI="${ROS_MASTER_URI:-http://192.168.0.10:11311}"
export ROS_IP="${ROS_IP:-192.168.0.20}"
unset ROS_HOSTNAME

camera=/astribot_camera/head_rgbd/color_compress/compressed
arm="${2:-left}"
case "$mode" in
  live|ee)
    case "$arm" in
      left|right) ;;
      *) echo '手臂参数为 left 或 right。' >&2; exit 2 ;;
    esac
    arm_topic="/astribot_arm_$arm"
    ;;
esac

case "$mode" in
  live)
    rqt_image_view "$camera" &
    camera_pid=$!
    trap 'kill "$camera_pid" 2>/dev/null || true' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    rqt_plot --empty "$arm_topic/joint_space_states/position[3]" \
      "$arm_topic/joint_space_command_recv/position[3]"
    ;;
  ee)
    endpoint="$arm_topic/endpoint_current_states/pose/position"
    exec rqt_plot --empty "$endpoint/x" "$endpoint/y" "$endpoint/z"
    ;;
  record)
    output="${2:?用法 bash view.sh record /path/to/trial.bag [SECONDS]}"
    duration=()
    if [[ -n "${3:-}" ]]; then
      duration=(--duration="$3")
    fi
    topics=()
    for camera_name in head left_wrist right_wrist; do
      topics+=("/astribot_camera/${camera_name}_rgbd/color_compress/compressed")
    done
    for part in arm_left arm_right gripper_left gripper_right torso head chassis; do
      topics+=("/astribot_$part/joint_space_states" "/astribot_$part/joint_space_command_recv")
    done
    exec rosbag record --lz4 -O "$output" "${duration[@]}" "${topics[@]}" \
      /astribot_arm_left/endpoint_current_states /astribot_arm_right/endpoint_current_states
    ;;
  bag)
    exec rqt_bag "${2:?用法 bash view.sh bag /path/to/trial.bag}"
    ;;
  *)
    echo '用法 bash view.sh live [left|right] | ee [left|right] | record FILE [SECONDS] | bag FILE | report DIR | align DIR' >&2
    exit 2
    ;;
esac
