#!/usr/bin/env bash
# Move the Astribot S1 to the fixed initial pose of the fold_towel dataset
#   /kpfs-intern/lumositytang/lumo1-sft/fold_towel/20251020_Folding_towel_s1_26
# Pose = per-joint median of frame 0 (joints_dict.joints_position_state) over all 338 episodes.
# SDK contract follows SDK_REAL_ROBOT_GUIDE.md (joint25, set_joints_position, direct, use_wbc=False).
#
# Usage (on the robot host):
#   ./init.sh                  # dry run: read current state, print plan, no motion
#   ./init.sh --execute        # move slowly to the init pose
#   ./init.sh --execute --take-control   # also take control rights from another SDK process
# Options: --vel RAD_PER_S (default 0.25)  --min-time S (default 4)  --move-chassis
set -euo pipefail

export ROS_MASTER_URI="${ROS_MASTER_URI:-http://192.168.0.10:11311}"
export ROS_IP="${ROS_IP:-192.168.0.20}"
unset ROS_HOSTNAME
export PI05_SDK_ROOT="${PI05_SDK_ROOT:-/home/baifuhuang/ref/astribot_sdk_ros1}"
export ROBOT_TYPE=S1
set +u
source /opt/ros/noetic/setup.bash
source "${PI05_SDK_ROOT}/env.sh"
set -u
ROS_PYTHON="${ROS_PYTHON:-/usr/bin/python3}"

exec "${ROS_PYTHON}" - "$@" <<'PY'
import argparse, ast, subprocess, sys, time
import numpy as np

# ---- fixed init pose (joint25 order, native units; grippers on SDK 0-100 scale) ----
INIT = {
    "astribot_chassis":       [-0.0156, -0.0077, -0.2012],          # only used with --move-chassis
    "astribot_torso":         [0.5557, -1.1738, 0.6765, -0.0190],
    "astribot_arm_left":      [0.2353, 0.1148, -1.3826, 1.5001, -0.1540, 0.3606, 0.1882],
    "astribot_gripper_left":  [0.0],
    "astribot_arm_right":     [-0.1830, 0.1070, 1.2587, 1.5561, 0.1705, 0.1877, -0.1868],
    "astribot_gripper_right": [0.0],
    "astribot_head":          [0.0586, 0.8757],
}
NAMES = list(INIT)
GRIPPERS = {"astribot_gripper_left", "astribot_gripper_right"}

p = argparse.ArgumentParser()
p.add_argument("--execute", action="store_true")
p.add_argument("--take-control", action="store_true")
p.add_argument("--move-chassis", action="store_true", help="also drive chassis to recorded x/y/yaw (off by default)")
p.add_argument("--vel", type=float, default=0.25, help="max joint speed, rad/s")
p.add_argument("--grip-vel", type=float, default=40.0, help="max gripper speed, units/s")
p.add_argument("--min-time", type=float, default=4.0)
p.add_argument("--hz", type=float, default=250.0)
a = p.parse_args()

def read_state(timeout=20):
    """Current joint positions from /{name}/joint_space_states (no ROS node in this process)."""
    out = {}
    for n in NAMES:
        txt = subprocess.run(["rostopic", "echo", "-n", "1", f"/{n}/joint_space_states/position"],
                             capture_output=True, text=True, timeout=timeout, check=True).stdout
        out[n] = [float(v) for v in ast.literal_eval(txt.split("---")[0].strip())]
        if len(out[n]) != len(INIT[n]):
            sys.exit(f"{n}: expected {len(INIT[n])} joints, got {len(out[n])}")
    return out

cur = read_state()
tgt = {n: (list(INIT[n]) if (n != "astribot_chassis" or a.move_chassis) else list(cur[n])) for n in NAMES}

T = a.min_time
print(f"{'part':24s} {'current':>48s}   max|diff|")
for n in NAMES:
    d = np.abs(np.array(tgt[n]) - np.array(cur[n])).max()
    T = max(T, d / (a.grip_vel if n in GRIPPERS else a.vel))
    print(f"{n:24s} {np.round(cur[n], 3)!s:>48s}   {d:.3f}")
print(f"planned duration {T:.1f}s; chassis {'MOVES' if a.move_chassis else 'held at current'}")

if not a.execute:
    print("dry run: no command sent (add --execute)")
    sys.exit(0)

from core.astribot_api.astribot_client import Astribot  # SDK import path (astribot_sdk_ros1)
robot = Astribot(freq=250, high_control_rights=a.take_control)
try:
    cur = read_state()  # SDK restart re-initialises desired from current; re-read before moving
    c = {n: np.array(cur[n]) for n in NAMES}
    g = {n: np.array(tgt[n]) for n in NAMES}
    steps = max(1, int(T * a.hz))
    t0 = time.time()
    for i in range(1, steps + 1):
        s = i / steps
        s = s * s * (3 - 2 * s)  # smoothstep: zero velocity at both ends
        robot.set_joints_position(NAMES, [list(c[n] + s * (g[n] - c[n])) for n in NAMES],
                                  control_way="direct", use_wbc=False, add_default_torso=False)
        time.sleep(max(0.0, t0 + i / a.hz - time.time()))
    time.sleep(1.0)
    fin = read_state()
    err = max(np.abs(np.array(fin[n]) - g[n]).max() for n in NAMES if n not in GRIPPERS | {"astribot_chassis"})
    print(f"done; max non-gripper joint error {err:.4f} rad")
except KeyboardInterrupt:
    print("interrupted")
finally:
    robot.stop_robot()
PY
