#!/usr/bin/env python3
"""Smoothly reset S1 upper body to the training-set initial pose (chassis held stationary).

The pnp_0827 training initial pose (ep000016) has torso_xyz ≈ [0.191, 0.000, 1.255],
L ≈ [0.400, +0.288, 0.908], R ≈ [0.377, -0.204, 0.939] m and head ≈ [-0.001, 0.908] rad.
Select a task with --pose-id or override it with frame zero of a teleop --hdf5 file.
Use --dry-run to preview the plan from read-only ROS observations without SDK control.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ICL_DIR = Path(__file__).resolve().parent
if str(ICL_DIR) not in sys.path:
    sys.path.insert(0, str(ICL_DIR))
SCRIPTS_DIR = ICL_DIR / "astribot_s1_deployment" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mission_control.s1_ik import solve_shifted_init_pose
from s1_rollout_runtime import RosStreams

UPPER_BODY_PARTS = [
    "astribot_torso",
    "astribot_arm_left",
    "astribot_gripper_left",
    "astribot_arm_right",
    "astribot_gripper_right",
    "astribot_head",
]

INIT_POSES_FILE = ICL_DIR / "mission_control" / "pnp_0827_init_poses.json"
DEFAULT_POSE_ID = "pnp_0827_ep000016"
DEFAULT_TARGETS: dict[str, list[float]] = {
    "astribot_torso": [0.5918, -0.7929, 0.3666, -0.0016],
    "astribot_arm_left": [0.5720, -0.1728, -1.3569, 1.8521, -0.3099, 0.0949, 0.1045],
    "astribot_gripper_left": [0.0],
    "astribot_arm_right": [-0.6400, 0.1157, 1.1746, 2.1586, 0.2962, -0.2924, -0.4988],
    "astribot_gripper_right": [0.0],
    "astribot_head": [-0.0010, 0.9077],
}

OUT_REPORT = ICL_DIR / "stage0_out" / "init_reset_report.json"
OUT_POSE = ICL_DIR / "purewam_init_pose.json"


def _unpack_upper_from_joint25(j25: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "astribot_torso": j25[3:7].copy(),
        "astribot_arm_left": j25[7:14].copy(),
        "astribot_gripper_left": j25[14:15].copy(),
        "astribot_arm_right": j25[15:22].copy(),
        "astribot_gripper_right": j25[22:23].copy(),
        "astribot_head": j25[23:25].copy(),
    }


def _resolve_targets(pose_id: str, hdf5: str) -> tuple[dict[str, np.ndarray], str]:
    if hdf5:
        try:
            if not Path(hdf5).is_file():
                raise FileNotFoundError(hdf5)
            import h5py

            with h5py.File(hdf5, "r") as hf:
                key = "joints_dict/joints_position_state"
                j25 = np.asarray(hf[key if key in hf else "joints_state25"][0], dtype=float)
            if j25.shape != (25,) or not np.isfinite(j25).all():
                raise ValueError("expected 25 finite joint values in frame zero")
            targets = _unpack_upper_from_joint25(j25)
            targets["astribot_gripper_left"][:] = 0.0
            targets["astribot_gripper_right"][:] = 0.0
            return targets, "teleop_hdf5"
        except Exception as exc:
            print(f"Warning: cannot read {hdf5} ({exc}), trying {pose_id}", file=sys.stderr)

    try:
        entry = json.loads(INIT_POSES_FILE.read_text(encoding="utf-8"))[pose_id]
        targets = {}
        for name, default in DEFAULT_TARGETS.items():
            values = np.asarray(entry[name], dtype=float)
            if values.shape != (len(default),) or not np.isfinite(values).all():
                raise ValueError(f"invalid target for {name}")
            targets[name] = values
        return targets, "builtin_uid"
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        print(f"Warning: cannot load {pose_id} ({exc}), using built-in {DEFAULT_POSE_ID}", file=sys.stderr)
        return {k: np.asarray(v, dtype=float) for k, v in DEFAULT_TARGETS.items()}, "builtin_fallback"


def _plan(before: dict[str, np.ndarray], targets: dict[str, np.ndarray]) -> dict[str, Any]:
    diffs = {
        name: float(np.max(np.abs(targets[name] - before[name])))
        for name in UPPER_BODY_PARTS
    }
    non_grip = max(d for name, d in diffs.items() if "gripper" not in name)
    grip = max(d for name, d in diffs.items() if "gripper" in name)
    return {
        "part_max_abs_diff_rad": diffs,
        "max_non_grip_diff_rad": non_grip,
        "max_grip_diff": grip,
        "planned_duration_s": max(6.0, non_grip / 0.20, grip / 50.0),
    }


def _summarize_obs(obs: dict[str, Any]) -> dict[str, Any]:
    st = np.asarray(obs["state"], dtype=float)
    j25 = np.asarray(obs["capture"]["joint_state"], dtype=float)
    return {
        "torso_xyz_m": [round(float(x), 4) for x in st[0:3]],
        "left_arm_xyz_m": [round(float(x), 4) for x in st[9:12]],
        "left_gripper": round(float(st[18]), 2),
        "right_arm_xyz_m": [round(float(x), 4) for x in st[19:22]],
        "right_gripper": round(float(st[28]), 2),
        "head2_rad": [round(float(x), 4) for x in j25[23:25]],
        "chassis3": [round(float(x), 4) for x in j25[0:3]],
        "joint25": [float(x) for x in j25],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-id", default=DEFAULT_POSE_ID, help="Training episode UID")
    parser.add_argument("--hdf5", default="", help="Teleop episode to use before UID lookup")
    parser.add_argument("--dx-cm", type=float, default=0.0, help="Chassis-frame X shift in cm")
    parser.add_argument("--dy-cm", type=float, default=0.0, help="Chassis-frame Y shift in cm")
    parser.add_argument("--dz-cm", type=float, default=0.0, help="Chassis-frame Z shift in cm")
    parser.add_argument("--dry-run", action="store_true", help="Read ROS pose and print plan only")
    args = parser.parse_args()
    pose_id = args.pose_id
    targets, pose_source = _resolve_targets(pose_id, args.hdf5)
    offsets = (args.dx_cm, args.dy_cm, args.dz_cm)
    if not np.isfinite(offsets).all():
        parser.error("Offsets must be finite")
    if any(abs(value) > 1e-6 for value in offsets):
        solved = solve_shifted_init_pose(
            {k: v.tolist() for k, v in targets.items()},
            dx_cm=args.dx_cm, dy_cm=args.dy_cm, dz_cm=args.dz_cm,
        )
        targets = {k: np.asarray(v, dtype=float) for k, v in solved["targets"].items()}
        shift_info = {
            "offset_cm": solved["offset_cm"],
            "ik_errors": solved["errors"],
            "torso_xyz": solved["torso_xyz"],
            "left_xyz": solved["left_xyz"],
            "right_xyz": solved["right_xyz"],
        }
    else:
        shift_info = {
            "offset_cm": [0.0, 0.0, 0.0],
            "ik_errors": {
                "torso_pos_mm": 0.0, "torso_rot_deg": 0.0,
                "left_pos_mm": 0.0, "right_pos_mm": 0.0,
            },
        }

    if args.dry_run:
        import rospy

        if not rospy.core.is_initialized():
            rospy.init_node("reset_upper_body_dry_run", anonymous=True, disable_signals=True)
        streams = RosStreams(state_space="cartesian29")
        try:
            before_obs = streams.capture(timeout=10.0, include_images=False)
            before = _unpack_upper_from_joint25(np.asarray(before_obs["capture"]["joint_state"], dtype=float))
            # Preview the requested head position without querying SDK limits.
            print(json.dumps({
                "status": "dry_run",
                "pose_id": pose_id,
                "pose_source": pose_source,
                **shift_info,
                "before": _summarize_obs(before_obs),
                "targets": {k: v.tolist() for k, v in targets.items()},
                **_plan(before, targets),
            }, indent=2))
        finally:
            streams.close()
        return

    from s1_rollout_runtime import check_ros_control_owners

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    check_ros_control_owners(take_control=False)

    from core.astribot_api.astribot_client import Astribot

    robot = None
    streams = None
    try:
        robot = Astribot(freq=250, high_control_rights=False)
        if not robot.get_control_rights_status():
            raise RuntimeError("Failed to acquire Astribot SDK control rights.")

        streams = RosStreams(state_space="cartesian29")
        before_obs = streams.capture(timeout=10.0, include_images=False)
        before_summary = _summarize_obs(before_obs)
        before_j25 = np.asarray(before_obs["capture"]["joint_state"], dtype=float)
        before_parts = _unpack_upper_from_joint25(before_j25)

        print(
            f"[before] torso_xyz={before_summary['torso_xyz_m']} | "
            f"head2={before_summary['head2_rad']} | "
            f"chassis3={before_summary['chassis3']}",
            flush=True,
        )

        lowers_raw, uppers_raw = robot.get_joints_position_limit(UPPER_BODY_PARTS)
        target_parts: dict[str, np.ndarray] = {}
        head_clamp_info: dict[str, Any] = {"clamped": False}

        for idx, name in enumerate(UPPER_BODY_PARTS):
            lo = np.asarray(lowers_raw[idx], dtype=float)
            hi = np.asarray(uppers_raw[idx], dtype=float)
            tgt = targets[name]

            if name == "astribot_head":
                safe_lo = lo + 0.005
                safe_hi = hi - 0.005
                if np.any(tgt < safe_lo) or np.any(tgt > safe_hi):
                    clamped = np.clip(tgt, safe_lo, safe_hi)
                    head_clamp_info = {
                        "clamped": True,
                        "requested": tgt.tolist(),
                        "limits_lower": lo.tolist(),
                        "limits_upper": hi.tolist(),
                        "clamped_to": clamped.tolist(),
                    }
                    print(
                        f"[limit] astribot_head requested={tgt.tolist()} "
                        f"limits=[{lo.tolist()}, {hi.tolist()}] -> clamped={clamped.tolist()}",
                        flush=True,
                    )
                    tgt = clamped
            else:
                if np.any(tgt < lo) or np.any(tgt > hi):
                    raise ValueError(
                        f"Target for {name}={tgt.tolist()} exceeds SDK limits "
                        f"[{lo.tolist()}, {hi.tolist()}]"
                    )

            target_parts[name] = tgt

        plan = _plan(before_parts, target_parts)
        max_non_grip_diff = plan["max_non_grip_diff_rad"]
        max_grip_diff = plan["max_grip_diff"]
        duration = plan["planned_duration_s"]
        target_lists = [target_parts[name].tolist() for name in UPPER_BODY_PARTS]

        print(
            f"[move] Moving upper body ONLY (chassis held stationary) | "
            f"max_non_grip_diff={max_non_grip_diff:.3f} rad | "
            f"max_grip_diff={max_grip_diff:.1f} | duration={duration:.2f}s",
            flush=True,
        )

        started = time.monotonic()
        move_res = robot.move_joints_position(
            UPPER_BODY_PARTS,
            target_lists,
            duration=duration,
            use_wbc=False,
            add_default_torso=False,
        )
        print(f"[move] move_joints_position returned: {move_res!r}", flush=True)
        settle_until = started + duration + 0.6
        while time.monotonic() < settle_until:
            time.sleep(0.05)

        if not robot.get_control_rights_status():
            raise RuntimeError("Lost SDK control rights during upper-body reset.")

        after_obs = streams.capture(timeout=10.0, include_images=False)
        after_summary = _summarize_obs(after_obs)
        after_j25 = np.asarray(after_obs["capture"]["joint_state"], dtype=float)
        after_parts = _unpack_upper_from_joint25(after_j25)

        tracking_err: dict[str, float] = {}
        for name in UPPER_BODY_PARTS:
            tracking_err[name] = round(
                float(np.max(np.abs(after_parts[name] - target_parts[name]))), 5
            )

        max_non_grip_err = max(
            err for name, err in tracking_err.items() if "gripper" not in name
        )
        max_grip_err = max(
            err for name, err in tracking_err.items() if "gripper" in name
        )
        chassis_drift = float(np.max(np.abs(after_j25[0:3] - before_j25[0:3])))

        print(
            f"[after] torso_xyz={after_summary['torso_xyz_m']} | "
            f"L={after_summary['left_arm_xyz_m']} (g={after_summary['left_gripper']}) | "
            f"R={after_summary['right_arm_xyz_m']} (g={after_summary['right_gripper']}) | "
            f"head2={after_summary['head2_rad']} | "
            f"max_non_grip_err={max_non_grip_err:.4f} rad | "
            f"max_grip_err={max_grip_err:.2f} | chassis_drift={chassis_drift:.5f}",
            flush=True,
        )

        if max_non_grip_err >= 0.05:
            raise RuntimeError(
                f"Upper-body tracking error too high: max_non_grip_err={max_non_grip_err:.4f} rad"
            )
        if max_grip_err >= 3.0:
            raise RuntimeError(
                f"Gripper tracking error too high: max_grip_err={max_grip_err:.2f}"
            )

        provenance = {
            **shift_info,
            "pose_id": pose_id,
            "pose_source": pose_source,
            "source": f"pnp_0827_{pose_id}_init",
        }
        report = {
            **provenance,
            "status": "arrived",
            "duration_s": round(duration, 3),
            "move_result": repr(move_res),
            "head_clamp_info": head_clamp_info,
            "before": before_summary,
            "after": after_summary,
            "targets": {k: v.tolist() for k, v in target_parts.items()},
            "tracking_errors": tracking_err,
            "max_non_grip_err_rad": max_non_grip_err,
            "max_grip_err": max_grip_err,
            "chassis_drift_max": chassis_drift,
        }
        OUT_REPORT.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        OUT_POSE.write_text(
            json.dumps(
                {
                    **provenance,
                    "joint25": after_summary["joint25"],
                    "torso_xyz_m": after_summary["torso_xyz_m"],
                    "head2_rad": after_summary["head2_rad"],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Saved reset report to {OUT_REPORT} and pose to {OUT_POSE}", flush=True)
    finally:
        if streams is not None:
            streams.close()
        if robot is not None:
            try:
                if robot.get_control_rights_status():
                    robot.stop_robot()
            except Exception:
                pass


if __name__ == "__main__":
    main()
