#!/usr/bin/env python3
"""ROS1/SDK entrypoint for S1 stream checks, pose capture/reset, and rollout."""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np

from s1_rollout_runtime import (
    ControlRightsLostError,
    JOINT25_GRIPPERS,
    RosStreams,
    check_ros_control_owners,
    reset_to_start_pose,
    run_episode_replay,
    run_robot_session,
)


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


def _cmd_check(argv):
    parser = argparse.ArgumentParser(prog="pi05_cup_robot.py check")
    parser.add_argument("--state-space", choices=("joint25", "cartesian29"), default="joint25")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args(argv)

    streams = RosStreams(state_space=args.state_space)
    try:
        obs = streams.capture(timeout=args.timeout, include_images=True)
    finally:
        streams.close()
    state = obs["state"]
    summary = {
        "ready": True,
        "state_space": args.state_space,
        "camera_keys": list(obs["images"].keys()),
        "state_dim": len(state),
        "grippers_sdk_0open_100closed": (
            {"left": state[14], "right": state[22]}
            if args.state_space == "joint25"
            else {"left": state[18], "right": state[28]}
        ),
        "receipt_skew_s": obs["capture"]["receipt_skew_s"],
        "streams": obs["capture"]["streams"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


def _cmd_save_pose(argv):
    parser = argparse.ArgumentParser(prog="pi05_cup_robot.py save-pose")
    parser.add_argument("output", type=Path)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)

    streams = RosStreams(state_space="joint25")
    try:
        obs = streams.capture(timeout=args.timeout, include_images=False)
    finally:
        streams.close()

    record = {
        "source": "live_ros_capture",
        "captured_wall_time": obs["capture"]["wall_time"],
        "note": args.note,
        "joint25": obs["state"],
        "grippers_sdk_0open_100closed": {
            "left": obs["state"][JOINT25_GRIPPERS[0]],
            "right": obs["state"][JOINT25_GRIPPERS[1]],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"已保存当前 25 维实测关节位姿到 {args.output.resolve()}")
    return 0


def _cmd_home(argv):
    parser = argparse.ArgumentParser(prog="pi05_cup_robot.py home")
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--take-control", action="store_true")
    args = parser.parse_args(argv)

    robot = None
    try:
        check_ros_control_owners(args.take_control)
        from core.astribot_api.astribot_client import Astribot

        robot = Astribot(freq=250, high_control_rights=args.take_control)
        if not robot.get_control_rights_status():
            raise RuntimeError("未获取 SDK 控制权，无法回 home。")
        print(f"移动机器人到 SDK 默认 home 位姿（{args.duration:.1f} 秒）...", flush=True)
        robot.move_to_home(duration=args.duration)
        print("已回到 SDK home 位姿。", flush=True)
        return 0
    finally:
        if robot is not None:
            try:
                if robot.get_control_rights_status():
                    robot.stop_robot()
            except Exception:
                pass


def _cmd_sdk_stop(argv):
    """Explicit SDK stop_robot() matching ref/astribot_sdk_ros1/examples/999-stop_robot.py."""
    parser = argparse.ArgumentParser(prog="pi05_cup_robot.py sdk-stop")
    parser.add_argument("--take-control", action="store_true")
    args = parser.parse_args(argv)

    from core.astribot_api.astribot_client import Astribot

    robot = Astribot(freq=250, high_control_rights=args.take_control)
    try:
        robot.stop_robot()
        print("已向 SDK 发送 stop_robot()。", flush=True)
    finally:
        pass
    return 0


def _cmd_pose(argv):
    parser = argparse.ArgumentParser(prog="pi05_cup_robot.py pose")
    parser.add_argument("run_dir", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--init-pose", type=Path, default=None)
    parser.add_argument("--take-control", action="store_true")
    parser.add_argument("--capture-timeout", type=float, default=10.0)
    args = parser.parse_args(argv)

    pose_path = args.init_pose or (args.run_dir / "start_pose.json")
    robot = None
    streams = None
    try:
        if args.execute:
            check_ros_control_owners(args.take_control)
            from core.astribot_api.astribot_client import Astribot

            robot = Astribot(freq=250, high_control_rights=args.take_control)
        streams = RosStreams(state_space="joint25")
        streams.wait_ready(timeout=args.capture_timeout)
        reset_to_start_pose(
            pose_path,
            args.run_dir,
            execute=args.execute,
            streams=streams,
            robot=robot,
            capture_timeout=args.capture_timeout,
        )
        return 0
    finally:
        if streams is not None:
            streams.close()
        if robot is not None:
            try:
                if robot.get_control_rights_status():
                    robot.stop_robot()
            except Exception:
                pass


def _cmd_session(argv):
    parser = argparse.ArgumentParser(prog="pi05_cup_robot.py session")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--prompt", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--init-pose", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--max-chunks", type=int, default=32)
    parser.add_argument("--execute-steps", type=int, default=25)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--speed", type=float, default=0.6)
    parser.add_argument("--control-hz", type=float, default=250.0)
    parser.add_argument("--arm-rate", type=float, default=0.8)
    parser.add_argument("--chassis-rate", type=float, default=0.1)
    parser.add_argument("--gripper-rate", type=float, default=200.0)
    parser.add_argument("--settle-s", type=float, default=0.15)
    parser.add_argument("--cam-delay", type=float, default=0.0)
    parser.add_argument("--state-type", choices=("current", "desired"), default=None)
    parser.add_argument("--capture-timeout", type=float, default=10.0)
    parser.add_argument("--take-control", action="store_true")
    parser.add_argument("--rtc", action="store_true")
    parser.add_argument("--rtc-lead", type=int, default=5)
    parser.add_argument("--rtc-lead-s", type=float, default=0.55)
    parser.add_argument("--rtc-guidance", type=float, default=5.0)
    parser.add_argument("--rtc-max-age", type=float, default=1.5)
    parser.add_argument("--deadline-seconds", type=float, default=30.0)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-fps", type=float, default=15.0)
    parser.add_argument("--unlock-chassis", action="store_true")
    torso_group = parser.add_mutually_exclusive_group()
    torso_group.add_argument("--lock-torso", dest="torso_mode", action="store_const", const="locked", default="locked")
    torso_group.add_argument("--clamp-torso", dest="torso_mode", action="store_const", const="clamped")
    torso_group.add_argument("--unlock-torso", dest="torso_mode", action="store_const", const="free")
    parser.add_argument("--torso-max-pitch", type=float, default=0.28)
    parser.add_argument("--torso-max-yaw", type=float, default=0.55)
    parser.add_argument("--unlock-head", action="store_true")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--dataset-fps", type=float, default=30.0)
    parser.add_argument("--stop-file", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = run_robot_session(
        run_dir=args.run_dir,
        url=args.url,
        prompt=args.prompt,
        execute=args.execute,
        init_pose=args.init_pose,
        seed=args.seed,
        max_chunks=args.max_chunks,
        execute_steps=args.execute_steps,
        fps=args.fps,
        speed=args.speed,
        control_hz=args.control_hz,
        arm_rate=args.arm_rate,
        chassis_rate=args.chassis_rate,
        gripper_rate=args.gripper_rate,
        settle_s=args.settle_s,
        cam_delay=args.cam_delay,
        state_type=args.state_type,
        capture_timeout=args.capture_timeout,
        take_control=args.take_control,
        rtc=args.rtc,
        rtc_lead=args.rtc_lead,
        rtc_lead_s=args.rtc_lead_s,
        rtc_guidance=args.rtc_guidance,
        rtc_max_age=args.rtc_max_age,
        deadline_seconds=args.deadline_seconds,
        record_video=args.record_video,
        video_fps=args.video_fps,
        lock_chassis=not args.unlock_chassis,
        lock_torso=(args.torso_mode == "locked"),
        lock_head=not args.unlock_head,
        torso_max_pitch=None if args.torso_mode == "free" else args.torso_max_pitch,
        torso_max_yaw=None if args.torso_mode == "free" else args.torso_max_yaw,
        dataset_dir=args.dataset_dir,
        dataset_fps=args.dataset_fps,
        stop_file=args.stop_file,
    )
    reason = summary["termination_reason"]
    if reason in ("completed", "deadline", "stop_requested"):
        return 0
    if reason == "takeover":
        return 2
    return 1


def _cmd_replay(argv):
    parser = argparse.ArgumentParser(prog="pi05_cup_robot.py replay")
    parser.add_argument("source", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--speed", type=float, default=0.8)
    parser.add_argument("--control-hz", type=float, default=250.0)
    parser.add_argument("--arm-rate", type=float, default=1.0)
    parser.add_argument("--chassis-rate", type=float, default=0.1)
    parser.add_argument("--gripper-rate", type=float, default=220.0)
    parser.add_argument("--chunk-size", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--capture-timeout", type=float, default=10.0)
    parser.add_argument("--take-control", action="store_true")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-fps", type=float, default=15.0)
    parser.add_argument("--stop-file", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_episode_replay(
        source=args.source,
        run_dir=args.run_dir,
        execute=args.execute,
        dataset_dir=args.dataset_dir,
        speed=args.speed,
        control_hz=args.control_hz,
        arm_rate=args.arm_rate,
        chassis_rate=args.chassis_rate,
        gripper_rate=args.gripper_rate,
        chunk_size=args.chunk_size,
        max_steps=args.max_steps,
        capture_timeout=args.capture_timeout,
        take_control=args.take_control,
        record_video=args.record_video,
        video_fps=args.video_fps,
        stop_file=args.stop_file,
    )
    reason = report["termination_reason"]
    if reason in ("completed", "deadline", "stop_requested"):
        return 0
    if reason == "takeover":
        return 2
    return 1


def _cmd_record_teleop(argv):
    """Read-only 30 Hz LeRobot v2.1 recorder for VR teleoperation (zero SDK control rights)."""
    from datetime import datetime, timezone
    import threading
    import rollout_dataset

    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(prog="pi05_cup_robot.py record-teleop")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=project_root / "teleop_episodes",
        help="保存遥操 30 Hz LeRobot 数据的目录",
    )
    parser.add_argument(
        "--prompt",
        default="put the purple block into the cup.",
        help="任务英文指令（写入 meta/tasks.jsonl）",
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="可选定时录制秒数（不传则交互式按回车开始/结束，可连续录多条）",
    )
    parser.add_argument(
        "--auto-label",
        choices=("success", "fail", "unlabeled"),
        default=None,
        help="录制结束后自动打标（交互模式默认逐条询问 y/n/d）",
    )
    parser.add_argument(
        "--vr-trigger",
        action="store_true",
        help="同时监听 /astribot/vr_control_pub 的 begin_save / stop_save / save_in_disk / abnormal_delete",
    )
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args(argv)

    dataset_dir = args.dataset_dir.expanduser().resolve()
    run_root = project_root / "runs/teleop-snapshots"
    run_root.mkdir(parents=True, exist_ok=True)

    streams = RosStreams(state_space="joint25", subscribe_commands=True)
    vr_sub = None
    vr_events = []
    vr_evt = threading.Event()
    try:
        streams.wait_ready(timeout=args.timeout)
        _, live_cmds = streams.latest_joint_command_or_state()
        print(
            f"遥操只读录制已就绪（零控制权冲突）| 数据目录: {dataset_dir}\n"
            f"任务: {args.prompt} | 帧率: {args.fps:.0f} Hz | control_mode_labels=1 (human)\n"
            f"当前实时命令流在线部件 ({len(live_cmds)}/7): {live_cmds if live_cmds else '待遥操接管后自动接入，未发布部件回退实测状态'}",
            flush=True,
        )

        if args.vr_trigger:
            import rospy
            from std_msgs.msg import String as RosString

            def _vr_cb(msg):
                text = str(msg.data).strip()
                if any(
                    tok in text
                    for tok in ("begin_save", "stop_save", "save_in_disk", "abnormal_delete")
                ):
                    vr_events.append(text)
                    vr_evt.set()

            vr_sub = rospy.Subscriber("/astribot/vr_control_pub", RosString, _vr_cb, queue_size=8)
            print("已启用 /astribot/vr_control_pub VR 手柄录制触发监听。", flush=True)

        def _get_cmd():
            q, _ = streams.latest_joint_command_or_state()
            return q

        def _save_or_discard(recorder, label_choice: str) -> None:
            if label_choice == "d":
                recorder.stop()
                print("已丢弃本条轨迹（未写入磁盘）。", flush=True)
                return
            ep_dir = run_root / f"teleop_{int(time.time())}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            ep = recorder.export_episode(
                dataset_dir,
                prompt=args.prompt,
                run_dir=ep_dir,
                checkpoint="vr_teleop",
                termination_reason="completed",
                takeover_detected=False,
                mode="teleop",
            )
            if ep is None:
                print("未采集到任何帧，跳过保存。", flush=True)
                return
            ep_idx = int(ep["episode_index"])
            if label_choice in ("y", "success", "n", "fail"):
                verdict = "true" if label_choice in ("y", "success") else "false"
                ep = rollout_dataset.update_episode_record(
                    dataset_dir,
                    ep_idx,
                    human_judgment={
                        "verdict": verdict,
                        "source": "teleop_recorder",
                        "notes": "VR teleoperation demo",
                        "labeled_at_utc": datetime.now(timezone.utc).isoformat(),
                    },
                )
            ver = rollout_dataset.verify_episode_dataset(dataset_dir, ep_idx)
            print(
                f"已保存遥操 episode_{ep_idx:06d}: {ver['frames']} 帧 ({ep['duration_s']:.2f}s @ {args.fps:.0f}Hz) | "
                f"final_verdict={ep['final_verdict']}, eligible_for_rft={ep['eligible_for_rft']} | "
                f"Parquet + 3路 H.264 校验通过 -> {ep['parquet']}",
                flush=True,
            )

        if args.duration is not None and args.duration > 0:
            recorder = rollout_dataset.RolloutDatasetCapture(
                streams, _get_cmd, fps=args.fps, default_control_mode=1
            )
            print(f"开始定时遥操录制（{args.duration:.1f} 秒）...", flush=True)
            recorder.capture_once()
            recorder.start()
            deadline = time.monotonic() + float(args.duration)
            while time.monotonic() < deadline:
                time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
            recorder.capture_once()
            _save_or_discard(recorder, args.auto_label or "success")
            return 0

        # Interactive multi-episode recording loop
        while True:
            if args.vr_trigger:
                print(
                    "\n等待开始：按 [Enter] 开始录制，输入 q 退出，或在 VR/WebUI 触发 begin_save ...",
                    flush=True,
                )
            else:
                print("\n按 [Enter] 开始录制下一条遥操轨迹（输入 q 后回车退出）:", end=" ", flush=True)
            cmd_in = input().strip().lower()
            if cmd_in in ("q", "quit", "exit"):
                print("退出遥操录制。", flush=True)
                return 0

            recorder = rollout_dataset.RolloutDatasetCapture(
                streams, _get_cmd, fps=args.fps, default_control_mode=1
            )
            t0 = time.monotonic()
            recorder.capture_once()
            recorder.start()
            print("● 正在录制 30 Hz 遥操数据... 完成后按 [Enter] 停止录制。", flush=True)
            input()
            recorder.capture_once()
            elapsed = time.monotonic() - t0
            n_frames = recorder.frame_count()
            _, live_after = streams.latest_joint_command_or_state()
            print(
                f"■ 录制已停止：{n_frames} 帧（{elapsed:.2f}s），活跃命令部件 {len(live_after)}/7。",
                flush=True,
            )
            if args.auto_label is not None:
                choice = args.auto_label
            else:
                print("保存结果？[y]=成功示教(默认) / [n]=失败轨迹 / [u]=暂不标 / [d]=丢弃:", end=" ", flush=True)
                choice = input().strip().lower() or "y"
            _save_or_discard(recorder, choice)
    finally:
        if vr_sub is not None:
            try:
                vr_sub.unregister()
            except Exception:
                pass
        streams.close()


def main() -> int:
    import rospy

    # Let SIGTERM/SIGINT unwind SDK cleanup while ROS transports are still alive.
    rospy.init_node = partial(rospy.init_node, disable_signals=True)
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)

    if len(sys.argv) < 2:
        raise ValueError("缺少启动模式（支持 session / check / save-pose / pose / rollout）")
    mode = sys.argv[1]
    rest = sys.argv[2:]
    if mode == "session":
        return _cmd_session(rest)
    if mode == "check":
        return _cmd_check(rest)
    if mode == "save-pose":
        return _cmd_save_pose(rest)
    if mode == "pose":
        return _cmd_pose(rest)
    if mode == "home":
        return _cmd_home(rest)
    if mode == "sdk-stop":
        return _cmd_sdk_stop(rest)
    if mode == "replay":
        return _cmd_replay(rest)
    if mode == "record-teleop":
        return _cmd_record_teleop(rest)
    if mode == "rollout":
        import robot_rollout

        sys.argv = [sys.argv[0]] + rest
        robot_rollout.main()
        return 0
    raise ValueError(f"未知 SDK 启动模式 {mode}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("SDK 进程已响应停止信号。", file=sys.stderr)
        sys.exit(130)
    except (ControlRightsLostError, RuntimeError, OSError, ValueError) as exc:
        print(f"SDK 进程异常: {exc}", file=sys.stderr)
        sys.exit(1)
