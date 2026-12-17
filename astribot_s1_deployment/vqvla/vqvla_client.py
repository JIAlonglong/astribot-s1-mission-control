#!/usr/bin/env python3
"""Client & S1 SDK bridge for the remote VQ-VLA S5T+H2T cloud server (36.103.197.36:18080).

Integrates all real-robot lessons verified in /home/baifuhuang/jialong:
- 50s default rollout deadline with 250 Hz in-thread monotonic hard stop & takeover guard
- Startup smooth reset to init pose + post-episode smooth return to init pose + stop_robot()
- Locked chassis + torso + head + right arm by default (left-arm VQ-VLA tasks)
- Head-only cloud JPEG upload (cuts tunnel bandwidth in half) while recording all 3 cameras locally
- 30 Hz LeRobot v2.1 + Cartesian29 RFT dataset export (Parquet + 3 H.264 MP4s + s1_manifest.json)
- Autonomous VLM / visual fallback success judgment + authoritative human label override
- Saved trajectory readback verification & real-robot action replay with comparison plot
- Read-only 30 Hz VR teleop demo recorder (control_mode_labels=1, zero SDK control conflict)
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
from functools import partial
import io
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any, Dict, List, Optional
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image

VQVLA_DIR = Path(__file__).resolve().parent
JIALONG_DIR = Path(
    os.environ.get("JIALONG_DIR")
    or (
        str(VQVLA_DIR.parent)
        if (VQVLA_DIR.parent / "scripts/s1_rollout_runtime.py").exists()
        else "/home/baifuhuang/jialong"
    )
)
JIALONG_SCRIPTS = JIALONG_DIR / "scripts"
if str(JIALONG_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(JIALONG_SCRIPTS))

DEFAULT_URL = "http://127.0.0.1:18080"
DEFAULT_PROMPT = "put the purple mug in round woven basket"
DEFAULT_INIT_POSE = JIALONG_DIR / "configs/init_pose_lumo_flex.json"
DEFAULT_RFT_DIR = VQVLA_DIR / "collected_rft"
DEFAULT_TELEOP_DIR = VQVLA_DIR / "teleop_demos"
DEFAULT_DEADLINE_S = 50.0
DEFAULT_MAX_CHUNKS = 200
DEFAULT_EXECUTE_STEPS = 2
DEFAULT_SPEED = 0.5
DEFAULT_CARTESIAN_RATE = 0.25
DEFAULT_GRIPPER_RATE = 200.0
DEFAULT_SETTLE_S = 0.02


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 15.0):
    opener = build_opener(ProxyHandler({}))
    req = Request(
        url,
        data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with opener.open(req, timeout=timeout) as resp:
        data = json.load(resp)
    return data, (time.perf_counter() - t0) * 1000.0


def encode_rgb_jpeg_b64(rgb: np.ndarray, quality: int = 90) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _install_ros_signals() -> None:
    import rospy

    def _interrupt(_signum, _frame):
        raise KeyboardInterrupt

    rospy.init_node = partial(rospy.init_node, disable_signals=True)
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)


def _resolve_init_pose(spec: Optional[str], no_reset: bool) -> Optional[Path]:
    if no_reset or spec is None:
        return None
    if str(spec).strip().lower() in ("none", "current", "skip", ""):
        return None
    return Path(spec).expanduser().resolve()


def cmd_health(url: str) -> int:
    data, ms = http_json(url.rstrip("/") + "/health")
    print(json.dumps({"rtt_ms": round(ms, 2), "health": data}, ensure_ascii=False, indent=2))
    return 0


def cmd_reset_server(url: str) -> int:
    data, ms = http_json(url.rstrip("/") + "/reset", payload={})
    print(json.dumps({"rtt_ms": round(ms, 2), "result": data}, ensure_ascii=False, indent=2))
    return 0


def cmd_reload(url: str, adapter_path: str) -> int:
    data, ms = http_json(
        url.rstrip("/") + "/reload", payload={"adapter_path": adapter_path}, timeout=60.0
    )
    print(json.dumps({"rtt_ms": round(ms, 2), "health": data}, ensure_ascii=False, indent=2))
    return 0


def cmd_smoke(url: str, prompt: str, decode_mode: str) -> int:
    state29 = [
        0.1891, 0.0, 1.2547, 0.9866, 0.0021, 0.1631, -0.0021, 1.0, 0.0,
        0.3806, 0.3061, 0.8729, 0.0871, -0.8834, 0.4604, 0.9907, 0.0284, -0.1329, 0.2,
        0.3806, -0.3061, 0.8729, 0.0871, 0.8834, 0.4604, -0.9907, 0.0284, 0.1329, 0.2,
    ]
    dummy_rgb = np.full((720, 1280, 3), 120, dtype=np.uint8)
    payload = {
        "images": {"cam_high": encode_rgb_jpeg_b64(dummy_rgb)},
        "state": state29,
        "prompt": prompt,
        "decode_mode": decode_mode,
        "reset": True,
        "seed": 0,
    }
    res, ms = http_json(url.rstrip("/") + "/infer", payload=payload, timeout=30.0)
    actions = np.asarray(res["actions"], dtype=float)
    left5 = np.asarray(res["left_chunk_5x10"], dtype=float)
    summary = {
        "ok": True,
        "e2e_rtt_ms": round(ms, 2),
        "server_infer_ms": res.get("inference_ms"),
        "action_space": res.get("action_space"),
        "checkpoint": res.get("checkpoint"),
        "actions_shape": list(actions.shape),
        "finite": bool(np.isfinite(actions).all()),
        "left_xyz_step0": np.round(left5[0, :3], 4).tolist(),
        "left_xyz_step4": np.round(left5[4, :3], 4).tolist(),
        "left_disp_5steps_mm": round(
            float(np.linalg.norm(left5[4, :3] - np.asarray(state29[9:12])) * 1000.0), 2
        ),
        "raw_gripper_5": res.get("raw_gripper_5"),
        "debounced_gripper_5": np.round(left5[:, 9], 1).tolist(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    _install_ros_signals()
    from s1_rollout_runtime import RosStreams

    streams = RosStreams(state_space=args.state_space)
    try:
        obs = streams.capture(timeout=args.timeout, include_images=True)
    finally:
        streams.close()
    st = obs["state"]
    print(
        json.dumps(
            {
                "ready": True,
                "state_space": args.state_space,
                "state_dim": len(st),
                "camera_keys": list(obs["images"].keys()),
                "grippers_sdk_0open_100closed": (
                    {"left": st[18], "right": st[28]}
                    if args.state_space == "cartesian29"
                    else {"left": st[14], "right": st[22]}
                ),
                "receipt_skew_s": obs["capture"]["receipt_skew_s"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _move_to_init_pose(pose_path: Path, run_dir: Path, *, execute: bool, take_control: bool) -> None:
    from s1_rollout_runtime import RosStreams, check_ros_control_owners, reset_to_start_pose

    robot = None
    streams = None
    try:
        if execute:
            check_ros_control_owners(take_control)
            from core.astribot_api.astribot_client import Astribot

            robot = Astribot(freq=250, high_control_rights=take_control)
        streams = RosStreams(state_space="joint25")
        streams.wait_ready(timeout=10.0)
        reset_to_start_pose(
            pose_path, run_dir, execute=execute, streams=streams, robot=robot, capture_timeout=10.0
        )
    finally:
        if streams is not None:
            streams.close()
        if robot is not None:
            try:
                if robot.get_control_rights_status():
                    robot.stop_robot()
            except Exception:
                pass


def cmd_reset_pose(args: argparse.Namespace) -> int:
    _install_ros_signals()
    run_dir = VQVLA_DIR / "runs" / f"vqvla-reset-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    _move_to_init_pose(
        Path(args.init_pose).expanduser().resolve(),
        run_dir,
        execute=not args.dry_run,
        take_control=args.take_control,
    )
    print(f"复位完成，记录保存在 {run_dir}", flush=True)
    return 0


def cmd_home(args: argparse.Namespace) -> int:
    _install_ros_signals()
    from s1_rollout_runtime import check_ros_control_owners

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


def cmd_sdk_stop(args: argparse.Namespace) -> int:
    _install_ros_signals()
    from core.astribot_api.astribot_client import Astribot

    robot = Astribot(freq=250, high_control_rights=args.take_control)
    robot.stop_robot()
    print("已向 SDK 发送 stop_robot()。", flush=True)
    return 0


def cmd_save_pose(args: argparse.Namespace) -> int:
    _install_ros_signals()
    from s1_rollout_runtime import JOINT25_GRIPPERS, RosStreams

    streams = RosStreams(state_space="joint25")
    try:
        obs = streams.capture(timeout=args.timeout, include_images=False)
    finally:
        streams.close()
    out = Path(args.output).expanduser().resolve()
    _save_json(
        out,
        {
            "source": "live_ros_capture",
            "captured_wall_time": obs["capture"]["wall_time"],
            "note": args.note,
            "joint25": obs["state"],
            "grippers_sdk_0open_100closed": {
                "left": obs["state"][JOINT25_GRIPPERS[0]],
                "right": obs["state"][JOINT25_GRIPPERS[1]],
            },
        },
    )
    print(f"已保存当前 25 维实测关节位姿到 {out}", flush=True)
    return 0


def cmd_session(args: argparse.Namespace) -> int:
    _install_ros_signals()
    import episode_judge
    import rollout_dataset
    from s1_rollout_runtime import run_robot_session

    execute = bool(args.execute)
    init_pose = _resolve_init_pose(args.init_pose, args.no_reset)
    collect = args.collect if args.collect is not None else execute
    dataset_dir = Path(args.dataset_dir).expanduser().resolve() if collect else None
    record_video = args.record_video if args.record_video is not None else execute
    max_chunks = args.max_chunks if execute else min(args.max_chunks, 1)

    # Probe cloud health & reset episode-level H2T + gripper hysteresis state first.
    health, h_ms = http_json(args.url.rstrip("/") + "/health", timeout=10.0)
    http_json(args.url.rstrip("/") + "/reset", payload={}, timeout=10.0)
    print(
        f"云端 VQ-VLA 就绪 ({h_ms:.1f}ms) | ckpt={health.get('checkpoint')} | "
        f"space={health.get('action_space')} | decode={args.decode_mode}",
        flush=True,
    )

    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = VQVLA_DIR / "runs" / f"vqvla-{'exec' if execute else 'dry'}-{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    _save_json(run_dir / "health.json", health)

    stop_file = VQVLA_DIR / ".stop_requested"
    if stop_file.exists():
        stop_file.unlink()

    print(
        f"启动 VQ-VLA {'真机' if execute else 'dry-run'} | 日志: {run_dir}\n"
        f"任务: {args.prompt}\n"
        f"参数: steps={args.execute_steps}, speed={args.speed}, deadline={args.deadline:.1f}s, "
        f"max_chunks={max_chunks}, init_pose={init_pose or '跳过复位'}, "
        f"locks=chassis:1,torso:{int(not args.unlock_torso)},head:{int(not args.unlock_head)},right_arm:{int(not args.unlock_right_arm)}, "
        f"collect={'on' if dataset_dir else 'off'}, judge={args.judge}",
        flush=True,
    )

    summary = run_robot_session(
        run_dir=run_dir,
        url=args.url,
        prompt=args.prompt,
        execute=execute,
        init_pose=init_pose,
        seed=args.seed,
        max_chunks=max_chunks,
        execute_steps=args.execute_steps,
        fps=30.0,
        speed=args.speed,
        cartesian_rate=args.cartesian_rate,
        gripper_rate=args.gripper_rate,
        settle_s=args.settle_s,
        state_type=args.state_type,
        capture_timeout=args.capture_timeout,
        take_control=args.take_control,
        rtc=False,
        deadline_seconds=args.deadline,
        record_video=record_video,
        video_fps=args.video_fps,
        lock_chassis=True,
        lock_torso=not args.unlock_torso,
        lock_head=not args.unlock_head,
        lock_right_arm=not args.unlock_right_arm,
        dataset_dir=dataset_dir,
        dataset_fps=args.dataset_fps,
        extra_infer_payload={"decode_mode": args.decode_mode},
        send_only_head_image=True,
        infer_image_max_width=args.infer_image_max_width,
        reset_on_first_chunk=True,
        sync_max_age=args.sync_max_age,
        stop_file=stop_file,
    )

    outcome = str(summary.get("termination_reason", "error"))
    dataset_episode = summary.get("dataset_episode")
    vlm_judgment: Optional[Dict[str, Any]] = None

    # Automatic VLM / visual judgment on final_head.jpg captured BEFORE return-to-init.
    snaps = summary.get("snapshots") or {}
    final_img_str = snaps.get("final_head_jpg") or (
        str(run_dir / "final_head.jpg") if (run_dir / "final_head.jpg").is_file() else None
    )
    init_img_str = snaps.get("init_head_jpg") or (
        str(run_dir / "init_head.jpg") if (run_dir / "init_head.jpg").is_file() else None
    )
    if execute and args.judge != "none" and final_img_str and Path(final_img_str).is_file():
        try:
            vlm_judgment = episode_judge.judge_episode(
                Path(final_img_str),
                args.prompt,
                init_image=Path(init_img_str) if init_img_str else None,
                mode=args.judge,
                vlm_url=args.vlm_url,
                vlm_model=args.vlm_model,
            )
            verdict_cn = (
                "成功"
                if vlm_judgment.get("success") is True
                else ("失败" if vlm_judgment.get("success") is False else "未判定")
            )
            print(
                f"自动判定结果: {verdict_cn} "
                f"(method={vlm_judgment.get('method')}, confidence={vlm_judgment.get('confidence', 0.0):.2f}) | "
                f"{vlm_judgment.get('reason', '')}",
                flush=True,
            )
            if dataset_dir is not None and isinstance(dataset_episode, dict):
                dataset_episode = rollout_dataset.update_episode_record(
                    dataset_dir, int(dataset_episode["episode_index"]), vlm_judgment=vlm_judgment
                )
        except Exception as exc:
            vlm_judgment = {
                "method": args.judge,
                "success": None,
                "confidence": 0.0,
                "reason": f"自动判定异常: {exc}",
                "judged_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            print(f"警告: 自动判定失败: {exc}", file=sys.stderr, flush=True)

    auto_success = (
        vlm_judgment.get("success")
        if isinstance(vlm_judgment, dict) and isinstance(vlm_judgment.get("success"), bool)
        else None
    )
    result_record: Dict[str, Any] = {
        "termination_reason": outcome,
        "semantic_success": None,
        "auto_success": auto_success,
        "final_verdict": auto_success,
        "verdict_source": (
            str(vlm_judgment.get("method"))
            if auto_success is not None and isinstance(vlm_judgment, dict)
            else "unlabeled"
        ),
        "vlm_judgment": vlm_judgment,
        "mode": "execute" if execute else "dry-run",
        "prompt": args.prompt,
        "checkpoint": health.get("checkpoint"),
        "action_space": health.get("action_space"),
        "init_pose": str(init_pose) if init_pose is not None else None,
        "parameters": {
            "url": args.url,
            "decode_mode": args.decode_mode,
            "execute_steps": args.execute_steps,
            "speed": args.speed,
            "cartesian_rate": args.cartesian_rate,
            "gripper_rate": args.gripper_rate,
            "settle_s": args.settle_s,
            "deadline_s": args.deadline,
            "max_chunks": max_chunks,
            "seed": args.seed,
            "lock_torso": not args.unlock_torso,
            "lock_head": not args.unlock_head,
            "lock_right_arm": not args.unlock_right_arm,
            "collect_dataset": bool(dataset_dir is not None),
            "dataset_dir": str(dataset_dir) if dataset_dir is not None else None,
            "judge_mode": args.judge,
        },
        "takeover_detected": bool(summary.get("takeover_detected", False)),
        "chunks_completed": summary.get("chunks_completed", 0),
        "sdk_commands_total": summary.get("sdk_commands_total", 0),
        "timing": summary.get("timing"),
        "video": summary.get("video"),
        "snapshots": summary.get("snapshots"),
        "dataset_dir": str(dataset_dir) if dataset_dir is not None else None,
        "dataset_episode": dataset_episode,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _save_json(run_dir / "session_result.json", result_record)

    # Smooth return to init pose in a fresh subprocess so ROS1 Astribot() services never collide.
    if (
        execute
        and args.return_to_init
        and init_pose is not None
        and outcome in ("completed", "deadline")
        and not stop_file.exists()
    ):
        import subprocess

        print("回合结束，平滑回到初始位姿...", flush=True)
        reset_cmd = [
            "bash",
            str(VQVLA_DIR / "run_vqvla.sh"),
            "reset-pose",
            "--init-pose",
            str(init_pose),
        ]
        if args.take_control:
            reset_cmd.append("--take-control")
        subprocess.call(reset_cmd)

    print(f"会话结果已写入: {run_dir / 'session_result.json'}", flush=True)
    if outcome in ("completed", "deadline", "stop_requested"):
        return 0
    if outcome == "takeover":
        return 2
    return 1


def cmd_label(args: argparse.Namespace) -> int:
    import pi05_cup_session

    argv = [str(args.target), "--success", args.success, "--dataset-dir", str(args.dataset_dir)]
    if args.takeover is not None:
        argv += ["--takeover", args.takeover]
    if args.arm is not None:
        argv += ["--arm", args.arm]
    if args.prop_layout is not None:
        argv += ["--prop-layout", args.prop_layout]
    if args.notes:
        argv += ["--notes", args.notes]
    return pi05_cup_session.cmd_label(argv)


def cmd_judge(args: argparse.Namespace) -> int:
    import pi05_cup_session

    argv = [
        str(args.target),
        "--mode",
        args.mode,
        "--dataset-dir",
        str(args.dataset_dir),
    ]
    if args.prompt:
        argv += ["--prompt", args.prompt]
    if args.vlm_url:
        argv += ["--vlm-url", args.vlm_url]
    if args.vlm_model:
        argv += ["--vlm-model", args.vlm_model]
    return pi05_cup_session.cmd_judge(argv)


def cmd_replay(args: argparse.Namespace) -> int:
    import pi05_cup_session
    import rollout_dataset
    from s1_rollout_runtime import run_episode_replay

    ds_dir = Path(args.dataset_dir).expanduser().resolve()
    if str(args.source).isdigit() and (ds_dir / "meta" / "info.json").is_file():
        ep_idx = int(args.source)
        ver = rollout_dataset.verify_episode_dataset(ds_dir, ep_idx)
        print(
            f"数据集回读校验通过: episode_{ep_idx:06d} | {ver['frames']} 帧 @ {ver['fps']:.1f}Hz, "
            f"3 路 H.264 视频帧数一致。",
            flush=True,
        )

    if args.execute:
        _install_ros_signals()
    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = VQVLA_DIR / "runs" / f"vqvla-replay-{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    stop_file = VQVLA_DIR / ".stop_requested"
    if stop_file.exists():
        stop_file.unlink()

    report = run_episode_replay(
        source=Path(args.source),
        run_dir=run_dir,
        execute=args.execute,
        dataset_dir=ds_dir,
        speed=args.speed,
        chunk_size=args.chunk_size,
        max_steps=args.max_steps,
        take_control=args.take_control,
        record_video=args.execute and not args.no_record_video,
        stop_file=stop_file,
    )
    if args.execute:
        png = pi05_cup_session._render_replay_comparison_png(
            Path(report["source_parquet"]),
            run_dir / "replay" / "measured_states.jsonl",
            run_dir / "replay_comparison.png",
        )
        if png is not None:
            print(f"回放轨迹对比图: {png}", flush=True)
        init_pose = _resolve_init_pose(args.init_pose, False)
        if (
            report.get("termination_reason") == "completed"
            and args.return_to_init
            and init_pose is not None
            and not stop_file.exists()
        ):
            import subprocess

            print("回放结束，平滑回到初始位姿...", flush=True)
            reset_cmd = [
                "bash",
                str(VQVLA_DIR / "run_vqvla.sh"),
                "reset-pose",
                "--init-pose",
                str(init_pose),
            ]
            if args.take_control:
                reset_cmd.append("--take-control")
            subprocess.call(reset_cmd)
    return 0 if report.get("termination_reason") in ("completed", "deadline", "stop_requested") else 1


def cmd_record_teleop(args: argparse.Namespace) -> int:
    _install_ros_signals()
    import pi05_cup_robot

    argv = [
        "--dataset-dir",
        str(Path(args.dataset_dir).expanduser().resolve()),
        "--prompt",
        args.prompt,
        "--fps",
        str(args.fps),
    ]
    if args.duration is not None:
        argv += ["--duration", str(args.duration)]
    if args.auto_label is not None:
        argv += ["--auto-label", args.auto_label]
    if args.vr_trigger:
        argv.append("--vr-trigger")
    return pi05_cup_robot._cmd_record_teleop(argv)


def _add_common_cloud_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--url", default=argparse.SUPPRESS, help=f"云端推理地址（默认 {DEFAULT_URL}）")
    parser.add_argument("--prompt", default=argparse.SUPPRESS, help=f"英文任务指令（默认 {DEFAULT_PROMPT}）")
    parser.add_argument(
        "--decode-mode",
        choices=("s5t", "greedy"),
        default=argparse.SUPPRESS,
        help="VQ-VLA 解码模式（默认 s5t）",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="VQ-VLA S1 Cloud Inference, RFT Collection & Replay Client")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--decode-mode", choices=("s5t", "greedy"), default="s5t")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("health", "reset", "reset-server", "smoke"):
        sp = sub.add_parser(name)
        _add_common_cloud_args(sp)

    pr = sub.add_parser("reload")
    _add_common_cloud_args(pr)
    pr.add_argument("adapter_path")

    pc = sub.add_parser("check")
    pc.add_argument("--state-space", choices=("cartesian29", "joint25"), default="cartesian29")
    pc.add_argument("--timeout", type=float, default=10.0)

    prp = sub.add_parser("reset-pose")
    prp.add_argument("--init-pose", default=str(DEFAULT_INIT_POSE))
    prp.add_argument("--dry-run", action="store_true")
    prp.add_argument("--take-control", action="store_true")

    ph = sub.add_parser("home")
    ph.add_argument("--duration", type=float, default=4.0)
    ph.add_argument("--take-control", action="store_true")

    pss = sub.add_parser("sdk-stop")
    pss.add_argument("--take-control", action="store_true")

    psp = sub.add_parser("save-pose")
    psp.add_argument("output", type=Path)
    psp.add_argument("--timeout", type=float, default=10.0)
    psp.add_argument("--note", default="")

    for mode in ("dry-run", "execute"):
        ps = sub.add_parser(mode)
        _add_common_cloud_args(ps)
        ps.add_argument("--init-pose", default=str(DEFAULT_INIT_POSE))
        ps.add_argument("--no-reset", action="store_true")
        ps.add_argument("--max-chunks", type=int, default=DEFAULT_MAX_CHUNKS)
        ps.add_argument("--execute-steps", type=int, default=DEFAULT_EXECUTE_STEPS)
        ps.add_argument("--speed", type=float, default=DEFAULT_SPEED)
        ps.add_argument("--cartesian-rate", type=float, default=DEFAULT_CARTESIAN_RATE)
        ps.add_argument("--gripper-rate", type=float, default=DEFAULT_GRIPPER_RATE)
        ps.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_S)
        ps.add_argument("--deadline", type=float, default=DEFAULT_DEADLINE_S)
        ps.add_argument("--seed", type=int, default=0)
        ps.add_argument("--state-type", choices=("current", "desired"), default=None)
        ps.add_argument("--capture-timeout", type=float, default=10.0)
        ps.add_argument("--sync-max-age", type=float, default=6.0, help="云端同步推理最大允许观测年龄（秒，默认 6.0）")
        ps.add_argument("--infer-image-max-width", type=int, default=512, help="上传云端推理的头图最大宽度（本地数据仍存原分辨率，默认 512）")
        ps.add_argument("--take-control", action="store_true")
        ps.add_argument("--unlock-torso", action="store_true")
        ps.add_argument("--unlock-head", action="store_true")
        ps.add_argument("--unlock-right-arm", action="store_true")
        cg = ps.add_mutually_exclusive_group()
        cg.add_argument("--collect", dest="collect", action="store_true", default=None)
        cg.add_argument("--no-collect", dest="collect", action="store_false")
        ps.add_argument("--dataset-dir", default=str(DEFAULT_RFT_DIR))
        ps.add_argument("--dataset-fps", type=float, default=30.0)
        vg = ps.add_mutually_exclusive_group()
        vg.add_argument("--record-video", dest="record_video", action="store_true", default=None)
        vg.add_argument("--no-record-video", dest="record_video", action="store_false")
        ps.add_argument("--video-fps", type=float, default=15.0)
        ps.add_argument("--judge", choices=("auto", "vlm", "heuristic", "none"), default="auto")
        ps.add_argument("--vlm-url", default=None)
        ps.add_argument("--vlm-model", default=None)
        rg = ps.add_mutually_exclusive_group()
        rg.add_argument("--return-to-init", dest="return_to_init", action="store_true", default=True)
        rg.add_argument("--no-return-to-init", dest="return_to_init", action="store_false")

    pl = sub.add_parser("label")
    pl.add_argument("target", help="runs/vqvla-* 目录或 collected_rft 整数 episode 编号")
    pl.add_argument("--success", required=True, choices=("true", "false", "uncertain"))
    pl.add_argument("--takeover", choices=("true", "false"), default=None)
    pl.add_argument("--arm", choices=("left", "right", "both", "none"), default="left")
    pl.add_argument("--prop-layout", default=None)
    pl.add_argument("--notes", default="")
    pl.add_argument("--dataset-dir", type=Path, default=DEFAULT_RFT_DIR)

    pj = sub.add_parser("judge")
    pj.add_argument("target", help="runs/vqvla-* 目录、episode 编号或终帧图片")
    pj.add_argument("--mode", choices=("auto", "vlm", "heuristic"), default="auto")
    pj.add_argument("--prompt", default=None)
    pj.add_argument("--dataset-dir", type=Path, default=DEFAULT_RFT_DIR)
    pj.add_argument("--vlm-url", default=None)
    pj.add_argument("--vlm-model", default=None)

    prep = sub.add_parser("replay")
    prep.add_argument("source", help="parquet 路径、episode 编号或 runs/vqvla-* 目录")
    rmode = prep.add_mutually_exclusive_group(required=True)
    rmode.add_argument("--execute", action="store_true")
    rmode.add_argument("--dry-run", action="store_true")
    prep.add_argument("--dataset-dir", type=Path, default=DEFAULT_RFT_DIR)
    prep.add_argument("--speed", type=float, default=0.8)
    prep.add_argument("--chunk-size", type=int, default=30)
    prep.add_argument("--max-steps", type=int, default=None)
    prep.add_argument("--take-control", action="store_true")
    prep.add_argument("--no-record-video", action="store_true")
    prep.add_argument("--init-pose", default=str(DEFAULT_INIT_POSE))
    rrg = prep.add_mutually_exclusive_group()
    rrg.add_argument("--return-to-init", dest="return_to_init", action="store_true", default=True)
    rrg.add_argument("--no-return-to-init", dest="return_to_init", action="store_false")

    pt = sub.add_parser("record-teleop")
    pt.add_argument("--dataset-dir", type=Path, default=DEFAULT_TELEOP_DIR)
    pt.add_argument("--prompt", default=DEFAULT_PROMPT)
    pt.add_argument("--fps", type=float, default=30.0)
    pt.add_argument("--duration", type=float, default=None)
    pt.add_argument("--auto-label", choices=("success", "fail", "unlabeled"), default=None)
    pt.add_argument("--vr-trigger", action="store_true")

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "health":
        return cmd_health(args.url)
    if args.cmd in ("reset", "reset-server"):
        return cmd_reset_server(args.url)
    if args.cmd == "smoke":
        return cmd_smoke(args.url, args.prompt, args.decode_mode)
    if args.cmd == "reload":
        return cmd_reload(args.url, args.adapter_path)
    if args.cmd == "check":
        return cmd_check(args)
    if args.cmd == "reset-pose":
        return cmd_reset_pose(args)
    if args.cmd == "home":
        return cmd_home(args)
    if args.cmd == "sdk-stop":
        return cmd_sdk_stop(args)
    if args.cmd == "save-pose":
        return cmd_save_pose(args)
    if args.cmd == "label":
        return cmd_label(args)
    if args.cmd == "judge":
        return cmd_judge(args)
    if args.cmd == "replay":
        return cmd_replay(args)
    if args.cmd == "record-teleop":
        return cmd_record_teleop(args)
    args.execute = args.cmd == "execute"
    return cmd_session(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("VQ-VLA 客户端已响应停止信号。", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"VQ-VLA 客户端异常: {exc}", file=sys.stderr)
        sys.exit(1)
