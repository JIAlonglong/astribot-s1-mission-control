#!/usr/bin/env python3
"""Supervise S1 π0.5 real-robot trials, inference server lifecycle, and labels."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "runs"
DEFAULT_DATASET_DIR = PROJECT / "collected_episodes"
ACTIVE = RUNS / ".pi05-cup-active"
LOCK = RUNS / ".pi05-cup.lock"
SERVER_STATE = RUNS / ".pi05-cup-server.json"
def _resolve_deployment() -> Path:
    env_dir = os.environ.get("PI05_S1_SERVER_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    vendored = PROJECT / "vendor/pi05_s1_server"
    if (vendored / ".venv/bin/python").exists():
        return vendored
    legacy = Path("/home/baifuhuang/suheng/pi05_s1_server")
    if (legacy / ".venv/bin/python").exists():
        return legacy
    return vendored


def _resolve_default_checkpoint(deployment: Path) -> Path:
    env_ckpt = os.environ.get("PI05_CHECKPOINT")
    if env_ckpt:
        return Path(env_ckpt).expanduser()
    local_weights = PROJECT / "weights/pi05_lumo_flex/112088"
    if (local_weights / "model.safetensors").exists():
        return local_weights
    legacy_ckpt = deployment / "ckpts/pi05_lumo_flex/112088"
    if legacy_ckpt.exists():
        return legacy_ckpt
    return local_weights


def _resolve_openpi_data_home(deployment: Path) -> Path:
    env_cache = os.environ.get("OPENPI_DATA_HOME")
    if env_cache:
        return Path(env_cache).expanduser()
    for candidate in (
        deployment / ".cache",
        deployment / "tokenizer_cache",
        PROJECT / "vendor/pi05_s1_server/tokenizer_cache",
    ):
        if (candidate / "big_vision/paligemma_tokenizer.model").exists():
            return candidate
    return PROJECT / "vendor/pi05_s1_server/tokenizer_cache"


DEPLOYMENT = _resolve_deployment()
DEFAULT_CHECKPOINT = _resolve_default_checkpoint(DEPLOYMENT)
DEFAULT_POSE_FILE = PROJECT / "configs/init_pose_lumo_flex.json"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18765
DEFAULT_DEVICE = "cuda:0"
DEFAULT_PROMPT = "put the purple block into the cup."
PURPLE_CUP_PROMPT = "Pick up the purple block and put it to the left of the cup."
PICKUP_PROMPT = "Pick up the purple block."
DEFAULT_ROLLOUT_SECONDS = 50.0
DEFAULT_EXECUTE_STEPS = 25
DEFAULT_ROLLOUT_SPEED = 0.6
DEFAULT_FPS = 30.0
DEFAULT_GRIPPER_RATE = 200.0
DEFAULT_ARM_RATE = 0.8
DEFAULT_SETTLE_S = 0.05
DEFAULT_CAM_DELAY = 0.0
DEFAULT_MAX_CHUNKS = 64
DEFAULT_SEED = 11
SERVER_START_TIMEOUT_S = 120.0


class StopRequested(Exception):
    pass


def save_json(path: Path, record: Any) -> None:
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def active_session() -> Optional[Path]:
    try:
        text = ACTIVE.read_text(encoding="utf-8").strip()
        return Path(text) if text else None
    except FileNotFoundError:
        return None


def base_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.pop("ROS_HOSTNAME", None)
    env.setdefault("ROS_MASTER_URI", "http://192.168.0.10:11311")
    env.setdefault("ROS_IP", "192.168.0.20")
    env.setdefault("ROBOT_TYPE", "S1")
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OPENPI_DATA_HOME=str(_resolve_openpi_data_home(DEPLOYMENT)),
        PYTHONUNBUFFERED="1",
    )
    return env


def _terminate_process_group(proc: subprocess.Popen, grace_s: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.wait(timeout=5.0)


def probe_health(url: str, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(url.rstrip("/") + "/health", timeout=timeout) as response:
            return json.load(response)
    except (URLError, TimeoutError, OSError, ValueError):
        return None


def validate_health(
    health: Dict[str, Any],
    checkpoint: Optional[Path],
    device: Optional[str],
    norm_stats: Optional[Path],
    require_rtc: bool,
) -> None:
    if not health.get("ready"):
        raise RuntimeError(f"推理服务未就绪: {health}")
    if health.get("action_space") not in ("absolute_joint25", "absolute_cartesian29"):
        raise RuntimeError(f"推理服务 action_space 不受支持: {health.get('action_space')}")
    if checkpoint is not None:
        actual_ckpt = Path(str(health.get("checkpoint", ""))).resolve()
        expected_ckpt = checkpoint.expanduser().resolve()
        if actual_ckpt != expected_ckpt:
            raise RuntimeError(
                f"已有推理服务加载的是 {actual_ckpt}，与请求的 {expected_ckpt} 不一致。"
                "请先停止旧服务或更换 --port。"
            )
    if device is not None and health.get("device") != device:
        raise RuntimeError(
            f"已有推理服务运行在 {health.get('device')}，与请求的 {device} 不一致。"
        )
    if norm_stats is not None:
        actual_norm = health.get("norm_stats")
        if not actual_norm or Path(str(actual_norm)).resolve() != norm_stats.expanduser().resolve():
            raise RuntimeError("已有推理服务的 --norm-stats 与请求不一致。")
    if require_rtc:
        if health.get("action_space") != "absolute_joint25" or health.get("rtc") != "joint25_guidance_v1":
            raise RuntimeError("启用 --rtc 需要 joint25 权重且服务端支持 joint25_guidance_v1。")


def wait_for_server(
    url: str,
    server: subprocess.Popen,
    checkpoint: Path,
    device: str,
    norm_stats: Optional[Path],
    require_rtc: bool,
    stop_pending,
    timeout_s: float = SERVER_START_TIMEOUT_S,
) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if stop_pending():
            raise StopRequested()
        rc = server.poll()
        if rc is not None:
            if rc == 137 or rc == -9:
                raise RuntimeError(
                    "π0.5 服务被 SIGKILL 终止（可能内存/显存 OOM），请查看 server.log。"
                )
            raise RuntimeError(f"π0.5 服务加载失败（退出码 {rc}），请查看 server.log。")
        health = probe_health(url, timeout=0.5)
        if health is not None:
            validate_health(health, checkpoint, device, norm_stats, require_rtc)
            return health
        time.sleep(0.2)
    raise RuntimeError(f"等待 π0.5 服务就绪超时（{timeout_s:.0f}s），请查看 server.log。")


def ensure_server(
    *,
    url: str,
    host: str,
    port: int,
    checkpoint: Path,
    device: str,
    norm_stats: Optional[Path],
    require_rtc: bool,
    external_url: bool,
    log_path: Path,
    env: Dict[str, str],
    stop_pending,
) -> Tuple[Optional[subprocess.Popen], Dict[str, Any], bool]:
    """Reuse an existing matching server, or start a managed server process."""
    existing = probe_health(url, timeout=1.0)
    if existing is not None:
        validate_health(
            existing,
            None if external_url else checkpoint,
            None if external_url else device,
            norm_stats,
            require_rtc,
        )
        print(f"复用已有推理服务 {url} ({existing.get('checkpoint')})", flush=True)
        return None, existing, True

    if external_url:
        raise RuntimeError(f"无法连接指定的外部推理服务 {url}")

    checkpoint = checkpoint.expanduser().resolve()
    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"权重文件不存在: {checkpoint / 'model.safetensors'}")

    # Verify port is free before launching.
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((host, port))
        except OSError as exc:
            raise RuntimeError(
                f"端口 {host}:{port} 已被非健康进程占用，请释放端口或传 --port。"
            ) from exc

    cmd = [
        "bash",
        str(DEPLOYMENT / "start_server.sh"),
        "--checkpoint",
        str(checkpoint),
        "--device",
        device,
        "--host",
        host,
        "--port",
        str(port),
    ]
    if norm_stats is not None:
        cmd += ["--norm-stats", str(norm_stats.expanduser().resolve())]

    print(f"启动 π0.5 推理服务 ({checkpoint.parent.name}/{checkpoint.name}) ...", flush=True)
    stream = log_path.open("w", encoding="utf-8")
    try:
        server = subprocess.Popen(
            cmd,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        stream.close()

    try:
        health = wait_for_server(
            url, server, checkpoint, device, norm_stats, require_rtc, stop_pending
        )
    except BaseException:
        _terminate_process_group(server)
        raise
    return server, health, False


def start_rosbag_sidecar(bag_path: Path, log_path: Path, env: Dict[str, str]) -> subprocess.Popen:
    stream = log_path.open("w", encoding="utf-8")
    try:
        return subprocess.Popen(
            ["bash", str(PROJECT / "view.sh"), "record", str(bag_path)],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        stream.close()


def stop_rosbag_sidecar(proc: Optional[subprocess.Popen]) -> None:
    if proc is None or proc.poll() is not None:
        return
    # Send SIGINT so rosbag cleanly flushes and indexes the .bag file.
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    except OSError:
        proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=8.0)
    except subprocess.TimeoutExpired:
        _terminate_process_group(proc, grace_s=3.0)


def _kill_matching_processes(patterns: List[str]) -> List[int]:
    """Terminate lingering trial helper processes without touching unrelated sessions."""
    my_pid = os.getpid()
    killed: List[int] = []
    for pattern in patterns:
        res = subprocess.run(
            ["pgrep", "-f", pattern],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        for line in res.stdout.splitlines():
            line = line.strip()
            if not line.isdigit():
                continue
            pid = int(line)
            if pid == my_pid:
                continue
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
                killed.append(pid)
            except OSError:
                try:
                    os.kill(pid, signal.SIGTERM)
                    killed.append(pid)
                except OSError:
                    pass
    if killed:
        time.sleep(1.5)
        for pid in killed:
            try:
                os.kill(pid, 0)
            except OSError:
                continue
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except OSError:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
    return killed


def request_stop(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="stop.sh")
    parser.add_argument("--all", action="store_true", help="同时停止常驻 π0.5 推理服务")
    parser.add_argument("--reset", action="store_true", help="停止后平滑回到初始抓放位姿并停机")
    parser.add_argument("--home", action="store_true", help="停止后回到 SDK 默认 home 位姿并停机")
    parser.add_argument(
        "--sdk-stop",
        action="store_true",
        help="显式调用 SDK stop_robot()（参考 999-stop_robot.py）",
    )
    parser.add_argument("--init-pose", default=str(DEFAULT_POSE_FILE))
    parser.add_argument("--take-control", action="store_true")
    args = parser.parse_args(argv or [])

    RUNS.mkdir(exist_ok=True)
    had_active = False
    with LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            had_active = True
        else:
            ACTIVE.unlink(missing_ok=True)

    if had_active:
        run = active_session()
        if run is None:
            print("试跑会话正在切换，尝试等待退出...", file=sys.stderr)
        else:
            (run / "stop.request").touch()
            print(f"已请求停止当前试跑，日志目录 {run}", flush=True)
            deadline = time.monotonic() + 15.0
            while active_session() == run:
                if time.monotonic() >= deadline:
                    print("进程等待超时，正在清理残留子进程...", file=sys.stderr)
                    break
                time.sleep(0.1)
            if active_session() != run:
                print("试跑进程已安全退出。", flush=True)
    else:
        print("当前没有运行中的杯旁试跑会话。", flush=True)

    # Clean up any orphaned jialong robot/rosbag processes.
    lingering = _kill_matching_processes(
        [
            str(PROJECT / "scripts" / "pi05_cup_robot.py"),
            f"rosbag record.*{RUNS}",
        ]
    )
    if lingering:
        print(f"已清理残留进程 PID: {lingering}", flush=True)

    if args.all:
        cmd_server(["stop"])

    if args.sdk_stop:
        cmd = ["bash", str(PROJECT / "scripts" / "pi05_cup_robot.sh"), "sdk-stop"]
        if args.take_control:
            cmd.append("--take-control")
        rc = subprocess.call(cmd, env=base_env())
        if rc != 0:
            return rc

    if args.home:
        return cmd_home(["--take-control"] if args.take_control else [])
    if args.reset:
        reset_args = ["--init-pose", args.init_pose]
        if args.take_control:
            reset_args.append("--take-control")
        return cmd_reset(reset_args)
    return 0


def cmd_reset(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(prog="run.sh reset")
    parser.add_argument("--init-pose", default=str(DEFAULT_POSE_FILE))
    parser.add_argument("--take-control", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    RUNS.mkdir(exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="pi05-reset-", dir=RUNS))
    cmd = [
        "bash",
        str(PROJECT / "scripts" / "pi05_cup_robot.sh"),
        "pose",
        str(tmp_dir),
        "--dry-run" if args.dry_run else "--execute",
        "--init-pose",
        str(Path(args.init_pose).expanduser().resolve()),
    ]
    if args.take_control:
        cmd.append("--take-control")
    rc = subprocess.call(cmd, env=base_env())
    if rc == 0:
        print(f"复位完成，记录保存在 {tmp_dir}")
    return rc


def cmd_home(argv: List[str]) -> int:
    cmd = ["bash", str(PROJECT / "scripts" / "pi05_cup_robot.sh"), "home"] + argv
    return subprocess.call(cmd, env=base_env())


def supervise_robot_process(
    log_path: Path,
    command: List[str],
    env: Dict[str, str],
    stop_pending,
    watchdog_limit_s: float,
) -> int:
    """Supervise the ROS/SDK child while letting its internal monotonic deadline act first."""
    if stop_pending():
        raise StopRequested()
    print(f"日志 {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as stream:
        child = subprocess.Popen(
            command,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + watchdog_limit_s
        stop_forwarded = False
        try:
            while child.poll() is None:
                if stop_pending() and not stop_forwarded:
                    stop_forwarded = True
                    try:
                        os.killpg(os.getpgid(child.pid), signal.SIGTERM)
                    except OSError:
                        child.terminate()
                if time.monotonic() >= deadline:
                    print(
                        f"安全看门狗超时（{watchdog_limit_s:.0f}s），强制请求 SDK 进程退出。",
                        flush=True,
                    )
                    _terminate_process_group(child, grace_s=5.0)
                    return 124
                time.sleep(0.05)
            return child.returncode
        finally:
            if child.poll() is None:
                _terminate_process_group(child, grace_s=5.0)


def _resolve_init_pose(spec: Optional[str], no_reset: bool) -> Optional[Path]:
    if no_reset or spec is None:
        return None
    if spec.strip().lower() in ("none", "current", "skip", ""):
        return None
    return Path(spec).expanduser().resolve()


def run_trial(args: argparse.Namespace) -> int:
    RUNS.mkdir(exist_ok=True)
    execute = bool(args.execute)
    if args.prompt:
        prompt = args.prompt
    elif args.pickup_only:
        prompt = PICKUP_PROMPT
    elif args.purple:
        prompt = PURPLE_CUP_PROMPT
    else:
        prompt = DEFAULT_PROMPT

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    norm_stats = Path(args.norm_stats).expanduser().resolve() if args.norm_stats else None
    init_pose = _resolve_init_pose(args.init_pose, args.no_reset)
    external_url = args.url is not None
    url = args.url.rstrip("/") if args.url else f"http://{args.host}:{args.port}"
    max_chunks = args.max_chunks if execute else min(args.max_chunks, 1)
    record_video = args.record_video if args.record_video is not None else execute
    collect_dataset = args.collect if args.collect is not None else execute
    dataset_dir = Path(args.dataset_dir).expanduser().resolve() if collect_dataset else None

    with LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("已存在杯旁试跑会话，请先等待结束或执行 stop.sh。") from None

        run = Path(tempfile.mkdtemp(prefix="pi05-cup-trial-", dir=RUNS))
        print(f"日志目录 {run}", flush=True)
        interrupted = False

        def on_signal(_signum, _frame):
            nonlocal interrupted
            interrupted = True

        def stop_pending() -> bool:
            return interrupted or (run / "stop.request").exists()

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, on_signal)

        pending_active = run / "active.path"
        pending_active.write_text(str(run) + "\n", encoding="utf-8")
        pending_active.replace(ACTIVE)

        env = base_env()
        server: Optional[subprocess.Popen] = None
        reused_server = False
        bag_proc: Optional[subprocess.Popen] = None
        outcome = "error"
        episode_summary: Dict[str, Any] = {}
        vlm_judgment: Optional[Dict[str, Any]] = None
        dataset_episode: Optional[Dict[str, Any]] = None
        try:
            server, health, reused_server = ensure_server(
                url=url,
                host=args.host,
                port=args.port,
                checkpoint=checkpoint,
                device=args.device,
                norm_stats=norm_stats,
                require_rtc=args.rtc,
                external_url=external_url,
                log_path=run / "server.log",
                env=env,
                stop_pending=stop_pending,
            )
            save_json(run / "health.json", health)

            if args.keep_server and server is not None:
                save_json(
                    SERVER_STATE,
                    {
                        "pid": server.pid,
                        "url": url,
                        "checkpoint": str(checkpoint),
                        "device": args.device,
                        "log": str(run / "server.log"),
                    },
                )

            if args.record_bag:
                bag_path = run / "recording.bag"
                print(f"启动 ROS bag 录制: {bag_path}", flush=True)
                bag_proc = start_rosbag_sidecar(bag_path, run / "rosbag.log", env)
                time.sleep(0.5)

            sdk_cmd = [
                "bash",
                str(PROJECT / "scripts" / "pi05_cup_robot.sh"),
                "session",
                "--run-dir",
                str(run),
                "--url",
                url,
                "--prompt",
                prompt,
                "--execute" if execute else "--dry-run",
                "--seed",
                str(args.seed),
                "--max-chunks",
                str(max_chunks),
                "--execute-steps",
                str(args.execute_steps),
                "--fps",
                str(args.fps),
                "--speed",
                str(args.speed),
                "--arm-rate",
                str(args.arm_rate),
                "--gripper-rate",
                str(args.gripper_rate),
                "--settle-s",
                str(args.settle_s),
                "--cam-delay",
                str(args.cam_delay),
                "--capture-timeout",
                str(args.capture_timeout),
                "--deadline-seconds",
                str(args.duration),
                "--stop-file",
                str(run / "stop.request"),
            ]
            if init_pose is not None:
                sdk_cmd += ["--init-pose", str(init_pose)]
            if args.state_type:
                sdk_cmd += ["--state-type", args.state_type]
            if args.take_control:
                sdk_cmd.append("--take-control")
            if args.rtc:
                sdk_cmd += [
                    "--rtc",
                    "--rtc-lead",
                    str(args.rtc_lead),
                    "--rtc-lead-s",
                    str(args.rtc_lead_s),
                    "--rtc-guidance",
                    str(args.rtc_guidance),
                    "--rtc-max-age",
                    str(args.rtc_max_age),
                ]
            if record_video:
                sdk_cmd += ["--record-video", "--video-fps", str(args.video_fps)]
            if dataset_dir is not None:
                sdk_cmd += ["--dataset-dir", str(dataset_dir), "--dataset-fps", str(args.dataset_fps)]
            if args.unlock_chassis:
                sdk_cmd.append("--unlock-chassis")
            if args.torso_mode == "locked":
                sdk_cmd.append("--lock-torso")
            elif args.torso_mode == "free":
                sdk_cmd.append("--unlock-torso")
            else:
                sdk_cmd += [
                    "--clamp-torso",
                    "--torso-max-pitch",
                    str(args.torso_max_pitch),
                    "--torso-max-yaw",
                    str(args.torso_max_yaw),
                ]
            if args.unlock_head:
                sdk_cmd.append("--unlock-head")

            print(
                f"启动{'真机' if execute else 'dry-run'} | "
                f"steps={args.execute_steps}, speed={args.speed}, gripper_rate={args.gripper_rate:.0f}, "
                f"rtc={'on' if args.rtc else 'off'}, deadline={args.duration:.1f}s, "
                f"collect={'on' if dataset_dir else 'off'}, judge={args.judge}",
                flush=True,
            )
            print(f"任务: {prompt}", flush=True)
            print(f"起始位: {init_pose if init_pose else '保持当前位姿（跳过复位）'}", flush=True)
            if dataset_dir is not None:
                print(f"数据采集目录: {dataset_dir}", flush=True)

            # Parent watchdog adds ample margin for reset + post-stop H.264 video muxing;
            # the exact rollout deadline is enforced inside the 250 Hz control thread.
            watchdog_s = max(args.duration + 90.0, 120.0)
            status = supervise_robot_process(
                run / "rollout.log", sdk_cmd, env, stop_pending, watchdog_s
            )

            summary_path = run / "rollout" / "episode_summary.json"
            if summary_path.is_file():
                episode_summary = json.loads(summary_path.read_text(encoding="utf-8"))
                outcome = str(episode_summary.get("termination_reason", "error"))
                dataset_episode = episode_summary.get("dataset_episode")
            elif status == 124:
                outcome = "deadline"
            elif stop_pending():
                outcome = "stop_requested"
            elif status == 0 and (run / "prediction.json").is_file():
                outcome = "completed"

            # Automatic VLM / visual success judgment on the final frame captured BEFORE return-to-init.
            snaps = episode_summary.get("snapshots") or {}
            final_img_str = snaps.get("final_head_jpg") or (
                str(run / "final_head.jpg") if (run / "final_head.jpg").is_file() else None
            )
            init_img_str = snaps.get("init_head_jpg") or (
                str(run / "init_head.jpg") if (run / "init_head.jpg").is_file() else None
            )
            if execute and args.judge != "none" and final_img_str and Path(final_img_str).is_file():
                try:
                    import episode_judge

                    vlm_judgment = episode_judge.judge_episode(
                        Path(final_img_str),
                        prompt,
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
                        f"(method={vlm_judgment.get('method')}, "
                        f"confidence={vlm_judgment.get('confidence', 0.0):.2f}) | "
                        f"{vlm_judgment.get('reason', '')}",
                        flush=True,
                    )
                    if dataset_dir is not None and isinstance(dataset_episode, dict):
                        import rollout_dataset

                        dataset_episode = rollout_dataset.update_episode_record(
                            dataset_dir,
                            int(dataset_episode["episode_index"]),
                            vlm_judgment=vlm_judgment,
                        )
                except Exception as judge_exc:
                    vlm_judgment = {
                        "method": args.judge,
                        "success": None,
                        "confidence": 0.0,
                        "reason": f"自动判定异常: {judge_exc}",
                        "judged_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    print(f"警告: 自动判定失败: {judge_exc}", file=sys.stderr, flush=True)

            if outcome in ("completed", "deadline", "stop_requested"):
                if outcome == "deadline":
                    print(f"已到 {args.duration:.1f}s 截止并安全停机。", flush=True)
                elif outcome == "stop_requested":
                    print("本次试跑已按停止请求安全结束。", flush=True)
                if (
                    execute
                    and args.return_to_init
                    and init_pose is not None
                    and outcome in ("completed", "deadline")
                    and not stop_pending()
                ):
                    print("回合结束，平滑回到初始位姿...", flush=True)
                    reset_cmd = [
                        "bash",
                        str(PROJECT / "scripts" / "pi05_cup_robot.sh"),
                        "pose",
                        str(run),
                        "--execute",
                        "--init-pose",
                        str(init_pose),
                    ]
                    if args.take_control:
                        reset_cmd.append("--take-control")
                    subprocess.call(reset_cmd, env=env)
                return 0
            if outcome == "takeover":
                print("本次试跑因控制权转移/人工接管结束，请复核日志。", file=sys.stderr, flush=True)
                return 0
            raise RuntimeError(f"SDK 回合退出码 {status}，请查看 {run / 'rollout.log'}。")
        except StopRequested:
            outcome = "stop_requested"
            print("本次试跑已结束。", flush=True)
            return 0
        finally:
            try:
                stop_rosbag_sidecar(bag_proc)
                if server is not None and not reused_server and not args.keep_server:
                    _terminate_process_group(server, grace_s=5.0)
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
                    "prompt": prompt,
                    "checkpoint": str(checkpoint),
                    "init_pose": str(init_pose) if init_pose is not None else None,
                    "parameters": {
                        "execute_steps": args.execute_steps,
                        "speed": args.speed,
                        "fps": args.fps,
                        "gripper_rate": args.gripper_rate,
                        "arm_rate": args.arm_rate,
                        "settle_s": args.settle_s,
                        "cam_delay": args.cam_delay,
                        "rtc": args.rtc,
                        "duration_s": args.duration,
                        "seed": args.seed,
                        "collect_dataset": bool(dataset_dir is not None),
                        "dataset_dir": str(dataset_dir) if dataset_dir is not None else None,
                        "judge_mode": args.judge,
                    },
                    "takeover_detected": bool(episode_summary.get("takeover_detected", False)),
                    "chunks_completed": episode_summary.get("chunks_completed", 0),
                    "sdk_commands_total": episode_summary.get("sdk_commands_total", 0),
                    "timing": episode_summary.get("timing"),
                    "video": episode_summary.get("video"),
                    "snapshots": episode_summary.get("snapshots"),
                    "dataset_dir": str(dataset_dir) if dataset_dir is not None else None,
                    "dataset_episode": dataset_episode,
                    "bag": str(run / "recording.bag") if args.record_bag else None,
                    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                save_json(run / "session_result.json", result_record)
            finally:
                ACTIVE.unlink(missing_ok=True)


def cmd_check(argv: List[str]) -> int:
    cmd = ["bash", str(PROJECT / "scripts" / "pi05_cup_robot.sh"), "check"] + argv
    return subprocess.call(cmd, env=base_env())


def cmd_record_teleop(argv: List[str]) -> int:
    cmd = ["bash", str(PROJECT / "scripts" / "pi05_cup_robot.sh"), "record-teleop"] + argv
    return subprocess.call(cmd, env=base_env())


def cmd_save_pose(argv: List[str]) -> int:
    cmd = ["bash", str(PROJECT / "scripts" / "pi05_cup_robot.sh"), "save-pose"] + argv
    return subprocess.call(cmd, env=base_env())


def cmd_label(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(prog="run.sh label")
    parser.add_argument(
        "target",
        help="试跑日志目录 runs/pi05-cup-trial-* 或数据集整数 episode 编号（如 0）",
    )
    parser.add_argument(
        "--success",
        required=True,
        choices=("true", "false", "uncertain"),
        help="现场人工判定结果",
    )
    parser.add_argument(
        "--takeover",
        choices=("true", "false"),
        default=None,
        help="是否有人工接管",
    )
    parser.add_argument(
        "--arm",
        choices=("left", "right", "both", "none"),
        default=None,
        help="本次实际尝试抓取的手臂",
    )
    parser.add_argument("--prop-layout", default=None, help="道具摆放说明")
    parser.add_argument("--notes", default="", help="补充观察记录")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="数据集目录（当 target 为 episode 编号或同步更新 manifest 时使用）",
    )
    args = parser.parse_args(argv)

    human_label = {
        "verdict": args.success,
        "arm_used": args.arm,
        "prop_layout": args.prop_layout,
        "notes": args.notes,
        "labeled_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    mapping = {"true": True, "false": False, "uncertain": None}

    if str(args.target).isdigit():
        import rollout_dataset

        ep_idx = int(args.target)
        ds_dir = args.dataset_dir.expanduser().resolve()
        updated = rollout_dataset.update_episode_record(
            ds_dir, ep_idx, human_judgment=human_label
        )
        print(
            f"已更新数据集人工标签: episode_{ep_idx:06d} -> final_verdict={updated['final_verdict']} "
            f"(eligible_for_rft={updated['eligible_for_rft']})"
        )
        run_dir_str = updated.get("run_dir")
        if run_dir_str and (Path(run_dir_str) / "session_result.json").is_file():
            result_path = Path(run_dir_str) / "session_result.json"
            record = json.loads(result_path.read_text(encoding="utf-8"))
            record["semantic_success"] = mapping[args.success]
            record["final_verdict"] = updated["final_verdict"]
            record["verdict_source"] = updated["verdict_source"]
            if args.takeover is not None:
                record["human_takeover"] = args.takeover == "true"
            record["human_label"] = human_label
            record["dataset_episode"] = updated
            save_json(result_path, record)
            print(f"已同步更新会话记录: {result_path}")
        return 0

    run_dir = Path(args.target).expanduser().resolve()
    result_path = run_dir / "session_result.json"
    if not result_path.is_file():
        raise FileNotFoundError(f"未找到 {result_path}")
    record = json.loads(result_path.read_text(encoding="utf-8"))
    record["semantic_success"] = mapping[args.success]
    if args.takeover is not None:
        record["human_takeover"] = args.takeover == "true"
    record["human_label"] = human_label

    ds_ep = record.get("dataset_episode")
    if isinstance(ds_ep, dict) and "episode_index" in ds_ep:
        ds_dir_str = record.get("dataset_dir")
        ds_dir = (
            Path(ds_dir_str)
            if ds_dir_str
            else (
                Path(ds_ep["parquet"]).parents[2]
                if ds_ep.get("parquet")
                else args.dataset_dir.expanduser().resolve()
            )
        )
        if (ds_dir / "meta" / "episode_records.jsonl").is_file():
            import rollout_dataset

            updated = rollout_dataset.update_episode_record(
                ds_dir, int(ds_ep["episode_index"]), human_judgment=human_label
            )
            record["dataset_episode"] = updated
            record["final_verdict"] = updated["final_verdict"]
            record["verdict_source"] = updated["verdict_source"]
            print(
                f"已同步更新数据集与 manifest: episode_{int(ds_ep['episode_index']):06d} "
                f"(eligible_for_rft={updated['eligible_for_rft']})"
            )
    else:
        if mapping[args.success] is not None:
            record["final_verdict"] = mapping[args.success]
            record["verdict_source"] = "human"

    save_json(result_path, record)
    print(f"已更新人工标签: {result_path}")
    return 0


def cmd_judge(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(prog="run.sh judge")
    parser.add_argument(
        "target",
        help="试跑日志目录、数据集 episode 编号（如 0）或终帧图像路径",
    )
    parser.add_argument("--mode", choices=("auto", "vlm", "heuristic"), default="auto")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--vlm-url", default=None)
    parser.add_argument("--vlm-model", default=None)
    args = parser.parse_args(argv)

    import episode_judge
    import rollout_dataset

    final_img: Optional[Path] = None
    init_img: Optional[Path] = None
    prompt = args.prompt or DEFAULT_PROMPT
    run_dir: Optional[Path] = None
    ds_dir: Optional[Path] = None
    ep_idx: Optional[int] = None

    if str(args.target).isdigit():
        ep_idx = int(args.target)
        ds_dir = args.dataset_dir.expanduser().resolve()
        rows = rollout_dataset._read_jsonl(ds_dir / "meta" / "episode_records.jsonl")
        rec = next((r for r in rows if int(r["episode_index"]) == ep_idx), None)
        if rec is None:
            raise FileNotFoundError(f"未在 {ds_dir} 中找到 episode {ep_idx}")
        final_img = Path(rec["final_head_jpg"])
        init_img = Path(rec["init_head_jpg"]) if rec.get("init_head_jpg") else None
        if args.prompt is None and rec.get("prompt"):
            prompt = str(rec["prompt"])
        if rec.get("run_dir"):
            run_dir = Path(rec["run_dir"])
    else:
        p = Path(args.target).expanduser().resolve()
        if p.is_file():
            final_img = p
        elif p.is_dir():
            run_dir = p
            sr_path = p / "session_result.json"
            if sr_path.is_file():
                sr = json.loads(sr_path.read_text(encoding="utf-8"))
                if args.prompt is None and sr.get("prompt"):
                    prompt = str(sr["prompt"])
                snaps = sr.get("snapshots") or {}
                if snaps.get("final_head_jpg"):
                    final_img = Path(snaps["final_head_jpg"])
                if snaps.get("init_head_jpg"):
                    init_img = Path(snaps["init_head_jpg"])
                ds_ep = sr.get("dataset_episode")
                if isinstance(ds_ep, dict) and "episode_index" in ds_ep:
                    ep_idx = int(ds_ep["episode_index"])
                    ds_dir = Path(sr.get("dataset_dir") or args.dataset_dir).expanduser().resolve()
            if final_img is None and (p / "final_head.jpg").is_file():
                final_img = p / "final_head.jpg"
            if init_img is None and (p / "init_head.jpg").is_file():
                init_img = p / "init_head.jpg"
        else:
            raise FileNotFoundError(f"未找到目标: {args.target}")

    if final_img is None or not final_img.is_file():
        raise FileNotFoundError(f"未找到终帧图像 final_head.jpg ({args.target})")

    verdict = episode_judge.judge_episode(
        final_img,
        prompt,
        init_image=init_img if (init_img and init_img.is_file()) else None,
        mode=args.mode,
        vlm_url=args.vlm_url,
        vlm_model=args.vlm_model,
    )
    print(json.dumps(verdict, ensure_ascii=False, indent=2, allow_nan=False))

    updated_ep = None
    if ds_dir is not None and ep_idx is not None and (ds_dir / "meta" / "episode_records.jsonl").is_file():
        updated_ep = rollout_dataset.update_episode_record(ds_dir, ep_idx, vlm_judgment=verdict)
    if run_dir is not None and (run_dir / "session_result.json").is_file():
        sr_path = run_dir / "session_result.json"
        sr = json.loads(sr_path.read_text(encoding="utf-8"))
        sr["vlm_judgment"] = verdict
        sr["auto_success"] = verdict.get("success") if isinstance(verdict.get("success"), bool) else None
        if updated_ep is not None:
            sr["dataset_episode"] = updated_ep
            sr["final_verdict"] = updated_ep["final_verdict"]
            sr["verdict_source"] = updated_ep["verdict_source"]
        elif sr.get("semantic_success") is None:
            sr["final_verdict"] = sr["auto_success"]
            sr["verdict_source"] = str(verdict.get("method", "vlm"))
        save_json(sr_path, sr)
    return 0


def _render_replay_comparison_png(
    saved_commands_path: Path,
    measured_jsonl: Path,
    output_png: Path,
) -> Optional[Path]:
    """Render a side-by-side trajectory comparison PNG using OpenCV (no matplotlib required)."""
    import cv2
    import numpy as np
    import rollout_dataset

    if not measured_jsonl.is_file():
        return None
    loaded = rollout_dataset.load_episode_actions(saved_commands_path)
    saved_cmd = loaded["commands"]
    meas_rows = []
    for line in measured_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            meas_rows.append(json.loads(line))
    if len(meas_rows) < 2 or len(saved_cmd) < 2:
        return None

    meas = np.asarray([r["state"] for r in meas_rows], dtype=np.float64)
    t_meas = np.asarray([r["monotonic_time"] for r in meas_rows], dtype=np.float64)
    t_meas = (t_meas - t_meas[0]) / max(t_meas[-1] - t_meas[0], 1e-6)
    t_saved = np.linspace(0.0, 1.0, len(saved_cmd))

    panels = [
        ("Left Arm J1-J4 (rad) | dashed=saved cmd, solid=replayed meas", [7, 8, 9, 10]),
        ("Right Arm J1-J4 (rad) | dashed=saved cmd, solid=replayed meas", [15, 16, 17, 18]),
        ("Grippers L(14) & R(22) (0=open, 100=closed)", [14, 22]),
    ]
    colors = [(220, 60, 60), (40, 150, 40), (40, 90, 220), (190, 110, 20)]
    W, panel_h = 1100, 230
    H = panel_h * len(panels) + 30
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 70, 25, 34, 28
    plot_w = W - pad_l - pad_r
    plot_h = panel_h - pad_t - pad_b

    for p_idx, (title, idxs) in enumerate(panels):
        y0 = p_idx * panel_h + 10
        cv2.putText(canvas, title, (pad_l, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.rectangle(
            canvas,
            (pad_l, y0 + pad_t),
            (pad_l + plot_w, y0 + pad_t + plot_h),
            (210, 210, 210),
            1,
        )
        vals = np.concatenate([saved_cmd[:, idxs].ravel(), meas[:, idxs].ravel()])
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        span = max(vmax - vmin, 1e-3)
        vmin -= 0.08 * span
        vmax += 0.08 * span
        cv2.putText(canvas, f"{vmax:.2f}", (6, y0 + pad_t + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1)
        cv2.putText(canvas, f"{vmin:.2f}", (6, y0 + pad_t + plot_h), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1)

        def to_xy(ts: np.ndarray, ys: np.ndarray) -> np.ndarray:
            xs = pad_l + (ts * plot_w).astype(np.int32)
            py = y0 + pad_t + ((vmax - ys) / (vmax - vmin) * plot_h).astype(np.int32)
            return np.stack([xs, np.clip(py, y0 + pad_t, y0 + pad_t + plot_h)], axis=1)

        for c_i, j_idx in enumerate(idxs):
            col = colors[c_i % len(colors)]
            pts_saved = to_xy(t_saved, saved_cmd[:, j_idx])
            # Draw saved command as dotted segments
            step = max(1, len(pts_saved) // 160)
            for k in range(0, len(pts_saved) - step, step * 2):
                cv2.line(canvas, tuple(pts_saved[k]), tuple(pts_saved[k + step]), col, 1, cv2.LINE_AA)
            pts_meas = to_xy(t_meas, meas[:, j_idx])
            cv2.polylines(canvas, [pts_meas], False, col, 2, cv2.LINE_AA)

    cv2.imwrite(str(output_png), canvas)
    return output_png


def cmd_replay(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(prog="run.sh replay")
    parser.add_argument(
        "source",
        help="要读取并回放的数据源：parquet 路径、数据集 episode 编号（如 0）或试跑目录 runs/pi05-cup-trial-*",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true", help="真机回放已保存动作轨迹")
    mode.add_argument("--dry-run", action="store_true", help="仅读取 parquet 并校验轨迹连续性与速度限制")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--speed", type=float, default=0.8, help="回放倍速 (0, 1]（默认 0.8）")
    parser.add_argument("--arm-rate", type=float, default=1.0)
    parser.add_argument("--gripper-rate", type=float, default=220.0)
    parser.add_argument("--chunk-size", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--capture-timeout", type=float, default=10.0)
    parser.add_argument("--take-control", action="store_true")
    parser.add_argument("--no-record-video", action="store_true")
    parser.add_argument("--video-fps", type=float, default=15.0)
    parser.add_argument("--init-pose", default=str(DEFAULT_POSE_FILE))
    ret_group = parser.add_mutually_exclusive_group()
    ret_group.add_argument("--return-to-init", dest="return_to_init", action="store_true", default=True)
    ret_group.add_argument("--no-return-to-init", dest="return_to_init", action="store_false")
    args = parser.parse_args(argv)

    import rollout_dataset

    ds_dir = args.dataset_dir.expanduser().resolve()
    # First verify readback integrity when source is an episode index in dataset_dir.
    if str(args.source).isdigit() and (ds_dir / "meta" / "info.json").is_file():
        ep_idx = int(args.source)
        ver = rollout_dataset.verify_episode_dataset(ds_dir, ep_idx)
        print(
            f"数据集回读校验通过: episode_{ep_idx:06d} | {ver['frames']} 帧 @ {ver['fps']:.1f}Hz, "
            f"valid_32_windows={ver['valid_32_windows']}, 3 路 H.264 视频帧数全部一致。",
            flush=True,
        )

    RUNS.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="pi05-replay-", dir=RUNS))
    print(f"回放日志目录 {run}", flush=True)
    env = base_env()

    sdk_cmd = [
        "bash",
        str(PROJECT / "scripts" / "pi05_cup_robot.sh"),
        "replay",
        str(args.source),
        "--run-dir",
        str(run),
        "--execute" if args.execute else "--dry-run",
        "--dataset-dir",
        str(ds_dir),
        "--speed",
        str(args.speed),
        "--arm-rate",
        str(args.arm_rate),
        "--gripper-rate",
        str(args.gripper_rate),
        "--chunk-size",
        str(args.chunk_size),
        "--capture-timeout",
        str(args.capture_timeout),
        "--stop-file",
        str(run / "stop.request"),
    ]
    if args.max_steps is not None:
        sdk_cmd += ["--max-steps", str(args.max_steps)]
    if args.take_control:
        sdk_cmd.append("--take-control")
    if args.execute and not args.no_record_video:
        sdk_cmd += ["--record-video", "--video-fps", str(args.video_fps)]

    if not args.execute:
        return subprocess.call(sdk_cmd, env=env)

    with LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("已存在杯旁试跑或回放会话，请先等待结束或执行 stop.sh。") from None

        interrupted = False

        def on_signal(_signum, _frame):
            nonlocal interrupted
            interrupted = True

        def stop_pending() -> bool:
            return interrupted or (run / "stop.request").exists()

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, on_signal)

        pending_active = run / "active.path"
        pending_active.write_text(str(run) + "\n", encoding="utf-8")
        pending_active.replace(ACTIVE)

        try:
            # Compute generous watchdog from parquet length & speed.
            loaded = rollout_dataset.load_episode_actions(Path(args.source), dataset_dir=ds_dir)
            est_s = (loaded["frames"] / max(loaded["fps"] * args.speed, 1e-3)) * 2.5 + 90.0
            status = supervise_robot_process(
                run / "replay.log", sdk_cmd, env, stop_pending, max(est_s, 120.0)
            )
            report_path = run / "replay_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
            outcome = str(report.get("termination_reason", "error"))
            plot_path = _render_replay_comparison_png(
                Path(loaded["parquet"]),
                run / "replay" / "measured_states.jsonl",
                run / "replay_comparison.png",
            )
            if plot_path is not None:
                print(f"回放轨迹对比图: {plot_path}", flush=True)
            if report.get("tracking_summary"):
                ts = report["tracking_summary"]
                print(
                    f"回放追踪精度: median={ts.get('median_joints_rad')} rad, "
                    f"max={ts.get('max_joints_rad')} rad, "
                    f"max_gripper={ts.get('max_gripper_sdk_units')}",
                    flush=True,
                )

            init_pose = _resolve_init_pose(args.init_pose, False)
            if (
                outcome == "completed"
                and args.return_to_init
                and init_pose is not None
                and not stop_pending()
            ):
                print("回放结束，平滑回到初始位姿...", flush=True)
                reset_cmd = [
                    "bash",
                    str(PROJECT / "scripts" / "pi05_cup_robot.sh"),
                    "pose",
                    str(run),
                    "--execute",
                    "--init-pose",
                    str(init_pose),
                ]
                if args.take_control:
                    reset_cmd.append("--take-control")
                subprocess.call(reset_cmd, env=env)
            return 0 if status == 0 else status
        finally:
            ACTIVE.unlink(missing_ok=True)


def cmd_server(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(prog="run.sh server")
    parser.add_argument("action", choices=("start", "stop", "status"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--norm-stats", type=Path, default=None)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    args = parser.parse_args(argv)
    url = f"http://{args.host}:{args.port}"

    if args.action == "status":
        health = probe_health(url, timeout=1.0)
        if health is None:
            print(f"服务未运行 ({url})")
            return 1
        print(json.dumps(health, ensure_ascii=False, indent=2))
        return 0

    if args.action == "stop":
        if not SERVER_STATE.is_file():
            print("未找到常驻推理服务状态文件。")
            return 0
        state = json.loads(SERVER_STATE.read_text(encoding="utf-8"))
        pid = int(state["pid"])
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        SERVER_STATE.unlink(missing_ok=True)
        print(f"已停止常驻推理服务 (pid={pid})")
        return 0

    RUNS.mkdir(exist_ok=True)
    log_path = RUNS / "pi05-server.log"
    server, health, reused = ensure_server(
        url=url,
        host=args.host,
        port=args.port,
        checkpoint=args.checkpoint,
        device=args.device,
        norm_stats=args.norm_stats,
        require_rtc=False,
        external_url=False,
        log_path=log_path,
        env=base_env(),
        stop_pending=lambda: False,
    )
    if not reused and server is not None:
        save_json(
            SERVER_STATE,
            {
                "pid": server.pid,
                "url": url,
                "checkpoint": str(args.checkpoint.expanduser().resolve()),
                "device": args.device,
                "log": str(log_path),
            },
        )
        print(f"常驻推理服务已就绪 (pid={server.pid}, url={url}, log={log_path})")
    return 0


def build_trial_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true", help="真机执行")
    mode.add_argument("--dry-run", action="store_true", help="只读采集、推理和规划校验")

    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument("--prompt", default=None, help="自定义英文任务指令")
    prompt_group.add_argument(
        "--pickup-only", action="store_true", help="单块紫色积木抓起检查"
    )
    prompt_group.add_argument(
        "--purple",
        action="store_true",
        help="明确抓起紫色积木放到杯子左侧（替代未指定颜色的 left block）",
    )

    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="模型权重目录")
    parser.add_argument("--norm-stats", default=None, help="Cartesian 权重归一化 JSON（可选）")
    parser.add_argument(
        "--init-pose",
        default=str(DEFAULT_POSE_FILE),
        help="起始位文件（.parquet/.hdf5/.npy/.json），传 none 表示跳过复位",
    )
    parser.add_argument("--no-reset", action="store_true", help="跳过起始位复位，直接从当前位姿开始")
    parser.add_argument("--url", default=None, help="连接已有外部推理服务 URL（可选）")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--keep-server", action="store_true", help="试跑结束后保留本机推理服务以便连续复测")

    parser.add_argument("--duration", type=float, default=DEFAULT_ROLLOUT_SECONDS, help="整回合单调时钟上限（秒）")
    parser.add_argument("--execute-steps", type=int, default=DEFAULT_EXECUTE_STEPS, help="每块执行步数（1-32）")
    parser.add_argument("--speed", type=float, default=DEFAULT_ROLLOUT_SPEED, help="执行倍速 (0, 1]")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help="名义动作频率 Hz")
    parser.add_argument("--arm-rate", type=float, default=DEFAULT_ARM_RATE, help="手臂/躯干最大插值角速度 (rad/s @ speed=1)")
    parser.add_argument(
        "--gripper-rate",
        type=float,
        default=DEFAULT_GRIPPER_RATE,
        help="夹爪最大插值速度 (SDK 单位/s @ speed=1；默认 200，避免拉长双臂运动)",
    )
    parser.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_S, help="同步模式块间稳定等待秒数")
    parser.add_argument("--cam-delay", type=float, default=DEFAULT_CAM_DELAY, help="相机延迟补偿秒数（默认 0，可设 0.168）")
    parser.add_argument("--max-chunks", type=int, default=DEFAULT_MAX_CHUNKS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--state-type", choices=("current", "desired"), default=None)
    parser.add_argument("--capture-timeout", type=float, default=10.0)
    parser.add_argument("--take-control", action="store_true")

    rtc_group = parser.add_mutually_exclusive_group()
    rtc_group.add_argument(
        "--rtc",
        dest="rtc",
        action="store_true",
        default=False,
        help="显式开启时间受限 RTC 预取（默认关闭，避免旧观测导致夹爪反复重张）",
    )
    rtc_group.add_argument("--no-rtc", dest="rtc", action="store_false")
    parser.add_argument("--rtc-lead", type=int, default=5)
    parser.add_argument("--rtc-lead-s", type=float, default=0.55)
    parser.add_argument("--rtc-guidance", type=float, default=5.0)
    parser.add_argument("--rtc-max-age", type=float, default=1.5)

    vid_group = parser.add_mutually_exclusive_group()
    vid_group.add_argument("--record-video", dest="record_video", action="store_true", default=None)
    vid_group.add_argument("--no-record-video", dest="record_video", action="store_false")
    parser.add_argument("--video-fps", type=float, default=15.0)
    parser.add_argument("--record-bag", action="store_true", help="同会话同步录制 ROS bag 并自动安全收尾")

    collect_group = parser.add_mutually_exclusive_group()
    collect_group.add_argument(
        "--collect",
        dest="collect",
        action="store_true",
        default=None,
        help="实时采集 30Hz 训练格式数据（LeRobot v2.1 Parquet + 3路 H.264 MP4；--execute 时默认开启）",
    )
    collect_group.add_argument(
        "--no-collect",
        dest="collect",
        action="store_false",
        help="关闭实时训练数据采集",
    )
    parser.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_DATASET_DIR),
        help=f"实时采集数据集保存目录（默认 {DEFAULT_DATASET_DIR}）",
    )
    parser.add_argument("--dataset-fps", type=float, default=30.0, help="训练数据采集帧率（默认 30Hz）")
    parser.add_argument(
        "--judge",
        choices=("auto", "vlm", "heuristic", "none"),
        default="auto",
        help="终帧成败自动判定模式（auto=优先VLM回退本地视觉，vlm=仅VLM，heuristic=仅本地视觉，none=关闭）",
    )
    parser.add_argument("--vlm-url", default=None, help="可选 OpenAI 兼容 VLM 接口 URL")
    parser.add_argument("--vlm-model", default=None, help="可选 VLM 模型名")

    parser.add_argument(
        "--unlock-chassis",
        action="store_true",
        help="允许策略移动底盘（默认锁定启动时的底盘位姿）",
    )
    torso_group = parser.add_mutually_exclusive_group()
    torso_group.add_argument(
        "--lock-torso",
        dest="torso_mode",
        action="store_const",
        const="locked",
        default="locked",
        help="完全锁定躯干/腰部 4 关节（默认开启，固定桌面任务不转动腰部）",
    )
    torso_group.add_argument(
        "--clamp-torso",
        dest="torso_mode",
        action="store_const",
        const="clamped",
        help="允许腰部在限幅范围内小幅协同（见 --torso-max-pitch / --torso-max-yaw）",
    )
    torso_group.add_argument(
        "--unlock-torso",
        dest="torso_mode",
        action="store_const",
        const="free",
        help="完全放开躯干/腰部，不做幅值限制",
    )
    parser.add_argument(
        "--torso-max-pitch",
        type=float,
        default=0.28,
        help="默认限幅模式下腰部前倾/俯仰最大允许偏移 rad（相对起始位，默认 0.28）",
    )
    parser.add_argument(
        "--torso-max-yaw",
        type=float,
        default=0.55,
        help="默认限幅模式下腰部偏航最大允许偏移 rad（相对起始位，默认 0.55 ≈ 31.5°，防止转偏丢视野）",
    )
    parser.add_argument(
        "--unlock-head",
        action="store_true",
        help="允许策略抬头/转头（默认锁定头部直视桌面，防止头相机丢失水杯与积木）",
    )
    ret_group = parser.add_mutually_exclusive_group()
    ret_group.add_argument(
        "--return-to-init",
        dest="return_to_init",
        action="store_true",
        default=True,
        help="正常结束或到点后自动回到初始位姿并停机（默认开启；异常/接管/stop.sh 时不自动移动）",
    )
    ret_group.add_argument(
        "--no-return-to-init",
        dest="return_to_init",
        action="store_false",
        help="回合结束后停留在当前姿态",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "stop":
        return request_stop(argv[1:])
    if argv and argv[0] == "check":
        return cmd_check(argv[1:])
    if argv and argv[0] == "save-pose":
        return cmd_save_pose(argv[1:])
    if argv and argv[0] == "reset":
        return cmd_reset(argv[1:])
    if argv and argv[0] == "home":
        return cmd_home(argv[1:])
    if argv and argv[0] == "label":
        return cmd_label(argv[1:])
    if argv and argv[0] == "judge":
        return cmd_judge(argv[1:])
    if argv and argv[0] == "replay":
        return cmd_replay(argv[1:])
    if argv and argv[0] == "record-teleop":
        return cmd_record_teleop(argv[1:])
    if argv and argv[0] == "server":
        return cmd_server(argv[1:])

    parser = build_trial_parser()
    args = parser.parse_args(argv)
    return run_trial(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, ValueError) as exc:
        sys.exit(str(exc))
