#!/usr/bin/env python3
"""Thread-safe ROS1 read-only bridge, offline dry-run & ICL engine, demo & rollout video recorder, and job manager.

CRITICAL SAFETY INVARIANT:
This module NEVER imports or instantiates `Astribot` in the web server process.
All robot motion runs exclusively in isolated child subprocesses (`reset_upper_body_to_init.py`
or `worker_rollout.py`).
"""
from __future__ import annotations

import copy
import csv
import io
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Generator
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener

import cv2
import numpy as np

ICL_DIR = Path(__file__).resolve().parent.parent
MC_DIR = Path(__file__).resolve().parent
ALIGN_FILE = MC_DIR / "workspace_align.json"
INIT_POSES_FILE = MC_DIR / "pnp_0827_init_poses.json"
DEFAULT_INIT_POSE_ID = "pnp_0827_ep000016"
DEMOS_DIR = ICL_DIR / "demos"
ROLLOUTS_DIR = ICL_DIR / "rollout_videos"
TRIALS_FILE = MC_DIR / "trials.jsonl"
ARCHIVES_DIR = MC_DIR / "archives"
MAX_DRY_RUN_KEEP = 30
RUNTIME_DIR = MC_DIR / "runtime"
PROMPT_CACHE_DIR = RUNTIME_DIR / "prompt_videos"
STAGE0_OUT_DIR = ICL_DIR / "stage0_out"
SCRIPTS_DIR = ICL_DIR / "astribot_s1_deployment" / "scripts"

if str(ICL_DIR) not in sys.path:
    sys.path.insert(0, str(ICL_DIR))
if str(MC_DIR) not in sys.path:
    sys.path.insert(0, str(MC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from deploy_client_example import AstribotS1HttpClient, rot6d_to_quat_xyzw
from hud_auto_align import DEFAULT_DX_BOUNDS, DEFAULT_DY_BOUNDS, estimate_optimal_align_shift, hud_scores
from projection import get_active_head_calib, load_head_calibration, project_chunk_to_head_uv
from s1_rollout_runtime import RosStreams
from teleop_collector import MANIFEST_FILE, TELEOP_DATASET_DIR, TeleopCollector
from s1_ik import solve_shifted_init_pose, offset_cm_to_m, robot_state_to_model_c34, model_chunk_to_robot_c34
from reset_upper_body_to_init import DEFAULT_TARGETS, _plan, _unpack_upper_from_joint25


def _alignment(dx_cm=0.0, dy_cm=0.0, dz_cm=0.0, apply_to_policy=False) -> dict[str, Any]:
    values = [float(dx_cm), float(dy_cm), float(dz_cm)]
    if not np.isfinite(values).all() or not isinstance(apply_to_policy, bool):
        raise ValueError("Expected finite offsets and a boolean apply_to_policy")
    return dict(dx_cm=values[0], dy_cm=values[1], dz_cm=values[2], apply_to_policy=apply_to_policy)



PROMPT_CATALOG: list[dict[str, Any]] = [
    {
        "id": "cola",
        "label": "红色可乐罐",
        "en_name": "cola can",
        "primary_uid": "pnp_0827_ep000016",
        "uids": ["pnp_0827_ep000016", "pnp_0827_ep000058"],
        "split": "train (n=2), val (ep000382)",
        "tier": "主力首选",
    },
    {
        "id": "corn",
        "label": "黄色玉米",
        "en_name": "corn",
        "primary_uid": "pnp_0827_ep000056",
        "uids": ["pnp_0827_ep000056", "pnp_0827_ep000333", "pnp_0827_ep000368"],
        "split": "train (n=3), val (ep000452)",
        "tier": "主力首选",
    },
    {
        "id": "carrot",
        "label": "毛绒胡萝卜",
        "en_name": "plush carrot",
        "primary_uid": "pnp_0827_ep000360",
        "uids": ["pnp_0827_ep000360", "pnp_0827_ep000383", "pnp_0827_ep000447"],
        "split": "train (n=3)",
        "tier": "备选 / 干扰物",
    },
    {
        "id": "croissant",
        "label": "可颂面包",
        "en_name": "croissant",
        "primary_uid": "pnp_0827_ep000276",
        "uids": ["pnp_0827_ep000276", "pnp_0827_ep000381"],
        "split": "train (n=2)",
        "tier": "干扰物 / 备选",
    },
    {
        "id": "pumpkin",
        "label": "橙色小南瓜",
        "en_name": "pumpkin",
        "primary_uid": "pnp_0827_ep000304",
        "uids": ["pnp_0827_ep000304"],
        "split": "train (n=1)",
        "tier": "备选 (演示少)",
    },
    {
        "id": "donut",
        "label": "甜甜圈",
        "en_name": "donut",
        "primary_uid": "pnp_0827_ep000322",
        "uids": ["pnp_0827_ep000322"],
        "split": "train (n=1)",
        "tier": "备选 (演示少)",
    },
]

STAGE_DEFS: list[dict[str, Any]] = [
    {
        "id": "stage0",
        "title": "Stage 0 · 安全门禁 & HUD 对齐",
        "target_trials": 2,
        "setup": "桌面仅留编织篮 + 2 个待测物体（间距 >= 18 cm）；先校验 HUD 对齐度，再跑 Dry-Run 验证安全锁与单步跳变 <= 3.5 cm。",
        "prompt_hint": "内置 pnp_0827_ep000016",
    },
    {
        "id": "task1a",
        "title": "Task 1 · 零录跨场景 Prompt 切换 (3+3)",
        "target_trials": 6,
        "setup": "0 现场录制、完全冻结权重：在全新桌面/光照下同桌摆编织篮 + 可乐 + 玉米，仅切换内置 pnp_0827 UID (ep000016 可乐 vs ep000056 玉米) 各测 3 次，验证跨场景泛化。",
        "prompt_hint": "内置 UID 切换 (ep000016 vs ep000056)",
    },
    {
        "id": "task_multi_obj",
        "title": "Task 2 · 多物体零录跨场景泛化 (6)",
        "target_trials": 6,
        "setup": "在全新桌面切换内置胡萝卜 (ep000360/383/447)、可颂 (ep000276/381) 等 Prompt，并在桌面混入未见干扰物（如毛绒香蕉），验证零录多目标选择与抗干扰泛化。",
        "prompt_hint": "内置多物体 UID + 未见干扰物",
    },
    {
        "id": "icl_ablation",
        "title": "ICL-A · CFG / 反事实因果消融 (3+3)",
        "target_trials": 6,
        "setup": "同一桌面对比 CFG=0.0（无条件）/ 误导 Prompt vs CFG=2.5/3.0（有引导），先用「🔬 CFG 消融」离线验证因果响应，再跑真机对照。",
        "prompt_hint": "CFG=0.0 无条件 vs CFG=2.5/3.0",
    },
    {
        "id": "icl_layout_swap",
        "title": "ICL-B · 跨位置/跨左右手布局互换 (5)",
        "target_trials": 5,
        "setup": "保持同一条内置 pnp_0827 UID 不变，物理交换桌面目标物与干扰物左右位置（位移 >= 18 cm），验证零录语义级 ICL 泛化而非抄录轨迹。",
        "prompt_hint": "同一内置 UID 跨布局 (swapped)",
    },
]


def detect_robot_ros_ip(master_ip: str | None = None) -> str:
    """Detect local IP used to reach the S1 ROS master."""
    if not master_ip:
        master_uri = os.environ.get("ROS_MASTER_URI", "")
        master_ip = urlparse(master_uri).hostname or "192.168.0.10"
    try:
        out = subprocess.check_output(
            ["ip", "route", "get", master_ip], text=True, timeout=2.0
        )
        m = re.search(r"\bsrc\s+(\d+\.\d+\.\d+\.\d+)", out)
        if m:
            return m.group(1)
    except Exception:
        pass
    return os.environ.get("ROS_IP", "192.168.0.75")


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]+", "_", name.strip()).strip("_")
    return cleaned or "demo"


def _stitch_mp4_files(src_paths: list[Path], out_mp4: Path, default_fps: float = 4.0) -> bool:
    """Concatenate one or more OpenCV-readable MP4 clips into a single mp4v file."""
    valid = [p for p in src_paths if p.is_file() and p.stat().st_size > 0]
    if not valid:
        return False
    if len(valid) == 1 and valid[0].resolve() == out_mp4.resolve():
        return True

    first_cap = cv2.VideoCapture(str(valid[0]))
    try:
        if not first_cap.isOpened():
            return False
        w = int(first_cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 224)
        h = int(first_cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 224)
        fps = float(first_cap.get(cv2.CAP_PROP_FPS) or default_fps)
        if fps <= 0.1:
            fps = default_fps
    finally:
        first_cap.release()

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_mp4.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        return False
    written = 0
    try:
        for p in valid:
            cap = cv2.VideoCapture(str(p))
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    if frame.shape[1] != w or frame.shape[0] != h:
                        frame = cv2.resize(frame, (w, h))
                    writer.write(frame)
                    written += 1
            finally:
                cap.release()
    finally:
        writer.release()

    if written > 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
        os.replace(tmp_out, out_mp4)
        return True
    tmp_out.unlink(missing_ok=True)
    return False


def _summarize_pred_chunk(pred: np.ndarray, cur_c34: np.ndarray) -> dict[str, Any]:
    l_xyz = np.round(pred[:, 9:12], 4)
    r_xyz = np.round(pred[:, 19:22], 4)
    l_delta = (pred[-1, 9:12] - pred[0, 9:12]) * 100.0
    r_delta = (pred[-1, 19:22] - pred[0, 19:22]) * 100.0
    l_steps = np.linalg.norm(np.diff(pred[:, 9:12], axis=0), axis=-1) * 100.0 if len(pred) > 1 else np.zeros((0,))
    r_steps = np.linalg.norm(np.diff(pred[:, 19:22], axis=0), axis=-1) * 100.0 if len(pred) > 1 else np.zeros((0,))
    l_disp = float(np.linalg.norm(l_delta))
    r_disp = float(np.linalg.norm(r_delta))
    proj = project_chunk_to_head_uv(pred, cur_c34)
    return {
        "steps": int(len(pred)),
        "left_xyz": l_xyz.tolist(),
        "right_xyz": r_xyz.tolist(),
        "left_gripper": np.round(pred[:, 18], 2).tolist(),
        "right_gripper": np.round(pred[:, 28], 2).tolist(),
        "left_delta_cm": [round(float(x), 2) for x in l_delta],
        "right_delta_cm": [round(float(x), 2) for x in r_delta],
        "left_disp_cm": round(l_disp, 2),
        "right_disp_cm": round(r_disp, 2),
        "dominant_arm": "left" if l_disp >= r_disp else "right",
        "left_path_len_cm": round(float(l_steps.sum()), 2),
        "right_path_len_cm": round(float(r_steps.sum()), 2),
        "left_max_step_cm": round(float(l_steps.max()) if len(l_steps) else 0.0, 2),
        "right_max_step_cm": round(float(r_steps.max()) if len(r_steps) else 0.0, 2),
        "init_left_xyz": [round(float(x), 4) for x in cur_c34[9:12]],
        "init_right_xyz": [round(float(x), 4) for x in cur_c34[19:22]],
        **proj,
    }


def _prompt_meta_from_health(health: dict[str, Any] | None, current_meta: dict[str, Any] | None) -> dict[str, Any]:
    """Derive exact prompt provenance, preserving local_mp4 filename when active."""
    ap = (health or {}).get("active_prompt") or {}
    kind = ap.get("kind") or (current_meta or {}).get("kind") or "episode_uid"
    if kind == "episode_uid" and ap.get("episode_uid"):
        uid = str(ap["episode_uid"])
        return {
            "kind": "episode_uid",
            "prompt_id": uid,
            "prompt_demo_file": None,
            "prompt_video_path": f"train_uid:{uid}",
            "task_key": ap.get("task_key") or uid,
            "object_name": ap.get("object_name"),
        }
    if current_meta and current_meta.get("prompt_demo_file"):
        return copy.deepcopy(current_meta)
    label = ap.get("task_key") or ap.get("video_path") or kind
    return {
        "kind": str(kind),
        "prompt_id": str(label),
        "prompt_demo_file": None,
        "prompt_video_path": str(ap.get("video_path") or kind),
        "task_key": str(label),
        "object_name": ap.get("object_name"),
    }


def _read_trial_rows() -> list[dict[str, Any]]:
    # Never silently drop unreadable rows during a rewrite or orphan scan.
    if not TRIALS_FILE.exists():
        return []
    with TRIALS_FILE.open(encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]


def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _rewrite_trials(rows: list[dict[str, Any]]) -> None:
    tmp = TRIALS_FILE.with_suffix(".jsonl.tmp")
    tmp.write_text(_jsonl(rows), encoding="utf-8")
    os.replace(tmp, TRIALS_FILE)


def _files_under(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if not p.is_symlink() and p.is_file()]


def _runtime_temp_files(active_ids: set[str]) -> list[Path]:
    return [
        p for suffix in ("_status.json", ".stop")
        for p in RUNTIME_DIR.glob("*" + suffix)
        if p.name[:-len(suffix)] not in active_ids and not p.is_symlink() and p.is_file()
    ]


def _rollout_dirs() -> list[Path]:
    return [p for p in ROLLOUTS_DIR.iterdir() if not p.is_symlink() and p.is_dir()]


def _file_bytes(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def _mb(size: int) -> float:
    return round(size / (1024 ** 2), 2)


def _file_stats(files: list[Path]) -> dict[str, Any]:
    size = sum(map(_file_bytes, files))
    return {"bytes": size, "mb": _mb(size), "files": len(files)}


def _remove_files(files: list[Path]) -> int:
    freed = 0
    for path in files:
        if path.is_symlink() or not path.is_file():
            continue
        size = _file_bytes(path)
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        freed += size
    return freed


def _remove_rollout_dir(path: Path, ignore_errors: bool = False) -> int:
    if path.is_symlink() or not path.is_dir():
        return 0
    size = sum(map(_file_bytes, _files_under(path)))
    shutil.rmtree(path, ignore_errors=ignore_errors)
    return size


class MissionControlBridge:
    def __init__(self, server_url: str = "http://127.0.0.1:8095") -> None:
        self.server_url = server_url.rstrip("/")
        DEMOS_DIR.mkdir(parents=True, exist_ok=True)
        ROLLOUTS_DIR.mkdir(parents=True, exist_ok=True)
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        PROMPT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        ARCHIVES_DIR.mkdir(parents=True, exist_ok=True)

        self.ros_master_uri = os.environ.get("ROS_MASTER_URI", "http://192.168.0.10:11311")
        self.ros_ip = detect_robot_ros_ip()

        self._lock = threading.RLock()
        self._init_poses: dict[str, dict[str, Any]] = {}
        try:
            poses = json.loads(INIT_POSES_FILE.read_text(encoding="utf-8"))
            if isinstance(poses, dict):
                self._init_poses = {uid: entry for uid, entry in poses.items() if isinstance(entry, dict)}
        except (OSError, ValueError):
            pass

        try:
            self._workspace_align = _alignment(**json.loads(ALIGN_FILE.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError, OverflowError):
            self._workspace_align = _alignment()
        self._ik_pose_cache: dict[tuple, dict[str, Any]] = {}
        self._hdf5_targets: dict[tuple, dict[str, list[float]] | None] = {}
        self._demo_lookup = None
        self._latest_joint25: np.ndarray | None = None
        self._streams: RosStreams | None = None
        self._ros_connected = False
        self._ros_error: str | None = None

        self._latest_frames: dict[str, bytes] = {}
        self._latest_frame_time: dict[str, float] = {}
        self._latest_pose: dict[str, Any] | None = None
        self._latest_c34: np.ndarray | None = None

        self._align_sample_time = 0.0
        self._auto_align_preview_jpeg: bytes | None = None
        self._auto_align_result: dict[str, Any] | None = None
        self._auto_align_stop_evt = threading.Event()
        self._auto_align_thread: threading.Thread | None = None

        self._hud_jpeg: bytes | None = None
        self._hud_metrics: dict[str, Any] | None = None
        self._hud_updated_at: float | None = None

        self._traj_bg_jpeg: bytes | None = None
        self._traj_bg_meta: dict[str, Any] = {
            "source": "none",
            "timestamp": None,
            "bg_ts": 0,
            "width": 1280,
            "height": 720,
        }
        cached_head = STAGE0_OUT_DIR / "head.jpg"
        if cached_head.is_file():
            try:
                self._traj_bg_jpeg = cached_head.read_bytes()
                self._traj_bg_meta = {
                    "source": "cached_stage0",
                    "timestamp": time.strftime(
                        "%Y-%m-%d %H:%M:%S", time.localtime(cached_head.stat().st_mtime)
                    ),
                    "bg_ts": int(time.time() * 1000),
                    "width": 1280,
                    "height": 720,
                }
            except Exception:
                pass

        self._server_health: dict[str, Any] | None = None
        self._server_ok = False
        self._server_error: str | None = None
        self._active_prompt_meta: dict[str, Any] = {
            "kind": "episode_uid",
            "prompt_id": "pnp_0827_ep000016",
            "prompt_demo_file": None,
            "prompt_video_path": "train_uid:pnp_0827_ep000016",
            "task_key": "pnp::put the cola can in round woven basket",
            "object_name": "cola can",
        }

        self._job_state = "IDLE"
        self._job_detail: str = ""
        self._job_proc: subprocess.Popen[str] | None = None
        self._job_started_at: float | None = None
        self._live_status_file: Path | None = None
        self._live_stop_file: Path | None = None
        self._live_trial_id: str | None = None
        self._manual_trial_id: str | None = None
        self._dry_trial_id: str | None = None
        self._live_meta: dict[str, Any] = {}
        self._last_live_result: dict[str, Any] | None = None
        self._last_finished_trial: dict[str, Any] | None = None

        self._rollout_rec_stop: threading.Event | None = None
        self._rollout_rec_thread: threading.Thread | None = None
        self._rollout_rec_info: dict[str, Any] | None = None

        self._recording_state: dict[str, Any] = {
            "active": False,
            "filename": None,
            "elapsed_s": 0.0,
            "duration_s": 6.0,
            "frames": 0,
            "error": None,
        }

        self.teleop = TeleopCollector(DEMOS_DIR)
        self._vr_sub: Any = None
        self._teleop_stop: threading.Event | None = None
        self._teleop_thread: threading.Thread | None = None
        self._teleop_buf: dict[str, Any] | None = None
        self._teleop_state: dict[str, Any] = {
            "active": False,
            "tier": "tier_a",
            "object_id": "cola_can",
            "layout_id": "layout_01",
            "source_mode": "teleop",
            "elapsed_s": 0.0,
            "frames": 0,
            "live_torso_std_mm": 0.0,
            "vr_trigger_enabled": False,
            "last_vr_event": None,
            "last_saved": None,
            "error": None,
        }

        self._last_dry_run: dict[str, Any] | None = None
        self._last_compare: dict[str, Any] | None = None
        self._last_ablation: dict[str, Any] | None = None
        self._swap_state: dict[str, Any] = {"baseline": None, "comparison": None}

        self._calib_synced_from_ros = False
        self._calib_last_attempt_at = 0.0
        load_head_calibration(try_ros=False)

        self._stop_evt = threading.Event()
        self._ros_thread = threading.Thread(target=self._ros_poll_loop, daemon=True)
        self._health_thread = threading.Thread(target=self._health_poll_loop, daemon=True)
        self._ros_thread.start()
        self._health_thread.start()

    # ------------------------------------------------------------------
    # Background pollers (read-only)
    # ------------------------------------------------------------------
    def _ros_master_reachable(self) -> bool:
        parsed = urlparse(self.ros_master_uri)
        host = parsed.hostname or "192.168.0.10"
        port = int(parsed.port or 11311)
        try:
            with socket.create_connection((host, port), timeout=0.8):
                return True
        except OSError:
            return False

    def _ensure_streams(self) -> RosStreams:
        if self._streams is None:
            self.ros_ip = detect_robot_ros_ip()
            os.environ["ROS_IP"] = self.ros_ip
            os.environ.pop("ROS_HOSTNAME", None)
            self._streams = RosStreams(state_space="cartesian29", subscribe_commands=True)
            try:
                import rospy
                from std_msgs.msg import String as RosString

                def _vr_cb(msg: Any) -> None:
                    text = str(msg.data).strip()
                    with self._lock:
                        self._teleop_state["last_vr_event"] = f"{time.strftime('%H:%M:%S')} {text}"
                        vr_on = bool(self._teleop_state["vr_trigger_enabled"])
                        rec_active = bool(self._teleop_state["active"])
                    if not vr_on:
                        return
                    if "begin_save" in text and not rec_active:
                        try:
                            with self._lock:
                                t = self._teleop_state["tier"]
                                o = self._teleop_state["object_id"]
                                l = self._teleop_state["layout_id"]
                                m = self._teleop_state["source_mode"]
                            self.start_teleop_capture(tier=t, object_id=o, layout_id=l, source_mode=m)
                        except Exception:
                            pass
                    elif ("stop_save" in text or "save_in_disk" in text) and rec_active:
                        try:
                            self.stop_teleop_capture(action="save")
                        except Exception:
                            pass
                    elif "abnormal_delete" in text and rec_active:
                        try:
                            self.stop_teleop_capture(action="discard")
                        except Exception:
                            pass

                self._vr_sub = rospy.Subscriber("/astribot/vr_control_pub", RosString, _vr_cb, queue_size=8)
            except Exception:
                pass
        return self._streams

    def refresh_camera_calibration(self, *, try_ros: bool = True) -> dict[str, Any]:
        """Load head intrinsics (trying read-only ROS calibration service when online)."""
        can_try_ros = False
        if try_ros and self._ros_master_reachable():
            try:
                self._ensure_streams()
                can_try_ros = True
            except Exception:
                can_try_ros = False
        self._calib_last_attempt_at = time.monotonic()
        calib = load_head_calibration(try_ros=can_try_ros, ros_timeout=1.5, save_cache=True)
        with self._lock:
            self._calib_synced_from_ros = calib.get("source") == "robot_ros_service"
        return calib

    def _ros_poll_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                if self._streams is None and not self._ros_master_reachable():
                    with self._lock:
                        self._ros_connected = False
                        self._calib_synced_from_ros = False
                        self._ros_error = f"ROS Master 离线 ({self.ros_master_uri})"
                    self._stop_evt.wait(2.0)
                    continue
                streams = self._ensure_streams()
                # Polling returns cached values. Use actual monotonic receipt times for alignment.
                with streams._condition:
                    keys = ("cam_high", "astribot_torso_pose", "astribot_arm_left_pose", "astribot_arm_right_pose")
                    sample_time = min(streams._latest.get(k, (0.0,))[0] for k in keys)
                frames = streams.raw_camera_frames()
                cart = streams.latest_cartesian_state()
                joints, ages = streams.latest_joint_state_and_ages()
                now = time.time()

                need_calib_sync = False
                with self._lock:
                    if frames is not None:
                        _, _, cam_dict = frames
                        for k, raw_bytes in cam_dict.items():
                            self._latest_frames[k] = raw_bytes
                            self._latest_frame_time[k] = now

                    if cart is not None and joints is not None:
                        c34 = np.concatenate([cart, joints[23:25], joints[0:3]], axis=0).astype(np.float32)
                        if frames is not None:
                            self._align_sample_time = min(sample_time, time.monotonic() - max(ages.values()))
                        self._latest_c34 = c34
                        self._latest_joint25 = np.array(joints, dtype=float, copy=True)
                        try:
                            tx, _, tz = self.resolve_reset_pose()["torso_xyz"]
                        except ValueError:
                            # A changed prompt may be unreachable with the saved shift.
                            tx = tz = float("nan")
                        self._latest_pose = {
                            "torso_xyz_m": [round(float(x), 4) for x in c34[0:3]],
                            "left_arm_xyz_m": [round(float(x), 4) for x in c34[9:12]],
                            "left_gripper": round(float(c34[18]), 2),
                            "right_arm_xyz_m": [round(float(x), 4) for x in c34[19:22]],
                            "right_gripper": round(float(c34[28]), 2),
                            "head2_rad": [round(float(x), 4) for x in c34[29:31]],
                            "chassis3": [round(float(x), 4) for x in c34[31:34]],
                            "max_joint_age_s": round(float(max(ages.values())), 3),
                            "checks": {
                                "torso_ok": (abs(float(c34[0]) - float(tx)) <= 0.05
                                             and abs(float(c34[2]) - float(tz)) <= 0.05),
                                "head_pitch_ok": 0.80 <= float(c34[30]) <= 0.96,
                                "arms_z_ok": (0.82 <= float(c34[11]) <= 0.96) and (0.82 <= float(c34[21]) <= 0.96),
                                "grippers_open": (float(c34[18]) < 15.0) and (float(c34[28]) < 15.0),
                            },
                        }
                        self._ros_connected = True
                        self._ros_error = None
                    elif frames is not None:
                        self._ros_connected = True
                    elif self._streams is not None and not self._ros_master_reachable():
                        self._ros_connected = False
                        self._calib_synced_from_ros = False
                        self._ros_error = f"ROS Master 离线 ({self.ros_master_uri})"

                    if (
                        self._ros_connected
                        and not self._calib_synced_from_ros
                        and (time.monotonic() - self._calib_last_attempt_at > 15.0)
                    ):
                        need_calib_sync = True

                if need_calib_sync:
                    try:
                        self.refresh_camera_calibration(try_ros=True)
                    except Exception:
                        pass
            except Exception as exc:
                with self._lock:
                    self._ros_connected = False
                    self._calib_synced_from_ros = False
                    self._ros_error = str(exc)
                time.sleep(0.5)
            time.sleep(1.0 / 30.0)

    def _health_poll_loop(self) -> None:
        client = AstribotS1HttpClient(self.server_url, timeout=5.0)
        while not self._stop_evt.is_set():
            try:
                h = client.health()
                with self._lock:
                    self._server_health = h
                    self._server_ok = True
                    self._server_error = None
                    self._active_prompt_meta = _prompt_meta_from_health(h, self._active_prompt_meta)
            except Exception as exc:
                with self._lock:
                    self._server_ok = False
                    self._server_error = str(exc)
            self._reconcile_job_locked()
            self._stop_evt.wait(1.5)

    # ------------------------------------------------------------------
    # Rollout 3-view + Head Video Archival Recorder
    # ------------------------------------------------------------------
    def _start_rollout_video_recorder(self, trial_id: str, meta: dict[str, Any]) -> dict[str, Any]:
        trial_dir = ROLLOUTS_DIR / trial_id
        trial_dir.mkdir(parents=True, exist_ok=True)

        prompt_demo_file = meta.get("prompt_demo_file")
        copied_prompt_name = None
        if prompt_demo_file:
            src = DEMOS_DIR / Path(str(prompt_demo_file)).name
            if src.is_file():
                copied_prompt_name = f"prompt_used_{src.name}"
                shutil.copy2(src, trial_dir / copied_prompt_name)
        elif meta.get("prompt_kind") == "episode_uid" and meta.get("prompt_id"):
            try:
                cached = self.ensure_prompt_video_cached(str(meta["prompt_id"]))
                src = self._resolve_media_path(cached["rel_src"])
                copied_prompt_name = f"prompt_used_{src.name}"
                shutil.copy2(src, trial_dir / copied_prompt_name)
            except Exception:
                pass

        meta_record = {
            **meta,
            "trial_id": trial_id,
            "prompt_copied_file": copied_prompt_name,
            "local_3view_mp4": "rollout_3view.mp4",
            "local_head_mp4": "rollout_head.mp4",
            "frames_recorded": 0,
            "duration_s": 0.0,
            "outcome": "pending",
            "notes": "",
        }
        (trial_dir / "trial_meta.json").write_text(
            json.dumps(meta_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        stop_evt = threading.Event()
        rec_info: dict[str, Any] = {
            "trial_id": trial_id,
            "trial_dir": trial_dir,
            "copied_prompt_name": copied_prompt_name,
            "frames": 0,
            "duration_s": 0.0,
            "error": None,
        }

        def _worker() -> None:
            fps = 20.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            head_writer = None
            comp_writer = None
            t0 = time.monotonic()
            banner_h = 44
            banner_txt = (
                f"{trial_id} | {meta.get('stage','')} | {meta.get('layout_tag','normal')}/"
                f"{meta.get('control_tag','guided')} | Prompt: {meta.get('prompt_id','')} | "
                f"cfg={meta.get('cfg','')}"
            )
            try:
                head_writer = cv2.VideoWriter(str(trial_dir / "rollout_head.mp4"), fourcc, fps, (1280, 720))
                comp_writer = cv2.VideoWriter(str(trial_dir / "rollout_3view.mp4"), fourcc, fps, (1280, 720 + 360 + banner_h))
                frame_idx = 0
                while not stop_evt.is_set() and not self._stop_evt.is_set():
                    try:
                        h_bgr = self._decode_latest_bgr("cam_high")
                        l_bgr = self._decode_latest_bgr("cam_left_wrist")
                        r_bgr = self._decode_latest_bgr("cam_right_wrist")
                    except Exception:
                        time.sleep(0.05)
                        continue

                    if h_bgr.shape[:2] != (720, 1280):
                        h_bgr = cv2.resize(h_bgr, (1280, 720))
                    if l_bgr.shape[:2] != (360, 640):
                        l_bgr = cv2.resize(l_bgr, (640, 360))
                    if r_bgr.shape[:2] != (360, 640):
                        r_bgr = cv2.resize(r_bgr, (640, 360))

                    head_writer.write(h_bgr)

                    elapsed = time.monotonic() - t0
                    banner = np.full((banner_h, 1280, 3), (15, 22, 34), dtype=np.uint8)
                    cv2.putText(
                        banner,
                        f"{banner_txt} | t={elapsed:.1f}s",
                        (14, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (56, 189, 248),
                        1,
                        cv2.LINE_AA,
                    )
                    wrists = np.hstack([l_bgr, r_bgr])
                    comp = np.vstack([banner, h_bgr, wrists])
                    comp_writer.write(comp)

                    frame_idx += 1
                    rec_info["frames"] = frame_idx
                    rec_info["duration_s"] = round(elapsed, 2)

                    target_t = t0 + frame_idx / fps
                    rem = target_t - time.monotonic()
                    if rem > 0:
                        stop_evt.wait(rem)
            except Exception as exc:
                rec_info["error"] = str(exc)
            finally:
                if head_writer is not None:
                    head_writer.release()
                if comp_writer is not None:
                    comp_writer.release()

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        self._rollout_rec_stop = stop_evt
        self._rollout_rec_thread = th
        self._rollout_rec_info = rec_info
        return meta_record

    def _compose_side_by_side_mp4(
        self, prompt_mp4: Path, head_mp4: Path, out_mp4: Path, banner_txt: str
    ) -> bool:
        """Compose a synchronized side-by-side MP4 (Demo Prompt | Live Rollout)."""
        cap_p = cv2.VideoCapture(str(prompt_mp4))
        cap_r = cv2.VideoCapture(str(head_mp4))
        try:
            frames_p: list[np.ndarray] = []
            while True:
                ok, f = cap_p.read()
                if not ok:
                    break
                frames_p.append(cv2.resize(f, (640, 360)))
            frames_r: list[np.ndarray] = []
            while True:
                ok, f = cap_r.read()
                if not ok:
                    break
                frames_r.append(cv2.resize(f, (640, 360)))
        finally:
            cap_p.release()
            cap_r.release()

        if not frames_p or not frames_r:
            return False

        n_total = max(len(frames_p), len(frames_r))
        banner_h = 44
        fps = 20.0
        writer = cv2.VideoWriter(
            str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 360 + banner_h)
        )
        if not writer.isOpened():
            return False
        try:
            for k in range(n_total):
                prog = k / max(1, n_total - 1)
                ip = min(len(frames_p) - 1, int(round(prog * (len(frames_p) - 1))))
                ir = min(len(frames_r) - 1, int(round(prog * (len(frames_r) - 1))))
                fp = frames_p[ip].copy()
                fr = frames_r[ir].copy()
                cv2.putText(fp, f"DEMO PROMPT ({ip+1}/{len(frames_p)})", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (56, 189, 248), 2, cv2.LINE_AA)
                cv2.putText(fr, f"LIVE ROLLOUT ({ir+1}/{len(frames_r)})", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (34, 197, 94), 2, cv2.LINE_AA)
                banner = np.full((banner_h, 1280, 3), (15, 22, 34), dtype=np.uint8)
                cv2.putText(banner, banner_txt[:115], (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 237, 247), 1, cv2.LINE_AA)
                writer.write(np.vstack([banner, np.hstack([fp, fr])]))
        finally:
            writer.release()
        return out_mp4.is_file() and out_mp4.stat().st_size > 0

    def _compose_3panel_mp4(
        self,
        prompt_mp4: Path | None,
        model_mp4: Path | None,
        head_mp4: Path,
        out_mp4: Path,
        banner_txt: str,
    ) -> bool:
        """Compose synchronized 3-panel MP4 (Prompt | Model Imagined Rollout | Live Rollout)."""
        panel_w, panel_h = 480, 360

        def _fit_panel(bgr: np.ndarray) -> np.ndarray:
            h0, w0 = bgr.shape[:2]
            scale = min(panel_w / max(1, w0), panel_h / max(1, h0))
            nw = max(1, int(round(w0 * scale)))
            nh = max(1, int(round(h0 * scale)))
            resized = cv2.resize(bgr, (nw, nh))
            canvas = np.full((panel_h, panel_w, 3), (11, 16, 24), dtype=np.uint8)
            x0 = (panel_w - nw) // 2
            y0 = (panel_h - nh) // 2
            canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
            return canvas

        def _read_all(path: Path | None) -> list[np.ndarray]:
            if path is None or not path.is_file():
                return []
            cap = cv2.VideoCapture(str(path))
            frames: list[np.ndarray] = []
            try:
                while True:
                    ok, f = cap.read()
                    if not ok or f is None:
                        break
                    frames.append(_fit_panel(f))
            finally:
                cap.release()
            return frames

        frames_p = _read_all(prompt_mp4)
        frames_m = _read_all(model_mp4)
        frames_r = _read_all(head_mp4)
        if not frames_r or not frames_m:
            return False

        n_total = max(len(frames_r), len(frames_p), len(frames_m))
        banner_h = 44
        fps = 20.0
        total_w = panel_w * 3
        writer = cv2.VideoWriter(
            str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (total_w, panel_h + banner_h)
        )
        if not writer.isOpened():
            return False
        empty_prompt = np.full((panel_h, panel_w, 3), (11, 16, 24), dtype=np.uint8)
        cv2.putText(empty_prompt, "NO PROMPT VIDEO", (110, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (148, 163, 184), 2, cv2.LINE_AA)
        try:
            for k in range(n_total):
                prog = k / max(1, n_total - 1)
                if frames_p:
                    ip = min(len(frames_p) - 1, int(round(prog * (len(frames_p) - 1))))
                    fp = frames_p[ip].copy()
                    cv2.putText(fp, f"1. PROMPT ({ip+1}/{len(frames_p)})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (56, 189, 248), 2, cv2.LINE_AA)
                else:
                    fp = empty_prompt.copy()
                im = min(len(frames_m) - 1, int(round(prog * (len(frames_m) - 1))))
                fm = frames_m[im].copy()
                cv2.putText(fm, f"2. MODEL IMAGINED ({im+1}/{len(frames_m)})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (192, 132, 252), 2, cv2.LINE_AA)
                ir = min(len(frames_r) - 1, int(round(prog * (len(frames_r) - 1))))
                fr = frames_r[ir].copy()
                cv2.putText(fr, f"3. LIVE ROLLOUT ({ir+1}/{len(frames_r)})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (34, 197, 94), 2, cv2.LINE_AA)
                banner = np.full((banner_h, total_w, 3), (15, 22, 34), dtype=np.uint8)
                cv2.putText(banner, banner_txt[:135], (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 237, 247), 1, cv2.LINE_AA)
                writer.write(np.vstack([banner, np.hstack([fp, fm, fr])]))
        finally:
            writer.release()
        return out_mp4.is_file() and out_mp4.stat().st_size > 0

    def _stop_rollout_video_recorder(self, final_updates: dict[str, Any] | None = None) -> dict[str, Any] | None:
        stop_evt = self._rollout_rec_stop
        th = self._rollout_rec_thread
        info = self._rollout_rec_info
        self._rollout_rec_stop = None
        self._rollout_rec_thread = None
        self._rollout_rec_info = None

        if stop_evt is not None:
            stop_evt.set()
        if th is not None:
            th.join(timeout=3.0)
        if info is not None:
            meta_path = info["trial_dir"] / "trial_meta.json"
            head_p = info["trial_dir"] / "rollout_head.mp4"
            prompt_p = (info["trial_dir"] / info["copied_prompt_name"]) if info.get("copied_prompt_name") else None
            model_p = info["trial_dir"] / "model_rollout.mp4"
            sbs_ok = False
            tri_ok = False
            if prompt_p is not None and prompt_p.is_file() and head_p.is_file():
                sbs_p = info["trial_dir"] / "rollout_side_by_side.mp4"
                try:
                    banner_txt = f"{info['trial_id']} | Prompt: {info['copied_prompt_name']}"
                    sbs_ok = self._compose_side_by_side_mp4(prompt_p, head_p, sbs_p, banner_txt)
                except Exception:
                    sbs_ok = False
            if model_p.is_file() and model_p.stat().st_size > 0 and head_p.is_file():
                tri_p = info["trial_dir"] / "rollout_3panel.mp4"
                try:
                    banner_txt = f"{info['trial_id']} | Prompt vs Model Rollout vs Live"
                    tri_ok = self._compose_3panel_mp4(prompt_p, model_p, head_p, tri_p, banner_txt)
                except Exception:
                    tri_ok = False
            info["sbs_ok"] = sbs_ok
            info["tri_ok"] = tri_ok
            info["model_ok"] = model_p.is_file() and model_p.stat().st_size > 0

            if meta_path.exists():
                try:
                    data = json.loads(meta_path.read_text(encoding="utf-8"))
                    data["frames_recorded"] = info["frames"]
                    data["duration_s"] = info["duration_s"]
                    data["local_sbs_mp4"] = "rollout_side_by_side.mp4" if sbs_ok else None
                    data["local_model_mp4"] = "model_rollout.mp4" if info["model_ok"] else None
                    data["local_3panel_mp4"] = "rollout_3panel.mp4" if tri_ok else None
                    if info.get("error"):
                        data["recorder_error"] = info["error"]
                    if final_updates:
                        data.update(final_updates)
                    meta_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                except Exception:
                    pass
        return info

    def _reconcile_job_locked(self) -> None:
        with self._lock:
            if self._job_state == "AUTO_ALIGN":
                if self._auto_align_thread is None or not self._auto_align_thread.is_alive():
                    self._job_proc = None
                    self._job_state, self._job_detail = "IDLE", "空闲"
                return
            proc = self._job_proc
            if proc is None:
                return
            rc = proc.poll()
            live_status = None
            if self._live_status_file and self._live_status_file.exists():
                try:
                    live_status = json.loads(self._live_status_file.read_text(encoding="utf-8"))
                    self._last_live_result = live_status
                except Exception:
                    pass
            if rc is not None:
                prev_state = self._job_state
                if prev_state == "LIVE_ROLLOUT" and self._live_trial_id:
                    summary = live_status or {"status": f"exited_{rc}"}
                    stop_reason = summary.get("stop_reason") or f"exit_{rc}"
                    rec_info = self._stop_rollout_video_recorder(
                        {
                            "chunks_executed": summary.get("chunks_executed", 0),
                            "stop_reason": stop_reason,
                            "flush_result": summary.get("flush_result"),
                            "error": summary.get("error"),
                        }
                    )
                    tid = self._live_trial_id
                    copied_prompt = rec_info.get("copied_prompt_name") if rec_info else None
                    prompt_demo_file = self._live_meta.get("prompt_demo_file")
                    prompt_video_url = (
                        f"/rollouts/{tid}/{copied_prompt}"
                        if copied_prompt
                        else (f"/demos/{prompt_demo_file}" if prompt_demo_file else None)
                    )
                    has_local_vid = rec_info is not None and (rec_info["trial_dir"] / "rollout_3view.mp4").exists()
                    has_sbs_vid = rec_info is not None and bool(rec_info.get("sbs_ok"))
                    has_model_vid = rec_info is not None and bool(rec_info.get("model_ok"))
                    has_3panel_vid = rec_info is not None and bool(rec_info.get("tri_ok"))
                    trial_rec = {
                        "trial_id": tid,
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "stage": self._live_meta.get("stage", "task1a"),
                        "mode": "live",
                        "layout_tag": self._live_meta.get("layout_tag", "normal"),
                        "control_tag": self._live_meta.get("control_tag", "guided"),
                        "prompt_kind": self._live_meta.get("prompt_kind", "episode_uid"),
                        "prompt_id": self._live_meta.get("prompt_id", "active"),
                        "prompt_demo_file": prompt_demo_file,
                        "prompt_video_path": self._live_meta.get("prompt_video_path"),
                        "prompt": self._live_meta.get("prompt_label", "active"),
                        "cfg": self._live_meta.get("cfg", 2.0),
                        "video_denoise_steps": self._live_meta.get("video_denoise_steps", 0),
                        "action_steps": self._live_meta.get("action_steps", 10),
                        "chunks_executed": summary.get("chunks_executed", 0),
                        "stop_reason": stop_reason,
                        "has_video": bool(has_local_vid),
                        "local_3view_mp4": f"{tid}/rollout_3view.mp4" if has_local_vid else None,
                        "local_head_mp4": f"{tid}/rollout_head.mp4" if has_local_vid else None,
                        "local_3view_url": f"/rollouts/{tid}/rollout_3view.mp4" if has_local_vid else None,
                        "local_head_url": f"/rollouts/{tid}/rollout_head.mp4" if has_local_vid else None,
                        "local_sbs_mp4": f"{tid}/rollout_side_by_side.mp4" if has_sbs_vid else None,
                        "local_sbs_url": f"/rollouts/{tid}/rollout_side_by_side.mp4" if has_sbs_vid else None,
                        "local_model_mp4": f"{tid}/model_rollout.mp4" if has_model_vid else None,
                        "model_video_url": f"/rollouts/{tid}/model_rollout.mp4" if has_model_vid else None,
                        "local_3panel_mp4": f"{tid}/rollout_3panel.mp4" if has_3panel_vid else None,
                        "local_3panel_url": f"/rollouts/{tid}/rollout_3panel.mp4" if has_3panel_vid else None,
                        "prompt_video_url": prompt_video_url,
                        "remote_record_dir": self._live_meta.get("record_dir"),
                        "flush_result": summary.get("flush_result"),
                        "error": summary.get("error"),
                        "outcome": "pending",
                        "notes": "",
                    }
                    self._append_trial(trial_rec)
                    self._last_finished_trial = copy.deepcopy(trial_rec)
                self._job_proc = None
                self._job_state = "IDLE"
                self._job_detail = f"上次任务已结束 ({prev_state}, rc={rc})"
                self._live_trial_id = None

    # ------------------------------------------------------------------
    # Camera & HUD helpers
    # ------------------------------------------------------------------
    def _decode_latest_bgr(self, cam_key: str) -> np.ndarray:
        with self._lock:
            raw = self._latest_frames.get(cam_key)
        if raw is None:
            raise RuntimeError(f"Camera stream '{cam_key}' not ready yet")
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to decode JPEG for '{cam_key}'")
        return bgr

    def _decode_latest_rgb(self, cam_key: str) -> np.ndarray:
        return cv2.cvtColor(self._decode_latest_bgr(cam_key), cv2.COLOR_BGR2RGB)

    def _get_live_snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with self._lock:
            c34 = None if self._latest_c34 is None else self._latest_c34.copy()
        if c34 is None:
            raise RuntimeError("Robot state not received from ROS1 yet")
        head_rgb = self._decode_latest_rgb("cam_high")
        left_rgb = self._decode_latest_rgb("cam_left_wrist")
        right_rgb = self._decode_latest_rgb("cam_right_wrist")
        return c34, head_rgb, left_rgb, right_rgb

    def _get_eval_snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        """Return live ROS1 snapshot when connected, else cached stage0_out snapshot for read-only dry-run."""
        try:
            c34, head_rgb, left_rgb, right_rgb = self._get_live_snapshot()
            return c34, head_rgb, left_rgb, right_rgb, "live_ros"
        except Exception as live_exc:
            head_p = STAGE0_OUT_DIR / "head.jpg"
            left_p = STAGE0_OUT_DIR / "left_wrist.jpg"
            right_p = STAGE0_OUT_DIR / "right_wrist.jpg"
            state_p = STAGE0_OUT_DIR / "current_state.json"
            if not (head_p.is_file() and left_p.is_file() and right_p.is_file() and state_p.is_file()):
                raise RuntimeError(f"{live_exc}; 离线缓存 stage0_out 不完整") from live_exc
            state_data = json.loads(state_p.read_text(encoding="utf-8"))
            c34 = np.asarray(state_data["cur_c34"], dtype=np.float32)

            def _read_rgb(p: Path) -> np.ndarray:
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError(f"Failed to read cached image {p}")
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            return c34, _read_rgb(head_p), _read_rgb(left_p), _read_rgb(right_p), "offline_snapshot"

    def _set_traj_bg_from_rgb(self, head_rgb: np.ndarray, source: str) -> int:
        ok, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(np.asarray(head_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 88],
        )
        if not ok:
            return int(time.time() * 1000)
        bg_ts = int(time.time() * 1000)
        h, w = head_rgb.shape[:2]
        with self._lock:
            self._traj_bg_jpeg = buf.tobytes()
            self._traj_bg_meta = {
                "source": source,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "bg_ts": bg_ts,
                "width": int(w),
                "height": int(h),
            }
        return bg_ts

    def get_traj_bg_jpeg(self) -> bytes | None:
        with self._lock:
            if self._traj_bg_jpeg is not None:
                return self._traj_bg_jpeg
            live_raw = self._latest_frames.get("cam_high")
            if live_raw is not None:
                return live_raw
        cached_head = STAGE0_OUT_DIR / "head.jpg"
        if cached_head.is_file():
            try:
                return cached_head.read_bytes()
            except Exception:
                return None
        return None

    def mjpeg_stream(self, cam_key: str) -> Generator[bytes, None, None]:
        while not self._stop_evt.is_set():
            with self._lock:
                frame = self._latest_frames.get(cam_key)
            if frame is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            time.sleep(1.0 / 20.0)

    def refresh_hud(self) -> dict[str, Any]:
        try:
            head_rgb = self._decode_latest_rgb("cam_high")
            snap_source = "live_ros"
        except Exception:
            if threading.current_thread() is self._auto_align_thread:
                raise
            head_p = STAGE0_OUT_DIR / "head.jpg"
            if not head_p.is_file():
                raise
            bgr = cv2.imread(str(head_p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read cached {head_p}")
            head_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            snap_source = "offline_snapshot"
        self._set_traj_bg_from_rgb(head_rgb, source=snap_source)
        client = AstribotS1HttpClient(self.server_url, timeout=15.0)
        hud_rgb, metrics = client.hud(head_rgb)
        ok, buf = cv2.imencode(
            ".jpg", cv2.cvtColor(hud_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90]
        )
        if not ok:
            raise RuntimeError("Failed to encode HUD JPEG")
        with self._lock:
            self._hud_jpeg = buf.tobytes()
            self._hud_metrics = metrics
            self._hud_updated_at = time.time()
        return metrics

    def get_hud_jpeg(self) -> bytes | None:
        with self._lock:
            return self._hud_jpeg

    # ------------------------------------------------------------------
    # Prompt & Demo Library
    # ------------------------------------------------------------------
    def list_demos(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for p in sorted(DEMOS_DIR.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
            stat = p.stat()
            cap = cv2.VideoCapture(str(p))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cap.release()
            items.append(
                {
                    "filename": p.name,
                    "size_kb": round(stat.st_size / 1024.0, 1),
                    "mtime": time.strftime("%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
                    "frames": frames,
                    "fps": round(fps, 1),
                    "duration_s": round(frames / max(fps, 1.0), 2),
                    "resolution": f"{width}x{height}" if width else "-",
                }
            )
        return items

    def delete_demo(self, filename: str) -> None:
        safe = Path(filename).name
        target = DEMOS_DIR / safe
        if not target.is_file() or target.suffix.lower() != ".mp4":
            raise FileNotFoundError(f"Demo not found: {safe}")
        target.unlink()

    def set_prompt_uid(self, uid: str, cfg: float | None = None) -> dict[str, Any]:
        client = AstribotS1HttpClient(self.server_url, timeout=30.0)
        res = client.set_prompt(episode_uid=uid, prompt_cfg_scale=cfg)
        h = client.health()
        with self._lock:
            self._server_health = h
            self._active_prompt_meta = _prompt_meta_from_health(h, None)
        return res

    def set_prompt_demo(self, filename: str, cfg: float | None = None) -> dict[str, Any]:
        safe = Path(filename).name
        target = DEMOS_DIR / safe
        if not target.is_file():
            raise FileNotFoundError(f"Demo file not found: {safe}")
        client = AstribotS1HttpClient(self.server_url, timeout=60.0)
        res = client.upload_mp4_prompt(target, prompt_cfg_scale=cfg)
        h = client.health()
        with self._lock:
            self._server_health = h
            self._active_prompt_meta = {
                "kind": "local_mp4",
                "prompt_id": safe,
                "prompt_demo_file": safe,
                "prompt_video_path": str(target),
                "task_key": f"mp4::{safe}",
                "object_name": None,
            }
        return res

    def save_uploaded_demo(self, filename: str, raw_bytes: bytes, activate: bool = True, cfg: float | None = None) -> dict[str, Any]:
        stem = _sanitize_name(Path(filename).stem)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_name = f"{stem}_{ts}.mp4"
        out_path = DEMOS_DIR / out_name
        out_path.write_bytes(raw_bytes)
        prompt_res = None
        if activate:
            prompt_res = self.set_prompt_demo(out_name, cfg=cfg)
        return {"filename": out_name, "prompt_result": prompt_res}

    def start_record_demo(self, name: str, duration_s: float = 6.0, fps: float = 30.0) -> dict[str, Any]:
        duration_s = max(1.0, min(15.0, float(duration_s)))
        fps = max(10.0, min(30.0, float(fps)))
        with self._lock:
            self._reconcile_job_locked()
            if self._job_state != "IDLE":
                raise RuntimeError(f"当前忙于 {self._job_state}，无法开始录制")
            self._job_state = "RECORDING_DEMO"
            self._job_detail = f"正在录制现场示范 ({duration_s:.1f}s)..."
            ts = time.strftime("%Y%m%d_%H%M%S")
            fname = f"{_sanitize_name(name)}_{ts}.mp4"
            self._recording_state = {
                "active": True,
                "filename": fname,
                "elapsed_s": 0.0,
                "duration_s": duration_s,
                "frames": 0,
                "error": None,
            }

        out_path = DEMOS_DIR / fname

        def _rec_worker() -> None:
            writer = None
            try:
                head_rgb = self._decode_latest_rgb("cam_high")
                h, w = head_rgb.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
                if not writer.isOpened():
                    raise RuntimeError("OpenCV VideoWriter failed to open mp4v writer")
                total_frames = max(1, int(round(duration_s * fps)))
                t0 = time.monotonic()
                for idx in range(total_frames):
                    if self._stop_evt.is_set():
                        break
                    with self._lock:
                        if self._job_state != "RECORDING_DEMO":
                            break
                    frame_rgb = self._decode_latest_rgb("cam_high")
                    writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
                    elapsed = time.monotonic() - t0
                    with self._lock:
                        self._recording_state["elapsed_s"] = round(elapsed, 2)
                        self._recording_state["frames"] = idx + 1
                    target_t = t0 + (idx + 1) / fps
                    rem = target_t - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)
            except Exception as exc:
                with self._lock:
                    self._recording_state["error"] = str(exc)
            finally:
                if writer is not None:
                    writer.release()
                with self._lock:
                    self._recording_state["active"] = False
                    if self._job_state == "RECORDING_DEMO":
                        self._job_state = "IDLE"
                        self._job_detail = f"录制完成: {fname}"

        t = threading.Thread(target=_rec_worker, daemon=True)
        t.start()
        return {"filename": fname, "duration_s": duration_s, "fps": fps}

    # ------------------------------------------------------------------
    # Archived Rollouts Management & Standalone 3-View Recorder
    # ------------------------------------------------------------------
    def list_rollouts(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for d in sorted(ROLLOUTS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if not d.is_dir():
                continue
            meta_file = d / "trial_meta.json"
            meta = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    pass
            files = {p.name: round(p.stat().st_size / 1024.0, 1) for p in d.iterdir() if p.is_file()}
            items.append({"trial_id": d.name, "meta": meta, "files_kb": files})
        return items

    def _active_trial_ids_locked(self) -> set[str]:
        recorder = self._rollout_rec_info or {}
        return {tid for tid in (
            self._live_trial_id, self._manual_trial_id, self._dry_trial_id,
            recorder.get("trial_id"),
        ) if tid}

    def delete_rollout(self, trial_id: str) -> None:
        safe = Path(trial_id).name
        target = ROLLOUTS_DIR / safe
        with self._lock:
            if safe in self._active_trial_ids_locked():
                raise RuntimeError("Cannot delete an active running trial")
            if safe in ("", ".", "..") or target.is_symlink() or not target.is_dir():
                raise FileNotFoundError(f"Rollout folder not found: {safe}")
            shutil.rmtree(target)

    def _resolve_media_path(self, rel_src: str) -> Path:
        clean = str(rel_src or "").lstrip("/")
        parts = Path(clean).parts
        if len(parts) == 2 and parts[0] == "demos":
            p = (DEMOS_DIR / parts[1]).resolve()
            if p.parent == DEMOS_DIR.resolve() and p.is_file():
                return p
        elif len(parts) == 3 and parts[0] == "rollouts":
            p = (ROLLOUTS_DIR / parts[1] / parts[2]).resolve()
            if p.parent.parent == ROLLOUTS_DIR.resolve() and p.is_file():
                return p
        elif len(parts) == 4 and parts[0] == "teleop":
            p = (TELEOP_DATASET_DIR / parts[1] / parts[2] / parts[3]).resolve()
            if p.parent.parent.parent == TELEOP_DATASET_DIR.resolve() and p.is_file():
                return p
        elif len(parts) == 2 and parts[0] == "prompt_cache":
            p = (PROMPT_CACHE_DIR / parts[1]).resolve()
            if p.parent == PROMPT_CACHE_DIR.resolve() and p.is_file():
                return p
        raise FileNotFoundError(f"Media not found or disallowed: {rel_src}")

    def _active_prompt_cached_src_locked(self) -> str | None:
        meta = self._active_prompt_meta or {}
        if meta.get("kind") == "local_mp4" and meta.get("prompt_demo_file"):
            p = DEMOS_DIR / Path(str(meta["prompt_demo_file"])).name
            return f"demos/{p.name}" if p.is_file() else None
        if meta.get("kind") == "episode_uid" and meta.get("prompt_id"):
            safe = f"{_sanitize_name(str(meta['prompt_id']))}.mp4"
            p = PROMPT_CACHE_DIR / safe
            return f"prompt_cache/{safe}" if (p.is_file() and p.stat().st_size > 0) else None
        return None

    def ensure_prompt_video_cached(self, episode_uid: str | None = None) -> dict[str, Any]:
        """Ensure built-in training UID prompt video is downloaded & cached locally as an OpenCV-readable MP4."""
        with self._lock:
            pmeta = copy.deepcopy(self._active_prompt_meta)
        if not episode_uid and pmeta.get("kind") == "local_mp4" and pmeta.get("prompt_demo_file"):
            fname = Path(str(pmeta["prompt_demo_file"])).name
            return {
                "kind": "local_mp4",
                "episode_uid": None,
                "rel_src": f"demos/{fname}",
                "url": f"/demos/{fname}",
            }

        uid = str(episode_uid or pmeta.get("prompt_id") or "").strip()
        if not uid:
            raise ValueError("episode_uid is required when active prompt is not episode_uid")
        safe_name = f"{_sanitize_name(uid)}.mp4"
        dest = PROMPT_CACHE_DIR / safe_name
        if not (dest.is_file() and dest.stat().st_size > 0):
            client = AstribotS1HttpClient(self.server_url, timeout=45.0)
            raw = client.download_prompt_video(uid)
            if not raw:
                raise RuntimeError(f"Server returned empty prompt video for {uid}")
            PROMPT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, dest)
        return {
            "kind": "episode_uid",
            "episode_uid": uid,
            "rel_src": f"prompt_cache/{safe_name}",
            "url": f"/prompt_cache/{safe_name}",
        }

    def get_video_info(self, rel_src: str) -> dict[str, Any]:
        p = self._resolve_media_path(rel_src)
        cap = cv2.VideoCapture(str(p))
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {rel_src}")
            frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
            if fps <= 0:
                fps = 20.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            return {
                "src": rel_src.lstrip("/"),
                "frames": frames,
                "fps": round(fps, 2),
                "duration_s": round(frames / fps, 3),
                "width": w,
                "height": h,
            }
        finally:
            cap.release()

    def read_video_frame_jpeg(self, rel_src: str, frame_idx: int, max_w: int = 640) -> bytes:
        p = self._resolve_media_path(rel_src)
        cap = cv2.VideoCapture(str(p))
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {rel_src}")
            total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
            idx = max(0, min(total - 1, int(frame_idx)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Failed to decode frame {idx} from {rel_src}")
            if max_w > 0 and bgr.shape[1] > max_w:
                new_h = max(1, int(round(bgr.shape[0] * (max_w / bgr.shape[1]))))
                bgr = cv2.resize(bgr, (max_w, new_h))
            ok_enc, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if not ok_enc:
                raise RuntimeError("JPEG encode failed")
            return buf.tobytes()
        finally:
            cap.release()

    def mjpeg_video_loop(self, rel_src: str, fps: float = 15.0, max_w: int = 640) -> Generator[bytes, None, None]:
        p = self._resolve_media_path(rel_src)
        fps = max(1.0, min(30.0, float(fps)))
        delay = 1.0 / fps
        while not self._stop_evt.is_set():
            cap = cv2.VideoCapture(str(p))
            try:
                while not self._stop_evt.is_set():
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    if max_w > 0 and bgr.shape[1] > max_w:
                        new_h = max(1, int(round(bgr.shape[0] * (max_w / bgr.shape[1]))))
                        bgr = cv2.resize(bgr, (max_w, new_h))
                    ok_enc, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok_enc:
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                    time.sleep(delay)
            finally:
                cap.release()
            time.sleep(0.05)

    def record_manual_rollout(self, *, duration_s: float = 1.5, stage: str = "stage0", cfg: float = 2.0) -> dict[str, Any]:
        duration_s = max(0.5, min(20.0, float(duration_s)))
        with self._lock:
            self._reconcile_job_locked()
            if self._job_state != "IDLE":
                raise RuntimeError(f"当前忙于 {self._job_state}")
            if not self._ros_connected:
                raise RuntimeError("ROS1 未连接，无法录制三视角视频")
            self._job_state = "RECORDING_DEMO"
            self._job_detail = f"正在录制三视角归档测试 ({duration_s:.1f}s)..."
            pmeta = copy.deepcopy(self._active_prompt_meta)

        trial_id = f"manual_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        meta = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": stage,
            "mode": "manual_video",
            "layout_tag": "normal",
            "control_tag": "guided",
            "prompt_kind": pmeta["kind"],
            "prompt_id": pmeta["prompt_id"],
            "prompt_demo_file": pmeta["prompt_demo_file"],
            "prompt_video_path": pmeta["prompt_video_path"],
            "cfg": float(cfg),
        }
        try:
            with self._lock:
                self._manual_trial_id = trial_id
            self._start_rollout_video_recorder(trial_id, meta)
            time.sleep(duration_s)
            info = self._stop_rollout_video_recorder({"stop_reason": "manual_complete"})
            sbs_ok = bool(info and info.get("sbs_ok"))
            has_vid = info is not None and (info["trial_dir"] / "rollout_3view.mp4").exists()
            copied_prompt = info.get("copied_prompt_name") if info else None
            prompt_demo_file = pmeta.get("prompt_demo_file")
            prompt_video_url = (
                f"/rollouts/{trial_id}/{copied_prompt}"
                if copied_prompt
                else (f"/demos/{prompt_demo_file}" if prompt_demo_file else None)
            )
            trial_rec = {
                "trial_id": trial_id,
                "timestamp": meta["timestamp"],
                "stage": stage,
                "mode": "manual_video",
                "layout_tag": "normal",
                "control_tag": "guided",
                "prompt_kind": pmeta["kind"],
                "prompt_id": pmeta["prompt_id"],
                "prompt_demo_file": prompt_demo_file,
                "prompt_video_path": pmeta["prompt_video_path"],
                "prompt": pmeta.get("task_key") or pmeta["prompt_id"],
                "cfg": float(cfg),
                "has_video": bool(has_vid),
                "local_3view_mp4": f"{trial_id}/rollout_3view.mp4" if has_vid else None,
                "local_head_mp4": f"{trial_id}/rollout_head.mp4" if has_vid else None,
                "local_3view_url": f"/rollouts/{trial_id}/rollout_3view.mp4" if has_vid else None,
                "local_head_url": f"/rollouts/{trial_id}/rollout_head.mp4" if has_vid else None,
                "local_sbs_mp4": f"{trial_id}/rollout_side_by_side.mp4" if sbs_ok else None,
                "local_sbs_url": f"/rollouts/{trial_id}/rollout_side_by_side.mp4" if sbs_ok else None,
                "prompt_video_url": prompt_video_url,
                "stop_reason": "manual_complete",
                "outcome": "pending",
                "notes": "",
            }
            with self._lock:
                self._append_trial(trial_rec)
                self._last_finished_trial = copy.deepcopy(trial_rec)
            return {
                "trial_id": trial_id,
                "frames": info["frames"] if info else 0,
                "duration_s": info["duration_s"] if info else 0.0,
                "rollout_3view_url": f"/rollouts/{trial_id}/rollout_3view.mp4",
                "rollout_head_url": f"/rollouts/{trial_id}/rollout_head.mp4",
                "rollout_sbs_url": f"/rollouts/{trial_id}/rollout_side_by_side.mp4" if sbs_ok else None,
                "meta_url": f"/rollouts/{trial_id}/trial_meta.json",
                "prompt_meta": pmeta,
            }
        finally:
            with self._lock:
                self._manual_trial_id = None
                if self._job_state == "RECORDING_DEMO":
                    self._job_state = "IDLE"
                    self._job_detail = f"三视角录制完成: {trial_id}"

    # ------------------------------------------------------------------
    # Offline Dry-Run & ICL Verification Engine (ZERO robot motion)
    # ------------------------------------------------------------------
    def _step_dry_once(
        self,
        client: AstribotS1HttpClient,
        cur_c34: np.ndarray,
        head_rgb: np.ndarray,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        *,
        cfg: float,
        exec_horizon: int,
        frame_step: int = 0,
        video_denoise_steps: int | None = None,
        action_steps: int | None = None,
        return_model_video: bool = False,
        locked_robot_init_c34: np.ndarray | None = None,
        offset_m: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
        if locked_robot_init_c34 is None:
            locked_robot_init_c34 = cur_c34
            offset_m = self._dry_offset()
        model_cur = robot_state_to_model_c34(cur_c34, offset_m) if offset_m is not None else cur_c34
        cmd, info = client.step_chunk(
            head_rgb,
            left_rgb,
            right_rgb,
            model_cur,
            frame_step=frame_step,
            video_denoise_steps=video_denoise_steps,
            action_steps=action_steps,
            return_model_video=return_model_video,
        )
        pred = np.asarray(
            info["predicted_cmd34_chunk"] if info.get("predicted_cmd34_chunk") is not None else cmd,
            dtype=np.float32,
        )
        if offset_m is not None:
            cmd = model_chunk_to_robot_c34(cmd, locked_robot_init_c34, offset_m)
            pred = model_chunk_to_robot_c34(pred, locked_robot_init_c34, offset_m)
            if info.get("predicted_cmd34_chunk") is not None:
                info["predicted_cmd34_chunk"] = pred.tolist()
        return cmd, info, pred

    def _rollout_dry_open_loop(
        self,
        client: AstribotS1HttpClient,
        init_c34: np.ndarray,
        head_rgb: np.ndarray,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        *,
        cfg: float,
        dry_horizon: int = 24,
        dry_chunks: int = 4,
        video_denoise_steps: int = 0,
        action_steps: int = 10,
        collect_model_videos: bool = False,
    ) -> tuple[list[np.ndarray], list[dict[str, Any]], np.ndarray, float, list[str]]:
        """Execute multi-chunk open-loop autoregressive rollout under dry_run=True (ZERO robot motion)."""
        horizon = max(1, min(24, int(dry_horizon)))
        n_chunks = max(1, min(8, int(dry_chunks)))
        k_vid = max(0, min(50, int(video_denoise_steps)))
        a_steps = max(1, min(50, int(action_steps)))
        want_vid = bool(collect_model_videos and k_vid > 0)

        offset_m = self._dry_offset()
        client.reset(
            robot_state_to_model_c34(init_c34, offset_m) if offset_m is not None else init_c34,
            prompt_cfg_scale=float(cfg),
            exec_horizon=horizon,
            action_steps=a_steps,
            video_denoise_steps=k_vid,
            dry_run=True,
        )

        sim_c34 = init_c34.astype(np.float32).copy()
        frame_step = 0
        preds: list[np.ndarray] = []
        infos: list[dict[str, Any]] = []
        model_video_urls: list[str] = []
        cmd0_hold_diff = 0.0

        for c_idx in range(n_chunks):
            cmd, info, pred = self._step_dry_once(
                client,
                sim_c34,
                head_rgb,
                left_rgb,
                right_rgb,
                cfg=cfg,
                exec_horizon=horizon,
                frame_step=frame_step,
                video_denoise_steps=k_vid,
                action_steps=a_steps,
                return_model_video=want_vid,
                locked_robot_init_c34=init_c34,
                offset_m=offset_m,
            )
            if c_idx == 0:
                cmd0_hold_diff = float(np.max(np.abs(cmd - init_c34[None, :])))
            mv_url = info.get("model_video_url") or (
                f"/model_video/{info['model_video_id']}" if info.get("model_video_id") else None
            )
            if mv_url:
                model_video_urls.append(str(mv_url))
            preds.append(pred)
            infos.append(info)

            if c_idx < n_chunks - 1 and len(pred) > 0:
                if len(pred) >= 4:
                    mid_idx = len(pred) // 2
                    mid_c34 = pred[mid_idx].astype(np.float32).copy()
                    mid_c34[0:9] = init_c34[0:9]
                    mid_c34[29:34] = init_c34[29:34]
                    mid_c34[18] = float(np.clip(mid_c34[18], 0.0, 100.0))
                    mid_c34[28] = float(np.clip(mid_c34[28], 0.0, 100.0))
                    try:
                        client.record_obs(
                            head_rgb,
                            left_rgb,
                            right_rgb,
                            robot_state_to_model_c34(mid_c34, offset_m) if offset_m is not None else mid_c34,
                            frame_step=frame_step + mid_idx,
                        )
                    except Exception:
                        pass

                sim_c34 = pred[-1].astype(np.float32).copy()
                sim_c34[0:9] = init_c34[0:9]
                sim_c34[29:34] = init_c34[29:34]
                sim_c34[18] = float(np.clip(sim_c34[18], 0.0, 100.0))
                sim_c34[28] = float(np.clip(sim_c34[28], 0.0, 100.0))
                frame_step += len(pred)

        full_pred = np.concatenate(preds, axis=0)
        return preds, infos, full_pred, cmd0_hold_diff, model_video_urls

    def _save_dry_overlay_image(
        self,
        trial_id: str,
        head_rgb: np.ndarray,
        summary0: dict[str, Any],
        meta: dict[str, Any],
        full_summary: dict[str, Any] | None = None,
    ) -> str | None:
        """Archive trajectory-overlay visual snapshot (`dry_overlay.jpg` + `trial_meta.json`) for every Dry-Run."""
        try:
            trial_dir = ROLLOUTS_DIR / trial_id
            trial_dir.mkdir(parents=True, exist_ok=True)
            vis = cv2.cvtColor(np.asarray(head_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)

            full_s = full_summary or summary0
            c0_steps = int(summary0.get("steps") or len(summary0.get("left_uv") or []))
            tot_steps = int(full_s.get("steps") or c0_steps)
            tot_dur = round(tot_steps / 30.0, 1)

            def _draw_uv_segment(
                pts: list[tuple[int, int]],
                bgr: tuple[int, int, int],
                *,
                dashed: bool = False,
                arrow_label: str | None = None,
            ) -> None:
                if len(pts) < 2:
                    return
                for i in range(len(pts) - 1):
                    if dashed and (i % 2 == 1):
                        continue
                    cv2.line(vis, pts[i], pts[i + 1], (0, 0, 0), 7 if not dashed else 5, cv2.LINE_AA)
                for i in range(len(pts) - 1):
                    if dashed and (i % 2 == 1):
                        continue
                    cv2.line(vis, pts[i], pts[i + 1], bgr, 3 if not dashed else 2, cv2.LINE_AA)
                if arrow_label:
                    end_pt = pts[-1]
                    prev_pt = pts[-2]
                    for p in reversed(pts[:-1]):
                        if ((end_pt[0] - p[0]) ** 2 + (end_pt[1] - p[1]) ** 2) >= 9:
                            prev_pt = p
                            break
                    cv2.arrowedLine(vis, prev_pt, end_pt, (0, 0, 0), 6, cv2.LINE_AA, tipLength=0.45)
                    cv2.arrowedLine(vis, prev_pt, end_pt, bgr, 3, cv2.LINE_AA, tipLength=0.45)
                    tx = min(1150, max(12, end_pt[0] + 10))
                    ty = min(700, max(54, end_pt[1] - 6))
                    cv2.putText(vis, arrow_label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(vis, arrow_label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr, 2, cv2.LINE_AA)

            def _draw_uv_arm(uvs: Any, bgr: tuple[int, int, int], init_uv: Any, init_lbl: str, arm_tag: str) -> None:
                pts = [tuple(int(round(v)) for v in uv) for uv in (uvs or []) if uv is not None]
                if len(pts) >= 2:
                    has_extrap = len(pts) > c0_steps and c0_steps >= 2
                    pts_c0 = pts[:c0_steps] if has_extrap else pts
                    _draw_uv_segment(
                        pts_c0,
                        bgr,
                        dashed=False,
                        arrow_label=None if has_extrap else f"{arm_tag} {tot_dur}s",
                    )
                    if has_extrap:
                        pts_ext = pts[c0_steps - 1 :]
                        _draw_uv_segment(
                            pts_ext,
                            bgr,
                            dashed=True,
                            arrow_label=f"{arm_tag} {tot_dur}s",
                        )
                if init_uv is not None and len(init_uv) >= 2:
                    ix, iy = int(round(init_uv[0])), int(round(init_uv[1]))
                    cv2.circle(vis, (ix, iy), 9, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(vis, (ix, iy), 6, bgr, 3, cv2.LINE_AA)
                    cv2.circle(vis, (ix, iy), 2, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.putText(vis, init_lbl, (ix + 11, iy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(vis, init_lbl, (ix + 11, iy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, bgr, 2, cv2.LINE_AA)

            _draw_uv_arm(full_s.get("left_uv"), (248, 189, 56), full_s.get("init_left_uv"), "L0", "L")
            _draw_uv_arm(full_s.get("right_uv"), (11, 158, 245), full_s.get("init_right_uv"), "R0", "R")

            banner = np.full((38, vis.shape[1], 3), (15, 22, 34), dtype=np.uint8)
            hdr = (
                f"{trial_id} | {meta.get('stage','')} | Prompt={meta.get('prompt_id','')} | "
                f"cfg={meta.get('cfg','')} | {tot_steps}f ({tot_dur}s) | locked={meta.get('locked_max_delta',0.0)}"
            )
            cv2.putText(banner, hdr[:115], (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (56, 189, 248), 1, cv2.LINE_AA)
            out_img = np.vstack([banner, vis])
            cv2.imwrite(str(trial_dir / "dry_overlay.jpg"), out_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            meta_record = {
                **meta,
                "trial_id": trial_id,
                "dry_overlay_jpg": "dry_overlay.jpg",
                "outcome": "pending",
                "notes": "离线开环验证",
            }
            (trial_dir / "trial_meta.json").write_text(
                json.dumps(meta_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            return f"{trial_id}/dry_overlay.jpg"
        except Exception:
            return None

    def run_dry_run_single(
        self,
        *,
        cfg: float = 2.0,
        exec_horizon: int = 24,
        dry_chunks: int = 4,
        dry_horizon: int | None = None,
        video_denoise_steps: int = 0,
        action_steps: int = 10,
        stage: str = "stage0",
        layout_tag: str = "normal",
        control_tag: str = "guided",
    ) -> dict[str, Any]:
        horizon = int(dry_horizon if dry_horizon is not None else exec_horizon)
        horizon = max(1, min(24, horizon))
        n_chunks = max(1, min(8, int(dry_chunks)))
        k_vid = max(0, min(50, int(video_denoise_steps)))
        a_steps = max(1, min(50, int(action_steps)))
        with self._lock:
            self._reconcile_job_locked()
            if self._job_state != "IDLE":
                raise RuntimeError(f"当前忙于 {self._job_state}")
            self._job_state = "DRY_RUN"
            self._job_detail = f"正在执行 {n_chunks}×{horizon} 步离线开环 Dry-Run (k={k_vid}, 不下发动作)..."
            pmeta = copy.deepcopy(self._active_prompt_meta)
        try:
            cur_c34, head_rgb, left_rgb, right_rgb, snap_source = self._get_eval_snapshot()
            bg_ts = self._set_traj_bg_from_rgb(head_rgb, source=snap_source)
            client = AstribotS1HttpClient(self.server_url, timeout=120.0)
            health_before = client.health()
            pmeta = _prompt_meta_from_health(health_before, pmeta)

            preds, infos, full_pred, cmd0_hold_diff, mv_urls = self._rollout_dry_open_loop(
                client,
                cur_c34,
                head_rgb,
                left_rgb,
                right_rgb,
                cfg=cfg,
                dry_horizon=horizon,
                dry_chunks=n_chunks,
                video_denoise_steps=k_vid,
                action_steps=a_steps,
                collect_model_videos=(k_vid > 0),
            )

            chunk_summaries = [_summarize_pred_chunk(p, cur_c34) for p in preds]
            summary0 = chunk_summaries[0]
            summary1 = chunk_summaries[1] if len(chunk_summaries) > 1 else None
            full_summary = _summarize_pred_chunk(full_pred, cur_c34)

            trial_id = f"dry_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
            with self._lock:
                self._dry_trial_id = trial_id
            ts_str = time.strftime("%Y-%m-%d %H:%M:%S")
            locked_delta = max(float(inf.get("locked_max_delta", 0.0)) for inf in infos)
            max_jump = max(float(inf.get("max_step_jump_cm", 0.0)) for inf in infos)
            total_lat = sum(float(inf.get("latency_ms", 0.0)) for inf in infos)
            total_steps = int(len(full_pred))
            total_dur_s = round(total_steps / 30.0, 2)

            prompt_video_url = f"/demos/{pmeta['prompt_demo_file']}" if pmeta.get("prompt_demo_file") else None
            if prompt_video_url is None and pmeta.get("kind") == "episode_uid" and pmeta.get("prompt_id"):
                try:
                    cached = self.ensure_prompt_video_cached(str(pmeta["prompt_id"]))
                    prompt_video_url = cached["url"]
                except Exception:
                    pass

            local_model_mp4 = None
            model_video_url = None
            if mv_urls:
                trial_dir = ROLLOUTS_DIR / trial_id
                trial_dir.mkdir(parents=True, exist_ok=True)
                tmp_clips: list[Path] = []
                for idx_mv, mv_url in enumerate(mv_urls):
                    try:
                        clip_bytes = client.download_model_video(mv_url)
                        clip_p = trial_dir / f"_chunk_{idx_mv}.mp4"
                        clip_p.write_bytes(clip_bytes)
                        tmp_clips.append(clip_p)
                    except Exception:
                        pass
                out_model = trial_dir / "model_rollout.mp4"
                if tmp_clips and _stitch_mp4_files(tmp_clips, out_model, default_fps=3.75):
                    local_model_mp4 = f"{trial_id}/model_rollout.mp4"
                    model_video_url = f"/rollouts/{trial_id}/model_rollout.mp4"
                for cp in tmp_clips:
                    cp.unlink(missing_ok=True)

            dry_meta = {
                "timestamp": ts_str,
                "stage": stage,
                "mode": "dry_run",
                "snapshot_source": snap_source,
                "layout_tag": layout_tag,
                "control_tag": control_tag,
                "prompt_kind": pmeta["kind"],
                "prompt_id": pmeta["prompt_id"],
                "prompt_demo_file": pmeta["prompt_demo_file"],
                "prompt_video_path": pmeta["prompt_video_path"],
                "cfg": float(cfg),
                "video_denoise_steps": k_vid,
                "action_steps": a_steps,
                "dry_chunks": n_chunks,
                "dry_horizon": horizon,
                "total_steps": total_steps,
                "total_duration_s": total_dur_s,
                "locked_max_delta": locked_delta,
                "local_model_mp4": "model_rollout.mp4" if local_model_mp4 else None,
            }
            dry_overlay_rel = self._save_dry_overlay_image(
                trial_id, head_rgb, summary0, dry_meta, full_summary=full_summary
            )
            dry_overlay_url = f"/rollouts/{dry_overlay_rel}" if dry_overlay_rel else None

            result = {
                "trial_id": trial_id,
                "timestamp": ts_str,
                "snapshot_source": snap_source,
                "bg_ts": bg_ts,
                "dry_overlay_url": dry_overlay_url,
                "prompt_video_url": prompt_video_url,
                "local_model_mp4": local_model_mp4,
                "model_video_url": model_video_url,
                "prompt": health_before.get("active_prompt") or {},
                "prompt_meta": pmeta,
                "cfg": float(cfg),
                "video_denoise_steps": k_vid,
                "action_steps": a_steps,
                "exec_horizon": horizon,
                "dry_chunks": n_chunks,
                "dry_horizon": horizon,
                "total_steps": total_steps,
                "total_duration_s": total_dur_s,
                "layout_tag": layout_tag,
                "control_tag": control_tag,
                "latency_ms": round(total_lat, 2),
                "avg_chunk_latency_ms": round(total_lat / max(1, len(infos)), 2),
                "locked_max_delta": locked_delta,
                "max_step_jump_cm": round(max_jump, 3),
                "dry_run_hold_diff": cmd0_hold_diff,
                "chunk0": summary0,
                "chunk1": summary1,
                "chunks": chunk_summaries,
                "full": full_summary,
            }
            self._append_trial(
                {
                    "trial_id": trial_id,
                    "timestamp": ts_str,
                    "stage": stage,
                    "mode": "dry_run",
                    "snapshot_source": snap_source,
                    "layout_tag": layout_tag,
                    "control_tag": control_tag,
                    "prompt_kind": pmeta["kind"],
                    "prompt_id": pmeta["prompt_id"],
                    "prompt_demo_file": pmeta["prompt_demo_file"],
                    "prompt_video_path": pmeta["prompt_video_path"],
                    "prompt_video_url": prompt_video_url,
                    "prompt": pmeta["task_key"],
                    "cfg": float(cfg),
                    "video_denoise_steps": k_vid,
                    "action_steps": a_steps,
                    "total_steps": total_steps,
                    "latency_ms": result["latency_ms"],
                    "locked_max_delta": locked_delta,
                    "max_step_jump_cm": result["max_step_jump_cm"],
                    "left_delta_cm": full_summary["left_delta_cm"],
                    "right_delta_cm": full_summary["right_delta_cm"],
                    "has_video": bool(local_model_mp4),
                    "local_model_mp4": local_model_mp4,
                    "model_video_url": model_video_url,
                    "dry_overlay_jpg": dry_overlay_rel,
                    "dry_overlay_url": dry_overlay_url,
                    "outcome": "pending",
                    "notes": f"离线开环 {n_chunks}×{horizon} 步 ({total_dur_s}s, k={k_vid})",
                }
            )
            with self._lock:
                self._last_dry_run = result
                self._server_health = client.health()
                self._active_prompt_meta = pmeta
            return result
        finally:
            with self._lock:
                self._dry_trial_id = None
                if self._job_state == "DRY_RUN":
                    self._job_state = "IDLE"
                    self._job_detail = "离线 Dry-Run 完成"

    def run_dry_run_compare(
        self,
        cfg: float = 2.5,
        exec_horizon: int = 24,
        dry_chunks: int = 3,
        dry_horizon: int | None = None,
        video_denoise_steps: int = 0,
        action_steps: int = 10,
    ) -> dict[str, Any]:
        horizon = max(1, min(24, int(dry_horizon if dry_horizon is not None else exec_horizon)))
        n_chunks = max(1, min(8, int(dry_chunks)))
        k_vid = max(0, min(50, int(video_denoise_steps)))
        a_steps = max(1, min(50, int(action_steps)))
        with self._lock:
            self._reconcile_job_locked()
            if self._job_state != "IDLE":
                raise RuntimeError(f"当前忙于 {self._job_state}")
            self._job_state = "DRY_RUN"
            self._job_detail = f"正在对比 可乐 / 玉米 / 胡萝卜 ({n_chunks}×{horizon} 步, k={k_vid})..."
            prev_meta = copy.deepcopy(self._active_prompt_meta)

        cases = [
            ("pnp_0827_ep000016", "cola can (可乐)", "#ef4444"),
            ("pnp_0827_ep000056", "corn (玉米)", "#eab308"),
            ("pnp_0827_ep000360", "plush carrot (胡萝卜)", "#f97316"),
        ]
        client = AstribotS1HttpClient(self.server_url, timeout=120.0)
        prev_health = client.health()
        prev_prompt = prev_health.get("active_prompt") or {}
        prev_cfg = float(prev_health.get("prompt_cfg_scale", 2.0))

        try:
            cur_c34, head_rgb, left_rgb, right_rgb, snap_source = self._get_eval_snapshot()
            bg_ts = self._set_traj_bg_from_rgb(head_rgb, source=snap_source)
            series: list[dict[str, Any]] = []
            endpoints: dict[str, tuple[np.ndarray, np.ndarray]] = {}

            for uid, label, color in cases:
                client.set_prompt(episode_uid=uid, prompt_cfg_scale=float(cfg))
                preds, infos, full_pred, _, _ = self._rollout_dry_open_loop(
                    client,
                    cur_c34,
                    head_rgb,
                    left_rgb,
                    right_rgb,
                    cfg=cfg,
                    dry_horizon=horizon,
                    dry_chunks=n_chunks,
                    video_denoise_steps=k_vid,
                    action_steps=a_steps,
                    collect_model_videos=False,
                )
                s = _summarize_pred_chunk(full_pred, cur_c34)
                endpoints[uid] = (full_pred[-1, 9:12].copy(), full_pred[-1, 19:22].copy())
                series.append(
                    {
                        "uid": uid,
                        "label": label,
                        "color": color,
                        "chunk0_steps": int(len(preds[0])),
                        "total_steps": int(len(full_pred)),
                        "total_duration_s": round(len(full_pred) / 30.0, 2),
                        "latency_ms": round(sum(float(x.get("latency_ms", 0.0)) for x in infos), 2),
                        "locked_max_delta": max(float(x.get("locked_max_delta", 0.0)) for x in infos),
                        "max_step_jump_cm": round(max(float(x.get("max_step_jump_cm", 0.0)) for x in infos), 3),
                        **s,
                    }
                )

            sep_cola_corn = None
            if "pnp_0827_ep000016" in endpoints and "pnp_0827_ep000056" in endpoints:
                l1, r1 = endpoints["pnp_0827_ep000016"]
                l2, r2 = endpoints["pnp_0827_ep000056"]
                sep_cola_corn = {
                    "left_cm": round(float(np.linalg.norm(l1 - l2) * 100.0), 2),
                    "right_cm": round(float(np.linalg.norm(r1 - r2) * 100.0), 2),
                }

            result = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "snapshot_source": snap_source,
                "bg_ts": bg_ts,
                "cfg": float(cfg),
                "dry_chunks": n_chunks,
                "dry_horizon": horizon,
                "series": series,
                "cola_vs_corn_sep_cm": sep_cola_corn,
            }
            with self._lock:
                self._last_compare = result
            return result
        finally:
            try:
                if prev_prompt.get("kind") == "episode_uid" and prev_prompt.get("episode_uid"):
                    client.set_prompt(episode_uid=prev_prompt["episode_uid"], prompt_cfg_scale=prev_cfg)
                elif prev_meta.get("prompt_demo_file"):
                    demo_p = DEMOS_DIR / prev_meta["prompt_demo_file"]
                    if demo_p.is_file():
                        client.upload_mp4_prompt(demo_p, prompt_cfg_scale=prev_cfg)
                self._server_health = client.health()
                self._active_prompt_meta = _prompt_meta_from_health(self._server_health, prev_meta)
            except Exception:
                pass
            with self._lock:
                if self._job_state == "DRY_RUN":
                    self._job_state = "IDLE"
                    self._job_detail = "多提示离线对比完成"

    def run_dry_run_ablation(
        self,
        cfg_values: tuple[float, ...] = (0.0, 1.0, 2.0, 2.5),
        exec_horizon: int = 24,
        dry_chunks: int = 3,
        dry_horizon: int | None = None,
        video_denoise_steps: int = 0,
        action_steps: int = 10,
    ) -> dict[str, Any]:
        """Sweep CFG (from 0.0 unconditional to 2.5 guided) on the active prompt without moving."""
        horizon = max(1, min(24, int(dry_horizon if dry_horizon is not None else exec_horizon)))
        n_chunks = max(1, min(8, int(dry_chunks)))
        k_vid = max(0, min(50, int(video_denoise_steps)))
        a_steps = max(1, min(50, int(action_steps)))
        with self._lock:
            self._reconcile_job_locked()
            if self._job_state != "IDLE":
                raise RuntimeError(f"当前忙于 {self._job_state}")
            self._job_state = "DRY_RUN"
            self._job_detail = f"正在运行 CFG 消融 ({n_chunks}×{horizon} 步, k={k_vid})..."
            pmeta = copy.deepcopy(self._active_prompt_meta)

        client = AstribotS1HttpClient(self.server_url, timeout=120.0)
        prev_health = client.health()
        prev_cfg = float(prev_health.get("prompt_cfg_scale", 2.0))
        prev_k = int(prev_health.get("video_denoise_steps", 0))
        pmeta = _prompt_meta_from_health(prev_health, pmeta)
        palette = {0.0: "#64748b", 1.0: "#38bdf8", 2.0: "#a855f7", 2.5: "#22c55e"}

        cur_c34, head_rgb, left_rgb, right_rgb, snap_source = self._get_eval_snapshot()
        bg_ts = self._set_traj_bg_from_rgb(head_rgb, source=snap_source)
        try:
            series: list[dict[str, Any]] = []
            uncond_end: tuple[np.ndarray, np.ndarray] | None = None

            for c in cfg_values:
                cf = float(c)
                preds, infos, full_pred, _, _ = self._rollout_dry_open_loop(
                    client,
                    cur_c34,
                    head_rgb,
                    left_rgb,
                    right_rgb,
                    cfg=cf,
                    dry_horizon=horizon,
                    dry_chunks=n_chunks,
                    video_denoise_steps=k_vid,
                    action_steps=a_steps,
                    collect_model_videos=False,
                )
                s = _summarize_pred_chunk(full_pred, cur_c34)
                l_end = full_pred[-1, 9:12].copy()
                r_end = full_pred[-1, 19:22].copy()
                if abs(cf) < 1e-6:
                    uncond_end = (l_end, r_end)

                shift = {"left_cm": 0.0, "right_cm": 0.0}
                if uncond_end is not None:
                    shift = {
                        "left_cm": round(float(np.linalg.norm(l_end - uncond_end[0]) * 100.0), 2),
                        "right_cm": round(float(np.linalg.norm(r_end - uncond_end[1]) * 100.0), 2),
                    }

                series.append(
                    {
                        "cfg": cf,
                        "label": f"CFG={cf:.1f}" + (" (无条件)" if cf == 0.0 else ""),
                        "color": palette.get(cf, "#f59e0b"),
                        "chunk0_steps": int(len(preds[0])),
                        "total_steps": int(len(full_pred)),
                        "total_duration_s": round(len(full_pred) / 30.0, 2),
                        "latency_ms": round(sum(float(x.get("latency_ms", 0.0)) for x in infos), 2),
                        "locked_max_delta": max(float(x.get("locked_max_delta", 0.0)) for x in infos),
                        "max_step_jump_cm": round(max(float(x.get("max_step_jump_cm", 0.0)) for x in infos), 3),
                        "shift_from_uncond_cm": shift,
                        **s,
                    }
                )

            result = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "snapshot_source": snap_source,
                "bg_ts": bg_ts,
                "dry_chunks": n_chunks,
                "dry_horizon": horizon,
                "prompt_meta": pmeta,
                "series": series,
            }
            with self._lock:
                self._last_ablation = result
            return result
        finally:
            try:
                offset_m = self._dry_offset()
                client.reset(
                    robot_state_to_model_c34(cur_c34, offset_m) if offset_m is not None else cur_c34,
                    prompt_cfg_scale=prev_cfg,
                    exec_horizon=int(exec_horizon),
                    video_denoise_steps=prev_k,
                    dry_run=True,
                )
                self._server_health = client.health()
            except Exception:
                pass
            with self._lock:
                if self._job_state == "DRY_RUN":
                    self._job_state = "IDLE"
                    self._job_detail = "CFG 消融完成"

    def capture_swap_baseline(
        self,
        *,
        cfg: float = 2.5,
        exec_horizon: int = 15,
        video_denoise_steps: int = 0,
        action_steps: int = 10,
    ) -> dict[str, Any]:
        with self._lock:
            self._reconcile_job_locked()
            if self._job_state != "IDLE":
                raise RuntimeError(f"当前忙于 {self._job_state}")
            self._job_state = "DRY_RUN"
            self._job_detail = "正在记录布局 A 基线轨迹..."
            pmeta = copy.deepcopy(self._active_prompt_meta)
        try:
            cur_c34, head_rgb, left_rgb, right_rgb, snap_source = self._get_eval_snapshot()
            bg_ts = self._set_traj_bg_from_rgb(head_rgb, source=snap_source)
            client = AstribotS1HttpClient(self.server_url, timeout=90.0)
            h = client.health()
            pmeta = _prompt_meta_from_health(h, pmeta)
            k_vid = max(0, min(50, int(video_denoise_steps)))
            a_steps = max(1, min(50, int(action_steps)))
            offset_m = self._dry_offset()
            client.reset(
                robot_state_to_model_c34(cur_c34, offset_m) if offset_m is not None else cur_c34,
                prompt_cfg_scale=float(cfg),
                exec_horizon=int(exec_horizon),
                action_steps=a_steps,
                video_denoise_steps=k_vid,
                dry_run=True,
            )
            _, info0, pred0 = self._step_dry_once(
                client,
                cur_c34,
                head_rgb,
                left_rgb,
                right_rgb,
                cfg=cfg,
                exec_horizon=exec_horizon,
                video_denoise_steps=k_vid,
                action_steps=a_steps,
                locked_robot_init_c34=cur_c34,
                offset_m=offset_m,
            )
            s = _summarize_pred_chunk(pred0, cur_c34)
            baseline = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "snapshot_source": snap_source,
                "bg_ts": bg_ts,
                "prompt_meta": pmeta,
                "cfg": float(cfg),
                "video_denoise_steps": k_vid,
                "action_steps": a_steps,
                "latency_ms": round(float(info0.get("latency_ms", 0.0)), 2),
                "locked_max_delta": float(info0.get("locked_max_delta", 0.0)),
                "max_step_jump_cm": round(float(info0.get("max_step_jump_cm", 0.0)), 3),
                "chunk0": s,
                "dominant_arm": s["dominant_arm"],
                "left_end": [float(x) for x in pred0[-1, 9:12]],
                "right_end": [float(x) for x in pred0[-1, 19:22]],
            }
            with self._lock:
                self._swap_state = {"baseline": baseline, "comparison": None}
                self._server_health = client.health()
            return baseline
        finally:
            with self._lock:
                if self._job_state == "DRY_RUN":
                    self._job_state = "IDLE"
                    self._job_detail = "已记录布局 A 基线，请交换桌面物体后点击「互换对比 B」"

    def compare_swap_current(
        self,
        *,
        cfg: float = 2.5,
        exec_horizon: int = 15,
        video_denoise_steps: int = 0,
        action_steps: int = 10,
    ) -> dict[str, Any]:
        with self._lock:
            self._reconcile_job_locked()
            if self._job_state != "IDLE":
                raise RuntimeError(f"当前忙于 {self._job_state}")
            baseline = copy.deepcopy(self._swap_state.get("baseline"))
            if not baseline:
                raise RuntimeError("请先点击「1. 录布局 A」记录基线，再交换桌面物体进行对比")
            self._job_state = "DRY_RUN"
            self._job_detail = "正在对比互换后的布局 B 轨迹..."
            pmeta = copy.deepcopy(self._active_prompt_meta)
        try:
            cur_c34, head_rgb, left_rgb, right_rgb, snap_source = self._get_eval_snapshot()
            bg_ts = self._set_traj_bg_from_rgb(head_rgb, source=snap_source)
            client = AstribotS1HttpClient(self.server_url, timeout=90.0)
            h = client.health()
            pmeta = _prompt_meta_from_health(h, pmeta)
            k_vid = max(0, min(50, int(video_denoise_steps)))
            a_steps = max(1, min(50, int(action_steps)))
            offset_m = self._dry_offset()
            client.reset(
                robot_state_to_model_c34(cur_c34, offset_m) if offset_m is not None else cur_c34,
                prompt_cfg_scale=float(cfg),
                exec_horizon=int(exec_horizon),
                action_steps=a_steps,
                video_denoise_steps=k_vid,
                dry_run=True,
            )
            _, info0, pred0 = self._step_dry_once(
                client,
                cur_c34,
                head_rgb,
                left_rgb,
                right_rgb,
                cfg=cfg,
                exec_horizon=exec_horizon,
                video_denoise_steps=k_vid,
                action_steps=a_steps,
                locked_robot_init_c34=cur_c34,
                offset_m=offset_m,
            )
            s = _summarize_pred_chunk(pred0, cur_c34)
            l_end = pred0[-1, 9:12]
            r_end = pred0[-1, 19:22]
            l_shift = float(np.linalg.norm(l_end - np.asarray(baseline["left_end"])) * 100.0)
            r_shift = float(np.linalg.norm(r_end - np.asarray(baseline["right_end"])) * 100.0)

            dom_a = baseline["dominant_arm"]
            dom_b = s["dominant_arm"]
            arm_flipped = dom_a != dom_b
            semantic_response = arm_flipped or max(l_shift, r_shift) >= 2.5
            if arm_flipped:
                verdict = f"✅ 语义跟随强：主导手从 {dom_a} 切换为 {dom_b}（L偏移 {l_shift:.2f}cm, R偏移 {r_shift:.2f}cm），未抄原轨迹"
            elif max(l_shift, r_shift) >= 2.5:
                verdict = f"✅ 轨迹随场景显著调整（L偏移 {l_shift:.2f}cm, R偏移 {r_shift:.2f}cm），主导手 {dom_b}"
            else:
                verdict = f"⚠ 警惕轨迹复读：物体互换后轨迹偏移较小（L={l_shift:.2f}cm, R={r_shift:.2f}cm），建议提高 CFG 或使用同桌现录 .mp4"

            comparison = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "snapshot_source": snap_source,
                "bg_ts": bg_ts,
                "prompt_meta": pmeta,
                "cfg": float(cfg),
                "latency_ms": round(float(info0.get("latency_ms", 0.0)), 2),
                "locked_max_delta": float(info0.get("locked_max_delta", 0.0)),
                "max_step_jump_cm": round(float(info0.get("max_step_jump_cm", 0.0)), 3),
                "chunk0": s,
                "shift_A_vs_B_cm": {"left_cm": round(l_shift, 2), "right_cm": round(r_shift, 2)},
                "dominant_arm_A": dom_a,
                "dominant_arm_B": dom_b,
                "arm_flipped": arm_flipped,
                "semantic_response": semantic_response,
                "verdict": verdict,
            }
            with self._lock:
                self._swap_state["comparison"] = comparison
                self._server_health = client.health()
            return copy.deepcopy(self._swap_state)
        finally:
            with self._lock:
                if self._job_state == "DRY_RUN":
                    self._job_state = "IDLE"
                    self._job_detail = "布局互换对比完成"

    # ------------------------------------------------------------------
    # Subprocess Robot Control (Init Reset, Live Rollout, E-STOP)
    # ------------------------------------------------------------------
    def _subprocess_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.pop("ROS_HOSTNAME", None)
        env["ROS_MASTER_URI"] = self.ros_master_uri
        self.ros_ip = detect_robot_ros_ip()
        env["ROS_IP"] = self.ros_ip
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def get_workspace_align(self) -> dict[str, Any]:
        with self._lock:
            return self._workspace_align.copy()

    def _active_align_offset_m_locked(self) -> tuple[np.ndarray, bool]:
        align = self._workspace_align
        return offset_cm_to_m(align["dx_cm"], align["dy_cm"], align["dz_cm"]), bool(align["apply_to_policy"])

    def _dry_offset(self) -> np.ndarray | None:
        with self._lock:
            offset, enabled = self._active_align_offset_m_locked()
            return offset if enabled and np.any(np.abs(offset) > 1e-6) else None

    def _get_base_targets_for_pose(
        self, entry: dict[str, Any] | None, hdf5_path: str | None,
    ) -> dict[str, list[float]]:
        if hdf5_path:
            try:
                key = (hdf5_path, Path(hdf5_path).stat().st_mtime_ns)
            except OSError:
                key = (hdf5_path, None)
            if key not in self._hdf5_targets:
                # Invalidate all offsets for a replaced episode, including cached read failures.
                for old in list(self._ik_pose_cache):
                    if old[1] == hdf5_path:
                        del self._ik_pose_cache[old]
                for old in list(self._hdf5_targets):
                    if old[0] == hdf5_path:
                        del self._hdf5_targets[old]
                try:
                    import h5py
                    with h5py.File(hdf5_path, "r") as hf:
                        name = "joints_dict/joints_position_state"
                        joints = np.asarray(hf[name if name in hf else "joints_state25"][0], dtype=float)
                    if joints.shape != (25,) or not np.isfinite(joints).all():
                        raise ValueError("Invalid frame zero")
                    joints[[14, 22]] = 0.0
                    self._hdf5_targets[key] = {k: v.tolist() for k, v in _unpack_upper_from_joint25(joints).items()}
                except (ImportError, OSError, KeyError, IndexError, ValueError, TypeError, RuntimeError):
                    self._hdf5_targets[key] = None
            if self._hdf5_targets[key] is not None:
                return self._hdf5_targets[key]
        base = entry or self._init_poses.get(DEFAULT_INIT_POSE_ID) or DEFAULT_TARGETS
        return {k: base[k] for k in DEFAULT_TARGETS}

    def _demo_hdf5_locked(self, stem: str) -> str | None:
        try:
            stamp = MANIFEST_FILE.stat().st_mtime_ns
        except OSError:
            stamp = None
        if self._demo_lookup and self._demo_lookup[:2] == (stem, stamp):
            return self._demo_lookup[2]
        match = None
        for ep in self.teleop.list_episodes(limit=1000):
            if not ep.get("hdf5_rel"):
                continue
            path = TELEOP_DATASET_DIR / ep["hdf5_rel"]
            demo = ep.get("prompt_demo_name") or (
                f"{ep.get('object_id')}_{ep.get('layout_id')}_{ep.get('ep_id')}.mp4"
            )
            if stem in (Path(demo).stem, path.stem) and path.suffix == ".hdf5":
                match = str(path)
                break
        self._demo_lookup = (stem, stamp, match)
        return match

    def _solve_pose_locked(self, prompt_id: str | None, align: dict[str, Any]) -> dict[str, Any]:
        meta = self._active_prompt_meta or {}
        pose_id, source, hdf5_path = DEFAULT_INIT_POSE_ID, "pnp_0827_default", None
        if prompt_id and prompt_id in self._init_poses:
            pose_id, source = prompt_id, "builtin_uid"
        elif meta.get("kind") == "episode_uid" and meta.get("prompt_id") in self._init_poses:
            pose_id, source = meta["prompt_id"], "builtin_uid"
        elif meta.get("kind") == "local_mp4" and meta.get("prompt_demo_file"):
            stem = Path(meta["prompt_demo_file"]).stem
            path = self._demo_hdf5_locked(stem)
            if path and Path(path).is_file():
                pose_id, source, hdf5_path = stem, "teleop_hdf5", path

        dx, dy, dz = align["dx_cm"], align["dy_cm"], align["dz_cm"]
        key = (pose_id, hdf5_path, dx, dy, dz)
        base = self._get_base_targets_for_pose(self._init_poses.get(pose_id), hdf5_path)
        if key not in self._ik_pose_cache:
            try:
                self._ik_pose_cache[key] = solve_shifted_init_pose(base, dx_cm=dx, dy_cm=dy, dz_cm=dz)
            except ValueError as exc:
                self._ik_pose_cache[key] = {"error": str(exc)}
        if "error" in self._ik_pose_cache[key]:
            raise ValueError(self._ik_pose_cache[key]["error"])
        pose = copy.deepcopy(self._ik_pose_cache[key])
        pose["ik_errors"] = pose.pop("errors")
        pose.update(pose_id=pose_id, source=source, hdf5_path=hdf5_path,
                    short_label=pose_id[:14] if hdf5_path else pose_id.replace("pnp_0827_", ""))
        return pose

    def resolve_reset_pose(self, prompt_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            pose = self._solve_pose_locked(prompt_id, self._workspace_align)
            pose.pop("targets")
            return pose

    def set_workspace_align(
        self, *, dx_cm: float, dy_cm: float, dz_cm: float, apply_to_policy: bool = False,
    ) -> dict[str, Any]:
        align = _alignment(dx_cm, dy_cm, dz_cm, apply_to_policy)
        with self._lock:
            if self._job_state == "AUTO_ALIGN" and threading.current_thread() is not self._auto_align_thread:
                raise ValueError("自动对齐期间无法手动修改偏移")
            pose = self._solve_pose_locked(None, align)
            pose.pop("targets")
            tmp = ALIGN_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(align, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, ALIGN_FILE)
            self._workspace_align = align
            return {"workspace_align": align.copy(), "active_reset_pose": pose}

    def preview_reset_pose_ik(
        self, *, prompt_id: str | None = None, dx_cm: float | None = None,
        dy_cm: float | None = None, dz_cm: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            align = self.get_workspace_align()
            for axis, value in (("dx_cm", dx_cm), ("dy_cm", dy_cm), ("dz_cm", dz_cm)):
                if value is not None:
                    align[axis] = float(value)
            pose = self._solve_pose_locked(prompt_id, align)
            pose.update(part_max_abs_diff_rad=None, max_non_grip_diff_rad=None, planned_duration_s=None)
            # C34 contains Cartesian poses. Use the joint sample from the same ROS poll for radians.
            if self._latest_c34 is not None and self._latest_joint25 is not None:
                before = _unpack_upper_from_joint25(self._latest_joint25)
                targets = {k: np.asarray(v, dtype=float) for k, v in pose["targets"].items()}
                pose.update(_plan(before, targets))
            return pose

    def _get_base_pose_for_auto_align_locked(self) -> tuple[str, dict[str, list[float]], dict[str, Any]]:
        pose = self._solve_pose_locked(None, _alignment(0.0, 0.0, 0.0, False))
        targets = self._get_base_targets_for_pose(self._init_poses.get(pose["pose_id"]), pose.get("hdf5_path"))
        return pose["pose_id"], targets, pose

    def _check_auto_align_live_locked(self, since: float = 0.0) -> None:
        if not self._server_ok:
            raise RuntimeError("HUD 推理服务器未连接")
        if not self._ros_connected or self._latest_c34 is None:
            raise RuntimeError("ROS 或机器人 C34 状态未连接")
        if self._align_sample_time < max(since, time.monotonic() - 1.0):
            raise RuntimeError("ROS 头部图像或 C34 状态过期，请等待新数据")

    def _auto_align_snapshot(self):
        with self._lock:
            self._check_auto_align_live_locked()
            return self._decode_latest_rgb("cam_high"), self._latest_c34.copy()

    @staticmethod
    def _auto_align_jpeg(rgb: np.ndarray) -> bytes:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("Failed to encode auto-align JPEG")
        return buf.tobytes()

    def get_auto_align_preview_jpeg(self) -> bytes | None:
        with self._lock:
            return self._auto_align_preview_jpeg

    def preview_auto_align_hud(
        self, *, objective: str = "goal", dz_min: float = -2.0, dz_max: float = 4.0,
    ) -> dict[str, Any]:
        with self._lock:
            if self._job_state != "IDLE":
                raise RuntimeError(f"当前忙于 {self._job_state}")
            rgb, c34 = self._auto_align_snapshot()
            pose_id, targets, pose = self._get_base_pose_for_auto_align_locked()
            align = self.get_workspace_align()
            started = self._job_started_at
        result = estimate_optimal_align_shift(
            rgb, c34, targets, pose, self.server_url, objective=objective,
            dz_bounds=(float(dz_min), float(dz_max)),
            current_offset_cm=(align["dx_cm"], align["dy_cm"], align["dz_cm"]),
        )
        jpeg = self._auto_align_jpeg(result.pop("best_hud_rgb"))
        result.update(mode="preview", pose_id=pose_id, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                      preview_image_url="/api/align/auto_preview_image")
        with self._lock:
            if started != self._job_started_at or self._job_state != "IDLE":
                raise RuntimeError("任务已变更，请重新测算")
            self._auto_align_preview_jpeg = jpeg
            self._auto_align_result = result
            return copy.deepcopy(result)

    def start_auto_align_hud(
        self, *, objective: str = "goal", max_refine_rounds: int = 1,
        dz_min: float = -2.0, dz_max: float = 4.0, apply_to_policy: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            self._reconcile_job_locked()
            if self._job_state != "IDLE":
                raise RuntimeError(f"当前忙于 {self._job_state}")
            self._check_auto_align_live_locked()
            dz_bounds = (float(dz_min), float(dz_max))
            if (objective not in ("goal", "overall") or not all(map(math.isfinite, dz_bounds))
                    or dz_bounds[0] > dz_bounds[1]):
                raise ValueError("Invalid objective or dz bounds")
            rounds = max(0, min(2, int(max_refine_rounds)))
            self._auto_align_stop_evt.clear()
            self._job_state = "AUTO_ALIGN"
            self._job_detail = "正在自动测算最优上半身 HUD 对齐..."
            self._job_started_at = time.time()
            self._job_proc = None
            self._auto_align_result = None
            self._auto_align_preview_jpeg = None
            self._auto_align_thread = threading.Thread(
                target=self._run_auto_align_job, args=(objective, rounds, dz_bounds), daemon=True,
            )
            try:
                self._auto_align_thread.start()
            except RuntimeError:
                self._job_state, self._job_detail = "IDLE", "空闲"
                raise
            return {"job_state": self._job_state}

    def _run_auto_align_job(self, objective, max_refine_rounds, dz_bounds):
        stop = self._auto_align_stop_evt
        iterations = []
        guidance = []
        start_real = final_real = pose_id = error = None
        status = "completed"

        def check_stop():
            if stop.is_set():
                raise RuntimeError("AUTO_ALIGN_STOPPED")

        def measured(metrics, offset):
            goal, overall, _ = hud_scores(metrics)
            return dict(goal_score=goal, overall_score=overall, offset_cm=list(offset),
                        score=goal if objective == "goal" else overall)

        def _apply_and_move_upper_body(dx, dy, dz, stage_label):
            nonlocal final_real
            cmd = [sys.executable, str(ICL_DIR / "reset_upper_body_to_init.py"), "--pose-id", pose_id,
                   "--dx-cm", str(dx), "--dy-cm", str(dy), "--dz-cm", str(dz)]
            if pose.get("hdf5_path"):
                cmd.extend(["--hdf5", str(pose["hdf5_path"])])
            check_stop()
            env = self._subprocess_env()
            # A file avoids blocking the child on a full stdout pipe while polling.
            with tempfile.TemporaryFile() as output:
                with self._lock:
                    check_stop()
                    self._check_auto_align_live_locked()
                    active_id, active_targets, active_pose = self._get_base_pose_for_auto_align_locked()
                    if (active_id != pose_id or active_targets != targets
                            or active_pose.get("hdf5_path") != pose.get("hdf5_path")):
                        raise RuntimeError("初始位姿已变更，请重新测算")
                    self.set_workspace_align(dx_cm=dx, dy_cm=dy, dz_cm=dz, apply_to_policy=False)
                    self._job_detail = f"HUD 对齐 · {stage_label} · ΔXYZ={[dx, dy, dz]} cm"
                    proc = subprocess.Popen(cmd, env=env, start_new_session=True,
                                            stdout=output, stderr=subprocess.STDOUT)
                    self._job_proc = proc
                    # A previous measurement cannot describe an interrupted move.
                    final_real = None
                while proc.poll() is None:
                    if stop.wait(0.1):
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                            try:
                                proc.wait(timeout=2)
                            except subprocess.TimeoutExpired:
                                os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait()
                        break
                with self._lock:
                    self._job_proc = None
                check_stop()
                if proc.returncode != 0:
                    output.seek(max(0, output.tell() - 1500))
                    tail = output.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"Upper-body reset failed ({proc.returncode}): {tail}")
            finished = time.monotonic()
            stop.wait(0.35)
            check_stop()
            with self._lock:
                self._check_auto_align_live_locked(since=finished)
            post_m = self.refresh_hud()
            goal, overall, _ = hud_scores(post_m)
            return goal, overall, post_m

        try:
            check_stop()
            with self._lock:
                pose_id, targets, pose = self._get_base_pose_for_auto_align_locked()
                align = self.get_workspace_align()
            current = (align["dx_cm"], align["dy_cm"], align["dz_cm"])
            start_metrics = self.refresh_hud()
            start_real = final_real = measured(start_metrics, current)
            # A previous manual offset may be outside the allowed rollback range.
            bounds = (DEFAULT_DX_BOUNDS, DEFAULT_DY_BOUNDS, dz_bounds)
            best_real = start_real if all(lo <= v <= hi for v, (lo, hi) in zip(current, bounds)) else None
            for round_idx in range(max_refine_rounds + 1):
                check_stop()
                rgb, c34 = self._auto_align_snapshot()
                prediction = estimate_optimal_align_shift(
                    rgb, c34, targets, pose, self.server_url, objective=objective, dz_bounds=dz_bounds,
                    current_offset_cm=current, center_offset_cm=current if round_idx else None,
                    local_radius_cm=1.5 if round_idx else None, stop_check=stop.is_set,
                )
                check_stop()
                jpeg = self._auto_align_jpeg(prediction.pop("best_hud_rgb"))
                with self._lock:
                    self._auto_align_preview_jpeg = jpeg
                guidance = prediction["guidance"]
                rec = prediction["recommended"]
                candidate = (rec["dx_cm"], rec["dy_cm"], rec["dz_cm"])
                gain = rec[f"predicted_{objective}_score"] - final_real["score"]
                distance = math.dist(candidate, current)
                stage = f"refine_{round_idx}" if round_idx else "global"
                row = dict(stage=stage, recommended=rec, gain=gain, dist_cm=distance)
                iterations.append(row)
                if round_idx and not (gain >= 0.015 and distance >= 1.0):
                    row.update(skipped=True, reason="预测增益不足 0.015" if gain < 0.015 else "位移不足 1 cm")
                    break
                _, _, metrics = _apply_and_move_upper_body(*candidate, stage)
                current = candidate
                final_real = measured(metrics, current)
                row["real"] = final_real
                if best_real is None or final_real["score"] > best_real["score"]:
                    best_real = final_real

            check_stop()
            if (final_real["score"] < best_real["score"] - 0.005
                    and math.dist(current, best_real["offset_cm"]) >= 0.5):
                stage = "monotonic_rollback"
                _, _, metrics = _apply_and_move_upper_body(*best_real["offset_cm"], stage)
                final_real = measured(metrics, best_real["offset_cm"])
                iterations.append(dict(stage=stage, real=final_real))
        except Exception as exc:
            status, error = "error", str(exc)
        finally:
            with self._lock:
                if stop.is_set():
                    status, error = "stopped", None
                self._auto_align_result = dict(
                    mode="auto_run", status=status, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                    pose_id=pose_id, objective=objective, before=start_real, after=final_real,
                    final_align=self.get_workspace_align(), iterations=iterations, guidance=guidance,
                    error=error, preview_image_url="/api/align/auto_preview_image",
                )
                self._job_proc = None
                self._job_state, self._job_detail = "IDLE", "空闲"

    def trigger_reset_upper_body(self, prompt_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            self._reconcile_job_locked()
            if self._job_state != "IDLE":
                raise RuntimeError(f"当前忙于 {self._job_state}，无法执行复位")
            resolved = self.resolve_reset_pose(prompt_id=prompt_id)
            cmd = [sys.executable, str(ICL_DIR / "reset_upper_body_to_init.py"), "--pose-id", resolved["pose_id"]]
            for axis in ("dx", "dy", "dz"):
                cmd.extend([f"--{axis}-cm", str(self._workspace_align[axis + "_cm"])])
            if resolved.get("hdf5_path"):
                cmd.extend(["--hdf5", str(resolved["hdf5_path"])])
            proc = subprocess.Popen(
                cmd,
                env=self._subprocess_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            self._job_proc = proc
            self._job_state = "RESETTING_POSE"
            self._job_detail = f"正在平滑复位上半身到 {resolved['pose_id']} 初始位姿（底盘锁死）..."
            self._job_started_at = time.time()
        return {"pid": proc.pid, "ros_ip": self.ros_ip, "reset_pose": resolved}

    def start_live_rollout(
        self,
        *,
        stage: str,
        cfg: float,
        exec_horizon: int = 10,
        max_chunks: int,
        speed: float,
        deadline: float = 0.0,
        cartesian_rate: float = 0.35,
        layout_tag: str = "normal",
        control_tag: str = "guided",
        video_denoise_steps: int = 0,
        action_steps: int = 10,
        record_local_video: bool = True,
        take_control: bool = False,
        safety_confirmed: bool = False,
        adaptive_horizon: bool = False,
        pre_grasp_horizon: int = 6,
        post_grasp_horizon: int = 14,
        grasp_threshold: float = 45.0,
    ) -> dict[str, Any]:
        if not safety_confirmed:
            raise ValueError("必须勾选安全确认后才能启动真机闭环执行")
        # Every live experiment MUST archive full-run 3-view + head + side-by-side MP4 videos.
        record_local_video = True
        k_vid = max(0, min(50, int(video_denoise_steps)))
        a_steps = max(1, min(50, int(action_steps)))
        with self._lock:
            self._reconcile_job_locked()
            if self._job_state != "IDLE":
                raise RuntimeError(f"当前忙于 {self._job_state}，无法启动真机闭环")
            if not self._ros_connected or not self._server_ok:
                raise RuntimeError("ROS1 或推理机未就绪，禁止启动真机执行")

            trial_id = f"live_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
            status_file = RUNTIME_DIR / f"{trial_id}_status.json"
            stop_file = RUNTIME_DIR / f"{trial_id}.stop"
            if stop_file.exists():
                stop_file.unlink()
            remote_record_dir = f"/tmp/s1_live_{trial_id}"

            pmeta = _prompt_meta_from_health(self._server_health, self._active_prompt_meta)
            prompt_label = pmeta["task_key"]

            align = self.get_workspace_align()
            self._live_meta = {
                "workspace_align": align,
                "adaptive_horizon": adaptive_horizon,
                "pre_grasp_horizon": pre_grasp_horizon,
                "post_grasp_horizon": post_grasp_horizon,
                "grasp_threshold": grasp_threshold,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "stage": stage,
                "mode": "live",
                "layout_tag": layout_tag,
                "control_tag": control_tag,
                "cfg": float(cfg),
                "video_denoise_steps": k_vid,
                "action_steps": a_steps,
                "speed": float(speed),
                "exec_horizon": int(exec_horizon),
                "prompt_label": prompt_label,
                "prompt_kind": pmeta["kind"],
                "prompt_id": pmeta["prompt_id"],
                "prompt_demo_file": pmeta["prompt_demo_file"],
                "prompt_video_path": pmeta["prompt_video_path"],
                "record_dir": remote_record_dir,
            }

            try:
                self._set_traj_bg_from_rgb(self._decode_latest_rgb("cam_high"), source="live_rollout_init")
            except Exception:
                pass

            if record_local_video:
                self._start_rollout_video_recorder(trial_id, self._live_meta)

            model_vid_out = str(ROLLOUTS_DIR / trial_id / "model_rollout.mp4") if k_vid > 0 else ""

            cmd = [
                sys.executable,
                str(MC_DIR / "worker_rollout.py"),
                "--server-url", self.server_url,
                "--cfg", str(float(cfg)),
                "--exec-horizon", str(int(exec_horizon)),
                "--pre-grasp-horizon", str(pre_grasp_horizon),
                "--post-grasp-horizon", str(post_grasp_horizon),
                "--grasp-threshold", str(grasp_threshold),
                "--align-dx-cm", str(align["dx_cm"]),
                "--align-dy-cm", str(align["dy_cm"]),
                "--align-dz-cm", str(align["dz_cm"]),
                "--max-chunks", str(int(max_chunks)),
                "--speed", str(float(speed)),
                "--deadline", str(max(0.0, float(deadline))),
                "--cartesian-rate", str(float(cartesian_rate)),
                "--video-denoise-steps", str(k_vid),
                "--action-steps", str(a_steps),
                "--record-dir", remote_record_dir,
                "--status-file", str(status_file),
                "--stop-file", str(stop_file),
            ]
            if adaptive_horizon:
                cmd.append("--adaptive-horizon")
            if align["apply_to_policy"]:
                cmd.append("--apply-align-to-policy")
            if model_vid_out:
                cmd.extend(["--model-video-out", model_vid_out])
            if take_control:
                cmd.append("--take-control")

            proc = subprocess.Popen(
                cmd,
                env=self._subprocess_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            self._job_proc = proc
            self._job_state = "LIVE_ROLLOUT"
            self._job_detail = f"真机闭环执行中 ({stage} | {pmeta['prompt_id']})"
            self._job_started_at = time.time()
            self._live_status_file = status_file
            self._live_stop_file = stop_file
            self._live_trial_id = trial_id
            return {
                "trial_id": trial_id,
                "pid": proc.pid,
                "record_dir": remote_record_dir,
                "prompt_meta": pmeta,
                "local_rollout_dir": str(ROLLOUTS_DIR / trial_id) if record_local_video else None,
            }

    def stop_active_job(self) -> dict[str, Any]:
        return self.emergency_stop()

    def emergency_stop(self) -> dict[str, Any]:
        actions: list[str] = []
        with self._lock:
            prev_state = self._job_state
            self._auto_align_stop_evt.set()
            if self._live_stop_file is not None:
                try:
                    self._live_stop_file.touch()
                    actions.append("touched_stop_file")
                except Exception:
                    pass
            if self._job_state == "RECORDING_DEMO":
                self._job_state = "IDLE"
                self._job_detail = "录制已手动停止"
                actions.append("stopped_recording")
            if self._job_state == "RECORDING_TELEOP":
                actions.append("stopped_teleop_capture")
            proc = self._job_proc

        if prev_state == "RECORDING_TELEOP":
            try:
                self.stop_teleop_capture(action="discard")
            except Exception:
                pass

        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)
                actions.append("sent_SIGINT")
            except Exception:
                pass
            for _ in range(10):
                if proc.poll() is not None:
                    break
                time.sleep(0.05)
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    actions.append("sent_SIGTERM")
                except Exception:
                    pass

        if prev_state in ("LIVE_ROLLOUT", "RESETTING_POSE", "AUTO_ALIGN"):
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "from core.astribot_api.astribot_client import Astribot; "
                        "r = Astribot(freq=250, high_control_rights=True); r.stop_robot()",
                    ],
                    env=self._subprocess_env(),
                    timeout=6.0,
                    capture_output=True,
                    text=True,
                )
                actions.append("called_sdk_stop_robot")
            except Exception as exc:
                actions.append(f"sdk_stop_err:{exc}")

        self._reconcile_job_locked()
        if self._rollout_rec_stop is not None:
            self._stop_rollout_video_recorder({"stop_reason": "emergency_stop"})
            actions.append("stopped_rollout_recorder")
        return {"ok": True, "prev_state": prev_state, "actions": actions}

    # ------------------------------------------------------------------
    # Trial History & Stats
    # ------------------------------------------------------------------
    def _compute_experiment_summary(self, trials: list[dict[str, Any]]) -> dict[str, Any]:
        live_rows = [t for t in trials if t.get("mode") in ("live", "manual_video")]
        live_success = sum(1 for t in live_rows if t.get("outcome") == "success")
        live_fail = sum(1 for t in live_rows if t.get("outcome") == "fail")
        live_pending = sum(1 for t in live_rows if t.get("outcome", "pending") == "pending")
        live_judged = live_success + live_fail
        live_with_video = sum(1 for t in live_rows if t.get("local_3view_mp4") or t.get("local_head_mp4"))
        by_stage: dict[str, dict[str, Any]] = {}
        for st in STAGE_DEFS:
            sid = st["id"]
            st_all = [t for t in trials if t.get("stage") == sid]
            st_live = [t for t in st_all if t.get("mode") in ("live", "manual_video")]
            st_ok = sum(1 for t in st_live if t.get("outcome") == "success")
            st_fail = sum(1 for t in st_live if t.get("outcome") == "fail")
            st_pend = sum(1 for t in st_live if t.get("outcome", "pending") == "pending")
            st_vid = sum(1 for t in st_live if t.get("local_3view_mp4") or t.get("local_head_mp4"))
            by_stage[sid] = {
                "title": st["title"],
                "total": len(st_all),
                "live": len(st_live),
                "success": st_ok,
                "fail": st_fail,
                "pending": st_pend,
                "with_video": st_vid,
                "pass_rate_pct": round((st_ok / (st_ok + st_fail)) * 100.0, 1) if (st_ok + st_fail) else None,
            }
        return {
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_trials": len(trials),
            "live_trials": len(live_rows),
            "live_success": live_success,
            "live_fail": live_fail,
            "live_pending": live_pending,
            "live_pass_rate_pct": round((live_success / live_judged) * 100.0, 1) if live_judged else None,
            "live_with_video": live_with_video,
            "video_coverage_pct": round((live_with_video / len(live_rows)) * 100.0, 1) if live_rows else 100.0,
            "by_stage": by_stage,
        }

    def _write_experiment_summary(self) -> dict[str, Any]:
        trials = list(reversed(self.list_trials(limit=2000)))
        summary = self._compute_experiment_summary(trials)
        ROLLOUTS_DIR.mkdir(parents=True, exist_ok=True)
        summary_file = ROLLOUTS_DIR / "experiment_summary.json"
        tmp = summary_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, summary_file)
        return summary

    def get_experiment_summary(self) -> dict[str, Any]:
        trials = list(reversed(self.list_trials(limit=2000)))
        return self._compute_experiment_summary(trials)

    def _append_trial(self, record: dict[str, Any]) -> None:
        with self._lock:
            with TRIALS_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if record.get("mode") == "dry_run":
                # Once logged, the new dry run occupies one of the retained slots.
                if self._dry_trial_id == record.get("trial_id"):
                    self._dry_trial_id = None
                if self._auto_prune_dry_runs_locked():
                    return  # Pruning already refreshed the summary.
            self._write_experiment_summary()

    def _finish_trial_removal_locked(
        self, removed_ids: set[str], kept: list[dict[str, Any]],
        delete_files: bool, *, pruning: bool = False,
    ) -> int:
        _rewrite_trials(kept)
        if self._last_finished_trial and self._last_finished_trial.get("trial_id") in removed_ids:
            self._last_finished_trial = None
        freed = 0
        try:
            if delete_files:
                protected = self._active_trial_ids_locked() | {r.get("trial_id") for r in kept}
                for tid in removed_ids - protected:
                    if not tid or tid in (".", "..") or Path(tid).name != tid:
                        continue
                    freed += _remove_rollout_dir(ROLLOUTS_DIR / tid, ignore_errors=pruning)
                    freed += _remove_files([
                        RUNTIME_DIR / f"{tid}_status.json", RUNTIME_DIR / f"{tid}.stop",
                    ])
        finally:
            self._write_experiment_summary()
        return freed

    def _auto_prune_dry_runs_locked(self, max_keep: int = MAX_DRY_RUN_KEEP) -> int:
        rows = _read_trial_rows()
        active = self._active_trial_ids_locked()
        eligible = [
            i for i, row in enumerate(rows)
            if row.get("mode") == "dry_run" and row.get("trial_id") not in active
        ]
        excess = len(eligible) - max(0, max_keep)
        if excess <= 0:
            return 0
        indices = set(eligible[:excess])
        kept = [row for i, row in enumerate(rows) if i not in indices]
        removed_ids = {rows[i].get("trial_id") for i in indices}
        self._finish_trial_removal_locked(removed_ids, kept, True, pruning=True)
        return excess

    def delete_trial(self, trial_id: str, delete_files: bool = True) -> dict[str, Any]:
        safe_tid = Path(str(trial_id)).name
        with self._lock:
            if safe_tid in self._active_trial_ids_locked():
                raise RuntimeError("Cannot delete an active running trial")
            rows = _read_trial_rows()
            kept = [row for row in rows if row.get("trial_id") != safe_tid]
            if len(kept) == len(rows):
                raise FileNotFoundError(f"Trial {safe_tid} not found")
            freed = self._finish_trial_removal_locked({safe_tid}, kept, delete_files)
            return {"deleted_trial_id": safe_tid, "freed_bytes": freed, "remaining_trials": len(kept)}

    def clear_trials(
        self, scope: str = "dry_only", delete_files: bool = True, archive: bool = True,
    ) -> dict[str, Any]:
        if scope not in ("dry_only", "pending", "fail", "all"):
            raise ValueError("scope must be dry_only, pending, fail, or all")
        with self._lock:
            if scope == "all" and self._job_state in (
                "LIVE_ROLLOUT", "RECORDING_VIDEO", "TELEOP_RECORDING",
                "RECORDING_DEMO", "RECORDING_TELEOP",
            ):
                raise RuntimeError("Cannot clear all trials while a job is active")
            active_ids = self._active_trial_ids_locked()
            removed, kept = [], []
            for row in _read_trial_rows():
                matches = (
                    scope == "all"
                    or (scope == "dry_only" and row.get("mode") == "dry_run")
                    or (scope == "pending" and (row.get("outcome") or "pending") == "pending")
                    or (scope == "fail" and row.get("outcome") == "fail")
                )
                if matches and row.get("trial_id") not in active_ids:
                    removed.append(row)
                else:
                    kept.append(row)

            archive_name = None
            if archive and removed:
                base = f"trials_{scope}_{time.strftime('%Y%m%d_%H%M%S')}"
                path = ARCHIVES_DIR / f"{base}.jsonl"
                if path.exists():
                    path = ARCHIVES_DIR / f"{base}_{uuid.uuid4().hex[:8]}.jsonl"
                with path.open("x", encoding="utf-8") as out:
                    out.write(_jsonl(removed))
                archive_name = path.name
            freed = self._finish_trial_removal_locked(
                {row.get("trial_id") for row in removed}, kept, delete_files,
            )
            return {
                "scope": scope, "removed_count": len(removed), "remaining_count": len(kept),
                "freed_bytes": freed, "archive_file": archive_name,
            }

    def get_storage_stats(self) -> dict[str, Any]:
        with self._lock:
            rows = _read_trial_rows()
            active = self._active_trial_ids_locked()
            protected = active | {row.get("trial_id") for row in rows}
            trials = {
                "total": len(rows),
                "file_bytes": _file_bytes(TRIALS_FILE) + _file_bytes(ROLLOUTS_DIR / "experiment_summary.json"),
                "max_dry_run_keep": MAX_DRY_RUN_KEEP,
            }
            for mode in ("live", "dry_run", "manual_video"):
                trials[mode] = sum(row.get("mode") == mode for row in rows)
            for outcome in ("pending", "success", "fail"):
                trials[outcome] = sum((row.get("outcome") or "pending") == outcome for row in rows)

            dirs = _rollout_dirs()
            video_bytes = orphan_dirs = orphan_bytes = 0
            for directory in dirs:
                size = sum(map(_file_bytes, _files_under(directory)))
                video_bytes += size
                if directory.name not in protected:
                    orphan_dirs += 1
                    orphan_bytes += size
            groups = {
                "prompt_cache": _file_stats(_files_under(PROMPT_CACHE_DIR)),
                "runtime_temp": _file_stats(_runtime_temp_files(active)),
                "demos": _file_stats(_files_under(DEMOS_DIR)),
                "archives": _file_stats(_files_under(ARCHIVES_DIR)),
            }
            total = trials["file_bytes"] + video_bytes + sum(g["bytes"] for g in groups.values())
            return {
                "trials": trials,
                "rollout_videos": {
                    "bytes": video_bytes, "mb": _mb(video_bytes), "dirs": len(dirs),
                    "orphan_dirs": orphan_dirs, "orphan_bytes": orphan_bytes, "orphan_mb": _mb(orphan_bytes),
                },
                **groups,
                "total_managed_mb": _mb(total),
                "disk_free_gb": round(shutil.disk_usage(str(ICL_DIR)).free / (1024 ** 3), 2),
            }

    def cleanup_storage(self, actions: list[str]) -> dict[str, Any]:
        valid = ("orphan_rollouts", "runtime_temp", "prompt_cache", "archives", "swap_state")
        if not isinstance(actions, list) or not actions:
            raise ValueError("actions must be a non-empty list")
        for action in actions:
            if action not in valid:
                raise ValueError(f"Unknown cleanup action: {action}")

        details = {}
        total = 0
        with self._lock:
            active = self._active_trial_ids_locked()
            for action in dict.fromkeys(actions):
                if action == "orphan_rollouts":
                    protected = active | {row.get("trial_id") for row in _read_trial_rows()}
                    dirs = [p for p in _rollout_dirs() if p.name not in protected]
                    freed = sum(_remove_rollout_dir(p) for p in dirs)
                    details[action] = {"dirs": len(dirs), "freed_bytes": freed}
                elif action == "swap_state":
                    self._swap_state = {"baseline": None, "comparison": None}
                    details[action] = {"reset": True, "freed_bytes": 0}
                    continue
                else:
                    if action == "runtime_temp":
                        files = _runtime_temp_files(active)
                    else:
                        root = PROMPT_CACHE_DIR if action == "prompt_cache" else ARCHIVES_DIR
                        files = _files_under(root)
                    freed = _remove_files(files)
                    details[action] = {"files": len(files), "freed_bytes": freed}
                total += freed
        return {
            "ok": True, "details": details, "total_freed_bytes": total,
            "storage": self.get_storage_stats(),
        }

    def list_trials(self, limit: int = 100) -> list[dict[str, Any]]:
        if not TRIALS_FILE.exists():
            return []
        rows: list[dict[str, Any]] = []
        with self._lock:
            for line in TRIALS_FILE.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        pass
        return list(reversed(rows[-limit:]))

    def label_trial(self, trial_id: str, outcome: str, notes: str | None = None) -> dict[str, Any]:
        if outcome not in ("pending", "success", "fail"):
            raise ValueError("outcome must be pending, success, or fail")
        if not TRIALS_FILE.exists():
            raise FileNotFoundError("No trials logged yet")
        updated = None
        labeled_at = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            lines = TRIALS_FILE.read_text(encoding="utf-8").splitlines()
            new_lines: list[str] = []
            for line in lines:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("trial_id") == trial_id:
                    rec["outcome"] = outcome
                    rec["labeled_at"] = labeled_at
                    if notes is not None:
                        rec["notes"] = notes
                    updated = rec
                new_lines.append(json.dumps(rec, ensure_ascii=False))
            if updated is None:
                raise FileNotFoundError(f"Trial {trial_id} not found")
            TRIALS_FILE.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

            if self._last_finished_trial and self._last_finished_trial.get("trial_id") == trial_id:
                self._last_finished_trial["outcome"] = outcome
                self._last_finished_trial["labeled_at"] = labeled_at
                if notes is not None:
                    self._last_finished_trial["notes"] = notes

            # Sync outcome/notes/labeled_at to archived rollout trial_meta.json if present
            meta_file = ROLLOUTS_DIR / Path(trial_id).name / "trial_meta.json"
            if meta_file.exists():
                try:
                    m = json.loads(meta_file.read_text(encoding="utf-8"))
                    m["outcome"] = outcome
                    m["labeled_at"] = labeled_at
                    if notes is not None:
                        m["notes"] = notes
                    meta_file.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                except Exception:
                    pass
            self._write_experiment_summary()
        return updated

    def export_trials_csv(self) -> str:
        trials = list(reversed(self.list_trials(limit=1000)))
        buf = io.StringIO()
        fields = [
            "trial_id", "timestamp", "stage", "mode", "layout_tag", "control_tag",
            "prompt_kind", "prompt_id", "prompt_demo_file", "prompt_video_path",
            "prompt", "cfg", "video_denoise_steps", "action_steps", "outcome", "labeled_at",
            "chunks_executed", "stop_reason", "latency_ms", "locked_max_delta", "max_step_jump_cm",
            "left_delta_cm", "right_delta_cm", "has_video",
            "local_3view_mp4", "local_head_mp4", "local_sbs_mp4", "local_model_mp4",
            "local_3panel_mp4", "dry_overlay_jpg", "remote_record_dir", "notes",
        ]
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in trials:
            writer.writerow(row)
        return buf.getvalue()

    def get_status(self) -> dict[str, Any]:
        self._reconcile_job_locked()
        trials = self.list_trials(limit=200)
        stage_stats: dict[str, dict[str, int]] = {}
        for st in STAGE_DEFS:
            sid = st["id"]
            st_trials = [t for t in trials if t.get("stage") == sid]
            live_trials = [t for t in st_trials if t.get("mode") == "live"]
            stage_stats[sid] = {
                "total": len(st_trials),
                "live": len(live_trials),
                "success": sum(1 for t in live_trials if t.get("outcome") == "success"),
                "fail": sum(1 for t in live_trials if t.get("outcome") == "fail"),
                "target": st["target_trials"],
            }

        with self._lock:
            try:
                active_reset_pose = self.resolve_reset_pose()
            except ValueError as exc:
                active_reset_pose = {"error": str(exc)}
            live_telemetry = None
            if self._live_status_file and self._live_status_file.exists():
                try:
                    live_telemetry = json.loads(self._live_status_file.read_text(encoding="utf-8"))
                except Exception:
                    live_telemetry = self._last_live_result
            elif self._last_live_result is not None:
                live_telemetry = self._last_live_result

            return {
                "ros_connected": self._ros_connected,
                "ros_error": self._ros_error,
                "ros_ip": self.ros_ip,
                "ros_master_uri": self.ros_master_uri,
                "server_ok": self._server_ok,
                "server_error": self._server_error,
                "server_health": copy.deepcopy(self._server_health),
                "active_prompt_meta": copy.deepcopy(self._active_prompt_meta),
                "active_reset_pose": active_reset_pose,
                "workspace_align": self.get_workspace_align(),
                "active_prompt_video_src": self._active_prompt_cached_src_locked(),
                "pose": copy.deepcopy(self._latest_pose),
                "auto_align_result": copy.deepcopy(self._auto_align_result),
                "auto_align_preview_available": self._auto_align_preview_jpeg is not None,
                "hud_available": self._hud_jpeg is not None,
                "hud_metrics": copy.deepcopy(self._hud_metrics),
                "hud_updated_at": self._hud_updated_at,
                "traj_bg_available": self.get_traj_bg_jpeg() is not None,
                "traj_bg_meta": copy.deepcopy(self._traj_bg_meta),
                "camera_calib": get_active_head_calib(),
                "job_state": self._job_state,
                "job_detail": self._job_detail,
                "recording": copy.deepcopy(self._recording_state),
                "teleop_state": copy.deepcopy(self._teleop_state),
                "live_telemetry": live_telemetry,
                "last_dry_run": copy.deepcopy(self._last_dry_run),
                "last_compare": copy.deepcopy(self._last_compare),
                "last_ablation": copy.deepcopy(self._last_ablation),
                "swap_state": copy.deepcopy(self._swap_state),
                "last_finished_trial": copy.deepcopy(self._last_finished_trial),
                "experiment_summary": self._compute_experiment_summary(trials),
                "stage_stats": stage_stats,
                "prompts_catalog": PROMPT_CATALOG,
                "stages": STAGE_DEFS,
            }

    # ------------------------------------------------------------------
    # Teleop Demonstration Collection & S1 Native WebUI Bridge
    # ------------------------------------------------------------------
    def get_s1_web_status(self) -> dict[str, Any]:
        url = "http://192.168.0.10:5141/"
        opener = build_opener(ProxyHandler({}))
        try:
            with opener.open(Request(url), timeout=1.0) as resp:
                return {"online": 200 <= resp.status < 500, "url": url, "status_code": resp.status}
        except Exception as exc:
            return {"online": False, "url": url, "error": str(exc)}

    def start_s1_web(self) -> dict[str, Any]:
        script = Path("/home/astribot/桌面/start_s1_web.sh")
        if not script.is_file():
            raise FileNotFoundError(f"S1 launcher not found: {script}")
        proc = subprocess.Popen(
            ["bash", str(script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        return {"started": True, "pid": proc.pid, "url": "http://192.168.0.10:5141/"}

    def set_vr_trigger(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            self._teleop_state["vr_trigger_enabled"] = bool(enabled)
            return copy.deepcopy(self._teleop_state)

    def start_teleop_capture(
        self,
        *,
        tier: str = "tier_a",
        object_id: str = "cola_can",
        layout_id: str = "layout_01",
        source_mode: str = "teleop",
    ) -> dict[str, Any]:
        with self._lock:
            self._reconcile_job_locked()
            if self._job_state != "IDLE":
                raise RuntimeError(f"当前忙于 {self._job_state}，无法开始遥操采录")
            if not self._ros_connected or self._streams is None:
                raise RuntimeError("S1 机器人 ROS1 未连接（当前处于离线模式）。如需离线测试，请点击「🧪 无机器人仿真采录测试」。")
            self._job_state = "RECORDING_TELEOP"
            self._job_detail = f"30 Hz 遥操采集进行中: {object_id} ({layout_id})..."
            self._teleop_state.update(
                {
                    "active": True,
                    "tier": tier,
                    "object_id": object_id,
                    "layout_id": layout_id,
                    "source_mode": source_mode,
                    "elapsed_s": 0.0,
                    "frames": 0,
                    "live_torso_std_mm": 0.0,
                    "error": None,
                }
            )

        stop_evt = threading.Event()
        buf: dict[str, Any] = {
            "tier": tier,
            "object_id": object_id,
            "layout_id": layout_id,
            "source_mode": source_mode,
            "times": [],
            "head_jpegs": [],
            "left_jpegs": [],
            "right_jpegs": [],
            "torso7": [],
            "larm7": [],
            "lgrip1": [],
            "rarm7": [],
            "rgrip1": [],
            "joints_state25": [],
            "joints_cmd25": [],
        }

        def _capture_loop() -> None:
            fps = 30.0
            t0 = time.monotonic()
            prev_tq = prev_lq = prev_rq = None
            idx = 0
            try:
                while not stop_evt.is_set() and not self._stop_evt.is_set():
                    streams = self._streams
                    if streams is None:
                        break
                    frames = streams.raw_camera_frames()
                    cart = streams.latest_cartesian_state()
                    j_state, _ = streams.latest_joint_state_and_ages()
                    j_cmd, _ = streams.latest_joint_command_or_state()
                    if frames is not None and cart is not None and j_state is not None:
                        _, _, cam_dict = frames
                        tq = rot6d_to_quat_xyzw(cart[3:9], ref_quat_xyzw=prev_tq)
                        lq = rot6d_to_quat_xyzw(cart[12:18], ref_quat_xyzw=prev_lq)
                        rq = rot6d_to_quat_xyzw(cart[22:28], ref_quat_xyzw=prev_rq)
                        prev_tq, prev_lq, prev_rq = tq, lq, rq

                        elapsed = time.monotonic() - t0
                        buf["times"].append(elapsed)
                        buf["head_jpegs"].append(cam_dict["cam_high"])
                        buf["left_jpegs"].append(cam_dict["cam_left_wrist"])
                        buf["right_jpegs"].append(cam_dict["cam_right_wrist"])
                        buf["torso7"].append(np.concatenate([cart[0:3], tq]))
                        buf["larm7"].append(np.concatenate([cart[9:12], lq]))
                        buf["lgrip1"].append([float(cart[18])])
                        buf["rarm7"].append(np.concatenate([cart[19:22], rq]))
                        buf["rgrip1"].append([float(cart[28])])
                        buf["joints_state25"].append(j_state.copy())
                        buf["joints_cmd25"].append(j_cmd.copy() if j_cmd is not None else j_state.copy())

                        t_arr = np.asarray(buf["torso7"], dtype=np.float32)[:, :3] * 1000.0
                        t_std = float(np.linalg.norm(np.std(t_arr, axis=0))) if len(t_arr) > 1 else 0.0
                        with self._lock:
                            self._teleop_state["elapsed_s"] = round(elapsed, 2)
                            self._teleop_state["frames"] = len(buf["times"])
                            self._teleop_state["live_torso_std_mm"] = round(t_std, 3)

                    idx += 1
                    rem = (t0 + idx / fps) - time.monotonic()
                    if rem > 0:
                        stop_evt.wait(rem)
            except Exception as exc:
                with self._lock:
                    self._teleop_state["error"] = str(exc)

        th = threading.Thread(target=_capture_loop, daemon=True)
        self._teleop_stop = stop_evt
        self._teleop_thread = th
        self._teleop_buf = buf
        th.start()
        return copy.deepcopy(self._teleop_state)

    def stop_teleop_capture(
        self,
        *,
        action: str = "save",
        also_register_prompt: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            stop_evt = self._teleop_stop
            th = self._teleop_thread
            buf = self._teleop_buf
            self._teleop_stop = None
            self._teleop_thread = None
            self._teleop_buf = None

        if stop_evt is not None:
            stop_evt.set()
        if th is not None:
            th.join(timeout=3.0)

        try:
            if action == "discard" or not buf or not buf["times"]:
                with self._lock:
                    self._teleop_state["active"] = False
                return {"discarded": True, "frames": len(buf["times"]) if buf else 0}

            t7 = np.asarray(buf["torso7"], dtype=np.float32)
            l7 = np.asarray(buf["larm7"], dtype=np.float32)
            lg = np.asarray(buf["lgrip1"], dtype=np.float32)
            r7 = np.asarray(buf["rarm7"], dtype=np.float32)
            rg = np.asarray(buf["rgrip1"], dtype=np.float32)
            rec = self.teleop.save_teleop_episode(
                tier=buf["tier"],
                object_id=buf["object_id"],
                layout_id=buf["layout_id"],
                source_mode=buf["source_mode"],
                times=np.asarray(buf["times"], dtype=np.float64),
                head_jpegs=buf["head_jpegs"],
                left_jpegs=buf["left_jpegs"],
                right_jpegs=buf["right_jpegs"],
                torso_state7=t7,
                larm_state7=l7,
                lgrip_state1=lg,
                rarm_state7=r7,
                rgrip_state1=rg,
                torso_cmd7=t7,
                larm_cmd7=l7,
                lgrip_cmd1=lg,
                rarm_cmd7=r7,
                rgrip_cmd1=rg,
                joints_state25=np.asarray(buf["joints_state25"], dtype=np.float32),
                joints_cmd25=np.asarray(buf["joints_cmd25"], dtype=np.float32),
                also_register_prompt=also_register_prompt,
                synthetic=False,
            )
            with self._lock:
                self._teleop_state["active"] = False
                self._teleop_state["last_saved"] = rec
            return {"saved": True, "episode": rec}
        finally:
            with self._lock:
                self._teleop_state["active"] = False
                if self._job_state == "RECORDING_TELEOP":
                    self._job_state = "IDLE"
                    self._job_detail = "遥操采集结束"

    def simulate_teleop_episode(
        self,
        *,
        tier: str = "tier_b",
        object_id: str = "cola_can",
        layout_id: str = "layout_01",
        source_mode: str = "teleop",
        also_register_prompt: bool = False,
    ) -> dict[str, Any]:
        rec = self.teleop.generate_synthetic_episode(
            tier=tier,
            object_id=object_id,
            layout_id=layout_id,
            source_mode=source_mode,
            also_register_prompt=also_register_prompt,
        )
        with self._lock:
            self._teleop_state["last_saved"] = rec
        return rec

    def use_teleop_episode_as_prompt(self, ep_id: str, cfg: float | None = None) -> dict[str, Any]:
        eps = self.teleop.list_episodes(limit=1000)
        found = next((e for e in eps if e.get("ep_id") == ep_id), None)
        if found is None:
            raise FileNotFoundError(f"Episode not found: {ep_id}")
        mp4_src = self._resolve_media_path(found["head_mp4_rel"])
        demo_name = found.get("prompt_demo_name") or f"{found['object_id']}_{found['layout_id']}_{ep_id}.mp4"
        dest = DEMOS_DIR / demo_name
        if not dest.is_file():
            shutil.copy2(mp4_src, dest)
        return self.set_prompt_demo(demo_name, cfg=cfg)
