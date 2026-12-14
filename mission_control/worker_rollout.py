#!/usr/bin/env python3
"""Subprocess-isolated PureWAM-S1 30 Hz closed-loop executor (dry_run=False).

Invoked only when the operator explicitly starts live execution from Mission Control.
"""
from __future__ import annotations

import argparse
import base64
import itertools
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ICL_DIR = Path(__file__).resolve().parent.parent
MC_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = ICL_DIR / "astribot_s1_deployment" / "scripts"
if str(ICL_DIR) not in sys.path:
    sys.path.insert(0, str(ICL_DIR))
if str(MC_DIR) not in sys.path:
    sys.path.insert(0, str(MC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from deploy_client_example import AstribotS1HttpClient
from projection import load_head_calibration, project_chunk_to_head_uv
from robot_bridge import _stitch_mp4_files
from s1_ik import (
    DEFAULT_ARM_XYZ_MIN,
    clamp_robot_chunk_c34,
    model_chunk_to_robot_c34,
    offset_cm_to_m,
    robot_state_to_model_c34,
)
from s1_rollout_runtime import (
    ControlRightsLostError,
    Controller,
    DeadlineReached,
    RosStreams,
    StopRequested,
    check_ros_control_owners,
)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _decode_rgb(b64_str: str) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode ROS camera frame")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _obs_to_c34_and_rgbs(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    state29 = np.asarray(obs["state"], dtype=np.float32)
    joint25 = np.asarray(obs["capture"]["joint_state"], dtype=np.float32)
    cur_c34 = np.concatenate([state29, joint25[23:25], joint25[0:3]], axis=0).astype(np.float32)
    head_rgb = _decode_rgb(obs["images"]["cam_high"])
    left_rgb = _decode_rgb(obs["images"]["cam_left_wrist"])
    right_rgb = _decode_rgb(obs["images"]["cam_right_wrist"])
    return cur_c34, head_rgb, left_rgb, right_rgb


def _obs_recorder_loop(
    streams: RosStreams,
    server_url: str,
    stop_evt: threading.Event,
    step_state: dict[str, Any],
    lock: threading.Lock,
    offset_m: np.ndarray,
    use_align: bool,
) -> None:
    """Lightly stream intermediate 30 Hz observations without blocking the 250 Hz controller."""
    rec_client = AstribotS1HttpClient(server_url, timeout=5.0)
    last_sent_step = -1
    while not stop_evt.is_set():
        time.sleep(1.0 / 30.0)
        with lock:
            active = step_state["recording_active"]
            base_step = step_state["chunk_start_step"]
            started_at = step_state["chunk_started_at"]
            max_step = step_state["chunk_end_step"] - 1
            speed = step_state["speed"]
        if not active:
            continue
        elapsed_steps = int((time.monotonic() - started_at) * 30.0 * speed)
        cur_step = min(max_step, base_step + max(1, elapsed_steps))
        if cur_step <= last_sent_step or cur_step > max_step:
            continue
        try:
            obs = streams.capture(timeout=0.2, max_age=0.5, max_skew=0.25, include_images=True)
            cur_c34, h_rgb, l_rgb, r_rgb = _obs_to_c34_and_rgbs(obs)
            if use_align:
                cur_c34 = robot_state_to_model_c34(cur_c34, offset_m)
            rec_client.record_obs(h_rgb, l_rgb, r_rgb, cur_c34, frame_step=cur_step)
            last_sent_step = cur_step
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description="PureWAM-S1 Live Closed-Loop Worker")
    ap.add_argument("--server-url", default="http://127.0.0.1:8095")
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--exec-horizon", type=int, default=10)
    ap.add_argument("--max-chunks", type=int, default=16, help="Maximum chunks (<= 0 for unlimited)")
    ap.add_argument("--speed", type=float, default=0.8)
    ap.add_argument("--deadline", type=float, default=0.0, help="Wall-clock deadline in seconds (<= 0 disables it)")
    ap.add_argument("--cartesian-rate", type=float, default=0.35)
    ap.add_argument("--video-denoise-steps", type=int, default=0)
    ap.add_argument("--action-steps", type=int, default=10)
    ap.add_argument("--model-video-out", default="")
    ap.add_argument("--record-dir", required=True)
    ap.add_argument("--status-file", required=True)
    ap.add_argument("--stop-file", required=True)
    ap.add_argument("--take-control", action="store_true")
    ap.add_argument("--adaptive-horizon", action="store_true")
    ap.add_argument("--pre-grasp-horizon", type=int, default=6)
    ap.add_argument("--post-grasp-horizon", type=int, default=14)
    ap.add_argument("--grasp-threshold", type=float, default=45.0)
    ap.add_argument("--align-dx-cm", type=float, default=0.0)
    ap.add_argument("--align-dy-cm", type=float, default=0.0)
    ap.add_argument("--align-dz-cm", type=float, default=0.0)
    ap.add_argument("--apply-align-to-policy", action="store_true")
    args = ap.parse_args()

    offset_m = (offset_cm_to_m(args.align_dx_cm, args.align_dy_cm, args.align_dz_cm)
                if args.apply_align_to_policy else np.zeros(3, dtype=np.float32))
    use_align = bool(args.apply_align_to_policy and np.any(np.abs(offset_m) > 1e-6))
    pre_h = max(1, min(24, int(args.pre_grasp_horizon)))
    post_h = max(pre_h, min(24, int(args.post_grasp_horizon)))
    grasped = False
    release_threshold = 15.0
    close_threshold = float(args.grasp_threshold)

    status_path = Path(args.status_file)
    stop_path = Path(args.stop_file)
    stop_signal = threading.Event()

    def _on_sig(_signum: int, _frame: Any) -> None:
        stop_signal.set()
        try:
            stop_path.touch()
        except Exception:
            pass

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    def _stop_requested() -> bool:
        return stop_signal.is_set() or stop_path.exists()

    status_data: dict[str, Any] = {
        "status": "starting",
        "started_wall_time": time.time(),
        "chunks_executed": 0,
        "max_chunks": int(args.max_chunks),
        "stop_reason": None,
        "error": None,
        "telemetry": [],
        "latest_chunk": None,
        "flush_result": None,
    }
    _atomic_write_json(status_path, status_data)

    robot = None
    streams = None
    ctrl = None
    obs_stop = threading.Event()
    obs_thread = None
    client = AstribotS1HttpClient(args.server_url, timeout=30.0)

    try:
        check_ros_control_owners(take_control=bool(args.take_control))
        from core.astribot_api.astribot_client import Astribot

        # Initialize Astribot BEFORE RosStreams (SDK calls rospy.init_node).
        robot = Astribot(freq=250, high_control_rights=bool(args.take_control))
        if not robot.get_control_rights_status():
            raise RuntimeError("Failed to acquire Astribot SDK control rights.")

        streams = RosStreams(state_space="cartesian29")
        try:
            load_head_calibration(try_ros=True, ros_timeout=1.5, save_cache=True)
        except Exception:
            pass
        init_obs = streams.capture(timeout=10.0, include_images=True)
        init_state29 = np.asarray(init_obs["state"], dtype=np.float32)
        init_joint25 = np.asarray(init_obs["capture"]["joint_state"], dtype=np.float32)
        init_c34 = np.concatenate([init_state29, init_joint25[23:25], init_joint25[0:3]], axis=0).astype(np.float32)

        client.reset(
            robot_state_to_model_c34(init_c34, offset_m) if use_align else init_c34,
            prompt_cfg_scale=float(args.cfg),
            exec_horizon=pre_h if args.adaptive_horizon else int(args.exec_horizon),
            action_steps=int(args.action_steps),
            video_denoise_steps=int(args.video_denoise_steps),
            dry_run=False,
            record_dir=str(args.record_dir),
        )

        deadline_mono = (time.monotonic() + float(args.deadline)) if float(args.deadline) > 0.0 else None
        ctrl = Controller(
            robot,
            "cartesian29",
            state=init_state29,
            joint_state=init_joint25,
            hz=250.0,
            streams=streams,
            episode_deadline=deadline_mono,
            stop_check=_stop_requested,
            lock_chassis=True,
            lock_torso=True,
            lock_head=True,
            lock_right_arm=False,
            cartesian_rate=float(args.cartesian_rate),
            gripper_rate=200.0,
        )

        step_lock = threading.Lock()
        step_state: dict[str, Any] = {
            "recording_active": False,
            "chunk_start_step": 0,
            "chunk_end_step": 0,
            "chunk_started_at": 0.0,
            "speed": float(args.speed),
        }
        obs_thread = threading.Thread(
            target=_obs_recorder_loop,
            args=(streams, args.server_url, obs_stop, step_state, step_lock, offset_m, use_align),
            daemon=True,
        )
        obs_thread.start()

        status_data["status"] = "running"
        _atomic_write_json(status_path, status_data)

        frame_step = 0
        want_model_vid = bool(int(args.video_denoise_steps) > 0 and str(args.model_video_out).strip())
        model_video_urls: list[str] = []
        chunk_iter = range(int(args.max_chunks)) if int(args.max_chunks) > 0 else itertools.count()
        for chunk_idx in chunk_iter:
            if _stop_requested():
                status_data["stop_reason"] = "operator_stop"
                break
            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                status_data["stop_reason"] = "deadline_reached"
                break

            obs = streams.capture(timeout=2.0, include_images=True, stop_check=_stop_requested)
            cur_c34, head_rgb, left_rgb, right_rgb = _obs_to_c34_and_rgbs(obs)
            model_cur_c34 = robot_state_to_model_c34(cur_c34, offset_m) if use_align else cur_c34
            desired_h = post_h if grasped else pre_h
            chunk34, info = client.step_chunk(
                head_rgb,
                left_rgb,
                right_rgb,
                model_cur_c34,
                frame_step=frame_step,
                exec_horizon=desired_h if args.adaptive_horizon else None,
                video_denoise_steps=int(args.video_denoise_steps),
                action_steps=int(args.action_steps),
                return_model_video=want_model_vid,
            )
            # Validate before restoring locked axes or clipping the arm workspace.
            if not np.isfinite(chunk34).all():
                raise RuntimeError("Inference server returned non-finite chunk34")
            dz = offset_m[2] if use_align else 0.0
            raw_min_z = float(min(np.min(chunk34[:, 11] + dz), np.min(chunk34[:, 21] + dz)))
            if use_align:
                chunk34 = model_chunk_to_robot_c34(chunk34, init_c34, offset_m)
            else:
                chunk34 = clamp_robot_chunk_c34(chunk34, init_c34)
            mv_url = info.get("model_video_url") or (
                f"/model_video/{info['model_video_id']}" if info.get("model_video_id") else None
            )
            if mv_url:
                model_video_urls.append(str(mv_url))

            locked_delta = float(info.get("locked_max_delta", 0.0))
            if locked_delta > 1e-3:
                raise RuntimeError(f"Safety lock violated: locked_max_delta={locked_delta}")

            if args.adaptive_horizon:
                cur_grip = max(float(cur_c34[18]), float(cur_c34[28]))
                if cur_grip >= close_threshold:
                    grasped = True
                elif grasped and cur_grip < release_threshold:
                    grasped = False
                if not grasped and float(np.max(chunk34[:, [18, 28]])) >= max(close_threshold, 50.0):
                    grasped = True
                phase_str = "post_grasp" if grasped else "pre_grasp"
            else:
                phase_str = "fixed"

            # The server advances by the full returned chunk, even if it ignores desired_h.
            exec_chunk = chunk34
            chunk_info = {
                "chunk_idx": chunk_idx,
                "frame_step": frame_step,
                "phase": phase_str,
                "exec_steps": int(len(exec_chunk)),
                "z_clamped": bool(raw_min_z < float(DEFAULT_ARM_XYZ_MIN[2])),
                "min_arm_z_m": round(float(min(exec_chunk[:, 11].min(), exec_chunk[:, 21].min())), 4),
                "latency_ms": round(float(info.get("latency_ms", 0.0)), 2),
                "locked_max_delta": locked_delta,
                "max_step_jump_cm": round(float(info.get("max_step_jump_cm", 0.0)), 3),
                "left_xyz": np.round(exec_chunk[:, 9:12], 4).tolist(),
                "right_xyz": np.round(exec_chunk[:, 19:22], 4).tolist(),
                "left_gripper": np.round(exec_chunk[:, 18], 2).tolist(),
                "right_gripper": np.round(exec_chunk[:, 28], 2).tolist(),
                **project_chunk_to_head_uv(exec_chunk, cur_c34),
            }
            status_data["latest_chunk"] = chunk_info
            status_data["telemetry"].append(
                {
                    "chunk_idx": chunk_idx,
                    "phase": phase_str,
                    "exec_steps": chunk_info["exec_steps"],
                    "z_clamped": chunk_info["z_clamped"],
                    "min_arm_z_m": chunk_info["min_arm_z_m"],
                    "latency_ms": chunk_info["latency_ms"],
                    "locked_max_delta": locked_delta,
                    "max_step_jump_cm": chunk_info["max_step_jump_cm"],
                }
            )
            _atomic_write_json(status_path, status_data)

            with step_lock:
                step_state["chunk_start_step"] = frame_step
                step_state["chunk_end_step"] = frame_step + len(exec_chunk)
                step_state["chunk_started_at"] = time.monotonic()
                step_state["recording_active"] = True

            ctrl.execute(exec_chunk[:, :29], fps=30.0, speed=float(args.speed), chunk=chunk_idx)

            with step_lock:
                step_state["recording_active"] = False

            frame_step += len(exec_chunk)
            status_data["chunks_executed"] = chunk_idx + 1
            _atomic_write_json(status_path, status_data)
        else:
            status_data["stop_reason"] = "completed_max_chunks"

        if status_data["stop_reason"] is None:
            status_data["stop_reason"] = "completed"
        status_data["status"] = "completed"

    except StopRequested:
        status_data["status"] = "stopped"
        status_data["stop_reason"] = "operator_stop"
    except DeadlineReached:
        status_data["status"] = "completed"
        status_data["stop_reason"] = "deadline_reached"
    except ControlRightsLostError as exc:
        status_data["status"] = "stopped"
        status_data["stop_reason"] = "control_rights_lost"
        status_data["error"] = str(exc)
    except Exception as exc:
        status_data["status"] = "error"
        status_data["stop_reason"] = "error"
        status_data["error"] = str(exc)
    finally:
        obs_stop.set()
        if obs_thread is not None:
            obs_thread.join(timeout=1.0)
        if ctrl is not None:
            try:
                ctrl.close()
            except Exception:
                pass
        elif robot is not None:
            try:
                if robot.get_control_rights_status():
                    robot.stop_robot()
            except Exception:
                pass
        if streams is not None:
            try:
                streams.close()
            except Exception:
                pass
        if str(args.model_video_out).strip() and locals().get("model_video_urls"):
            out_mv = Path(str(args.model_video_out))
            tmp_clips: list[Path] = []
            try:
                out_mv.parent.mkdir(parents=True, exist_ok=True)
                for idx_mv, mv_url in enumerate(model_video_urls):
                    try:
                        clip_bytes = client.download_model_video(mv_url)
                        cp = out_mv.parent / f"_live_mv_{idx_mv}.mp4"
                        cp.write_bytes(clip_bytes)
                        tmp_clips.append(cp)
                    except Exception:
                        pass
                if tmp_clips and _stitch_mp4_files(tmp_clips, out_mv, default_fps=3.75):
                    status_data["model_video_saved"] = str(out_mv)
            except Exception as exc:
                status_data["model_video_error"] = str(exc)
            finally:
                for cp in tmp_clips:
                    cp.unlink(missing_ok=True)
        try:
            status_data["flush_result"] = client.flush_recording()
        except Exception as exc:
            status_data["flush_error"] = str(exc)
        status_data["finished_wall_time"] = time.time()
        _atomic_write_json(status_path, status_data)


if __name__ == "__main__":
    main()
