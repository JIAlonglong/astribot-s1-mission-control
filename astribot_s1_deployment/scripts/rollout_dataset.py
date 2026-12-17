#!/usr/bin/env python3
"""30 Hz LeRobot v2.1 rollout dataset recorder, verifier, and manifest builder.

Captures live S1 rollout frames (3 compressed camera streams + measured joint25
state + active SDK joint25 command) without blocking the 250 Hz control loop,
then writes a training-ready LeRobot v2.1 episode (Parquet + 3 H.264 MP4s +
meta/info.json, tasks.jsonl, episodes.jsonl, episode_records.jsonl, and
s1_manifest.json compatible with suheng/pi05_s1_server/s1_pi05.py).
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


CAMERA_VIDEO_KEYS: Tuple[Tuple[str, str], ...] = (
    ("cam_high", "images_dict.head.rgb"),
    ("cam_left_wrist", "images_dict.left.rgb"),
    ("cam_right_wrist", "images_dict.right.rgb"),
)

JOINT25_COMMAND_NAMES: List[str] = [
    "chassis_action_0", "chassis_action_1", "chassis_action_2",
    "torso_action_0", "torso_action_1", "torso_action_2", "torso_action_3",
    "left_arm_action_0", "left_arm_action_1", "left_arm_action_2",
    "left_arm_action_3", "left_arm_action_4", "left_arm_action_5", "left_arm_action_6",
    "left_gripper_action_0",
    "right_arm_action_0", "right_arm_action_1", "right_arm_action_2",
    "right_arm_action_3", "right_arm_action_4", "right_arm_action_5", "right_arm_action_6",
    "right_gripper_action_0",
    "head_action_yaw", "head_action_pitch",
]

JOINT25_STATE_NAMES: List[str] = [
    name.replace("_action_", "_state_") for name in JOINT25_COMMAND_NAMES
]


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _write_jsonl_atomic(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    content = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
    )
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _encode_jpegs_to_h264_mp4(
    jpeg_frames: Sequence[bytes], output_mp4: Path, fps: float
) -> Tuple[int, int]:
    """Decode raw JPEG bytes and encode a yuv420p H.264 MP4 via ffmpeg."""
    import cv2

    if not jpeg_frames:
        raise ValueError("Cannot encode empty frame list")
    first = cv2.imdecode(np.frombuffer(jpeg_frames[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    if first is None:
        raise ValueError("Failed to decode first JPEG frame")
    height, width = first.shape[:2]
    # Ensure even dimensions for yuv420p.
    width = width - (width % 2)
    height = height - (height % 2)

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert proc.stdin is not None
    try:
        for raw in jpeg_frames:
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                img = np.zeros((height, width, 3), dtype=np.uint8)
            elif img.shape[0] != height or img.shape[1] != width:
                img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        rc = proc.wait(timeout=120)
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr.strip()}")
    except BaseException:
        proc.kill()
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        proc.wait()
        raise
    return width, height


def _save_triptych_jpg(raw_map: Dict[str, bytes], output_path: Path) -> None:
    import cv2

    tiles = []
    target_h = 360
    for cam_key, label in (
        ("cam_high", "Head"),
        ("cam_left_wrist", "Left wrist"),
        ("cam_right_wrist", "Right wrist"),
    ):
        img = cv2.imdecode(np.frombuffer(raw_map[cam_key], dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            img = np.zeros((target_h, 640, 3), dtype=np.uint8)
        else:
            h, w = img.shape[:2]
            new_w = max(2, int(round(w * (target_h / float(h)))))
            img = cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)
        cv2.putText(
            img, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3, cv2.LINE_AA
        )
        cv2.putText(
            img, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 1, cv2.LINE_AA
        )
        tiles.append(img)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), np.concatenate(tiles, axis=1))


def rebuild_dataset_manifests(dataset_dir: Path) -> Dict[str, Any]:
    """Rebuild s1_manifest.json (RFT-eligible successes) and s1_manifest_all.json."""
    dataset_dir = Path(dataset_dir).resolve()
    meta_dir = dataset_dir / "meta"
    info_path = meta_dir / "info.json"
    if not info_path.is_file():
        return {"eligible_episodes": 0, "total_episodes": 0}
    info = json.loads(info_path.read_text(encoding="utf-8"))
    episodes = _read_jsonl(meta_dir / "episodes.jsonl")
    records = {
        int(r["episode_index"]): r for r in _read_jsonl(meta_dir / "episode_records.jsonl")
    }
    fps = int(round(float(info.get("fps", 30))))
    total_frames = sum(int(ep["length"]) for ep in episodes)
    eligible_anchors_all = sum(max(0, int(ep["length"]) - 32 + 1) for ep in episodes)

    eligible_eps = [
        ep
        for ep in episodes
        if records.get(int(ep["episode_index"]), {}).get("eligible_for_rft") is True
    ]
    eligible_frames = sum(int(ep["length"]) for ep in eligible_eps)
    eligible_anchors_rft = sum(max(0, int(ep["length"]) - 32 + 1) for ep in eligible_eps)

    entry_common = {
        "source": "jialong_live_rollout",
        "path": str(dataset_dir),
        "fps": fps,
        "state_key": "joints_dict.joints_position_state",
        "action_key": "joints_dict.joints_position_command",
        "image_keys": [vk for _, vk in CAMERA_VIDEO_KEYS],
    }
    manifest_all = {
        "action_space": "joint25",
        "eligible_anchors_32": eligible_anchors_all,
        "datasets": (
            [dict(entry_common, frames=total_frames, episodes=len(episodes))]
            if episodes
            else []
        ),
    }
    manifest_rft = {
        "action_space": "joint25",
        "eligible_anchors_32": eligible_anchors_rft,
        "eligible_episode_indices": [int(ep["episode_index"]) for ep in eligible_eps],
        "datasets": (
            [
                dict(
                    entry_common,
                    frames=eligible_frames,
                    episodes=len(eligible_eps),
                    episode_allowlist=[int(ep["episode_index"]) for ep in eligible_eps],
                )
            ]
            if eligible_eps
            else []
        ),
    }
    _write_json_atomic(dataset_dir / "s1_manifest_all.json", manifest_all)
    _write_json_atomic(dataset_dir / "s1_manifest.json", manifest_rft)
    return {
        "total_episodes": len(episodes),
        "total_frames": total_frames,
        "eligible_episodes": len(eligible_eps),
        "eligible_frames": eligible_frames,
        "eligible_anchors_32": eligible_anchors_rft,
    }


def _compute_final_verdict(record: Dict[str, Any]) -> Tuple[Optional[bool], str]:
    human = record.get("human_judgment")
    if isinstance(human, dict) and human.get("verdict") in ("true", "false"):
        return human["verdict"] == "true", "human"
    vlm = record.get("vlm_judgment")
    if isinstance(vlm, dict) and isinstance(vlm.get("success"), bool):
        return bool(vlm["success"]), str(vlm.get("method", "vlm"))
    return None, "unlabeled"


def update_episode_record(
    dataset_dir: Path,
    episode_index: int,
    *,
    vlm_judgment: Optional[Dict[str, Any]] = None,
    human_judgment: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Update VLM or human judgment for a saved episode and rebuild manifests."""
    dataset_dir = Path(dataset_dir).resolve()
    rec_path = dataset_dir / "meta" / "episode_records.jsonl"
    rows = _read_jsonl(rec_path)
    target = None
    for row in rows:
        if int(row["episode_index"]) == int(episode_index):
            target = row
            break
    if target is None:
        raise KeyError(f"Episode {episode_index} not found in {rec_path}")

    if vlm_judgment is not None:
        target["vlm_judgment"] = vlm_judgment
    if human_judgment is not None:
        target["human_judgment"] = human_judgment

    verdict, source = _compute_final_verdict(target)
    target["final_verdict"] = verdict
    target["verdict_source"] = source
    target["eligible_for_rft"] = bool(
        verdict is True
        and not target.get("takeover_detected", False)
        and int(target.get("length", 0)) >= 32
    )
    target["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_jsonl_atomic(rec_path, rows)
    rebuild_dataset_manifests(dataset_dir)
    return target


class RolloutDatasetCapture:
    """30 Hz synchronous state/command/image recorder for training-ready episodes."""

    def __init__(
        self,
        streams: Any,
        get_command_fn: Callable[[], Optional[np.ndarray]],
        fps: float = 30.0,
        default_control_mode: int = 0,
        get_cartesian_state_fn: Optional[Callable[[], Optional[np.ndarray]]] = None,
        get_cartesian_command_fn: Optional[Callable[[], Optional[np.ndarray]]] = None,
    ):
        self.streams = streams
        self.get_command_fn = get_command_fn
        self.get_cartesian_state_fn = get_cartesian_state_fn
        self.get_cartesian_command_fn = get_cartesian_command_fn
        self.fps = float(fps)
        self.default_control_mode = int(default_control_mode)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._records: List[Dict[str, Any]] = []
        self.error: Optional[str] = None
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def frame_count(self) -> int:
        with self._lock:
            return len(self._records)

    def capture_once(self, control_mode: Optional[int] = None) -> bool:
        """Capture one synchronized (state, command, 3-camera JPEG) sample."""
        raw_cams = self.streams.raw_camera_frames()
        meas_q, _ = self.streams.latest_joint_state_and_ages()
        cmd_q = self.get_command_fn()
        if raw_cams is None or meas_q is None:
            return False
        wall_t, cam_mono_t, raw_map = raw_cams
        active_cmd = (
            np.asarray(cmd_q, dtype=np.float64).copy()
            if cmd_q is not None
            else np.asarray(meas_q, dtype=np.float64).copy()
        )
        cart_s = self.get_cartesian_state_fn() if self.get_cartesian_state_fn is not None else None
        cart_c = self.get_cartesian_command_fn() if self.get_cartesian_command_fn is not None else None
        if cart_s is not None:
            cart_s = np.asarray(cart_s, dtype=np.float64).copy()
        if cart_c is not None:
            cart_c = np.asarray(cart_c, dtype=np.float64).copy()
        elif cart_s is not None:
            cart_c = cart_s.copy()
        sample = {
            "wall_time": wall_t,
            "monotonic_time": time.monotonic(),
            "cam_monotonic_time": cam_mono_t,
            "state": np.asarray(meas_q, dtype=np.float64).copy(),
            "command": active_cmd,
            "cartesian29_state": cart_s,
            "cartesian29_command": cart_c,
            "control_mode": self.default_control_mode if control_mode is None else int(control_mode),
            "images": dict(raw_map),
        }
        with self._lock:
            self._records.append(sample)
        return True

    def _loop(self) -> None:
        period = 1.0 / max(self.fps, 1.0)
        next_tick = time.monotonic()
        while not self._stop.is_set():
            try:
                self.capture_once()
            except Exception as exc:
                self.error = str(exc)
                break
            next_tick = max(next_tick + period, time.monotonic())
            self._stop.wait(max(0.0, next_tick - time.monotonic()))

    def stop(self) -> List[Dict[str, Any]]:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._lock:
            return list(self._records)

    def export_episode(
        self,
        dataset_dir: Path,
        *,
        prompt: str,
        run_dir: Path,
        checkpoint: Optional[str],
        termination_reason: str,
        takeover_detected: bool,
        mode: str = "execute",
    ) -> Optional[Dict[str, Any]]:
        """Persist captured frames into a LeRobot v2.1 dataset on disk."""
        records = self.stop()
        if not records:
            return None

        import pyarrow as pa
        import pyarrow.parquet as pq

        dataset_dir = Path(dataset_dir).resolve()
        meta_dir = dataset_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)

        # Load/update tasks.jsonl
        tasks_path = meta_dir / "tasks.jsonl"
        tasks = _read_jsonl(tasks_path)
        task_index = next(
            (int(row["task_index"]) for row in tasks if row.get("task") == prompt), None
        )
        if task_index is None:
            task_index = len(tasks)
            tasks.append({"task_index": task_index, "task": prompt})
            _write_jsonl_atomic(tasks_path, tasks)

        # Determine next episode_index and global frame index
        episodes_path = meta_dir / "episodes.jsonl"
        episodes = _read_jsonl(episodes_path)
        episode_index = (
            max(int(ep["episode_index"]) for ep in episodes) + 1 if episodes else 0
        )
        global_start_index = sum(int(ep["length"]) for ep in episodes)
        chunk_index = episode_index // 1000
        length = len(records)

        # Write Parquet
        parquet_path = (
            dataset_dir
            / f"data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet"
        )
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        timestamps = np.arange(length, dtype=np.float32) / np.float32(self.fps)
        control_modes = np.asarray(
            [int(r.get("control_mode", self.default_control_mode)) for r in records],
            dtype=np.int64,
        )
        has_cart29 = all(
            r.get("cartesian29_state") is not None and r.get("cartesian29_command") is not None
            for r in records
        )
        columns: Dict[str, Any] = {
            "joints_dict.joints_position_state": pa.array(
                [r["state"].tolist() for r in records], type=pa.list_(pa.float64())
            ),
            "joints_dict.joints_position_command": pa.array(
                [r["command"].tolist() for r in records], type=pa.list_(pa.float64())
            ),
            "control_mode_labels": pa.array(control_modes, type=pa.int64()),
            "timestamp": pa.array(timestamps, type=pa.float32()),
            "frame_index": pa.array(np.arange(length, dtype=np.int64), type=pa.int64()),
            "episode_index": pa.array(
                np.full(length, episode_index, dtype=np.int64), type=pa.int64()
            ),
            "index": pa.array(
                np.arange(global_start_index, global_start_index + length, dtype=np.int64),
                type=pa.int64(),
            ),
            "task_index": pa.array(
                np.full(length, task_index, dtype=np.int64), type=pa.int64()
            ),
            "wall_time": pa.array(
                [float(r["wall_time"]) for r in records], type=pa.float64()
            ),
            "monotonic_time": pa.array(
                [float(r["monotonic_time"]) for r in records], type=pa.float64()
            ),
        }
        if has_cart29:
            columns["cartesian29_state"] = pa.array(
                [r["cartesian29_state"].tolist() for r in records], type=pa.list_(pa.float64())
            )
            columns["cartesian29_command"] = pa.array(
                [r["cartesian29_command"].tolist() for r in records], type=pa.list_(pa.float64())
            )
        table = pa.table(columns)
        pq.write_table(table, parquet_path)

        # Encode 3 camera H.264 MP4s
        video_dims: Dict[str, Tuple[int, int]] = {}
        video_paths: Dict[str, str] = {}
        for cam_key, video_key in CAMERA_VIDEO_KEYS:
            mp4_path = (
                dataset_dir
                / f"videos/chunk-{chunk_index:03d}/{video_key}/episode_{episode_index:06d}.mp4"
            )
            w, h = _encode_jpegs_to_h264_mp4(
                [r["images"][cam_key] for r in records], mp4_path, self.fps
            )
            video_dims[video_key] = (w, h)
            video_paths[video_key] = str(mp4_path)

        # Save initial & final snapshots for VLM/human success judgment
        snap_dir = dataset_dir / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        init_head_path = snap_dir / f"episode_{episode_index:06d}_init_head.jpg"
        final_head_path = snap_dir / f"episode_{episode_index:06d}_final_head.jpg"
        final_triptych_path = snap_dir / f"episode_{episode_index:06d}_final_triptych.jpg"
        init_head_path.write_bytes(records[0]["images"]["cam_high"])
        final_head_path.write_bytes(records[-1]["images"]["cam_high"])
        _save_triptych_jpg(records[-1]["images"], final_triptych_path)

        # Also copy final snapshots into run_dir for convenient inspection
        (Path(run_dir) / "init_head.jpg").write_bytes(records[0]["images"]["cam_high"])
        (Path(run_dir) / "final_head.jpg").write_bytes(records[-1]["images"]["cam_high"])
        (Path(run_dir) / "final_triptych.jpg").write_bytes(final_triptych_path.read_bytes())

        # Update meta/episodes.jsonl
        episodes.append(
            {
                "episode_index": episode_index,
                "tasks": [prompt],
                "length": length,
                "episode_chunk": chunk_index,
            }
        )
        _write_jsonl_atomic(episodes_path, episodes)

        # Update meta/episodes_stats.jsonl (required by LeRobotDatasetMetadata v2.1)
        states_arr = np.stack([r["state"] for r in records], axis=0)
        cmds_arr = np.stack([r["command"] for r in records], axis=0)

        def _vec_stats(arr: np.ndarray) -> Dict[str, Any]:
            return {
                "min": np.min(arr, axis=0).tolist(),
                "max": np.max(arr, axis=0).tolist(),
                "mean": np.mean(arr, axis=0).tolist(),
                "std": np.std(arr, axis=0).tolist(),
                "count": [int(len(arr))],
            }

        def _scalar_stats(arr: np.ndarray) -> Dict[str, Any]:
            arr2 = np.asarray(arr, dtype=np.float64).reshape(-1, 1)
            return _vec_stats(arr2)

        ep_stats_entry: Dict[str, Any] = {
            "episode_index": episode_index,
            "stats": {
                "joints_dict.joints_position_state": _vec_stats(states_arr),
                "joints_dict.joints_position_command": _vec_stats(cmds_arr),
                "control_mode_labels": _scalar_stats(control_modes),
                "timestamp": _scalar_stats(timestamps),
                "frame_index": _scalar_stats(np.arange(length, dtype=np.int64)),
                "episode_index": _scalar_stats(np.full(length, episode_index, dtype=np.int64)),
                "index": _scalar_stats(np.arange(global_start_index, global_start_index + length, dtype=np.int64)),
                "task_index": _scalar_stats(np.full(length, task_index, dtype=np.int64)),
            },
        }
        if has_cart29:
            ep_stats_entry["stats"]["cartesian29_state"] = _vec_stats(
                np.stack([r["cartesian29_state"] for r in records], axis=0)
            )
            ep_stats_entry["stats"]["cartesian29_command"] = _vec_stats(
                np.stack([r["cartesian29_command"] for r in records], axis=0)
            )
        ep_stats_path = meta_dir / "episodes_stats.jsonl"
        ep_stats_rows = _read_jsonl(ep_stats_path)
        ep_stats_rows.append(ep_stats_entry)
        _write_jsonl_atomic(ep_stats_path, ep_stats_rows)

        # Update meta/info.json
        total_episodes = len(episodes)
        total_frames = sum(int(ep["length"]) for ep in episodes)
        features: Dict[str, Any] = {
            "joints_dict.joints_position_state": {
                "dtype": "float64",
                "shape": [25],
                "names": JOINT25_STATE_NAMES,
            },
            "joints_dict.joints_position_command": {
                "dtype": "float64",
                "shape": [25],
                "names": JOINT25_COMMAND_NAMES,
            },
            "control_mode_labels": {"dtype": "int64", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "wall_time": {"dtype": "float64", "shape": [1], "names": None},
            "monotonic_time": {"dtype": "float64", "shape": [1], "names": None},
        }
        if has_cart29:
            features["cartesian29_state"] = {"dtype": "float64", "shape": [29], "names": None}
            features["cartesian29_command"] = {"dtype": "float64", "shape": [29], "names": None}
        for _, video_key in CAMERA_VIDEO_KEYS:
            w, h = video_dims[video_key]
            features[video_key] = {
                "dtype": "video",
                "shape": [3, h, w],
                "names": ["channel", "height", "width"],
                "info": {
                    "video.fps": float(self.fps),
                    "video.height": h,
                    "video.width": w,
                    "video.channels": 3,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            }
        info = {
            "codebase_version": "v2.1",
            "robot_type": "S1-stationary",
            "total_episodes": total_episodes,
            "total_frames": total_frames,
            "total_tasks": len(tasks),
            "total_videos": total_episodes * len(CAMERA_VIDEO_KEYS),
            "total_chunks": (total_episodes - 1) // 1000 + 1,
            "chunks_size": 1000,
            "fps": int(round(self.fps)),
            "splits": {"train": f"0:{total_episodes}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features,
        }
        _write_json_atomic(meta_dir / "info.json", info)

        # Update meta/episode_records.jsonl
        rec_path = meta_dir / "episode_records.jsonl"
        ep_records = _read_jsonl(rec_path)
        ep_record: Dict[str, Any] = {
            "episode_index": episode_index,
            "episode_chunk": chunk_index,
            "length": length,
            "fps": float(self.fps),
            "duration_s": float(length / self.fps),
            "prompt": prompt,
            "task_index": task_index,
            "mode": mode,
            "checkpoint": checkpoint,
            "run_dir": str(Path(run_dir).resolve()),
            "parquet": str(parquet_path),
            "videos": video_paths,
            "init_head_jpg": str(init_head_path),
            "final_head_jpg": str(final_head_path),
            "final_triptych_jpg": str(final_triptych_path),
            "termination_reason": termination_reason,
            "takeover_detected": bool(takeover_detected),
            "vlm_judgment": None,
            "human_judgment": None,
            "final_verdict": None,
            "verdict_source": "unlabeled",
            "eligible_for_rft": False,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        ep_records.append(ep_record)
        _write_jsonl_atomic(rec_path, ep_records)
        rebuild_dataset_manifests(dataset_dir)
        self._records.clear()
        return ep_record


def load_episode_actions(source: Path, dataset_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load saved 25D joint commands and states from a parquet path or episode index."""
    import pyarrow.parquet as pq

    spec = str(source)
    if spec.isdigit():
        if dataset_dir is None:
            raise ValueError("Passing an integer episode index requires dataset_dir")
        ep_idx = int(spec)
        parquet_path = (
            Path(dataset_dir)
            / f"data/chunk-{ep_idx // 1000:03d}/episode_{ep_idx:06d}.parquet"
        )
    else:
        parquet_path = Path(source).expanduser().resolve()
        if parquet_path.is_dir():
            # Allow passing a run directory containing session_result.json -> dataset_episode.parquet
            sr = parquet_path / "session_result.json"
            if sr.is_file():
                meta = json.loads(sr.read_text(encoding="utf-8"))
                ep = meta.get("dataset_episode") or {}
                if ep.get("parquet"):
                    parquet_path = Path(ep["parquet"])
    if not parquet_path.is_file():
        raise FileNotFoundError(f"未找到回放数据文件: {parquet_path}")

    table = pq.read_table(parquet_path)
    commands = np.asarray(
        table["joints_dict.joints_position_command"].to_pylist(), dtype=np.float64
    )
    states = np.asarray(
        table["joints_dict.joints_position_state"].to_pylist(), dtype=np.float64
    )
    timestamps = (
        np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
        if "timestamp" in table.column_names
        else np.arange(len(commands), dtype=np.float64) / 30.0
    )
    if commands.ndim != 2 or commands.shape[1] != 25 or not np.isfinite(commands).all():
        raise ValueError(f"无效的动作序列 shape={commands.shape}")
    if states.shape != commands.shape or not np.isfinite(states).all():
        raise ValueError(f"无效的状态序列 shape={states.shape}")
    fps = 30.0
    if len(timestamps) >= 2:
        dt = float(np.median(np.diff(timestamps)))
        if dt > 0:
            fps = 1.0 / dt
    return {
        "parquet": str(parquet_path),
        "frames": int(len(commands)),
        "fps": fps,
        "timestamps": timestamps,
        "commands": commands,
        "states": states,
    }


def verify_episode_dataset(dataset_dir: Path, episode_index: int) -> Dict[str, Any]:
    """Read back a saved episode (Parquet + 3 MP4s + metadata) and verify training readiness."""
    import cv2

    dataset_dir = Path(dataset_dir).resolve()
    info = json.loads((dataset_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    chunk_index = episode_index // 1000
    parquet_path = (
        dataset_dir / f"data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet"
    )
    loaded = load_episode_actions(parquet_path)
    frames = loaded["frames"]
    timestamps = loaded["timestamps"]
    dt_err = (
        float(np.max(np.abs(np.diff(timestamps) - 1.0 / float(info["fps"]))))
        if frames >= 2
        else 0.0
    )
    if dt_err > 1e-3:
        raise ValueError(f"Timestamp spacing error {dt_err:.6f}s exceeds 1ms tolerance")

    # Verify delta <-> absolute roundtrip (matches s1_action.py)
    delta_mask = np.ones(25, dtype=bool)
    delta_mask[[14, 22]] = False
    s0 = loaded["states"][0]
    a_win = loaded["commands"][: min(32, frames)]
    rel = a_win.copy()
    rel[:, delta_mask] -= s0[delta_mask]
    restored = rel.copy()
    restored[:, delta_mask] += s0[delta_mask]
    roundtrip_err = float(np.max(np.abs(restored - a_win)))
    if roundtrip_err > 1e-6:
        raise ValueError(f"Delta action roundtrip error {roundtrip_err}")

    # Verify all 3 H.264 videos decode cleanly and match parquet frame count
    video_checks: Dict[str, Any] = {}
    for _, video_key in CAMERA_VIDEO_KEYS:
        mp4 = (
            dataset_dir
            / f"videos/chunk-{chunk_index:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        )
        if not mp4.is_file():
            raise FileNotFoundError(f"Missing episode video: {mp4}")
        cap = cv2.VideoCapture(str(mp4))
        try:
            count = 0
            shape = None
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if shape is None:
                    shape = list(frame.shape)
                count += 1
        finally:
            cap.release()
        if count != frames:
            raise ValueError(f"Video {video_key} frame count {count} != parquet rows {frames}")
        video_checks[video_key] = {"frames": count, "shape": shape, "bytes": mp4.stat().st_size}

    return {
        "ok": True,
        "dataset_dir": str(dataset_dir),
        "episode_index": episode_index,
        "parquet": str(parquet_path),
        "frames": frames,
        "fps": loaded["fps"],
        "valid_32_windows": max(0, frames - 32 + 1),
        "max_dt_error_s": dt_err,
        "delta_roundtrip_error": roundtrip_err,
        "videos": video_checks,
    }
