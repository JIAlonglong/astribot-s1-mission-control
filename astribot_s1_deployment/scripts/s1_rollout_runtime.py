#!/usr/bin/env python3
"""Self-contained S1 observation, reset, recording, and bounded rollout runtime.

Combines proven S1 deployment practices from local colleague stacks:
- Persistent in-process ROS1 subscribers with thread-safe dynamic message
  generation and rolling joint history for optional camera-delay alignment
  (eliminating the ~0.9s subprocess-per-capture stall).
- Configurable gripper/arm rate limits so gripper closure does not stretch
  dual-arm interpolation by several seconds.
- Clean synchronous chunk execution by default (avoiding stale-RTC gripper
  re-opening sawtooth), with time-bounded opt-in RTC continuity guidance.
- Whole-episode monotonic deadline enforced directly inside the 250 Hz control
  thread, plus explicit control-rights/takeover detection and post-stop
  measured feedback capture.
- Automatic continuous measured-state logging, lifecycle event logging, and
  lightweight 3-camera MP4 recording.
"""
from __future__ import annotations

import base64
import concurrent.futures
import json
import math
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


PARTS: Tuple[Tuple[str, int], ...] = (
    ("astribot_chassis", 3),
    ("astribot_torso", 4),
    ("astribot_arm_left", 7),
    ("astribot_gripper_left", 1),
    ("astribot_arm_right", 7),
    ("astribot_gripper_right", 1),
    ("astribot_head", 2),
)
PART_NAMES: Tuple[str, ...] = tuple(name for name, _ in PARTS)
PART_DOFS: Tuple[int, ...] = tuple(dof for _, dof in PARTS)
JOINT_SLICES: Tuple[slice, ...] = (
    slice(0, 3),
    slice(3, 7),
    slice(7, 14),
    slice(14, 15),
    slice(15, 22),
    slice(22, 23),
    slice(23, 25),
)
POSE_NAMES: Tuple[str, ...] = (
    "astribot_torso",
    "astribot_arm_left",
    "astribot_arm_right",
)
POSE_STARTS: Tuple[int, ...] = (0, 9, 19)

# S1 SDK native gripper scale: 0 = fully open, 100 = fully closed.
JOINT25_GRIPPERS: Tuple[int, int] = (14, 22)
CARTESIAN29_GRIPPERS: Tuple[int, int] = (18, 28)

DEFAULT_CAMERA_TOPICS: Dict[str, str] = {
    "cam_high": "/astribot_camera/head_rgbd/color_compress/compressed",
    "cam_left_wrist": "/astribot_camera/left_wrist_rgbd/color_compress/compressed",
    "cam_right_wrist": "/astribot_camera/right_wrist_rgbd/color_compress/compressed",
}

JOINT_COMMAND_COLUMN = "joints_dict.joints_position_command"
JOINT_COMMAND_DATASET = "/joints_dict/joints_position_command"


class ControlRightsLostError(RuntimeError):
    """Raised when another controller (e.g. VR/operator takeover) takes control."""


class DeadlineReached(Exception):
    """Raised when the whole-episode monotonic deadline expires."""


class StopRequested(Exception):
    """Raised when an operator stop signal or stop.request is observed."""


def unpack_joints(row: Sequence[float]) -> List[List[float]]:
    arr = np.asarray(row, dtype=float)
    return [arr[block].tolist() for block in JOINT_SLICES]


def rotation_matrix(so3_6d: np.ndarray) -> np.ndarray:
    values = np.asarray(so3_6d, dtype=float)
    r1 = values[..., :3]
    r1 = r1 / np.linalg.norm(r1, axis=-1, keepdims=True)
    r2 = values[..., 3:6]
    r2 = r2 - np.sum(r1 * r2, axis=-1, keepdims=True) * r1
    r2 = r2 / np.linalg.norm(r2, axis=-1, keepdims=True)
    r3 = np.cross(r1, r2)
    return np.stack([r1, r2, r3], axis=-2)


def so3_to_pose(pose9: np.ndarray) -> np.ndarray:
    arr = np.asarray(pose9, dtype=float)
    quat = Rotation.from_matrix(rotation_matrix(arr[3:9])).as_quat()
    return np.concatenate([arr[:3], quat])


def pose_to_so3(pose7: Sequence[float]) -> np.ndarray:
    arr = np.asarray(pose7, dtype=float)
    mat = Rotation.from_quat(arr[3:7]).as_matrix()
    return np.concatenate([arr[:3], mat[:2].reshape(6)])


def load_start_pose_joint25(path: Path) -> Dict[str, Any]:
    """Load a 25D joint start pose from .parquet, .hdf5, .npy, or .json."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"起始位文件不存在: {path}")
    ext = path.suffix.lower()
    meta: Dict[str, Any] = {"source": str(path)}
    if ext == ".parquet":
        import pyarrow.parquet as parquet

        pf = parquet.ParquetFile(path)
        if JOINT_COMMAND_COLUMN not in pf.schema_arrow.names:
            raise ValueError(
                f"Parquet 缺少列 {JOINT_COMMAND_COLUMN}: {path}"
            )
        batch = next(pf.iter_batches(batch_size=1, columns=[JOINT_COMMAND_COLUMN]))
        values = np.asarray(batch.column(0)[0].as_py(), dtype=float).reshape(-1)
        meta.update(column=JOINT_COMMAND_COLUMN, row=0)
    elif ext == ".hdf5":
        import h5py

        with h5py.File(path, "r") as root:
            if JOINT_COMMAND_DATASET not in root:
                raise ValueError(
                    f"HDF5 缺少数据集 {JOINT_COMMAND_DATASET}: {path}"
                )
            values = np.asarray(root[JOINT_COMMAND_DATASET][0], dtype=float).reshape(-1)
        meta.update(dataset=JOINT_COMMAND_DATASET, row=0)
    elif ext == ".npy":
        values = np.asarray(np.load(path), dtype=float).reshape(-1)
        meta.update(format="npy")
    elif ext == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "joint25" in payload:
            values = np.asarray(payload["joint25"], dtype=float).reshape(-1)
        elif isinstance(payload, dict) and "state" in payload:
            values = np.asarray(payload["state"], dtype=float).reshape(-1)
        elif isinstance(payload, list):
            values = np.asarray(payload, dtype=float).reshape(-1)
        else:
            raise ValueError(f"JSON 起始位需包含 joint25/state 或 25 维数组: {path}")
        meta.update(format="json")
    else:
        raise ValueError(f"不支持的起始位格式 {ext}（支持 .parquet/.hdf5/.npy/.json）")

    if values.shape != (25,) or not np.isfinite(values).all():
        raise ValueError(f"起始位必须是 25 个有限数值，实际 shape={values.shape}")
    meta["joint25"] = values.tolist()
    return meta


class JsonlRecorder:
    """Non-blocking background JSONL writer that never silently drops records."""

    def __init__(self, path: Path, maxsize: int = 20000):
        self.path = Path(path)
        self.file = self.path.open("w", encoding="utf-8", buffering=1)
        self.queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=maxsize)
        self.error: Optional[Exception] = None
        self._closed = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            while True:
                item = self.queue.get()
                if item is None:
                    break
                self.file.write(
                    json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                    + "\n"
                )
        except Exception as exc:
            self.error = exc
        finally:
            try:
                self.file.flush()
            finally:
                self.file.close()

    def write(self, record: Dict[str, Any]) -> None:
        if self._closed:
            return
        if self.error is not None:
            raise RuntimeError(f"Cannot write {self.path.name}: {self.error}")
        try:
            self.queue.put_nowait(record)
        except queue.Full as exc:
            raise RuntimeError(f"Recorder queue full for {self.path.name}") from exc

    def record(self, target: np.ndarray, chunk: Optional[int]) -> None:
        self.write(
            {
                "wall_time": time.time(),
                "monotonic_time": time.monotonic(),
                "chunk": chunk,
                "target": np.asarray(target, dtype=float).tolist(),
            }
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self.thread.join(timeout=5.0)
        if self.error is not None:
            raise RuntimeError(f"Cannot write {self.path.name}: {self.error}")


class RosStreams:
    """Persistent read-only ROS1 stream subscriber for cameras, joints, and poses.

    Uses a dedicated lock around genpy.dynamic.generate_dynamic because ROS1
    dispatches topic callbacks on concurrent threads. Keeps a 3s rolling joint
    history for optional camera-delay alignment.
    """

    def __init__(
        self,
        state_space: str = "joint25",
        camera_topics: Optional[Dict[str, str]] = None,
        history_seconds: float = 3.0,
        subscribe_commands: bool = False,
    ):
        import rospy
        from genpy.dynamic import generate_dynamic

        self.rospy = rospy
        self._generate_dynamic = generate_dynamic
        self.state_space = state_space
        self.history_seconds = float(history_seconds)
        self.subscribe_commands = bool(subscribe_commands)
        self.camera_topics = dict(camera_topics or DEFAULT_CAMERA_TOPICS)
        self.camera_keys = tuple(self.camera_topics.keys())
        self.part_counts = dict(PARTS)

        if not rospy.core.is_initialized():
            rospy.init_node("pi05_s1_streams", anonymous=True, disable_signals=True)

        self._condition = threading.Condition()
        self._gen_lock = threading.Lock()
        self._classes: Dict[Tuple[str, str], Any] = {}
        self._latest: Dict[str, Tuple[float, Any, Dict[str, Any]]] = {}
        self._latest_cmd: Dict[str, Tuple[float, List[float]]] = {}
        self._errors: Dict[str, str] = {}
        self._joint_history: Dict[str, List[Tuple[float, np.ndarray]]] = {
            name: [] for name in PART_NAMES
        }
        self._subscribers: List[Any] = []

        self.topics: Dict[str, str] = dict(self.camera_topics)
        self.topics.update({part: f"/{part}/joint_space_states" for part in PART_NAMES})
        if state_space == "cartesian29":
            self.topics.update(
                {f"{part}_pose": f"/{part}/endpoint_current_states" for part in POSE_NAMES}
            )

        for key, topic in self.topics.items():
            buff_size = 16 * 1024 * 1024 if key in self.camera_topics else 65536
            self._subscribers.append(
                rospy.Subscriber(
                    topic,
                    rospy.AnyMsg,
                    self._callback,
                    callback_args=key,
                    queue_size=1,
                    buff_size=buff_size,
                )
            )
        if self.subscribe_commands:
            for part in PART_NAMES:
                self._subscribers.append(
                    rospy.Subscriber(
                        f"/{part}/joint_space_command",
                        rospy.AnyMsg,
                        self._cmd_callback,
                        callback_args=part,
                        queue_size=1,
                        buff_size=65536,
                    )
                )

    def _cmd_callback(self, raw: Any, part: str) -> None:
        received = time.monotonic()
        try:
            _, message = self._deserialize(raw)
            dofs = self.part_counts[part]
            raw_vals = getattr(message, "command", None)
            if raw_vals is None:
                raw_vals = getattr(message, "position", None)
            if raw_vals is None:
                return
            values = [float(v) for v in raw_vals[:dofs]]
            if len(values) != dofs or not all(math.isfinite(v) for v in values):
                return
            with self._condition:
                self._latest_cmd[part] = (received, values)
        except Exception:
            pass

    def _deserialize(self, raw: Any) -> Tuple[str, Any]:
        connection = raw._connection_header
        msg_type = connection["type"]
        class_key = (msg_type, connection["md5sum"])
        with self._gen_lock:
            msg_cls = self._classes.get(class_key)
            if msg_cls is None:
                msg_cls = self._generate_dynamic(msg_type, connection["message_definition"])[
                    msg_type
                ]
                self._classes[class_key] = msg_cls
        return msg_type, msg_cls().deserialize(raw._buff)

    def _callback(self, raw: Any, key: str) -> None:
        received = time.monotonic()
        try:
            msg_type, message = self._deserialize(raw)
            expected = (
                "astribot_msgs/RobotJointState"
                if key in self.part_counts
                else "astribot_msgs/RobotCartesianState"
                if key.endswith("_pose")
                else "sensor_msgs/CompressedImage"
            )
            if msg_type != expected:
                raise ValueError(f"expected {expected}, got {msg_type}")

            if key in self.part_counts:
                values = [float(v) for v in message.position]
                expected_count = self.part_counts[key]
                if len(values) != expected_count or not all(math.isfinite(v) for v in values):
                    raise ValueError(
                        f"expected {expected_count} finite joint positions, got {values}"
                    )
                value: Any = values
                meta = {
                    "topic": self.topics[key],
                    "stamp": message.header.stamp.to_sec(),
                    "names": list(message.name),
                }
            elif key.endswith("_pose"):
                pose = message.pose
                value = pose_to_so3(
                    [
                        pose.position.x,
                        pose.position.y,
                        pose.position.z,
                        pose.orientation.x,
                        pose.orientation.y,
                        pose.orientation.z,
                        pose.orientation.w,
                    ]
                ).tolist()
                meta = {
                    "topic": self.topics[key],
                    "stamp": message.header.stamp.to_sec(),
                    "names": None,
                }
            else:
                image_bytes = bytes(message.data)
                if not (
                    image_bytes.startswith(b"\xff\xd8")
                    or image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
                ):
                    raise ValueError("camera must publish JPEG or PNG")
                value = image_bytes
                meta = {
                    "topic": self.topics[key],
                    "stamp": message.header.stamp.to_sec(),
                    "names": None,
                }

            with self._condition:
                self._latest[key] = (received, value, meta)
                self._errors.pop(key, None)
                if key in self.part_counts:
                    hist = self._joint_history[key]
                    hist.append((received, np.asarray(value, dtype=np.float64)))
                    cutoff = received - self.history_seconds
                    while len(hist) > 1 and hist[0][0] < cutoff:
                        hist.pop(0)
                self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self._latest.pop(key, None)
                self._errors[key] = str(exc)
                self._condition.notify_all()

    def _joints_at_locked(self, target_monotonic: float) -> List[float]:
        out: List[float] = []
        for part in PART_NAMES:
            hist = self._joint_history[part]
            ts = np.array([item[0] for item in hist], dtype=np.float64)
            qs = np.stack([item[1] for item in hist], axis=0)
            if len(ts) == 1:
                out.extend(qs[0].tolist())
            else:
                for col in range(qs.shape[1]):
                    out.append(float(np.interp(target_monotonic, ts, qs[:, col])))
        return out

    def wait_ready(
        self,
        timeout: float = 10.0,
        max_age: float = 1.0,
        max_skew: float = 0.25,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.capture(
            timeout=timeout,
            max_age=max_age,
            max_skew=max_skew,
            include_images=True,
            stop_check=stop_check,
        )

    def capture(
        self,
        timeout: float = 10.0,
        max_age: float = 1.0,
        max_skew: float = 0.25,
        include_images: bool = True,
        cam_delay: float = 0.0,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        required_keys = list(self.topics.keys())
        if not include_images:
            required_keys = [k for k in required_keys if k not in self.camera_topics]

        deadline = time.monotonic() + float(timeout)
        with self._condition:
            while not self.rospy.is_shutdown():
                if stop_check is not None and stop_check():
                    raise StopRequested()
                now = time.monotonic()
                if all(k in self._latest for k in required_keys):
                    times = [self._latest[k][0] for k in required_keys]
                    if now - min(times) <= max_age and max(times) - min(times) <= max_skew:
                        if include_images and cam_delay > 0.0 and self.state_space == "joint25":
                            ref_cam_time = float(
                                np.mean([self._latest[k][0] for k in self.camera_keys])
                            )
                            joint_state = self._joints_at_locked(ref_cam_time - cam_delay)
                            timing_basis = (
                                f"local monotonic receipt with cam_delay={cam_delay:.3f}s"
                            )
                        else:
                            joint_state = [
                                v for part in PART_NAMES for v in self._latest[part][1]
                            ]
                            timing_basis = (
                                "local monotonic receipt (in-process subscriber)"
                            )

                        if self.state_space == "cartesian29":
                            state = (
                                self._latest["astribot_torso_pose"][1]
                                + self._latest["astribot_arm_left_pose"][1]
                                + self._latest["astribot_gripper_left"][1]
                                + self._latest["astribot_arm_right_pose"][1]
                                + self._latest["astribot_gripper_right"][1]
                            )
                        else:
                            state = joint_state

                        images: Dict[str, str] = {}
                        if include_images:
                            raw_images = {
                                k: self._latest[k][1] for k in self.camera_keys
                            }
                        else:
                            raw_images = {}

                        streams_meta = {
                            k: dict(self._latest[k][2], age_s=now - self._latest[k][0])
                            for k in required_keys
                        }
                        gripper_outside = {
                            part: self._latest[part][1][0]
                            for part in PART_NAMES
                            if "gripper" in part
                            and not 0.0 <= self._latest[part][1][0] <= 100.0
                        }
                        receipt_skew = max(times) - min(times)
                        wall_now = time.time()
                        mono_now = now
                        break

                if now >= deadline:
                    missing = [k for k in required_keys if k not in self._latest]
                    ages = {
                        k: round(now - self._latest[k][0], 3)
                        for k in required_keys
                        if k in self._latest
                    }
                    conns = {
                        k: sub.get_num_connections()
                        for k, sub in zip(self.topics.keys(), self._subscribers)
                        if k in required_keys
                    }
                    raise TimeoutError(
                        f"ROS capture timed out: missing={missing}, ages_s={ages}, "
                        f"errors={self._errors}, connections={conns}. "
                        "Check ROS_MASTER_URI, ROS_IP and robot/camera publishers."
                    )
                self._condition.wait(min(0.02, max(0.0, deadline - now)))
            else:
                raise RuntimeError("ROS shut down during capture")

        # Base64-encode outside the lock so ROS callbacks are never blocked.
        for key, raw_bytes in raw_images.items():
            images[key] = base64.b64encode(raw_bytes).decode("ascii")

        return {
            "images": images,
            "state": state,
            "capture": {
                "wall_time": wall_now,
                "monotonic_time": mono_now,
                "receipt_skew_s": receipt_skew,
                "joint_state": joint_state,
                "cam_delay_s": float(cam_delay),
                "timing_basis": timing_basis,
                "gripper_outside_nominal_range": gripper_outside,
                "streams": streams_meta,
            },
        }

    def latest_joint_state_and_ages(self) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
        now = time.monotonic()
        with self._condition:
            ages = {
                part: (now - self._latest[part][0] if part in self._latest else float("inf"))
                for part in PART_NAMES
            }
            if any(part not in self._latest for part in PART_NAMES):
                return None, ages
            state = np.array(
                [v for part in PART_NAMES for v in self._latest[part][1]],
                dtype=np.float64,
            )
            return state, ages

    def latest_joint_command_or_state(
        self, max_age: float = 1.0
    ) -> Tuple[Optional[np.ndarray], List[str]]:
        """Return 25D joint command using live /joint_space_command with per-part state fallback."""
        now = time.monotonic()
        with self._condition:
            if any(part not in self._latest for part in PART_NAMES):
                return None, []
            vals: List[float] = []
            live_parts: List[str] = []
            for part in PART_NAMES:
                cmd_entry = self._latest_cmd.get(part)
                if cmd_entry is not None and (now - cmd_entry[0]) <= max_age:
                    vals.extend(cmd_entry[1])
                    live_parts.append(part)
                else:
                    vals.extend(self._latest[part][1])
            return np.array(vals, dtype=np.float64), live_parts

    def latest_cartesian_state(self) -> Optional[np.ndarray]:
        """Return live 29D Cartesian state [torso9, L_arm9, L_grip, R_arm9, R_grip] if subscribed."""
        if self.state_space != "cartesian29":
            return None
        req = (
            "astribot_torso_pose",
            "astribot_arm_left_pose",
            "astribot_gripper_left",
            "astribot_arm_right_pose",
            "astribot_gripper_right",
        )
        with self._condition:
            if any(k not in self._latest for k in req):
                return None
            return np.array(
                self._latest["astribot_torso_pose"][1]
                + self._latest["astribot_arm_left_pose"][1]
                + self._latest["astribot_gripper_left"][1]
                + self._latest["astribot_arm_right_pose"][1]
                + self._latest["astribot_gripper_right"][1],
                dtype=np.float64,
            )

    def raw_camera_frames(self) -> Optional[Tuple[float, float, Dict[str, bytes]]]:
        with self._condition:
            if not all(k in self._latest for k in self.camera_keys):
                return None
            mono_t = max(self._latest[k][0] for k in self.camera_keys)
            return time.time(), mono_t, {k: self._latest[k][1] for k in self.camera_keys}

    def close(self) -> None:
        for sub in self._subscribers:
            try:
                sub.unregister()
            except Exception:
                pass
        self._subscribers.clear()


class TriCameraVideoRecorder:
    """Background 3-camera JPEG recorder; encodes a side-by-side MP4 on close."""

    def __init__(
        self,
        streams: Any,
        output_mp4: Path,
        timestamps_path: Path,
        fps: float = 15.0,
        tile_width: int = 426,
        tile_height: int = 240,
    ):
        self.streams = streams
        self.output_mp4 = Path(output_mp4)
        self.timestamps_path = Path(timestamps_path)
        self.fps = float(fps)
        self.tile_width = int(tile_width)
        self.tile_height = int(tile_height)
        self._stop = threading.Event()
        self._frames: List[Tuple[float, float, Dict[str, bytes]]] = []
        self.error: Optional[str] = None
        self.frame_count = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _loop(self) -> None:
        period = 1.0 / max(self.fps, 1.0)
        last_mono = -1.0
        while not self._stop.is_set():
            tick = time.monotonic()
            try:
                sample = self.streams.raw_camera_frames()
                if sample is not None and sample[1] != last_mono:
                    self._frames.append(sample)
                    last_mono = sample[1]
            except Exception as exc:
                self.error = str(exc)
                break
            self._stop.wait(max(0.0, period - (time.monotonic() - tick)))

    def close(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.frame_count = len(self._frames)
        if not self._frames:
            return {"frames": 0, "video": None, "error": self.error}
        try:
            import shutil
            import subprocess
            import cv2

            width = self.tile_width * 3
            height = self.tile_height
            # Ensure even dimensions for yuv420p H.264 compatibility across all players/browsers.
            width = width - (width % 2)
            height = height - (height % 2)
            ffmpeg_bin = shutil.which("ffmpeg")
            proc = None
            writer = None
            if ffmpeg_bin:
                cmd = [
                    ffmpeg_bin,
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
                    f"{self.fps:.6f}",
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "22",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.output_mp4),
                ]
                proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
            else:
                writer = cv2.VideoWriter(
                    str(self.output_mp4),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    self.fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"OpenCV VideoWriter failed to open {self.output_mp4}")

            keys = ("cam_high", "cam_left_wrist", "cam_right_wrist")
            labels = ("Head", "Left wrist", "Right wrist")
            t0 = self._frames[0][1]
            try:
                with self.timestamps_path.open("w", encoding="utf-8") as ts_stream:
                    for idx, (wall_t, mono_t, raw_map) in enumerate(self._frames):
                        tiles = []
                        for key, label in zip(keys, labels):
                            buf = np.frombuffer(raw_map[key], dtype=np.uint8)
                            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                            if img is None:
                                img = np.zeros((height, self.tile_width, 3), dtype=np.uint8)
                            else:
                                img = cv2.resize(
                                    img,
                                    (self.tile_width, height),
                                    interpolation=cv2.INTER_AREA,
                                )
                            cv2.putText(
                                img,
                                f"{label} +{mono_t - t0:.2f}s",
                                (8, 22),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (255, 255, 255),
                                2,
                                cv2.LINE_AA,
                            )
                            cv2.putText(
                                img,
                                f"{label} +{mono_t - t0:.2f}s",
                                (8, 22),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (20, 20, 20),
                                1,
                                cv2.LINE_AA,
                            )
                            tiles.append(img)
                        frame_bgr = np.concatenate(tiles, axis=1)
                        if frame_bgr.shape[1] != width or frame_bgr.shape[0] != height:
                            frame_bgr = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)
                        if proc is not None and proc.stdin is not None:
                            proc.stdin.write(frame_bgr.tobytes())
                        elif writer is not None:
                            writer.write(frame_bgr)
                        ts_stream.write(
                            json.dumps(
                                {
                                    "frame": idx,
                                    "wall_time": wall_t,
                                    "monotonic_time": mono_t,
                                    "elapsed_s": mono_t - t0,
                                },
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
            finally:
                if proc is not None:
                    if proc.stdin is not None:
                        proc.stdin.close()
                    stderr_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                    if proc.stdout is not None:
                        proc.stdout.close()
                    if proc.stderr is not None:
                        proc.stderr.close()
                    rc = proc.wait(timeout=120)
                    if rc != 0:
                        raise RuntimeError(f"ffmpeg cameras.mp4 failed (rc={rc}): {stderr_txt.strip()}")
                if writer is not None:
                    writer.release()
            return {
                "frames": self.frame_count,
                "video": str(self.output_mp4),
                "timestamps": str(self.timestamps_path),
                "fps": self.fps,
                "codec": "h264" if ffmpeg_bin else "mp4v",
                "error": self.error,
            }
        except Exception as exc:
            self.error = str(exc)
            return {"frames": self.frame_count, "video": None, "error": self.error}
        finally:
            self._frames.clear()


def sdk_observation(
    robot: Any, observation: Dict[str, Any], space: str, state_type: str
) -> Dict[str, Any]:
    """Attach SDK state according to state_type ('current' or 'desired')."""
    observation["capture"]["measured_state"] = list(observation["state"])
    if space == "joint25":
        if state_type == "desired":
            observation["state"] = np.concatenate(
                robot.get_desired_joints_position(list(PART_NAMES))
            ).tolist()
    elif state_type == "desired":
        poses = robot.get_desired_wbc_pose(list(POSE_NAMES))
        grippers = robot.get_desired_joints_position(
            ["astribot_gripper_left", "astribot_gripper_right"]
        )
        observation["state"] = np.r_[
            pose_to_so3(poses[0]),
            pose_to_so3(poses[1]),
            grippers[0],
            pose_to_so3(poses[2]),
            grippers[1],
        ].tolist()
    else:
        poses = [
            robot.get_desired_cartesian_pose(["astribot_torso"])[0]
        ] + robot.get_current_cartesian_pose(list(POSE_NAMES[1:]))
        grippers = robot.get_current_joints_position(
            ["astribot_gripper_left", "astribot_gripper_right"]
        )
        observation["state"] = np.r_[
            pose_to_so3(poses[0]),
            pose_to_so3(poses[1]),
            grippers[0],
            pose_to_so3(poses[2]),
            grippers[1],
        ].tolist()

    if not np.isfinite(observation["state"]).all():
        raise ValueError("SDK observation contains non-finite values")
    observation["capture"]["state_type"] = state_type
    observation["capture"]["sdk_state_wall_time"] = time.time()
    observation["capture"]["sdk_state_monotonic_time"] = time.monotonic()
    return observation


def check_cartesian_solver(robot: Any, state: np.ndarray) -> None:
    poses = [so3_to_pose(np.asarray(state)[i : i + 9]).tolist() for i in POSE_STARTS]
    valid, joints = robot.get_inverse_kinematics(list(POSE_NAMES), poses)
    if not valid or joints is None:
        raise RuntimeError(
            "SDK WBC cannot solve the initial hold pose. Check SDK/robot model, "
            "joint limits and initial pose; no policy actions were sent."
        )


def interpolate(start: np.ndarray, end: np.ndarray, fraction: float, space: str) -> np.ndarray:
    result = start + (end - start) * fraction
    if space == "cartesian29":
        for i in POSE_STARTS:
            rotations = Rotation.from_matrix(
                np.stack(
                    [rotation_matrix(start[i + 3 : i + 9]), rotation_matrix(end[i + 3 : i + 9])]
                )
            )
            result[i + 3 : i + 9] = Slerp([0, 1], rotations)(fraction).as_matrix()[:2].reshape(6)
    return result


def make_plan(
    start: np.ndarray,
    actions: np.ndarray,
    space: str,
    fps: float,
    speed: float,
    *,
    arm_rate: float = 0.8,
    chassis_rate: float = 0.1,
    cartesian_rate: float = 0.25,
    gripper_rate: float = 200.0,
    max_joint_jump: float = 1.2,
    max_step_jump: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate an action prefix and compute rate-bounded cumulative waypoint times.

    Compared with legacy robot_rollout.py:
    - gripper_rate defaults to 200 SDK units/s (instead of 40) so gripper
      closure does not stretch dual-arm interpolation by several seconds.
    - Continuity is checked via first-step/step-to-step jump (<= 0.35 rad)
      plus cumulative prefix span (<= 1.2 rad across up to 32 steps), instead
      of applying a tight 0.50 rad cap to an entire 25-step carry arc.
    """
    start = np.asarray(start, dtype=float)
    actions = np.asarray(actions, dtype=float)
    dim = 29 if space == "cartesian29" else 25
    if (
        actions.ndim != 2
        or actions.shape[1] != dim
        or not len(actions)
        or not np.isfinite(actions).all()
    ):
        raise ValueError("Invalid action prefix")
    if any(
        not math.isfinite(v) or v <= 0
        for v in (fps, speed, arm_rate, chassis_rate, cartesian_rate, gripper_rate)
    ):
        raise ValueError("Plan timing/rate limits must be positive and finite")

    grippers = CARTESIAN29_GRIPPERS if space == "cartesian29" else JOINT25_GRIPPERS
    actions = actions.copy()
    actions[:, list(grippers)] = np.clip(actions[:, list(grippers)], 0.0, 100.0)

    if space == "cartesian29":
        for i in POSE_STARTS:
            distance = np.linalg.norm(actions[:, i : i + 3] - start[i : i + 3], axis=-1)
            angle = Rotation.from_matrix(
                rotation_matrix(actions[:, i + 3 : i + 9])
                @ rotation_matrix(start[i + 3 : i + 9]).T
            ).magnitude()
            if distance.max() > 0.15 or angle.max() > 0.8:
                raise ValueError(
                    f"Pose block {i} jumps {distance.max():.3f}m/{angle.max():.3f}rad; "
                    "align initial pose/checkpoint before execution"
                )
    else:
        mask = np.ones(25, dtype=bool)
        mask[list(grippers)] = False
        first_jump = float(np.max(np.abs(actions[0, mask] - start[mask])))
        if first_jump > max_step_jump:
            raise ValueError(
                f"First joint step jumps {first_jump:.3f} native units from current "
                f"command (limit {max_step_jump:.2f}); check initial pose/checkpoint"
            )
        if len(actions) > 1:
            step_jump = float(np.max(np.abs(np.diff(actions[:, mask], axis=0))))
            if step_jump > max_step_jump:
                raise ValueError(
                    f"Adjacent joint step jumps {step_jump:.3f} native units "
                    f"(limit {max_step_jump:.2f}); refusing discontinuous chunk"
                )
        max_span = float(np.max(np.abs(actions[:, mask] - start[mask])))
        if max_span > max_joint_jump:
            raise ValueError(
                f"Joint prefix span exceeds {max_joint_jump:.2f} native units from current "
                f"command (got {max_span:.3f}); check initial pose"
            )

    durations: List[float] = []
    previous = start.copy()
    base_step_s = 1.0 / (fps * speed)
    for action in actions:
        duration = base_step_s
        if space == "cartesian29":
            for i in POSE_STARTS:
                duration = max(
                    duration,
                    float(np.linalg.norm(action[i : i + 3] - previous[i : i + 3]))
                    / (cartesian_rate * speed),
                )
                delta = (
                    rotation_matrix(action[i + 3 : i + 9])
                    @ rotation_matrix(previous[i + 3 : i + 9]).T
                )
                duration = max(duration, float(Rotation.from_matrix(delta).magnitude()) / (0.6 * speed))
        else:
            limits = np.full(25, arm_rate * speed, dtype=float)
            limits[:2] = chassis_rate * speed
            limits[list(grippers)] = gripper_rate * speed
            duration = max(duration, float(np.max(np.abs(action - previous) / limits)))
        duration = max(
            duration,
            float(np.max(np.abs(action[list(grippers)] - previous[list(grippers)])))
            / (gripper_rate * speed),
        )
        durations.append(duration)
        previous = action
    return actions, np.cumsum(durations)


def tracking_errors(target: np.ndarray, measured: np.ndarray, space: str) -> Dict[str, float]:
    target = np.asarray(target, dtype=float)
    measured = np.asarray(measured, dtype=float)
    if measured.shape != target.shape or not np.isfinite(measured).all():
        raise ValueError("Invalid measured feedback")
    errors: Dict[str, float] = {}
    if space == "cartesian29":
        for name, i in zip(("torso", "left_arm", "right_arm"), POSE_STARTS):
            errors[name + "_m"] = float(np.linalg.norm(target[i : i + 3] - measured[i : i + 3]))
            errors[name + "_rad"] = float(
                Rotation.from_matrix(
                    rotation_matrix(target[i + 3 : i + 9])
                    @ rotation_matrix(measured[i + 3 : i + 9]).T
                ).magnitude()
            )
        for name, i in (("left_gripper", 18), ("right_gripper", 28)):
            errors[name] = float(abs(target[i] - measured[i]))
    else:
        delta = np.abs(target - measured)
        errors["chassis_m"] = float(np.max(delta[:2]))
        errors["joints_rad"] = float(np.max(np.delete(delta, [0, 1, 14, 22])))
        errors["left_gripper"] = float(delta[14])
        errors["right_gripper"] = float(delta[22])
    return errors


def check_tracking(
    errors: Dict[str, float], final: bool = False, final_pos_tol: Optional[float] = None
) -> None:
    pos_tol = (final_pos_tol if final_pos_tol is not None else 0.008) if final else 0.04
    limits = {"_m": pos_tol, "_rad": 0.12 if final else 0.3}
    failed = {
        name: value
        for name, value in errors.items()
        if any(name.endswith(suffix) and value > limit for suffix, limit in limits.items())
    }
    if failed:
        raise RuntimeError(f"Robot did not track commands: {failed}. Execution stopped.")


class Controller:
    """250 Hz command thread with in-thread monotonic deadline & takeover guard."""

    def __init__(
        self,
        robot: Any,
        space: str,
        state: np.ndarray,
        joint_state: np.ndarray,
        hz: float,
        *,
        streams: Optional[Any] = None,
        recorder: Optional[JsonlRecorder] = None,
        measured_recorder: Optional[JsonlRecorder] = None,
        event_recorder: Optional[JsonlRecorder] = None,
        episode_deadline: Optional[float] = None,
        stop_check: Optional[Callable[[], bool]] = None,
        arm_rate: float = 0.8,
        chassis_rate: float = 0.1,
        cartesian_rate: float = 0.25,
        gripper_rate: float = 200.0,
        measured_log_hz: float = 30.0,
        lock_chassis: bool = True,
        lock_torso: bool = True,
        lock_head: bool = True,
        lock_right_arm: bool = False,
        torso_max_pitch: Optional[float] = 0.28,
        torso_max_yaw: Optional[float] = 0.55,
        limit_tolerance: float = 0.15,
    ):
        self.robot = robot
        self.space = space
        self.hz = float(hz)
        self.streams = streams
        self.recorder = recorder
        self.measured_recorder = measured_recorder
        self.event_recorder = event_recorder
        self.episode_deadline = episode_deadline
        self.stop_check = stop_check
        self.arm_rate = float(arm_rate)
        self.chassis_rate = float(chassis_rate)
        self.cartesian_rate = float(cartesian_rate)
        self.gripper_rate = float(gripper_rate)
        self.lock_chassis = bool(lock_chassis)
        self.lock_torso = bool(lock_torso)
        self.lock_head = bool(lock_head)
        self.lock_right_arm = bool(lock_right_arm)
        self.torso_max_pitch = None if torso_max_pitch is None else max(0.0, float(torso_max_pitch))
        self.torso_max_yaw = None if torso_max_yaw is None else max(0.0, float(torso_max_yaw))
        self.limit_tolerance = float(limit_tolerance)
        self._measured_stride = max(1, int(round(self.hz / max(measured_log_hz, 1.0))))
        self._track_stride = max(1, int(round(self.hz / 20.0)))

        grippers = CARTESIAN29_GRIPPERS if space == "cartesian29" else JOINT25_GRIPPERS
        self.command = np.asarray(state, dtype=float).copy()
        self.command[list(grippers)] = np.clip(self.command[list(grippers)], 0.0, 100.0)
        self.held_state = self.command.copy()
        self.held_joints = np.asarray(joint_state, dtype=float).copy()
        self._lock_slices: List[slice] = []
        if self.space == "joint25":
            if self.lock_chassis:
                self._lock_slices.append(slice(0, 3))
            if self.lock_torso:
                self._lock_slices.append(slice(3, 7))
            if self.lock_right_arm:
                self._lock_slices.append(slice(15, 23))
            if self.lock_head:
                self._lock_slices.append(slice(23, 25))
        elif self.space == "cartesian29":
            if self.lock_torso:
                self._lock_slices.append(slice(0, 9))
            if self.lock_right_arm:
                self._lock_slices.append(slice(19, 29))

        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.plan: Optional[Tuple[np.ndarray, np.ndarray, float, np.ndarray]] = None
        self.error: Optional[Exception] = None
        self.deadline_reached = False
        self.stop_requested = False
        self.takeover_detected = False
        self.deadline_hit_monotonic: Optional[float] = None
        self.last_command_monotonic: Optional[float] = None
        self.stop_robot_called_monotonic: Optional[float] = None
        self.sent = 0
        self.chunk: Optional[int] = None
        self.tracking_bad_since: Optional[float] = None
        self.names = list(PART_NAMES)
        lower, upper = robot.get_joints_position_limit(self.names)
        self.lower = np.concatenate(lower)
        self.upper = np.concatenate(upper)
        self._stop_robot_lock = threading.Lock()
        self._stop_robot_done = False

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _emit_event(self, kind: str, **details: Any) -> None:
        if self.event_recorder is not None:
            try:
                self.event_recorder.write(
                    {
                        "wall_time": time.time(),
                        "monotonic_time": time.monotonic(),
                        "event": kind,
                        **details,
                    }
                )
            except Exception:
                pass

    def _safe_stop_robot(self) -> None:
        with self._stop_robot_lock:
            if self._stop_robot_done:
                return
            self._stop_robot_done = True
            try:
                if self.robot.get_control_rights_status():
                    self.robot.stop_robot()
                    self.stop_robot_called_monotonic = time.monotonic()
                    self._emit_event("stop_robot_called")
            except Exception as exc:
                self._emit_event("stop_robot_error", error=str(exc))

    def _send(self, target: np.ndarray, chunk: Optional[int]) -> None:
        if self.streams is not None:
            measured_q, ages = self.streams.latest_joint_state_and_ages()
            stale = [name for name, age in ages.items() if age > 1.0]
            if stale:
                raise RuntimeError(f"Joint feedback stopped: {stale}")
        else:
            measured_q = None

        if not self.robot.get_control_rights_status():
            self.takeover_detected = True
            self._emit_event("control_rights_lost", chunk=chunk)
            raise ControlRightsLostError("Robot control rights lost (possible takeover)")

        if self.space == "joint25":
            over_low = self.lower - target
            over_high = target - self.upper
            max_over = float(max(over_low.max(), over_high.max()))
            if max_over > self.limit_tolerance:
                idx = int(np.argmax(np.maximum(over_low, over_high)))
                raise ValueError(
                    f"Target joint[{idx}]={target[idx]:.3f} exceeds SDK limits "
                    f"[{self.lower[idx]:.3f}, {self.upper[idx]:.3f}] by {max_over:.3f}"
                )
            target = np.clip(target, self.lower, self.upper)
            self.robot.set_joints_position(
                self.names,
                unpack_joints(target),
                control_way="direct",
                use_wbc=False,
                add_default_torso=False,
            )
        else:
            commands = [
                so3_to_pose(target[:9]).tolist(),
                so3_to_pose(target[9:18]).tolist(),
                [float(target[18])],
                so3_to_pose(target[19:28]).tolist(),
                [float(target[28])],
                self.held_joints[23:25].tolist(),
                self.held_joints[:3].tolist(),
            ]
            self.robot.set_different_type_command(
                [
                    "astribot_torso",
                    "astribot_arm_left",
                    "astribot_gripper_left",
                    "astribot_arm_right",
                    "astribot_gripper_right",
                    "astribot_head",
                    "astribot_chassis",
                ],
                ["cartesian", "cartesian", "joints", "cartesian", "joints", "joints", "joints"],
                commands,
                control_way="direct",
                use_wbc=True,
            )

        now_mono = time.monotonic()
        self.last_command_monotonic = now_mono
        if self.recorder is not None:
            self.recorder.record(target, chunk)
        self.sent += 1

        if self.measured_recorder is not None and self.sent % self._measured_stride == 0:
            if measured_q is None:
                measured_q = np.concatenate(self.robot.get_current_joints_position(self.names))
            self.measured_recorder.write(
                {
                    "wall_time": time.time(),
                    "monotonic_time": now_mono,
                    "chunk": chunk,
                    "state": measured_q.tolist(),
                }
            )

        if self.sent % self._track_stride == 0:
            if self.space == "cartesian29":
                poses = self.robot.get_current_cartesian_pose(list(POSE_NAMES))
                joints = (
                    measured_q
                    if measured_q is not None
                    else np.concatenate(self.robot.get_current_joints_position(self.names))
                )
                measured = np.r_[
                    pose_to_so3(poses[0]),
                    pose_to_so3(poses[1]),
                    joints[14],
                    pose_to_so3(poses[2]),
                    joints[22],
                ]
            else:
                measured = (
                    measured_q
                    if measured_q is not None
                    else np.concatenate(self.robot.get_current_joints_position(self.names))
                )
            try:
                check_tracking(tracking_errors(target, measured, self.space))
                self.tracking_bad_since = None
            except RuntimeError:
                if self.tracking_bad_since is None:
                    self.tracking_bad_since = now_mono
                elif now_mono - self.tracking_bad_since > 0.5:
                    raise

    def _run(self) -> None:
        period = 1.0 / self.hz
        next_tick = time.monotonic()
        try:
            while not self.stop.is_set():
                now = time.monotonic()
                if self.stop_check is not None and self.stop_check():
                    with self.condition:
                        self.stop_requested = True
                        self.stop.set()
                        self.condition.notify_all()
                    self._emit_event("stop_requested_in_control_thread", chunk=self.chunk)
                    self._safe_stop_robot()
                    return
                if self.episode_deadline is not None and now >= self.episode_deadline:
                    with self.condition:
                        self.deadline_reached = True
                        self.deadline_hit_monotonic = now
                        self.stop.set()
                        self.condition.notify_all()
                    self._emit_event(
                        "deadline_reached_in_control_thread",
                        chunk=self.chunk,
                        sent_commands=self.sent,
                    )
                    self._safe_stop_robot()
                    return

                with self.condition:
                    if self.plan is not None:
                        points, ends, began, origin = self.plan
                        elapsed = now - began
                        index = int(np.searchsorted(ends, elapsed, side="right"))
                        if index >= len(points):
                            self.command = points[-1].copy()
                            self.plan = None
                            self.condition.notify_all()
                        else:
                            begin = 0.0 if index == 0 else float(ends[index - 1])
                            span = max(float(ends[index]) - begin, 1e-9)
                            fraction = min(1.0, max(0.0, (elapsed - begin) / span))
                            # Smoothstep easing on the very first and last segment of each chunk
                            # eliminates abrupt acceleration spikes at chunk boundaries.
                            if index == 0 or index == len(points) - 1:
                                fraction = fraction * fraction * (3.0 - 2.0 * fraction)
                            prev_point = origin if index == 0 else points[index - 1]
                            self.command = interpolate(
                                prev_point, points[index], fraction, self.space
                            )
                    command = self.command.copy()
                    chunk = self.chunk

                self._send(command, chunk)
                next_tick = max(next_tick + period, time.monotonic())
                wait_s = max(0.0, next_tick - time.monotonic())
                if self.episode_deadline is not None:
                    wait_s = min(wait_s, max(0.0, self.episode_deadline - time.monotonic()))
                self.stop.wait(wait_s)
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.stop.set()
                self.condition.notify_all()
            self._emit_event("control_thread_error", error=str(exc), chunk=self.chunk)
            self._safe_stop_robot()

    def check_active(self) -> None:
        if self.stop_requested or (self.stop_check is not None and self.stop_check()):
            self.stop_requested = True
            raise StopRequested()
        if self.deadline_reached or (
            self.episode_deadline is not None and time.monotonic() >= self.episode_deadline
        ):
            self.deadline_reached = True
            raise DeadlineReached()
        if self.error is not None:
            raise self.error

    def _apply_joint_locks(self, arr: np.ndarray) -> np.ndarray:
        out = np.asarray(arr, dtype=float).copy()
        ref = self.held_joints if self.space == "joint25" else self.held_state
        for sl in self._lock_slices:
            out[..., sl] = ref[sl]
        if self.space == "joint25" and not self.lock_torso:
            if self.torso_max_pitch is not None:
                lo = self.held_joints[3:6] - self.torso_max_pitch
                hi = self.held_joints[3:6] + self.torso_max_pitch
                out[..., 3:6] = np.clip(out[..., 3:6], lo, hi)
            if self.torso_max_yaw is not None:
                lo_y = self.held_joints[6] - self.torso_max_yaw
                hi_y = self.held_joints[6] + self.torso_max_yaw
                out[..., 6] = np.clip(out[..., 6], lo_y, hi_y)
        return out

    def execute(
        self,
        actions: np.ndarray,
        fps: float,
        speed: float,
        started: Optional[threading.Event] = None,
        chunk: Optional[int] = None,
    ) -> float:
        with self.condition:
            self.check_active()
            origin = self.command.copy()
            locked_actions = self._apply_joint_locks(actions)
            points, ends = make_plan(
                origin,
                locked_actions,
                self.space,
                fps,
                speed,
                arm_rate=self.arm_rate,
                chassis_rate=self.chassis_rate,
                cartesian_rate=self.cartesian_rate,
                gripper_rate=self.gripper_rate,
            )
            if self.space == "joint25":
                over_low = self.lower - points
                over_high = points - self.upper
                max_over = float(max(over_low.max(), over_high.max()))
                if max_over > self.limit_tolerance:
                    flat_idx = int(np.argmax(np.maximum(over_low, over_high)))
                    step_idx, joint_idx = divmod(flat_idx, points.shape[1])
                    raise ValueError(
                        f"Action prefix step {step_idx} joint[{joint_idx}]="
                        f"{points[step_idx, joint_idx]:.3f} exceeds SDK limits "
                        f"[{self.lower[joint_idx]:.3f}, {self.upper[joint_idx]:.3f}] "
                        f"by {max_over:.3f}"
                    )
                points = np.clip(points, self.lower, self.upper)
            self.chunk = chunk
            self.plan = (points, ends, time.monotonic(), origin)
            self.condition.notify_all()
            if started is not None:
                started.set()
            while self.plan is not None:
                self.check_active()
                self.condition.wait(0.02)
        return float(ends[-1])

    def close(self) -> None:
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=2.0)
        self._safe_stop_robot()


def request_json(opener: Any, url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 15.0) -> Dict[str, Any]:
    request = Request(
        url,
        data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def check_ros_control_owners(take_control: bool) -> None:
    if take_control:
        return
    import rosgraph

    services = rosgraph.Master("/pi05_s1_control_check").getSystemState()[2]
    owners = [node for name, nodes in services if name == "/astribot/control_rights" for node in nodes]
    if owners:
        raise RuntimeError(
            f"已有 SDK 进程持有控制权 {owners}。请先停止对方，或显式传 --take-control。"
        )


def reset_to_start_pose(
    start_pose_path: Path,
    run_dir: Path,
    *,
    execute: bool,
    streams: Any,
    robot: Optional[Any] = None,
    capture_timeout: float = 10.0,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Validate or execute reset to a 25D joint start pose (chassis held in place)."""
    pose_info = load_start_pose_joint25(start_pose_path)
    target = np.asarray(pose_info["joint25"], dtype=float)
    (run_dir / "start_pose.json").write_text(
        json.dumps(pose_info, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    before_obs = streams.capture(
        timeout=capture_timeout, include_images=False, stop_check=stop_check
    )
    before = np.asarray(
        before_obs.get("capture", {}).get("joint_state", before_obs["state"]),
        dtype=float,
    )
    target[:3] = before[:3]
    diff = np.abs(target - before)
    angles = np.r_[diff[3:14], diff[15:22], diff[23:25]]
    duration = max(4.0, float(angles.max()) / 0.3, float(diff[list(JOINT25_GRIPPERS)].max()) / 80.0)
    report: Dict[str, Any] = {
        "status": "validated",
        "source": pose_info["source"],
        "measured_before": before.tolist(),
        "target": target.tolist(),
        "difference": {
            "torso_rad": float(diff[3:7].max()),
            "left_arm_rad": float(diff[7:14].max()),
            "right_arm_rad": float(diff[15:22].max()),
            "head_rad": float(diff[23:25].max()),
            "gripper_sdk_units": float(diff[list(JOINT25_GRIPPERS)].max()),
        },
        "planned_duration_s": duration,
    }

    if execute:
        if robot is None:
            raise RuntimeError("execute=True requires an initialized SDK robot instance")
        if not robot.get_control_rights_status():
            raise RuntimeError("起始位复位前未持有 SDK 控制权。")
        names = list(PART_NAMES[1:])
        lower, upper = map(np.concatenate, robot.get_joints_position_limit(names))
        if np.any(target[3:] < lower) or np.any(target[3:] > upper):
            raise ValueError("起始位超出 SDK 关节限位。")
        print(
            f"移动到起始位（底盘保持原位），计划 {duration:.2f} 秒，"
            f"最大关节差 {float(angles.max()):.3f} rad。",
            flush=True,
        )
        started = time.monotonic()
        robot.move_joints_position(
            names,
            unpack_joints(target)[1:],
            duration=duration,
            use_wbc=False,
            add_default_torso=False,
        )
        settle_until = started + duration + 0.4
        while time.monotonic() < settle_until:
            if stop_check is not None and stop_check():
                raise StopRequested()
            time.sleep(0.05)
        after_obs = streams.capture(
            timeout=capture_timeout, include_images=False, stop_check=stop_check
        )
        measured = after_obs.get("capture", {}).get("joint_state", after_obs["state"])
        errors = tracking_errors(target, np.asarray(measured, dtype=float), "joint25")
        check_tracking(errors, final=True)
        if not robot.get_control_rights_status():
            raise ControlRightsLostError("复位期间丢失 SDK 控制权。")
        report.update(status="arrived", measured_after=measured, tracking_errors=errors)

    (run_dir / "pose_check.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["difference"], ensure_ascii=False), flush=True)
    return report


def _prefetch_rtc(
    controller: Controller,
    streams: Any,
    space: str,
    state_type: str,
    *,
    url: str,
    prompt: str,
    seed: int,
    rtc_lead: int,
    rtc_lead_s: float,
    rtc_guidance: float,
    capture_timeout: float,
    cam_delay: float,
    opener: Any,
    started: threading.Event,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], int]:
    """Capture and infer near the time-bounded tail of the active chunk."""
    while not started.wait(0.02):
        controller.check_active()
        if controller.stop.is_set():
            raise controller.error or RuntimeError("Controller stopped before RTC prefetch")

    with controller.condition:
        controller.check_active()
        if controller.plan is not None:
            points, ends, began, _ = controller.plan
            step_trigger = (
                0.0 if len(points) <= rtc_lead else float(ends[len(points) - rtc_lead - 1])
            )
            # Never trigger earlier than rtc_lead_s before plan end; prevents
            # stale observations when rate-limiting stretches the chunk tail.
            time_trigger = max(0.0, float(ends[-1]) - rtc_lead_s)
            trigger = max(step_trigger, time_trigger)
            while controller.plan is not None and not controller.stop.is_set():
                controller.check_active()
                delay = began + trigger - time.monotonic()
                if delay <= 0.0:
                    break
                controller.condition.wait(min(0.02, delay))
        controller.check_active()

    observation = streams.capture(
        timeout=capture_timeout,
        include_images=True,
        cam_delay=cam_delay,
        stop_check=controller.stop_check,
    )
    observation = sdk_observation(controller.robot, observation, space, state_type)
    with controller.condition:
        controller.check_active()
        if controller.plan is None:
            prefix = np.empty((0, 25), dtype=float)
        else:
            points, ends, began, _ = controller.plan
            index = int(np.searchsorted(ends, time.monotonic() - began, side="right"))
            prefix = points[index:].copy()

    payload: Dict[str, Any] = {k: observation[k] for k in ("images", "state")}
    payload.update(prompt=prompt, seed=seed)
    if len(prefix):
        payload["rtc"] = {"prefix": prefix.tolist(), "max_guidance": rtc_guidance}
    result = request_json(opener, url.rstrip("/") + "/infer", payload)
    return observation, payload, result, len(prefix)


def run_robot_session(
    *,
    run_dir: Path,
    url: str,
    prompt: str,
    execute: bool,
    init_pose: Optional[Path] = None,
    seed: int = 11,
    max_chunks: int = 32,
    execute_steps: int = 25,
    fps: float = 30.0,
    speed: float = 0.6,
    control_hz: float = 250.0,
    arm_rate: float = 0.8,
    chassis_rate: float = 0.1,
    cartesian_rate: float = 0.25,
    gripper_rate: float = 200.0,
    settle_s: float = 0.15,
    cam_delay: float = 0.0,
    state_type: Optional[str] = None,
    capture_timeout: float = 10.0,
    take_control: bool = False,
    rtc: bool = False,
    rtc_lead: int = 5,
    rtc_lead_s: float = 0.55,
    rtc_guidance: float = 5.0,
    rtc_max_age: float = 1.5,
    deadline_seconds: Optional[float] = 30.0,
    record_video: bool = True,
    video_fps: float = 15.0,
    lock_chassis: bool = True,
    lock_torso: bool = True,
    lock_head: bool = True,
    lock_right_arm: bool = False,
    torso_max_pitch: Optional[float] = 0.28,
    torso_max_yaw: Optional[float] = 0.55,
    return_to_init: bool = False,
    dataset_dir: Optional[Path] = None,
    dataset_fps: float = 30.0,
    extra_infer_payload: Optional[Dict[str, Any]] = None,
    send_only_head_image: bool = False,
    infer_image_max_width: Optional[int] = None,
    reset_on_first_chunk: bool = False,
    sync_max_age: float = 3.0,
    stop_file: Optional[Path] = None,
    streams_factory: Optional[Callable[[str], Any]] = None,
    robot_factory: Optional[Callable[[float, bool], Any]] = None,
) -> Dict[str, Any]:
    """Run one complete reset + observe/infer/execute rollout inside a single process."""
    run_dir = Path(run_dir)
    log_dir = run_dir / "rollout"
    log_dir.mkdir(parents=True, exist_ok=False)

    interrupted = False

    def _on_signal(_signum: int, _frame: Any) -> None:
        nonlocal interrupted
        interrupted = True

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    def stop_pending() -> bool:
        return interrupted or (stop_file is not None and stop_file.exists())

    opener = build_opener(ProxyHandler({}))
    health = request_json(opener, url.rstrip("/") + "/health")
    spaces = {"absolute_joint25": "joint25", "absolute_cartesian29": "cartesian29"}
    if health.get("action_space") not in spaces:
        raise ValueError("Server lacks a supported action-space contract")
    space = spaces[health["action_space"]]
    if rtc and (space != "joint25" or health.get("rtc") != "joint25_guidance_v1"):
        raise ValueError("RTC requires a joint25 checkpoint and a server with joint25_guidance_v1")
    effective_state_type = state_type or ("desired" if space == "cartesian29" else "current")
    dimension = int(health["state_dim"])
    if dimension != (29 if space == "cartesian29" else 25):
        raise ValueError("Inconsistent server state contract")

    params_record = {
        "url": url,
        "prompt": prompt,
        "seed": seed,
        "max_chunks": max_chunks,
        "execute_steps": execute_steps,
        "fps": fps,
        "speed": speed,
        "control_hz": control_hz,
        "arm_rate": arm_rate,
        "chassis_rate": chassis_rate,
        "cartesian_rate": cartesian_rate,
        "gripper_rate": gripper_rate,
        "settle_s": settle_s,
        "cam_delay": cam_delay,
        "state_type": effective_state_type,
        "capture_timeout": capture_timeout,
        "take_control": take_control,
        "dry_run": not execute,
        "rtc": rtc,
        "rtc_lead": rtc_lead,
        "rtc_lead_s": rtc_lead_s,
        "rtc_guidance": rtc_guidance,
        "rtc_max_age": rtc_max_age,
        "deadline_seconds": deadline_seconds,
        "init_pose": str(init_pose) if init_pose is not None else None,
        "record_video": record_video,
        "lock_chassis": lock_chassis,
        "lock_torso": lock_torso,
        "lock_head": lock_head,
        "lock_right_arm": lock_right_arm,
        "torso_max_pitch": torso_max_pitch,
        "torso_max_yaw": torso_max_yaw,
        "return_to_init": return_to_init,
        "dataset_dir": str(dataset_dir) if dataset_dir is not None else None,
        "dataset_fps": dataset_fps,
        "send_only_head_image": send_only_head_image,
        "extra_infer_payload": extra_infer_payload,
    }
    (log_dir / "run.json").write_text(
        json.dumps(
            {
                "prompt": prompt,
                "seed": seed,
                "server": health,
                "parameters": params_record,
                "command_record": "sdk_commands.jsonl",
                "measured_record": "measured_states.jsonl",
                "events_record": "events.jsonl",
                "action_space": space,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Action record: {log_dir.resolve()}", flush=True)

    robot = None
    streams = None
    controller = None
    cmd_recorder = None
    measured_recorder = None
    event_recorder = JsonlRecorder(log_dir / "events.jsonl")
    video_recorder = None
    dataset_recorder = None
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1) if rtc else None
    pending = None

    termination_reason = "error"
    chunks_completed = 0
    episode_start_monotonic: Optional[float] = None
    episode_deadline: Optional[float] = None
    pose_report: Optional[Dict[str, Any]] = None
    video_info: Dict[str, Any] = {"frames": 0, "video": None}
    dataset_episode: Optional[Dict[str, Any]] = None
    dataset_error: Optional[str] = None
    init_head_saved: Optional[str] = None
    final_head_saved: Optional[str] = None
    final_triptych_saved: Optional[str] = None
    final_feedback: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None

    try:
        event_recorder.write(
            {
                "wall_time": time.time(),
                "monotonic_time": time.monotonic(),
                "event": "session_start",
                "execute": execute,
                "space": space,
            }
        )

        if execute:
            if robot_factory is not None:
                robot = robot_factory(control_hz, take_control)
            else:
                check_ros_control_owners(take_control)
                from core.astribot_api.astribot_client import Astribot

                robot = Astribot(freq=control_hz, high_control_rights=take_control)
            if not robot.get_control_rights_status():
                raise RuntimeError("SDK 未获取机器人控制权。")

        if streams_factory is not None:
            streams = streams_factory(space)
        else:
            streams = RosStreams(state_space=space)
        streams.wait_ready(timeout=capture_timeout, stop_check=stop_pending)

        if init_pose is not None:
            pose_report = reset_to_start_pose(
                init_pose,
                run_dir,
                execute=execute,
                streams=streams,
                robot=robot,
                capture_timeout=capture_timeout,
                stop_check=stop_pending,
            )
            event_recorder.write(
                {
                    "wall_time": time.time(),
                    "monotonic_time": time.monotonic(),
                    "event": "reset_done",
                    "status": pose_report["status"],
                }
            )
        else:
            current_q = streams.capture(
                timeout=capture_timeout, include_images=False, stop_check=stop_pending
            )["state"]
            pose_report = {
                "status": "skipped",
                "source": "current",
                "measured_before": current_q,
                "difference": {
                    "torso_rad": 0.0,
                    "left_arm_rad": 0.0,
                    "right_arm_rad": 0.0,
                    "head_rad": 0.0,
                    "gripper_sdk_units": 0.0,
                },
            }
            (run_dir / "pose_check.json").write_text(
                json.dumps(pose_report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

        if stop_pending():
            raise StopRequested()

        # Save initial head snapshot right after reset (before rollout starts).
        try:
            init_raw = streams.raw_camera_frames()
            if init_raw is not None and "cam_high" in init_raw[2]:
                init_p = run_dir / "init_head.jpg"
                init_p.write_bytes(init_raw[2]["cam_high"])
                init_head_saved = str(init_p)
        except Exception:
            pass

        if record_video:
            video_recorder = TriCameraVideoRecorder(
                streams,
                run_dir / "cameras.mp4",
                run_dir / "camera_frames.jsonl",
                fps=video_fps,
            )
            video_recorder.start()

        # Start the whole-episode monotonic clock AFTER reset completes.
        episode_start_monotonic = time.monotonic()
        episode_deadline = (
            None
            if deadline_seconds is None or deadline_seconds <= 0
            else episode_start_monotonic + float(deadline_seconds)
        )
        event_recorder.write(
            {
                "wall_time": time.time(),
                "monotonic_time": episode_start_monotonic,
                "event": "rollout_start",
                "deadline_seconds": deadline_seconds,
                "deadline_monotonic": episode_deadline,
            }
        )

        if execute:
            held_joints = np.concatenate(robot.get_desired_joints_position(list(PART_NAMES)))
            held_state = held_joints
            if space == "cartesian29":
                poses = robot.get_desired_wbc_pose(list(POSE_NAMES))
                held_state = np.r_[
                    pose_to_so3(poses[0]),
                    pose_to_so3(poses[1]),
                    held_joints[14],
                    pose_to_so3(poses[2]),
                    held_joints[22],
                ]
                check_cartesian_solver(robot, held_state)
                held_joints = np.concatenate(robot.get_desired_joints_position(list(PART_NAMES)))
            cmd_recorder = JsonlRecorder(log_dir / "sdk_commands.jsonl")
            measured_recorder = JsonlRecorder(log_dir / "measured_states.jsonl")
            controller = Controller(
                robot,
                space,
                held_state,
                held_joints,
                control_hz,
                streams=streams,
                recorder=cmd_recorder,
                measured_recorder=measured_recorder,
                event_recorder=event_recorder,
                episode_deadline=episode_deadline,
                stop_check=stop_pending,
                arm_rate=arm_rate,
                chassis_rate=chassis_rate,
                cartesian_rate=cartesian_rate,
                gripper_rate=gripper_rate,
                lock_chassis=lock_chassis,
                lock_torso=lock_torso,
                lock_head=lock_head,
                lock_right_arm=lock_right_arm,
                torso_max_pitch=torso_max_pitch,
                torso_max_yaw=torso_max_yaw,
            )

        if dataset_dir is not None:
            from rollout_dataset import RolloutDatasetCapture

            if space == "joint25":
                def _get_j_cmd():
                    return controller.command if controller is not None else None
                _get_c_state = None
                _get_c_cmd = None
            else:
                def _get_j_cmd():
                    if robot is not None:
                        try:
                            return np.concatenate(robot.get_desired_joints_position(list(PART_NAMES)))
                        except Exception:
                            return None
                    return None
                _get_c_state = streams.latest_cartesian_state
                def _get_c_cmd():
                    return controller.command if controller is not None else None

            dataset_recorder = RolloutDatasetCapture(
                streams,
                _get_j_cmd,
                fps=dataset_fps,
                default_control_mode=0,
                get_cartesian_state_fn=_get_c_state,
                get_cartesian_command_fn=_get_c_cmd,
            )
            dataset_recorder.capture_once()
            dataset_recorder.start()

        torso_desc = (
            "locked"
            if lock_torso
            else (
                f"clamp(p={torso_max_pitch},y={torso_max_yaw})"
                if (torso_max_pitch is not None or torso_max_yaw is not None)
                else "free"
            )
        )
        print(
            f"Rollout: {space} mode={'EXECUTE' if execute else 'dry-run'} "
            f"chunks={max_chunks} steps={execute_steps} speed={speed} "
            f"rtc={'on' if rtc else 'off'} gripper_rate={gripper_rate:.0f} "
            f"locks=chassis:{int(lock_chassis)},torso:{torso_desc},head:{int(lock_head)} "
            f"deadline={deadline_seconds}s",
            flush=True,
        )

        for index in range(max_chunks):
            if stop_pending():
                raise StopRequested()
            if episode_deadline is not None and time.monotonic() >= episode_deadline:
                raise DeadlineReached()
            if controller is not None:
                controller.check_active()

            prefetched = pending is not None
            if pending is not None:
                observation, payload, result, skip = pending.result()
                pending = None
            else:
                skip = 0

            if not prefetched:
                observation = streams.capture(
                    timeout=capture_timeout,
                    include_images=True,
                    cam_delay=cam_delay,
                    stop_check=stop_pending,
                )
                if controller is not None:
                    observation = sdk_observation(robot, observation, space, effective_state_type)
                else:
                    observation["capture"]["state_type"] = "measured (read-only dry-run)"
                if controller is not None:
                    controller.check_active()
                infer_images = (
                    {"cam_high": observation["images"]["cam_high"]}
                    if send_only_head_image and "cam_high" in observation["images"]
                    else dict(observation["images"])
                )
                if infer_image_max_width is not None and infer_image_max_width > 0:
                    import cv2

                    resized_images: Dict[str, str] = {}
                    for k_img, b64_str in infer_images.items():
                        raw_bytes = base64.b64decode(b64_str)
                        mat = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if mat is not None and mat.shape[1] > infer_image_max_width:
                            sc = float(infer_image_max_width) / float(mat.shape[1])
                            mat = cv2.resize(
                                mat,
                                (int(infer_image_max_width), max(2, int(round(mat.shape[0] * sc)))),
                                interpolation=cv2.INTER_AREA,
                            )
                            ok_enc, enc_buf = cv2.imencode(
                                ".jpg", mat, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
                            )
                            if ok_enc:
                                resized_images[k_img] = base64.b64encode(enc_buf.tobytes()).decode("ascii")
                                continue
                        resized_images[k_img] = b64_str
                    infer_images = resized_images
                payload = {"images": infer_images, "state": observation["state"]}
                payload.update(prompt=prompt, seed=seed)
                if extra_infer_payload:
                    payload.update(extra_infer_payload)
                if reset_on_first_chunk:
                    payload["reset"] = index == 0
                result = request_json(opener, url.rstrip("/") + "/infer", payload)

            while True:
                if controller is not None:
                    controller.check_active()
                obs_age = time.time() - observation["capture"]["wall_time"]
                stale_limit = rtc_max_age if prefetched else float(sync_max_age)
                rtc_mismatch = False
                if prefetched and controller is not None and space == "joint25":
                    # Reject RTC prefetch if gripper or arm state drifted
                    # substantially after the prefetch snapshot was taken.
                    obs_st = np.asarray(observation["state"], dtype=float)
                    cur_cmd = controller.command
                    grip_drift = float(
                        np.max(np.abs(cur_cmd[list(JOINT25_GRIPPERS)] - obs_st[list(JOINT25_GRIPPERS)]))
                    )
                    if skip == 0 and grip_drift > 20.0:
                        rtc_mismatch = True

                if obs_age <= stale_limit and not rtc_mismatch:
                    break
                if not prefetched:
                    raise RuntimeError(
                        f"Observation is {obs_age:.2f}s old (> {stale_limit:.1f}s); refusing stale inference"
                    )
                reason = "rtc gripper/state drift" if rtc_mismatch else "stale RTC prefetch"
                print(
                    f"Chunk {index + 1}: discarding RTC prefetch ({reason}, age={obs_age:.2f}s); "
                    "recapturing fresh observation.",
                    flush=True,
                )
                (log_dir / f"observation_{index:04d}_discarded_rtc.json").write_text(
                    json.dumps(
                        {
                            "request": payload,
                            "capture": observation["capture"],
                            "age_s": obs_age,
                            "reason": reason,
                        },
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                observation = streams.capture(
                    timeout=capture_timeout,
                    include_images=True,
                    cam_delay=cam_delay,
                    stop_check=stop_pending,
                )
                observation = sdk_observation(robot, observation, space, effective_state_type)
                payload = {k: observation[k] for k in ("images", "state")}
                payload.update(prompt=prompt, seed=seed)
                result = request_json(opener, url.rstrip("/") + "/infer", payload)
                skip = 0
                prefetched = False

            record = {"request": payload, "capture": observation["capture"]}
            (run_dir / "observation.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            (log_dir / f"observation_{index:04d}.json").write_text(
                json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
            )

            if (
                result.get("action_space") != health["action_space"]
                or result.get("checkpoint") != health["checkpoint"]
            ):
                raise ValueError("Inference response checkpoint/action space changed")
            actions = np.asarray(result["actions"], dtype=float)
            if actions.shape != (32, dimension) or not np.isfinite(actions).all():
                raise ValueError("Invalid inference response")
            if result.get("rtc_prefix_steps", 0) != skip or skip + execute_steps > len(actions):
                raise ValueError("RTC prefix alignment mismatch")

            selected_actions = actions[skip : skip + execute_steps]
            result["execution"] = {
                "status": "pending",
                "steps": execute_steps,
                "mode": "SDK" if execute else "dry-run",
                "rtc_prefix_skipped": skip,
            }
            chunk_path = log_dir / f"chunk_{index:04d}.json"
            chunk_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            result["executed"] = False

            try:
                if controller is not None:
                    started_evt = None
                    if rtc and index + 1 < max_chunks and executor is not None:
                        started_evt = threading.Event()
                        pending = executor.submit(
                            _prefetch_rtc,
                            controller,
                            streams,
                            space,
                            effective_state_type,
                            url=url,
                            prompt=prompt,
                            seed=seed,
                            rtc_lead=rtc_lead,
                            rtc_lead_s=rtc_lead_s,
                            rtc_guidance=rtc_guidance,
                            capture_timeout=capture_timeout,
                            cam_delay=cam_delay,
                            opener=opener,
                            started=started_evt,
                        )
                    duration = controller.execute(
                        selected_actions, fps, speed, started_evt, index
                    )
                    # Wait settle_s in sync mode; in RTC mode hand off smoothly without stalling.
                    if not rtc and settle_s > 0.0:
                        settle_end = time.monotonic() + settle_s
                        while time.monotonic() < settle_end:
                            controller.check_active()
                            time.sleep(min(0.02, max(0.0, settle_end - time.monotonic())))
                    feedback = streams.capture(
                        timeout=capture_timeout,
                        include_images=False,
                        stop_check=stop_pending,
                    )
                    errors = tracking_errors(
                        controller.command, np.asarray(feedback["state"], dtype=float), space
                    )
                    (log_dir / f"feedback_{index:04d}.json").write_text(
                        json.dumps(
                            {
                                "state": feedback["state"],
                                "capture": feedback["capture"],
                                "tracking_errors": errors,
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    result["execution"]["tracking_errors"] = errors
                    controller.check_active()
                    check_tracking(
                        errors,
                        final=True,
                        final_pos_tol=0.025 if space == "cartesian29" else 0.008,
                    )
                else:
                    _, ends = make_plan(
                        np.asarray(observation["state"], dtype=float),
                        selected_actions,
                        space,
                        fps,
                        speed,
                        arm_rate=arm_rate,
                        chassis_rate=chassis_rate,
                        cartesian_rate=cartesian_rate,
                        gripper_rate=gripper_rate,
                    )
                    duration = float(ends[-1])
            except (DeadlineReached, StopRequested) as stop_exc:
                reason_str = "deadline" if isinstance(stop_exc, DeadlineReached) else "stop_requested"
                result["execution"].update(
                    status=reason_str,
                    sdk_commands_total=controller.sent if controller is not None else 0,
                )
                chunk_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                (run_dir / "prediction.json").write_text(
                    json.dumps(result, indent=2) + "\n", encoding="utf-8"
                )
                raise
            except Exception as exc:
                result["execution"].update(
                    status="failed",
                    error=str(exc),
                    sdk_commands_total=controller.sent if controller is not None else 0,
                )
                chunk_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                (run_dir / "prediction.json").write_text(
                    json.dumps(result, indent=2) + "\n", encoding="utf-8"
                )
                raise

            chunks_completed += 1
            result["executed"] = controller is not None
            result["execution"].update(
                status="completed" if controller is not None else "validated",
                duration_s=duration,
                sdk_commands_total=controller.sent if controller is not None else 0,
            )
            chunk_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            (run_dir / "prediction.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"chunk {index + 1}/{max_chunks} shape={list(actions.shape)} "
                f"infer={result['inference_ms']:.1f}ms steps={execute_steps} "
                f"rtc_skipped={skip} duration={duration:.2f}s "
                f"{'executed' if controller is not None else 'validated'}",
                flush=True,
            )

        termination_reason = "completed"
        print(f"Rollout finished; logs: {log_dir}", flush=True)
    except DeadlineReached:
        termination_reason = "deadline"
        print("整回合单调时钟截止到达，控制线程已停止下发并请求 SDK 停机。", flush=True)
    except StopRequested:
        termination_reason = "stop_requested"
        print("收到停止请求，控制线程已停止下发并请求 SDK 停机。", flush=True)
    except ControlRightsLostError as exc:
        termination_reason = "takeover"
        error_message = str(exc)
        print(f"检测到控制权丢失/人工接管: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        termination_reason = "error"
        error_message = str(exc)
        raise
    finally:
        if pending is not None:
            pending.cancel()
        if controller is not None:
            controller.close()
        elif robot is not None:
            try:
                if robot.get_control_rights_status():
                    robot.stop_robot()
            except Exception:
                pass
        if executor is not None:
            executor.shutdown(wait=False)

        # Capture post-stop measured feedback & final camera snapshots before closing ROS streams.
        if streams is not None:
            try:
                snap = streams.capture(timeout=2.0, include_images=False)
                final_feedback = {
                    "wall_time": snap["capture"]["wall_time"],
                    "monotonic_time": snap["capture"]["monotonic_time"],
                    "state": snap["state"],
                }
                if controller is not None:
                    final_feedback["tracking_errors"] = tracking_errors(
                        controller.command, np.asarray(snap["state"], dtype=float), space
                    )
                (log_dir / "final_feedback.json").write_text(
                    json.dumps(final_feedback, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            except Exception:
                pass
            try:
                final_raw = streams.raw_camera_frames()
                if final_raw is not None:
                    raw_map = final_raw[2]
                    if "cam_high" in raw_map:
                        fp = run_dir / "final_head.jpg"
                        fp.write_bytes(raw_map["cam_high"])
                        final_head_saved = str(fp)
                    if all(k in raw_map for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")):
                        from rollout_dataset import _save_triptych_jpg

                        tp = run_dir / "final_triptych.jpg"
                        _save_triptych_jpg(raw_map, tp)
                        final_triptych_saved = str(tp)
            except Exception:
                pass

        if dataset_recorder is not None and dataset_dir is not None:
            try:
                dataset_recorder.capture_once()
                takeover_flag = bool(
                    (controller is not None and controller.takeover_detected)
                    or termination_reason == "takeover"
                )
                dataset_episode = dataset_recorder.export_episode(
                    Path(dataset_dir),
                    prompt=prompt,
                    run_dir=run_dir,
                    checkpoint=health.get("checkpoint"),
                    termination_reason=termination_reason,
                    takeover_detected=takeover_flag,
                    mode="execute" if execute else "dry-run",
                )
                if dataset_episode is not None:
                    init_head_saved = dataset_episode.get("init_head_jpg") or init_head_saved
                    final_head_saved = dataset_episode.get("final_head_jpg") or final_head_saved
                    final_triptych_saved = (
                        dataset_episode.get("final_triptych_jpg") or final_triptych_saved
                    )
                    print(
                        f"已采集 LeRobot 数据: episode_{dataset_episode['episode_index']:06d} "
                        f"({dataset_episode['length']} 帧 @ {dataset_episode['fps']:.0f}Hz) -> "
                        f"{dataset_episode['parquet']}",
                        flush=True,
                    )
            except Exception as ds_exc:
                dataset_error = str(ds_exc)
                print(f"警告: 实时数据集导出失败: {ds_exc}", file=sys.stderr, flush=True)

        if video_recorder is not None:
            video_info = video_recorder.close()
        if streams is not None:
            streams.close()
        if cmd_recorder is not None:
            cmd_recorder.close()
        if measured_recorder is not None:
            measured_recorder.close()

        summary = {
            "termination_reason": termination_reason,
            "mode": "execute" if execute else "dry-run",
            "action_space": space,
            "checkpoint": health.get("checkpoint"),
            "prompt": prompt,
            "chunks_completed": chunks_completed,
            "sdk_commands_total": controller.sent if controller is not None else 0,
            "takeover_detected": bool(
                (controller is not None and controller.takeover_detected)
                or termination_reason == "takeover"
            ),
            "timing": {
                "episode_start_monotonic": episode_start_monotonic,
                "episode_deadline_monotonic": episode_deadline,
                "deadline_hit_monotonic": (
                    controller.deadline_hit_monotonic if controller is not None else None
                ),
                "last_command_monotonic": (
                    controller.last_command_monotonic if controller is not None else None
                ),
                "stop_robot_called_monotonic": (
                    controller.stop_robot_called_monotonic if controller is not None else None
                ),
                "elapsed_s": (
                    None
                    if episode_start_monotonic is None
                    else time.monotonic() - episode_start_monotonic
                ),
            },
            "video": video_info,
            "snapshots": {
                "init_head_jpg": init_head_saved,
                "final_head_jpg": final_head_saved,
                "final_triptych_jpg": final_triptych_saved,
            },
            "dataset_episode": dataset_episode,
            "dataset_error": dataset_error,
            "final_feedback_saved": final_feedback is not None,
            "error": error_message,
        }
        try:
            event_recorder.write(
                {
                    "wall_time": time.time(),
                    "monotonic_time": time.monotonic(),
                    "event": "session_end",
                    "termination_reason": termination_reason,
                    "chunks_completed": chunks_completed,
                    "takeover_detected": summary["takeover_detected"],
                }
            )
            event_recorder.close()
        except Exception:
            pass
        (log_dir / "episode_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)

    return summary


def run_episode_replay(
    *,
    source: Path,
    run_dir: Path,
    execute: bool,
    dataset_dir: Optional[Path] = None,
    speed: float = 0.8,
    control_hz: float = 250.0,
    arm_rate: float = 1.0,
    chassis_rate: float = 0.1,
    gripper_rate: float = 220.0,
    chunk_size: int = 30,
    max_steps: Optional[int] = None,
    capture_timeout: float = 10.0,
    take_control: bool = False,
    record_video: bool = True,
    video_fps: float = 15.0,
    stop_file: Optional[Path] = None,
    streams_factory: Optional[Callable[[str], Any]] = None,
    robot_factory: Optional[Callable[[float, bool], Any]] = None,
) -> Dict[str, Any]:
    """Read back a saved Parquet action trajectory and validate or replay it on S1."""
    from rollout_dataset import load_episode_actions

    run_dir = Path(run_dir)
    log_dir = run_dir / "replay"
    log_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_episode_actions(source, dataset_dir=dataset_dir)
    commands = loaded["commands"]
    states = loaded["states"]
    fps = float(loaded["fps"])
    if max_steps is not None and max_steps > 0:
        commands = commands[:max_steps]
        states = states[:max_steps]
    n_frames = int(len(commands))
    if n_frames < 1:
        raise ValueError("回放轨迹为空")

    # Pre-validate the entire trajectory chunk-by-chunk before touching the robot.
    chunk_size = max(1, int(chunk_size))
    planned_duration_s = 0.0
    prev = commands[0].copy()
    validation_chunks = 0
    stream_cmds = commands[1:] if n_frames > 1 else commands
    for start_idx in range(0, len(stream_cmds), chunk_size):
        seg = stream_cmds[start_idx : start_idx + chunk_size].copy()
        seg[:, :3] = prev[:3]
        _, ends = make_plan(
            prev,
            seg,
            "joint25",
            fps,
            speed,
            arm_rate=arm_rate,
            chassis_rate=chassis_rate,
            gripper_rate=gripper_rate,
        )
        planned_duration_s += float(ends[-1])
        prev = seg[-1].copy()
        validation_chunks += 1

    plan_meta = {
        "source_parquet": loaded["parquet"],
        "frames": n_frames,
        "source_fps": fps,
        "speed": speed,
        "chunk_size": chunk_size,
        "chunks_total": validation_chunks,
        "planned_duration_s": planned_duration_s,
        "mode": "execute" if execute else "dry-run",
    }
    (run_dir / "replay_plan.json").write_text(
        json.dumps(plan_meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    if not execute:
        report: Dict[str, Any] = {
            **plan_meta,
            "status": "validated",
            "termination_reason": "completed",
            "chunks_completed": validation_chunks,
            "sdk_commands_total": 0,
            "takeover_detected": False,
        }
        (run_dir / "replay_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"回放 dry-run 校验通过: {loaded['parquet']} | {n_frames} 帧 @ {fps:.1f}Hz, "
            f"speed={speed}, 预计耗时 {planned_duration_s:.2f}s ({validation_chunks} chunks)",
            flush=True,
        )
        return report

    interrupted = False

    def _on_signal(_signum: int, _frame: Any) -> None:
        nonlocal interrupted
        interrupted = True

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    def stop_pending() -> bool:
        return interrupted or (stop_file is not None and stop_file.exists())

    robot = None
    streams = None
    controller = None
    cmd_recorder = None
    measured_recorder = None
    event_recorder = JsonlRecorder(log_dir / "events.jsonl")
    video_recorder = None

    termination_reason = "error"
    chunks_completed = 0
    replay_start_monotonic: Optional[float] = None
    video_info: Dict[str, Any] = {"frames": 0, "video": None}
    chunk_errors: List[Dict[str, Any]] = []
    init_head_saved: Optional[str] = None
    final_head_saved: Optional[str] = None
    final_triptych_saved: Optional[str] = None
    error_message: Optional[str] = None

    try:
        if robot_factory is not None:
            robot = robot_factory(control_hz, take_control)
        else:
            check_ros_control_owners(take_control)
            from core.astribot_api.astribot_client import Astribot

            robot = Astribot(freq=control_hz, high_control_rights=take_control)
        if not robot.get_control_rights_status():
            raise RuntimeError("SDK 未获取机器人控制权，无法回放。")

        if streams_factory is not None:
            streams = streams_factory("joint25")
        else:
            streams = RosStreams(state_space="joint25")
        streams.wait_ready(timeout=capture_timeout, stop_check=stop_pending)

        # Move smoothly to frame 0 of the recorded command trajectory (chassis held in place).
        start_pose_path = run_dir / "replay_start_pose.json"
        start_pose_path.write_text(
            json.dumps(
                {
                    "source": f"replay_frame0:{loaded['parquet']}",
                    "joint25": commands[0].tolist(),
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        reset_to_start_pose(
            start_pose_path,
            run_dir,
            execute=True,
            streams=streams,
            robot=robot,
            capture_timeout=capture_timeout,
            stop_check=stop_pending,
        )
        if stop_pending():
            raise StopRequested()

        try:
            init_raw = streams.raw_camera_frames()
            if init_raw is not None and "cam_high" in init_raw[2]:
                ip = run_dir / "init_head.jpg"
                ip.write_bytes(init_raw[2]["cam_high"])
                init_head_saved = str(ip)
        except Exception:
            pass

        if record_video:
            video_recorder = TriCameraVideoRecorder(
                streams,
                run_dir / "cameras.mp4",
                run_dir / "camera_frames.jsonl",
                fps=video_fps,
            )
            video_recorder.start()

        replay_start_monotonic = time.monotonic()
        replay_deadline = replay_start_monotonic + max(planned_duration_s * 2.5 + 30.0, 60.0)

        held_joints = np.concatenate(robot.get_desired_joints_position(list(PART_NAMES)))
        cmd_recorder = JsonlRecorder(log_dir / "sdk_commands.jsonl")
        measured_recorder = JsonlRecorder(log_dir / "measured_states.jsonl")
        controller = Controller(
            robot,
            "joint25",
            held_joints,
            held_joints,
            control_hz,
            streams=streams,
            recorder=cmd_recorder,
            measured_recorder=measured_recorder,
            event_recorder=event_recorder,
            episode_deadline=replay_deadline,
            stop_check=stop_pending,
            arm_rate=arm_rate,
            chassis_rate=chassis_rate,
            gripper_rate=gripper_rate,
            lock_chassis=True,
            lock_torso=False,
            lock_head=False,
            torso_max_pitch=None,
            torso_max_yaw=None,
        )

        print(
            f"开始真机动作回放: {loaded['parquet']} | {n_frames} 帧 @ {fps:.1f}Hz, "
            f"speed={speed}, 预计 {planned_duration_s:.2f}s ({validation_chunks} chunks)",
            flush=True,
        )

        for chunk_idx, start_idx in enumerate(range(0, len(stream_cmds), chunk_size)):
            if stop_pending():
                raise StopRequested()
            controller.check_active()
            seg = stream_cmds[start_idx : start_idx + chunk_size]
            duration = controller.execute(seg, fps, speed, chunk=chunk_idx)
            feedback = streams.capture(
                timeout=capture_timeout,
                include_images=False,
                stop_check=stop_pending,
            )
            err = tracking_errors(
                controller.command, np.asarray(feedback["state"], dtype=float), "joint25"
            )
            chunk_errors.append(
                {
                    "chunk": chunk_idx,
                    "frame_end": min(n_frames - 1, start_idx + len(seg)),
                    "duration_s": duration,
                    "tracking_errors": err,
                }
            )
            chunks_completed += 1
            if (chunk_idx + 1) % 5 == 0 or chunk_idx + 1 == validation_chunks:
                print(
                    f"replay chunk {chunk_idx + 1}/{validation_chunks} "
                    f"joints_err={err['joints_rad']:.4f}rad "
                    f"L_grip_err={err['left_gripper']:.1f} R_grip_err={err['right_gripper']:.1f}",
                    flush=True,
                )

        termination_reason = "completed"
        print(f"动作回放完成，共 {chunks_completed}/{validation_chunks} chunks。", flush=True)
    except DeadlineReached:
        termination_reason = "deadline"
        print("回放达到安全时间上限并已安全停机。", flush=True)
    except StopRequested:
        termination_reason = "stop_requested"
        print("收到停止请求，动作回放已安全终止。", flush=True)
    except ControlRightsLostError as exc:
        termination_reason = "takeover"
        error_message = str(exc)
        print(f"回放期间检测到控制权丢失/人工接管: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        termination_reason = "error"
        error_message = str(exc)
        raise
    finally:
        if controller is not None:
            controller.close()
        elif robot is not None:
            try:
                if robot.get_control_rights_status():
                    robot.stop_robot()
            except Exception:
                pass
        if streams is not None:
            try:
                final_raw = streams.raw_camera_frames()
                if final_raw is not None:
                    raw_map = final_raw[2]
                    if "cam_high" in raw_map:
                        fp = run_dir / "final_head.jpg"
                        fp.write_bytes(raw_map["cam_high"])
                        final_head_saved = str(fp)
                    if all(k in raw_map for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")):
                        from rollout_dataset import _save_triptych_jpg

                        tp = run_dir / "final_triptych.jpg"
                        _save_triptych_jpg(raw_map, tp)
                        final_triptych_saved = str(tp)
            except Exception:
                pass
        if video_recorder is not None:
            video_info = video_recorder.close()
        if streams is not None:
            streams.close()
        if cmd_recorder is not None:
            cmd_recorder.close()
        if measured_recorder is not None:
            measured_recorder.close()
        try:
            event_recorder.close()
        except Exception:
            pass

        joint_errs = [c["tracking_errors"]["joints_rad"] for c in chunk_errors]
        grip_errs = [
            max(c["tracking_errors"]["left_gripper"], c["tracking_errors"]["right_gripper"])
            for c in chunk_errors
        ]
        report = {
            **plan_meta,
            "status": "replayed" if termination_reason == "completed" else termination_reason,
            "termination_reason": termination_reason,
            "chunks_completed": chunks_completed,
            "sdk_commands_total": controller.sent if controller is not None else 0,
            "takeover_detected": bool(
                (controller is not None and controller.takeover_detected)
                or termination_reason == "takeover"
            ),
            "elapsed_s": (
                None
                if replay_start_monotonic is None
                else time.monotonic() - replay_start_monotonic
            ),
            "tracking_summary": {
                "median_joints_rad": float(np.median(joint_errs)) if joint_errs else None,
                "max_joints_rad": float(np.max(joint_errs)) if joint_errs else None,
                "max_gripper_sdk_units": float(np.max(grip_errs)) if grip_errs else None,
            },
            "chunk_errors": chunk_errors,
            "video": video_info,
            "snapshots": {
                "init_head_jpg": init_head_saved,
                "final_head_jpg": final_head_saved,
                "final_triptych_jpg": final_triptych_saved,
            },
            "error": error_message,
        }
        (run_dir / "replay_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)

    return report
