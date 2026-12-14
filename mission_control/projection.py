"""Calibrated 3D SDK base -> 2D 1280x720 head camera projection for PureWAM-S1 Mission Control.

Automatically loads head-camera factory intrinsics (and optional distortions) from the
connected Astribot S1 robot's read-only ROS1 service `/astribot_sensor_calib_info_server`,
persists a local cache for offline reuse, and falls back to the verified `pnp_0827`
default intrinsics (`DEFAULT_S1_HEAD_K`) when offline.

CRITICAL SAFETY INVARIANT:
This module NEVER imports or instantiates `Astribot`. It uses read-only ROS1
`std_srvs/Trigger` queries only when `rospy` is already initialized.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

MC_DIR = Path(__file__).resolve().parent
CALIB_OVERRIDE_PATH = MC_DIR / "camera_calib_override.json"
CALIB_CACHE_PATH = MC_DIR / "runtime" / "camera_calib_cache.json"
CALIB_ROS_SERVICE = "/astribot_sensor_calib_info_server"

# Fallback Astribot S1 `head_rgbd` intrinsics (`1280x720`, from `placement_guide.py`)
DEFAULT_S1_HEAD_K: dict[str, Any] = {
    "width": 1280.0,
    "height": 720.0,
    "fx": 748.0288,
    "fy": 747.6880,
    "cx": 633.3759,
    "cy": 355.1975,
    "distortions": [0.0, 0.0, 0.0, 0.0, 0.0],
    "source": "default_pnp0827",
    "fetched_at": None,
}
S1_HEAD_K: dict[str, Any] = copy.deepcopy(DEFAULT_S1_HEAD_K)

# Exact Z-rotation between Astribot ROS SDK base (`+X` forward, `+Y` left, `+Z` up)
# and calibrated S1 MuJoCo world (`-Y` forward, `+X` left, `+Z` up): `p_mj = [y_sdk, -x_sdk, z_sdk]`
R_MJ_FROM_SDK = np.array(
    [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)

# Gripper pinch-center TCP forward of wrist flange along `-R[:, 1]` so L0/R0 sit
# between the visible gripper jaws instead of clipping at the bottom edge of the frame.
DEFAULT_TIP_OFFSET_M: float = 0.13
DEFAULT_MOUNT_PITCH_DOWN_DEG: float = 0.0

_CALIB_LOCK = threading.RLock()
_ACTIVE_CALIB: dict[str, Any] = copy.deepcopy(DEFAULT_S1_HEAD_K)


def _extract_k_matrix(raw: Any) -> tuple[float, float, float, float] | None:
    """Parse 9-element flat list or 3x3 nested K matrix into `(fx, fy, cx, cy)`."""
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    except Exception:
        return None
    if arr.size != 9 or not np.isfinite(arr).all():
        return None
    return float(arr[0]), float(arr[4]), float(arr[2]), float(arr[5])


def _extract_distortions(raw: Any) -> list[float]:
    if raw is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    if isinstance(raw, dict):
        raw = raw.get("matrix")
    try:
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    except Exception:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    if arr.size == 0 or not np.isfinite(arr).all():
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    vals = [float(x) for x in arr[:5]]
    while len(vals) < 5:
        vals.append(0.0)
    return vals


def parse_astribot_camera_calib(
    payload: dict[str, Any] | None, *, source: str
) -> dict[str, Any] | None:
    """Parse & validate S1 head_rgbd intrinsics from SDK JSON, cache dict, or flat override."""
    if not isinstance(payload, dict):
        return None

    head_block: dict[str, Any] | None = None
    if isinstance(payload.get("camera"), dict) and isinstance(
        payload["camera"].get("head_rgbd"), dict
    ):
        head_block = payload["camera"]["head_rgbd"]
    elif isinstance(payload.get("head_rgbd"), dict):
        head_block = payload["head_rgbd"]
    elif isinstance(payload.get("raw_camera_calib"), dict):
        raw_cam = payload["raw_camera_calib"]
        if isinstance(raw_cam.get("head_rgbd"), dict):
            head_block = raw_cam["head_rgbd"]

    fx = fy = cx = cy = None
    width = payload.get("width", 1280.0)
    height = payload.get("height", 720.0)
    distortions = [0.0, 0.0, 0.0, 0.0, 0.0]
    raw_extrinsics = payload.get("raw_extrinsics")

    if all(k in payload for k in ("fx", "fy", "cx", "cy")):
        try:
            fx = float(payload["fx"])
            fy = float(payload["fy"])
            cx = float(payload["cx"])
            cy = float(payload["cy"])
            distortions = _extract_distortions(payload.get("distortions"))
        except Exception:
            return None
    elif head_block is not None:
        intr = head_block.get("intrinsics") or {}
        color_intr = intr.get("color") if isinstance(intr.get("color"), dict) else intr
        if not isinstance(color_intr, dict):
            return None
        parsed_k = _extract_k_matrix(color_intr.get("matrix"))
        if parsed_k is None:
            return None
        fx, fy, cx, cy = parsed_k
        width = color_intr.get("width", width)
        height = color_intr.get("height", height)
        distortions = _extract_distortions(head_block.get("distortions"))
        if "extrinsics" in head_block:
            raw_extrinsics = head_block.get("extrinsics")
    else:
        return None

    try:
        width_f = float(width)
        height_f = float(height)
    except Exception:
        width_f, height_f = 1280.0, 720.0

    vals = (fx, fy, cx, cy, width_f, height_f)
    if not all(math.isfinite(v) for v in vals):
        return None
    if not (100.0 <= fx <= 5000.0 and 100.0 <= fy <= 5000.0):
        return None
    if not (50.0 <= cx <= 2500.0 and 50.0 <= cy <= 1500.0):
        return None
    if not (160.0 <= width_f <= 4096.0 and 120.0 <= height_f <= 2160.0):
        return None

    out: dict[str, Any] = {
        "width": width_f,
        "height": height_f,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "distortions": distortions,
        "source": str(source),
        "fetched_at": payload.get("fetched_at"),
    }
    if raw_extrinsics is not None:
        out["raw_extrinsics"] = copy.deepcopy(raw_extrinsics)
    return out


def fetch_head_calib_from_ros(
    timeout: float = 1.5,
) -> tuple[dict[str, Any] | None, str | None]:
    """Read `head_rgbd` intrinsics from live read-only ROS1 `/astribot_sensor_calib_info_server`."""
    try:
        import rospy
        from std_srvs.srv import Trigger, TriggerRequest
    except Exception as exc:
        return None, f"rospy_import_error:{exc}"

    try:
        if not rospy.core.is_initialized():
            return None, "rospy_not_initialized"
        rospy.wait_for_service(CALIB_ROS_SERVICE, timeout=float(timeout))
        client = rospy.ServiceProxy(CALIB_ROS_SERVICE, Trigger)
        resp = client(TriggerRequest())
    except Exception as exc:
        return None, f"ros_service_error:{exc}"

    if not getattr(resp, "success", False):
        return None, f"service_failed:{getattr(resp, 'message', '')}"

    try:
        raw_data = json.loads(resp.message)
    except Exception as exc:
        return None, f"invalid_json:{exc}"

    parsed = parse_astribot_camera_calib(raw_data, source="robot_ros_service")
    if parsed is None:
        return None, "missing_or_invalid_head_rgbd_intrinsics"

    parsed["fetched_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(raw_data, dict) and isinstance(raw_data.get("camera"), dict):
        parsed["_raw_camera_calib"] = raw_data["camera"]
    return parsed, None


def _read_calib_json_file(path: Path, *, source: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return parse_astribot_camera_calib(data, source=source)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _set_active_calib(calib: dict[str, Any]) -> dict[str, Any]:
    clean = copy.deepcopy(calib)
    clean.pop("_raw_camera_calib", None)
    with _CALIB_LOCK:
        global _ACTIVE_CALIB
        _ACTIVE_CALIB = clean
        S1_HEAD_K.clear()
        S1_HEAD_K.update(copy.deepcopy(clean))
        return copy.deepcopy(_ACTIVE_CALIB)


def get_active_head_calib() -> dict[str, Any]:
    with _CALIB_LOCK:
        return copy.deepcopy(_ACTIVE_CALIB)


def load_head_calibration(
    *,
    try_ros: bool = False,
    ros_timeout: float = 1.5,
    save_cache: bool = True,
) -> dict[str, Any]:
    """Load head intrinsics along priority chain:
    override_file -> robot_ros_service -> cached_robot -> default_pnp0827.
    """
    env_override = os.environ.get("PUREWAM_CAMERA_CALIB_JSON", "").strip()
    override_path = Path(env_override) if env_override else CALIB_OVERRIDE_PATH
    override_calib = _read_calib_json_file(override_path, source="override_file")
    if override_calib is not None:
        return _set_active_calib(override_calib)

    if try_ros:
        ros_calib, _ = fetch_head_calib_from_ros(timeout=ros_timeout)
        if ros_calib is not None:
            raw_cam = ros_calib.pop("_raw_camera_calib", None)
            if save_cache:
                cache_payload = copy.deepcopy(ros_calib)
                cache_payload["source"] = "cached_robot"
                if raw_cam is not None:
                    cache_payload["raw_camera_calib"] = raw_cam
                try:
                    _atomic_write_json(CALIB_CACHE_PATH, cache_payload)
                except Exception:
                    pass
            return _set_active_calib(ros_calib)

    cached_calib = _read_calib_json_file(CALIB_CACHE_PATH, source="cached_robot")
    if cached_calib is not None:
        return _set_active_calib(cached_calib)

    return _set_active_calib(copy.deepcopy(DEFAULT_S1_HEAD_K))


def _quat_wxyz_to_mat(q: list[float] | tuple[float, ...] | np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot6d_to_mat(r6: np.ndarray) -> np.ndarray:
    """Gram-Schmidt row-based `[row0, row1]` -> `(3, 3)` orthonormal matrix."""
    a = np.asarray(r6, dtype=np.float64).reshape(6)
    n0 = float(np.linalg.norm(a[0:3]))
    r0 = a[0:3] / max(n0, 1e-8) if n0 > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v1 = a[3:6] - float(np.dot(r0, a[3:6])) * r0
    n1 = float(np.linalg.norm(v1))
    if n1 > 1e-8:
        r1 = v1 / n1
    else:
        basis = np.array([1.0, 0.0, 0.0] if abs(r0[0]) < 0.9 else [0.0, 1.0, 0.0], dtype=np.float64)
        fb = np.cross(basis, r0)
        r1 = fb / max(float(np.linalg.norm(fb)), 1e-8)
    return np.stack([r0, r1, np.cross(r0, r1)], axis=0)


def s1_head_twc_from_c34(
    c34_frame: np.ndarray, *, mount_pitch_down_deg: float = DEFAULT_MOUNT_PITCH_DOWN_DEG
) -> np.ndarray:
    """Analytical Astribot S1 `torso [0:9] + head [29:31] -> 4x4 T_world_cam`."""
    c34 = np.asarray(c34_frame, dtype=np.float64).reshape(-1)
    p_t = R_MJ_FROM_SDK @ c34[0:3]
    R_sdk = _rot6d_to_mat(c34[3:9])
    R_t_mj = R_MJ_FROM_SDK @ R_sdk @ R_MJ_FROM_SDK.T
    R_link4 = R_t_mj @ R_MJ_FROM_SDK
    p_h1 = p_t + R_t_mj @ np.array([0.0, 0.0, 0.123], dtype=np.float64)

    R_h1 = R_link4 @ _rot_z(float(c34[29]))
    R_h2 = R_h1 @ _quat_wxyz_to_mat([0.707105, -0.707108, 0.0, 0.0]) @ _rot_z(float(c34[30]))

    p_cam = p_h1 + R_h2 @ np.array([0.0603, -0.2139, -0.0277], dtype=np.float64)
    R_cam = R_h2 @ _quat_wxyz_to_mat([0.7025, -0.0295, -0.7100, -0.0135]) @ np.diag([-1.0, -1.0, 1.0])
    tp = -math.radians(mount_pitch_down_deg)
    R_cam = R_cam @ np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(tp), -math.sin(tp)], [0.0, math.sin(tp), math.cos(tp)]],
        dtype=np.float64,
    )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_cam
    T[:3, 3] = p_cam
    return T


def sdk_arm_tip_xyz(
    xyz: np.ndarray,
    rot6d: np.ndarray | None = None,
    tip_offset_m: float = DEFAULT_TIP_OFFSET_M,
) -> np.ndarray:
    """Offset wrist flange position along gripper forward axis `-R[:, 1]` to pinch-center TCP."""
    pts = np.asarray(xyz, dtype=np.float64)
    single = pts.ndim == 1
    pts_2d = pts.reshape(1, 3) if single else pts.reshape(-1, 3)

    if abs(float(tip_offset_m)) < 1e-9:
        out = pts_2d.copy()
    elif rot6d is None:
        out = pts_2d + np.array([float(tip_offset_m), 0.0, 0.0], dtype=np.float64)[None, :]
    else:
        r6 = np.asarray(rot6d, dtype=np.float64)
        r6_2d = r6.reshape(1, 6) if r6.ndim == 1 else r6.reshape(-1, 6)
        out = np.empty_like(pts_2d)
        for i in range(len(pts_2d)):
            R = _rot6d_to_mat(r6_2d[i])
            out[i] = pts_2d[i] + float(tip_offset_m) * (-R[:, 1])

    return out[0] if single else out


def project_sdk_points_to_head_uv(
    pts_sdk: np.ndarray,
    ref_c34: np.ndarray,
    *,
    mount_pitch_down_deg: float = DEFAULT_MOUNT_PITCH_DOWN_DEG,
) -> list[list[float] | None]:
    """Project `(N, 3)` SDK base-frame coordinates onto `1280x720` head camera pixels."""
    pts = np.asarray(pts_sdk, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return []
    T_wc = s1_head_twc_from_c34(ref_c34, mount_pitch_down_deg=mount_pitch_down_deg)
    R_cam = T_wc[:3, :3]
    p_cam = T_wc[:3, 3]

    pts_mj = (R_MJ_FROM_SDK @ pts.T).T
    pc = (R_cam.T @ (pts_mj - p_cam).T).T

    calib = get_active_head_calib()
    fx, fy = float(calib["fx"]), float(calib["fy"])
    cx, cy = float(calib["cx"]), float(calib["cy"])
    scale_x = 1280.0 / float(calib["width"])
    scale_y = 720.0 / float(calib["height"])
    k1, k2, p1, p2, k3 = [float(d) for d in calib.get("distortions", [0.0, 0.0, 0.0, 0.0, 0.0])]
    has_dist = any(abs(d) > 1e-9 for d in (k1, k2, p1, p2, k3))

    uvs: list[list[float] | None] = []
    for i in range(len(pc)):
        depth = -float(pc[i, 2])
        if depth <= 0.05 or not np.isfinite(depth):
            uvs.append(None)
            continue
        xn = float(pc[i, 0]) / depth
        yn = -float(pc[i, 1]) / depth
        if has_dist:
            r2 = xn * xn + yn * yn
            r4 = r2 * r2
            r6 = r4 * r2
            radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
            xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
            yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        else:
            xd, yd = xn, yn
        u = (fx * xd + cx) * scale_x
        v = (fy * yd + cy) * scale_y
        if not (math.isfinite(u) and math.isfinite(v)):
            uvs.append(None)
        else:
            uvs.append([round(u, 1), round(v, 1)])
    return uvs


def project_chunk_to_head_uv(
    pred_c34: np.ndarray,
    ref_c34: np.ndarray,
    *,
    tip_offset_m: float = DEFAULT_TIP_OFFSET_M,
    mount_pitch_down_deg: float = DEFAULT_MOUNT_PITCH_DOWN_DEG,
) -> dict[str, Any]:
    """Project predicted chunk left/right trajectories and initial grip TCPs to `1280x720` pixels."""
    pred = np.asarray(pred_c34, dtype=np.float64).reshape(-1, 34)
    ref = np.asarray(ref_c34, dtype=np.float64).reshape(34)
    calib = get_active_head_calib()

    l_tips = sdk_arm_tip_xyz(pred[:, 9:12], pred[:, 12:18], tip_offset_m=tip_offset_m)
    r_tips = sdk_arm_tip_xyz(pred[:, 19:22], pred[:, 22:28], tip_offset_m=tip_offset_m)
    init_l_tip = sdk_arm_tip_xyz(ref[9:12], ref[12:18], tip_offset_m=tip_offset_m)
    init_r_tip = sdk_arm_tip_xyz(ref[19:22], ref[22:28], tip_offset_m=tip_offset_m)

    left_uv = project_sdk_points_to_head_uv(
        l_tips, ref, mount_pitch_down_deg=mount_pitch_down_deg
    )
    right_uv = project_sdk_points_to_head_uv(
        r_tips, ref, mount_pitch_down_deg=mount_pitch_down_deg
    )
    init_uvs = project_sdk_points_to_head_uv(
        np.stack([init_l_tip, init_r_tip], axis=0),
        ref,
        mount_pitch_down_deg=mount_pitch_down_deg,
    )

    return {
        "left_uv": left_uv,
        "right_uv": right_uv,
        "init_left_uv": init_uvs[0],
        "init_right_uv": init_uvs[1],
        "proj_width": 1280,
        "proj_height": 720,
        "tip_offset_m": float(tip_offset_m),
        "calib_source": calib["source"],
    }


# Initialize from override/cache or fallback immediately on import (zero ROS latency)
load_head_calibration(try_ros=False)
