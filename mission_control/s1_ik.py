"""Offline S1 upper-body IK and Cartesian state frame conversions."""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ICL_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ICL_DIR / "astribot_s1_deployment" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from s1_tcp import MODEL, S1TCP

_PARTS = (
    ("astribot_torso", slice(3, 7)),
    ("astribot_arm_left", slice(7, 14)),
    ("astribot_arm_right", slice(15, 22)),
)
_HEAD = ("astribot_head", slice(23, 25))
_ARMS_XYZ = (slice(9, 12), slice(19, 22))
DEFAULT_ARM_XYZ_MIN = np.array([0.08, -0.62, 0.79], dtype=np.float32)
DEFAULT_ARM_XYZ_MAX = np.array([0.82, 0.62, 1.38], dtype=np.float32)


def _sdk_root() -> Path:
    for candidate in (
        os.environ.get("ASTRIBOT_SDK_ROOT"),
        os.environ.get("PI05_SDK_ROOT"),
        "/home/astribot/core-wam/astribot_sdk",
        "/home/baifuhuang/ref/astribot_sdk_ros1",
    ):
        if candidate and (Path(candidate) / MODEL).is_file():
            return Path(candidate)
    raise FileNotFoundError(f"Cannot find {MODEL}. Set ASTRIBOT_SDK_ROOT or PI05_SDK_ROOT.")


@lru_cache(maxsize=1)
def _get_solver():
    root = _sdk_root()
    model = ET.parse(root / MODEL)
    bounds = {}
    for name, sl in _PARTS:
        limits = []
        for i in range(1, sl.stop - sl.start + 1):
            joint = f"{name}_joint_{i}"
            limit = model.find(f"joint[@name='{joint}']/limit")
            if limit is None:
                raise ValueError(f"Missing URDF limits for {joint}")
            limits.append((float(limit.attrib["lower"]) + 0.02,
                           float(limit.attrib["upper"]) - 0.02))
        lo, hi = np.asarray(limits).T
        bounds[name] = (lo, hi)
    return S1TCP(root), bounds


def _rounded(values) -> list[float]:
    return [round(float(v), 4) for v in values]


def solve_shifted_init_pose(
    base_targets: dict[str, list[float]], *, dx_cm: float = 0.0,
    dy_cm: float = 0.0, dz_cm: float = 0.0,
) -> dict[str, Any]:
    """Translate the torso and both TCPs while preserving their orientations."""
    offset_cm = np.array([dx_cm, dy_cm, dz_cm], dtype=float)
    for axis, value, low, high in zip("xyz", offset_cm, (-10, -10, -12), (10, 10, 8)):
        if not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f"d{axis}_cm must be finite and in [{low}, {high}]")

    j25_ref = np.zeros(25)
    for name, sl in (*_PARTS, _HEAD):
        values = np.asarray(base_targets[name], dtype=float)
        if values.shape != j25_ref[sl].shape or not np.isfinite(values).all():
            raise ValueError(f"Expected {sl.stop - sl.start} finite joints for {name}")
        j25_ref[sl] = values

    tcp, bounds = _get_solver()
    T_ref = tcp.poses(j25_ref)
    targets = dict(base_targets)
    if not offset_cm.any():
        T_out = T_ref
        err_t = rot_t = err_l = err_r = 0.0
    else:
        T_target = T_ref.copy()
        T_target[:, :3, 3] += offset_cm * 0.01
        j_sol = j25_ref.copy()

        # Solve in chain order. Each trial changes only the current joint group.
        for idx, (name, sl) in enumerate(_PARTS):
            target = T_target[idx]
            weight = 0.1 if idx == 0 else 0.15

            def residual(q):
                trial = j_sol.copy()
                trial[sl] = q
                T = tcp.poses(trial)[idx]
                rotation = Rotation.from_matrix(T[:3, :3] @ target[:3, :3].T)
                return np.concatenate((
                    (T[:3, 3] - target[:3, 3]) * 100.0,
                    rotation.as_rotvec() * 10.0,
                    (q - j25_ref[sl]) * weight,
                ))

            lo, hi = bounds[name]
            initial = np.clip(j25_ref[sl], lo, hi)
            j_sol[sl] = least_squares(residual, initial, bounds=(lo, hi)).x

        T_out = tcp.poses(j_sol)
        errors_mm = np.linalg.norm(T_out[:, :3, 3] - T_target[:, :3, 3], axis=1) * 1000
        err_t, err_l, err_r = map(float, errors_mm)
        rot_t = float(np.degrees(Rotation.from_matrix(
            T_out[0, :3, :3] @ T_target[0, :3, :3].T
        ).magnitude()))
        if not (np.all(errors_mm <= 5.0) and rot_t <= 2.0):
            raise ValueError(
                f"Shift exceeds IK tolerance: torso={err_t:.3f} mm, {rot_t:.3f} deg, "
                f"left={err_l:.3f} mm, right={err_r:.3f} mm"
            )
        targets = {name: _rounded(j_sol[sl]) for name, sl in (*_PARTS, _HEAD)}

    targets["astribot_gripper_left"] = [0.0]
    targets["astribot_gripper_right"] = [0.0]
    return {
        "targets": targets,
        "offset_cm": [round(float(v), 2) for v in offset_cm],
        "torso_xyz": _rounded(T_out[0, :3, 3]),
        "left_xyz": _rounded(T_out[1, :3, 3]),
        "right_xyz": _rounded(T_out[2, :3, 3]),
        "head": _rounded(j25_ref[23:25]),
        "errors": {
            "torso_pos_mm": round(err_t, 3),
            "torso_rot_deg": round(rot_t, 3),
            "left_pos_mm": round(err_l, 3),
            "right_pos_mm": round(err_r, 3),
        },
    }


def offset_cm_to_m(dx_cm: float, dy_cm: float, dz_cm: float) -> np.ndarray:
    return np.array([dx_cm, dy_cm, dz_cm], dtype=np.float32) * 0.01


def robot_state_to_model_c34(cur_c34: np.ndarray, offset_m: np.ndarray) -> np.ndarray:
    state = np.array(cur_c34, dtype=np.float32, copy=True)
    for sl in (slice(0, 3), *_ARMS_XYZ):
        state[..., sl] -= offset_m
    return state


def model_chunk_to_robot_c34(
    chunk34: np.ndarray, locked_robot_init_c34: np.ndarray, offset_m: np.ndarray,
    z_min: Optional[float] = None,
) -> np.ndarray:
    chunk = np.array(chunk34, dtype=np.float32, copy=True)
    xyz_min = DEFAULT_ARM_XYZ_MIN.copy()
    if z_min is not None:
        xyz_min[2] = float(z_min)
    for sl in _ARMS_XYZ:
        chunk[..., sl] = np.clip(chunk[..., sl] + offset_m, xyz_min, DEFAULT_ARM_XYZ_MAX)
    chunk[..., 0:9] = locked_robot_init_c34[0:9]
    chunk[..., 29:34] = locked_robot_init_c34[29:34]
    return chunk


def clamp_robot_chunk_c34(
    chunk34: np.ndarray, locked_robot_init_c34: np.ndarray, z_min: Optional[float] = None,
) -> np.ndarray:
    return model_chunk_to_robot_c34(
        chunk34, locked_robot_init_c34, np.zeros(3, dtype=np.float32), z_min=z_min
    )
