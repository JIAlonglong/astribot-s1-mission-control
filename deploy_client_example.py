"""Standalone zero-repo-dependency client & CLI for PureWAM Astribot S1 Option-A HTTP Server.

Copy this single file onto the user / S1 robot control PC (`numpy` + `opencv-python` + stdlib only).

Example usage on robot PC (after `ssh -N -L 8095:127.0.0.1:8095 ...` or direct LAN connection):
  1. Health check:
     python deploy_client_example.py --url http://127.0.0.1:8095 --check
  2. Check tabletop alignment HUD with a live camera snapshot:
     python deploy_client_example.py --hud-image head.jpg --hud-out hud_overlay.jpg
  3. Hot-swap a newly recorded same-table `.mp4` prompt (R2 robot video or R3 bare-hand video):
     python deploy_client_example.py --upload-mp4 prompt_cola.mp4 --cfg 2.0
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any, Optional
from urllib import error as urllib_error
from urllib import request as urllib_request

import cv2
import numpy as np


def encode_rgb_jpeg_b64(rgb: np.ndarray, quality: int = 90) -> str:
    bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode RGB image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_rgb_b64(b64_str: str) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode base64 image from server")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def quat_xyzw_to_rot6d(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert `[..., 4]` quaternion `(qx, qy, qz, qw)` to `[..., 6]` `[R[0,:], R[1,:]]`."""
    q = np.asarray(quat_xyzw, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(norm > 1e-12, q / np.clip(norm, 1e-12, None), np.array([0.0, 0.0, 0.0, 1.0]))
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qz * qw)
    r02 = 2.0 * (qx * qz + qy * qw)
    r10 = 2.0 * (qx * qy + qz * qw)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qx * qw)
    return np.stack([r00, r01, r02, r10, r11, r12], axis=-1).astype(np.float32)


def rot6d_to_rotmat(rot6d: np.ndarray) -> np.ndarray:
    """Gram-Schmidt `[..., 6]` (`row0, row1`) -> orthonormal `[..., 3, 3]` rotation matrix."""
    arr = np.asarray(rot6d, dtype=np.float64)
    u0, u1 = arr[..., 0:3], arr[..., 3:6]
    n0 = np.linalg.norm(u0, axis=-1, keepdims=True)
    r0 = np.where(n0 > 1e-8, u0 / np.clip(n0, 1e-8, None), np.array([1.0, 0.0, 0.0]))
    v1 = u1 - np.sum(r0 * u1, axis=-1, keepdims=True) * r0
    n1 = np.linalg.norm(v1, axis=-1, keepdims=True)
    fb = np.where(
        np.abs(r0[..., 0:1]) < 0.9,
        np.cross(np.broadcast_to(np.array([1.0, 0.0, 0.0]), r0.shape), r0),
        np.cross(np.broadcast_to(np.array([0.0, 1.0, 0.0]), r0.shape), r0),
    )
    fb = fb / np.clip(np.linalg.norm(fb, axis=-1, keepdims=True), 1e-8, None)
    r1 = np.where(n1 > 1e-8, v1 / np.clip(n1, 1e-8, None), fb)
    r2 = np.cross(r0, r1)
    return np.stack([r0, r1, r2], axis=-2).astype(np.float32)


def _rotmat3x3_to_quat_xyzw(R: np.ndarray, ref_quat_xyzw: np.ndarray | None = None) -> np.ndarray:
    """Shepperd's method converting a single `(3, 3)` SO(3) matrix to `(qx, qy, qz, qw)`."""
    r00, r01, r02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    r10, r11, r12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    r20, r21, r22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = 2.0 * float(np.sqrt(max(1.0 + tr, 1e-12)))
        qw = 0.25 * s
        qx = (r21 - r12) / s
        qy = (r02 - r20) / s
        qz = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = 2.0 * float(np.sqrt(max(1.0 + r00 - r11 - r22, 1e-12)))
        qw = (r21 - r12) / s
        qx = 0.25 * s
        qy = (r01 + r10) / s
        qz = (r02 + r20) / s
    elif r11 > r22:
        s = 2.0 * float(np.sqrt(max(1.0 + r11 - r00 - r22, 1e-12)))
        qw = (r02 - r20) / s
        qx = (r01 + r10) / s
        qy = 0.25 * s
        qz = (r12 + r21) / s
    else:
        s = 2.0 * float(np.sqrt(max(1.0 + r22 - r00 - r11, 1e-12)))
        qw = (r10 - r01) / s
        qx = (r02 + r20) / s
        qy = (r12 + r21) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    if ref_quat_xyzw is not None:
        ref = np.asarray(ref_quat_xyzw, dtype=np.float64).reshape(4)
        if float(np.dot(q, ref)) < 0.0:
            q = -q
    return q.astype(np.float32)


def rot6d_to_quat_xyzw(
    rot6d: np.ndarray,
    ref_quat_xyzw: np.ndarray | None = None,
) -> np.ndarray:
    """Convert `(6,)` or `(N, 6)` rot6d to `(qx, qy, qz, qw)` with optional sign continuity."""
    arr = np.asarray(rot6d, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    mats = rot6d_to_rotmat(arr)
    out = np.zeros((len(mats), 4), dtype=np.float32)
    prev_q = None if ref_quat_xyzw is None else np.asarray(ref_quat_xyzw, dtype=np.float32).reshape(4)
    for i, mat in enumerate(mats):
        q = _rotmat3x3_to_quat_xyzw(mat, ref_quat_xyzw=prev_q)
        out[i] = q
        prev_q = q
    return out[0] if single else out


def s1_sdk_to_c34(
    torso7: np.ndarray | list[float],
    larm7: np.ndarray | list[float],
    lgrip1: float,
    rarm7: np.ndarray | list[float],
    rgrip1: float,
    head2: np.ndarray | list[float],
    chassis3: np.ndarray | list[float] | None = None,
) -> np.ndarray:
    """Pack Astribot S1 SDK Cartesian poses (`xyz + quat_xyzw`) into canonical `34D` vector."""
    t7 = np.asarray(torso7, dtype=np.float32).reshape(7)
    l7 = np.asarray(larm7, dtype=np.float32).reshape(7)
    r7 = np.asarray(rarm7, dtype=np.float32).reshape(7)
    hd = np.asarray(head2, dtype=np.float32).reshape(2)
    ch = np.zeros(3, dtype=np.float32) if chassis3 is None else np.asarray(chassis3, dtype=np.float32).reshape(3)
    return np.concatenate(
        [
            t7[:3],
            quat_xyzw_to_rot6d(t7[3:7]),
            l7[:3],
            quat_xyzw_to_rot6d(l7[3:7]),
            np.array([float(lgrip1)], dtype=np.float32),
            r7[:3],
            quat_xyzw_to_rot6d(r7[3:7]),
            np.array([float(rgrip1)], dtype=np.float32),
            hd,
            ch,
        ],
        axis=0,
    ).astype(np.float32)


def c34_to_s1_sdk(
    c34: np.ndarray | list[float],
    *,
    prev_l_quat: np.ndarray | None = None,
    prev_r_quat: np.ndarray | None = None,
) -> dict[str, Any]:
    """Unpack a single `34D` server command back into Astribot S1 SDK `xyz + quat_xyzw` poses."""
    arr = np.asarray(c34, dtype=np.float32).reshape(34)
    torso_q = rot6d_to_quat_xyzw(arr[3:9])
    l_q = rot6d_to_quat_xyzw(arr[12:18], ref_quat_xyzw=prev_l_quat)
    r_q = rot6d_to_quat_xyzw(arr[22:28], ref_quat_xyzw=prev_r_quat)
    return {
        "torso_pose7": np.concatenate([arr[0:3], torso_q], axis=0),
        "left_arm_pose7": np.concatenate([arr[9:12], l_q], axis=0),
        "left_gripper": float(np.clip(arr[18], 0.0, 100.0)),
        "right_arm_pose7": np.concatenate([arr[19:22], r_q], axis=0),
        "right_gripper": float(np.clip(arr[28], 0.0, 100.0)),
        "head2": arr[29:31].copy(),
        "chassis3": arr[31:34].copy(),
    }


class AstribotS1HttpClient:
    """Thin synchronous client for the remote Astribot S1 GPU inference server."""

    def __init__(self, base_url: str = "http://127.0.0.1:8095", timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        # Bypass container/host HTTP(S)_PROXY env vars for direct LAN / SSH-tunneled / localhost control
        self._opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))

    def _req(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib_request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib_error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {body}") from exc

    def _req_bytes(self, method: str, path: str) -> bytes:
        url = f"{self.base_url}{path}"
        req = urllib_request.Request(url, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib_error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {body}") from exc

    def download_prompt_video(self, episode_uid: str | None = None) -> bytes:
        """Download binary MP4 of built-in episode_uid (or currently active prompt)."""
        if episode_uid:
            from urllib.parse import quote
            return self._req_bytes("GET", f"/prompt_video?episode_uid={quote(str(episode_uid))}")
        return self._req_bytes("GET", "/prompt_video")

    def download_model_video(self, video_id_or_url: str) -> bytes:
        """Download binary MP4 of a denoised future model video returned by /step_chunk."""
        s = str(video_id_or_url).strip()
        path = s if s.startswith("/") else f"/model_video/{s}"
        return self._req_bytes("GET", path)

    def health(self) -> dict[str, Any]:
        return self._req("GET", "/health")

    def set_prompt(
        self,
        *,
        episode_uid: str | None = None,
        video_path: str | None = None,
        video_b64: str | None = None,
        prompt_cfg_scale: float | None = None,
        hud_ref_uid: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if episode_uid is not None:
            body["episode_uid"] = episode_uid
        if video_path is not None:
            body["video_path"] = video_path
        if video_b64 is not None:
            body["video_b64"] = video_b64
        if prompt_cfg_scale is not None:
            body["prompt_cfg_scale"] = float(prompt_cfg_scale)
        if hud_ref_uid is not None:
            body["hud_ref_uid"] = hud_ref_uid
        return self._req("POST", "/set_prompt", body)

    def upload_mp4_prompt(
        self,
        mp4_path: str | Path,
        *,
        prompt_cfg_scale: float | None = None,
        hud_ref_uid: str | None = None,
    ) -> dict[str, Any]:
        """Read a local `.mp4` on the user/robot PC and hot-swap it as prompt over HTTP."""
        raw = Path(mp4_path).read_bytes()
        return self.set_prompt(
            video_b64=base64.b64encode(raw).decode("ascii"),
            prompt_cfg_scale=prompt_cfg_scale,
            hud_ref_uid=hud_ref_uid,
        )

    def hud(
        self,
        head_rgb: np.ndarray,
        *,
        ghost_alpha: float = 0.18,
        show_safe_hull: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        res = self._req(
            "POST",
            "/hud",
            {
                "head_rgb_b64": encode_rgb_jpeg_b64(head_rgb, quality=92),
                "ghost_alpha": float(ghost_alpha),
                "show_safe_hull": bool(show_safe_hull),
            },
        )
        return decode_rgb_b64(res["hud_rgb_b64"]), res["metrics"]

    def reset(
        self,
        initial_state_c34: np.ndarray | list[float],
        *,
        prompt_cfg_scale: float | None = None,
        exec_horizon: int | None = None,
        action_steps: int | None = None,
        video_denoise_steps: int | None = None,
        dry_run: bool = True,
        record_dir: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "initial_state_c34": np.asarray(initial_state_c34, dtype=np.float32).reshape(34).tolist(),
            "dry_run": bool(dry_run),
        }
        if prompt_cfg_scale is not None:
            body["prompt_cfg_scale"] = float(prompt_cfg_scale)
        if exec_horizon is not None:
            body["exec_horizon"] = int(exec_horizon)
        if action_steps is not None:
            body["action_steps"] = int(action_steps)
        if video_denoise_steps is not None:
            body["video_denoise_steps"] = int(video_denoise_steps)
        if record_dir is not None:
            body["record_dir"] = str(record_dir)
        return self._req("POST", "/reset", body)

    def record_obs(
        self,
        head_rgb: np.ndarray,
        left_wrist_rgb: np.ndarray,
        right_wrist_rgb: np.ndarray,
        current_state_c34: np.ndarray | list[float],
        *,
        frame_step: int,
    ) -> dict[str, Any]:
        return self._req(
            "POST",
            "/record_obs",
            {
                "head_rgb_b64": encode_rgb_jpeg_b64(head_rgb, quality=92),
                "left_wrist_rgb_b64": encode_rgb_jpeg_b64(left_wrist_rgb, quality=92),
                "right_wrist_rgb_b64": encode_rgb_jpeg_b64(right_wrist_rgb, quality=92),
                "current_state_c34": np.asarray(current_state_c34, dtype=np.float32).reshape(34).tolist(),
                "frame_step": int(frame_step),
            },
        )

    def step_chunk(
        self,
        head_rgb: np.ndarray,
        left_wrist_rgb: np.ndarray,
        right_wrist_rgb: np.ndarray,
        current_state_c34: np.ndarray | list[float],
        *,
        frame_step: int | None = None,
        exec_horizon: Optional[int] = None,
        async_delay_steps: int = 0,
        seed: int = 0,
        video_denoise_steps: int | None = None,
        action_steps: int | None = None,
        return_model_video: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        body: dict[str, Any] = {
            "head_rgb_b64": encode_rgb_jpeg_b64(head_rgb, quality=92),
            "left_wrist_rgb_b64": encode_rgb_jpeg_b64(left_wrist_rgb, quality=92),
            "right_wrist_rgb_b64": encode_rgb_jpeg_b64(right_wrist_rgb, quality=92),
            "current_state_c34": np.asarray(current_state_c34, dtype=np.float32).reshape(34).tolist(),
            "async_delay_steps": int(async_delay_steps),
            "seed": int(seed),
            "return_model_video": bool(return_model_video),
        }
        if frame_step is not None:
            body["frame_step"] = int(frame_step)
        if exec_horizon is not None:
            body["exec_horizon"] = int(exec_horizon)
        if video_denoise_steps is not None:
            body["video_denoise_steps"] = int(video_denoise_steps)
        if action_steps is not None:
            body["action_steps"] = int(action_steps)
        res = self._req("POST", "/step_chunk", body)
        return np.asarray(res["cmd34_chunk"], dtype=np.float32), res

    def flush_recording(self) -> dict[str, Any]:
        return self._req("POST", "/flush_recording", {})


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Astribot S1 Robot-PC Client")
    ap.add_argument("--url", type=str, default="http://127.0.0.1:8095")
    ap.add_argument("--check", action="store_true", help="Query GET /health and exit")
    ap.add_argument("--set-prompt-uid", type=str, default=None, help="Hot-swap manifest episode_uid prompt")
    ap.add_argument("--upload-mp4", type=str, default=None, help="Upload local .mp4 file via POST /set_prompt")
    ap.add_argument("--cfg", type=float, default=None, help="Optional prompt_cfg_scale")
    ap.add_argument("--hud-image", type=str, default=None, help="Local head RGB snapshot for POST /hud")
    ap.add_argument("--hud-out", type=str, default="hud_overlay.jpg", help="Output path for overlaid HUD JPEG")
    args = ap.parse_args()

    client = AstribotS1HttpClient(args.url)
    did_any = False

    if args.set_prompt_uid:
        did_any = True
        print(json.dumps(client.set_prompt(episode_uid=args.set_prompt_uid, prompt_cfg_scale=args.cfg), indent=2))

    if args.upload_mp4:
        did_any = True
        print(json.dumps(client.upload_mp4_prompt(args.upload_mp4, prompt_cfg_scale=args.cfg), indent=2))

    if args.hud_image:
        did_any = True
        bgr = cv2.imread(args.hud_image, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read --hud-image: {args.hud_image}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        hud_rgb, metrics = client.hud(rgb)
        cv2.imwrite(args.hud_out, cv2.cvtColor(hud_rgb, cv2.COLOR_RGB2BGR))
        print(f"Saved HUD overlay to {args.hud_out} | metrics={json.dumps(metrics)}")

    if args.check or not did_any:
        print(json.dumps(client.health(), indent=2))


if __name__ == "__main__":
    main()
