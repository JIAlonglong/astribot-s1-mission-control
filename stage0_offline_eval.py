#!/usr/bin/env python3
"""Read-only Stage 0 HUD alignment & offline open-loop dry_run=True evaluation.

Does NOT instantiate Astribot SDK or send any motion commands to the robot.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ICL_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = ICL_DIR / "astribot_s1_deployment" / "scripts"
if str(ICL_DIR) not in sys.path:
    sys.path.insert(0, str(ICL_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from deploy_client_example import AstribotS1HttpClient, c34_to_s1_sdk
from s1_rollout_runtime import RosStreams

SERVER_URL = "http://127.0.0.1:8095"
OUT_DIR = ICL_DIR / "stage0_out"

EVAL_CASES = [
    ("pnp_0827_ep000016", "cola can", 2.0),
    ("pnp_0827_ep000016", "cola can", 2.5),
    ("pnp_0827_ep000056", "corn", 2.0),
    ("pnp_0827_ep000056", "corn", 2.5),
    ("pnp_0827_ep000360", "plush carrot", 2.0),
]


def _decode_b64_to_bgr_and_rgb(b64_str: str) -> tuple[np.ndarray, np.ndarray]:
    raw = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode ROS image bytes")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return bgr, rgb


def _summarize_arm_traj(pts: np.ndarray) -> dict[str, Any]:
    """Summarize `(T, 3)` arm trajectory in meters / cm."""
    diffs = np.diff(pts, axis=0)
    step_dists_cm = np.linalg.norm(diffs, axis=-1) * 100.0 if len(diffs) > 0 else np.zeros((0,))
    delta_cm = (pts[-1] - pts[0]) * 100.0
    return {
        "start_xyz_m": [round(float(x), 4) for x in pts[0]],
        "end_xyz_m": [round(float(x), 4) for x in pts[-1]],
        "delta_xyz_cm": [round(float(x), 2) for x in delta_cm],
        "disp_cm": round(float(np.linalg.norm(delta_cm)), 2),
        "path_len_cm": round(float(step_dists_cm.sum()), 2),
        "max_step_cm": round(float(step_dists_cm.max()) if len(step_dists_cm) else 0.0, 2),
    }


def _summarize_chunk(pred: np.ndarray, init_c34: np.ndarray, cmd34: np.ndarray) -> dict[str, Any]:
    return {
        "shape": list(pred.shape),
        "cmd34_chunk_max_diff_from_init": float(np.max(np.abs(cmd34 - init_c34[None, :]))),
        "left_arm": _summarize_arm_traj(pred[:, 9:12]),
        "right_arm": _summarize_arm_traj(pred[:, 19:22]),
        "left_gripper": {
            "start": round(float(pred[0, 18]), 2),
            "min": round(float(pred[:, 18].min()), 2),
            "max": round(float(pred[:, 18].max()), 2),
            "end": round(float(pred[-1, 18]), 2),
        },
        "right_gripper": {
            "start": round(float(pred[0, 28]), 2),
            "min": round(float(pred[:, 28].min()), 2),
            "max": round(float(pred[:, 28].max()), 2),
            "end": round(float(pred[-1, 28]), 2),
        },
        "locked_slices_max_delta_in_pred": {
            "torso_0_9": float(np.max(np.abs(pred[:, 0:9] - init_c34[None, 0:9]))),
            "head_29_31": float(np.max(np.abs(pred[:, 29:31] - init_c34[None, 29:31]))),
            "chassis_31_34": float(np.max(np.abs(pred[:, 31:34] - init_c34[None, 31:34]))),
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Capturing read-only ROS1 snapshot (cartesian29 + 3 cameras)...", flush=True)
    streams = RosStreams(state_space="cartesian29")
    try:
        obs = streams.capture(timeout=10.0, include_images=True)
    finally:
        streams.close()

    state29 = np.asarray(obs["state"], dtype=np.float32)
    joint25 = np.asarray(obs["capture"]["joint_state"], dtype=np.float32)
    cur_c34 = np.concatenate([state29, joint25[23:25], joint25[0:3]], axis=0).astype(np.float32)
    sdk_pose = c34_to_s1_sdk(cur_c34)

    state_summary = {
        "capture_wall_time": obs["capture"]["wall_time"],
        "receipt_skew_s": round(float(obs["capture"]["receipt_skew_s"]), 4),
        "torso_xyz_m": [round(float(x), 4) for x in cur_c34[0:3]],
        "left_arm_xyz_m": [round(float(x), 4) for x in cur_c34[9:12]],
        "left_gripper": round(float(cur_c34[18]), 2),
        "right_arm_xyz_m": [round(float(x), 4) for x in cur_c34[19:22]],
        "right_gripper": round(float(cur_c34[28]), 2),
        "head2_rad": [round(float(x), 4) for x in cur_c34[29:31]],
        "chassis3": [round(float(x), 4) for x in cur_c34[31:34]],
        "manual_ref_sec3_2": {
            "torso_xyz_m": [0.19, 0.0, 1.255],
            "head2_rad": [-0.001, 0.908],
            "left_y_range_m": [0.20, 0.30],
            "right_y_range_m": [-0.24, -0.13],
            "arms_z_range_m": [0.86, 0.94],
        },
        "sdk_pose7": {
            "torso_pose7": [round(float(x), 5) for x in sdk_pose["torso_pose7"]],
            "left_arm_pose7": [round(float(x), 5) for x in sdk_pose["left_arm_pose7"]],
            "right_arm_pose7": [round(float(x), 5) for x in sdk_pose["right_arm_pose7"]],
        },
        "cur_c34": [float(x) for x in cur_c34],
    }
    (OUT_DIR / "current_state.json").write_text(
        json.dumps(state_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"  torso={state_summary['torso_xyz_m']} | head2={state_summary['head2_rad']} | "
        f"L={state_summary['left_arm_xyz_m']} (g={state_summary['left_gripper']}) | "
        f"R={state_summary['right_arm_xyz_m']} (g={state_summary['right_gripper']})",
        flush=True,
    )

    cam_map = {
        "cam_high": "head.jpg",
        "cam_left_wrist": "left_wrist.jpg",
        "cam_right_wrist": "right_wrist.jpg",
    }
    rgbs: dict[str, np.ndarray] = {}
    for key, fname in cam_map.items():
        bgr, rgb = _decode_b64_to_bgr_and_rgb(obs["images"][key])
        cv2.imwrite(str(OUT_DIR / fname), bgr)
        rgbs[key] = rgb
        print(f"  saved {fname}: shape={rgb.shape}", flush=True)

    head_rgb = rgbs["cam_high"]
    left_rgb = rgbs["cam_left_wrist"]
    right_rgb = rgbs["cam_right_wrist"]

    print("[2/4] Connecting to inference server & generating HUD overlay...", flush=True)
    client = AstribotS1HttpClient(SERVER_URL, timeout=60.0)
    health_init = client.health()

    hud_rgb, hud_metrics = client.hud(head_rgb)
    cv2.imwrite(str(OUT_DIR / "hud_overlay.jpg"), cv2.cvtColor(hud_rgb, cv2.COLOR_RGB2BGR))
    print(f"  HUD metrics: {json.dumps(hud_metrics, ensure_ascii=False)}", flush=True)

    print("[3/4] Running offline open-loop dry_run=True evaluations...", flush=True)
    results: list[dict[str, Any]] = []
    pred_endpoints: dict[str, dict[str, np.ndarray]] = {}

    try:
        for uid, obj_label, cfg in EVAL_CASES:
            sp_res = client.set_prompt(episode_uid=uid, prompt_cfg_scale=cfg)
            rst_res = client.reset(
                cur_c34, prompt_cfg_scale=cfg, exec_horizon=15, dry_run=True
            )

            cmd0, info0 = client.step_chunk(
                head_rgb, left_rgb, right_rgb, cur_c34, frame_step=0
            )
            has_pred0 = info0.get("predicted_cmd34_chunk") is not None
            pred0 = np.asarray(
                info0["predicted_cmd34_chunk"] if has_pred0 else cmd0, dtype=np.float32
            )

            cmd1, info1 = client.step_chunk(
                head_rgb, left_rgb, right_rgb, cur_c34, frame_step=15
            )
            has_pred1 = info1.get("predicted_cmd34_chunk") is not None
            pred1 = np.asarray(
                info1["predicted_cmd34_chunk"] if has_pred1 else cmd1, dtype=np.float32
            )

            sum0 = _summarize_chunk(pred0, cur_c34, cmd0)
            sum1 = _summarize_chunk(pred1, cur_c34, cmd1)

            tag = f"{uid}_cfg{cfg}"
            pred_endpoints[tag] = {
                "left_end": pred0[-1, 9:12].copy(),
                "right_end": pred0[-1, 19:22].copy(),
            }

            entry = {
                "episode_uid": uid,
                "object_label": obj_label,
                "prompt_cfg_scale": cfg,
                "set_prompt_active": sp_res.get("active_prompt"),
                "reset_dry_run": rst_res.get("dry_run"),
                "info_keys": sorted(list(info0.keys())),
                "used_predicted_cmd34_chunk": bool(has_pred0),
                "chunk0": {
                    "latency_ms": info0.get("latency_ms"),
                    "locked_max_delta": info0.get("locked_max_delta"),
                    "max_step_jump_cm": info0.get("max_step_jump_cm"),
                    "dry_run": info0.get("dry_run"),
                    **sum0,
                },
                "chunk1_step15": {
                    "latency_ms": info1.get("latency_ms"),
                    "locked_max_delta": info1.get("locked_max_delta"),
                    "max_step_jump_cm": info1.get("max_step_jump_cm"),
                    "dry_run": info1.get("dry_run"),
                    **sum1,
                },
            }
            results.append(entry)
            print(
                f"  [{obj_label:12s} | {uid} | cfg={cfg}] "
                f"lat={info0.get('latency_ms')}ms | locked={info0.get('locked_max_delta')} | "
                f"jump={info0.get('max_step_jump_cm')}cm | "
                f"L_delta_cm={sum0['left_arm']['delta_xyz_cm']} R_delta_cm={sum0['right_arm']['delta_xyz_cm']} | "
                f"Lg={sum0['left_gripper']['start']}->{sum0['left_gripper']['end']} "
                f"Rg={sum0['right_gripper']['start']}->{sum0['right_gripper']['end']}",
                flush=True,
            )
    finally:
        print("[4/4] Restoring default prompt pnp_0827_ep000016 (cfg=2.0, dry_run=True)...", flush=True)
        client.set_prompt(episode_uid="pnp_0827_ep000016", prompt_cfg_scale=2.0)
        client.reset(cur_c34, prompt_cfg_scale=2.0, exec_horizon=15, dry_run=True)

    pairwise_sep_cm: dict[str, dict[str, float]] = {}
    pairs = [
        ("cola_vs_corn_cfg2.0", "pnp_0827_ep000016_cfg2.0", "pnp_0827_ep000056_cfg2.0"),
        ("cola_vs_corn_cfg2.5", "pnp_0827_ep000016_cfg2.5", "pnp_0827_ep000056_cfg2.5"),
        ("cola_vs_carrot_cfg2.0", "pnp_0827_ep000016_cfg2.0", "pnp_0827_ep000360_cfg2.0"),
        ("corn_vs_carrot_cfg2.0", "pnp_0827_ep000056_cfg2.0", "pnp_0827_ep000360_cfg2.0"),
    ]
    for name, k1, k2 in pairs:
        if k1 in pred_endpoints and k2 in pred_endpoints:
            l_diff = float(np.linalg.norm(pred_endpoints[k1]["left_end"] - pred_endpoints[k2]["left_end"]) * 100.0)
            r_diff = float(np.linalg.norm(pred_endpoints[k1]["right_end"] - pred_endpoints[k2]["right_end"]) * 100.0)
            pairwise_sep_cm[name] = {
                "left_end_diff_cm": round(l_diff, 2),
                "right_end_diff_cm": round(r_diff, 2),
            }
            print(f"  Pairwise separation [{name}]: L={l_diff:.2f} cm, R={r_diff:.2f} cm", flush=True)

    report = {
        "server_health_initial": health_init,
        "state_summary": state_summary,
        "hud_metrics": hud_metrics,
        "evaluations": results,
        "pairwise_endpoint_separation_cm": pairwise_sep_cm,
    }
    (OUT_DIR / "eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Done. Report saved to {OUT_DIR / 'eval_report.json'}", flush=True)


if __name__ == "__main__":
    main()
