#!/usr/bin/env python3
"""Astribot S1 Teleop Demonstration Collection Studio (Tier A 1-Shot + Tier B Counterfactual HDF5).

Produces HDF5 files 100% compatible with `fastwam_astribot_real/data.py` & `s1_contract.py`,
with automatic Train / Held-Out anti-leakage enforcement and 5-rule automated quality checks.
"""
from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np

ICL_DIR = Path(__file__).resolve().parent.parent
TELEOP_DATASET_DIR = ICL_DIR / "teleop_dataset"
MANIFEST_FILE = TELEOP_DATASET_DIR / "manifest.jsonl"

TRAIN_OBJECT_IDS: set[str] = {
    "cola_can",
    "corn",
    "plush_carrot",
    "croissant",
    "donut",
    "pumpkin",
}

TIER_A_SLOTS: list[dict[str, Any]] = [
    {
        "slot_id": "a_cola",
        "object_id": "cola_can",
        "label": "红色可乐罐 (Seen 主力)",
        "source_mode": "teleop",
        "group": "Seen 主力 (3条)",
        "split": "held_out_unseen",
        "target": 1,
        "guide": "同桌摆 2-3 个干扰物，遥操 S1 抓可乐进圆编织篮（5-8s）；测试时换位置验证。",
    },
    {
        "slot_id": "a_corn",
        "object_id": "corn",
        "label": "黄色玉米 (Seen 主力)",
        "source_mode": "teleop",
        "group": "Seen 主力 (3条)",
        "split": "held_out_unseen",
        "target": 1,
        "guide": "同桌摆 2-3 个干扰物，遥操 S1 抓玉米进圆编织篮（5-8s）。",
    },
    {
        "slot_id": "a_carrot",
        "object_id": "plush_carrot",
        "label": "毛绒胡萝卜 (Seen 主力)",
        "source_mode": "teleop",
        "group": "Seen 主力 (3条)",
        "split": "held_out_unseen",
        "target": 1,
        "guide": "同桌摆 2-3 个干扰物，遥操 S1 抓胡萝卜进圆编织篮（5-8s）。",
    },
    {
        "slot_id": "a_banana",
        "object_id": "plush_banana",
        "label": "毛绒香蕉 × 圆篮 (Unseen 组合)",
        "source_mode": "teleop",
        "group": "Unseen 组合 (1条)",
        "split": "held_out_unseen",
        "target": 1,
        "guide": "带 1 个干扰物，遥操抓香蕉进圆篮；严格禁入训练集。",
    },
    {
        "slot_id": "a_unseen_1",
        "object_id": "unseen_obj_1",
        "label": "全新未见物体 #1 (如水杯/瓶)",
        "source_mode": "teleop",
        "group": "Novel Object (2条)",
        "split": "held_out_unseen",
        "target": 1,
        "guide": "拿 1 个训练集中从未出现的新物体 + 可乐干扰物，遥操录 1 条（6s）。",
    },
    {
        "slot_id": "a_unseen_2",
        "object_id": "unseen_obj_2",
        "label": "全新未见物体 #2 (如订书机/玩具)",
        "source_mode": "teleop",
        "group": "Novel Object (2条)",
        "split": "held_out_unseen",
        "target": 1,
        "guide": "拿第 2 个全新物体 + 干扰物，遥操录 1 条（6s）。",
    },
    {
        "slot_id": "a_r3_cola",
        "object_id": "human_r3_cola",
        "label": "纯人手 R3 · 可乐进篮",
        "source_mode": "human_r3",
        "group": "纯人手 R3 (2条)",
        "split": "held_out_unseen",
        "target": 1,
        "guide": "机器人停在初始位不动，只用人手在头相机视野内把可乐放进篮子（5-7s）。",
    },
    {
        "slot_id": "a_r3_carrot",
        "object_id": "human_r3_carrot",
        "label": "纯人手 R3 · 胡萝卜进篮",
        "source_mode": "human_r3",
        "group": "纯人手 R3 (2条)",
        "split": "held_out_unseen",
        "target": 1,
        "guide": "机器人停在初始位不动，人手把胡萝卜放进篮子（5-7s）。",
    },
]

TIER_B_TRAIN_OBJECTS: list[dict[str, Any]] = [
    {"object_id": "cola_can", "label": "红色可乐罐 (cola can)", "target": 10},
    {"object_id": "corn", "label": "黄色玉米 (corn)", "target": 10},
    {"object_id": "plush_carrot", "label": "毛绒胡萝卜 (plush carrot)", "target": 10},
    {"object_id": "croissant", "label": "可颂 (croissant)", "target": 10},
    {"object_id": "donut", "label": "甜甜圈 (donut)", "target": 10},
]

HELD_OUT_OBJECTS: list[dict[str, Any]] = [
    {"object_id": "plush_banana", "label": "黄色毛绒香蕉 (Held-Out 组合)"},
    {"object_id": "unseen_obj_1", "label": "全新未见物体 #1 (Held-Out)"},
    {"object_id": "unseen_obj_2", "label": "全新未见物体 #2 (Held-Out)"},
    {"object_id": "human_r3_cola", "label": "纯人手 R3 · 可乐 (0训练)"},
    {"object_id": "human_r3_carrot", "label": "纯人手 R3 · 胡萝卜 (0训练)"},
]

REQUIRED_HDF5_DATASETS: tuple[str, ...] = (
    "time",
    "images_dict/head/rgb",
    "images_dict/head/rgb_size",
    "images_dict/left/rgb",
    "images_dict/left/rgb_size",
    "images_dict/right/rgb",
    "images_dict/right/rgb_size",
    "poses_dict/astribot_torso",
    "poses_dict/astribot_arm_left",
    "poses_dict/astribot_gripper_left",
    "poses_dict/astribot_arm_right",
    "poses_dict/astribot_gripper_right",
    "command_poses_dict/astribot_torso",
    "command_poses_dict/astribot_arm_left",
    "command_poses_dict/astribot_gripper_left",
    "command_poses_dict/astribot_arm_right",
    "command_poses_dict/astribot_gripper_right",
    "joints_dict/joints_position_state",
    "joints_dict/joints_position_command",
)


def resolve_safe_split(tier: str, object_id: str, source_mode: str) -> str:
    """Enforce anti-leakage split: held-out objects, human_r3, and tier_a never enter `train/`."""
    if source_mode == "human_r3":
        return "held_out_unseen"
    if object_id not in TRAIN_OBJECT_IDS:
        return "held_out_unseen"
    if tier == "tier_a":
        return "held_out_unseen"
    return "train"


def _write_jpeg_stream_dataset(group: h5py.Group, jpeg_list: list[bytes]) -> None:
    sizes = np.array([len(b) for b in jpeg_list], dtype=np.int64)
    joined = b"".join(jpeg_list)
    arr = np.frombuffer(joined, dtype=np.uint8)
    group.create_dataset("rgb", data=arr, dtype=np.uint8)
    group.create_dataset("rgb_size", data=sizes, dtype=np.int64)


def validate_episode_quality(
    *,
    hdf5_path: Path,
    times: np.ndarray,
    torso_poses: np.ndarray,
    larm_poses: np.ndarray,
    rarm_poses: np.ndarray,
    joints_state: np.ndarray,
    source_mode: str,
) -> dict[str, Any]:
    """Run the 5 hard-spec QA checks aligned with data.py and s1_contract.py."""
    n = int(len(times))
    duration_s = float(times[-1] - times[0]) if n > 1 else 0.0
    duration_ok = (4.8 <= duration_s <= 8.5) and (140 <= n <= 260)

    # 2. Torso locked (< 1 mm std, < 3 mm max drift)
    t_xyz = torso_poses[:, :3] * 1000.0
    torso_std_mm = float(np.linalg.norm(np.std(t_xyz, axis=0)))
    torso_drift_mm = float(np.max(np.linalg.norm(t_xyz - t_xyz[0:1], axis=1)))
    torso_locked_ok = (torso_std_mm < 1.0) and (torso_drift_mm < 3.0)

    # 3. Head & Chassis locked
    head2 = joints_state[:, 23:25]
    head_drift_rad = float(np.max(np.abs(head2 - head2[0:1])))
    ch_xy_mm = joints_state[:, 0:2] * 1000.0
    chassis_drift_mm = float(np.max(np.linalg.norm(ch_xy_mm - ch_xy_mm[0:1], axis=1)))
    head_chassis_locked_ok = (head_drift_rad < 0.03) and (chassis_drift_mm < 5.0)

    # 4. Motion pacing (starts within 1.0s, doesn't hover idle > 2.5s at tail)
    if source_mode == "human_r3":
        motion_pacing_ok = True
        pacing_note = "human_r3 (人手视频不要求机械臂移动)"
    else:
        l_disp = np.linalg.norm((larm_poses[:, :3] - larm_poses[0:1, :3]) * 100.0, axis=1)
        r_disp = np.linalg.norm((rarm_poses[:, :3] - rarm_poses[0:1, :3]) * 100.0, axis=1)
        max_disp_t = np.maximum(l_disp, r_disp)
        first_sec_idx = min(n - 1, 30)
        early_disp_cm = float(np.max(max_disp_t[: first_sec_idx + 1]))

        l_end_dist = np.linalg.norm((larm_poses[:, :3] - larm_poses[-1:, :3]) * 100.0, axis=1)
        r_end_dist = np.linalg.norm((rarm_poses[:, :3] - rarm_poses[-1:, :3]) * 100.0, axis=1)
        tail_active_mask = np.maximum(l_end_dist, r_end_dist) > 0.5
        if np.any(tail_active_mask):
            last_move_idx = int(np.where(tail_active_mask)[0][-1])
            tail_idle_s = float(times[-1] - times[last_move_idx])
        else:
            tail_idle_s = duration_s
        motion_pacing_ok = (early_disp_cm >= 1.0) and (tail_idle_s <= 2.5)
        pacing_note = f"起手1s位移={early_disp_cm:.1f}cm, 末尾静止={tail_idle_s:.2f}s"

    # 5. HDF5 readback compatibility with data.py
    hdf5_ok = False
    hdf5_err = None
    try:
        with h5py.File(hdf5_path, "r") as hf:
            for key in REQUIRED_HDF5_DATASETS:
                if key not in hf:
                    raise KeyError(f"Missing {key}")
            for cam in ("head", "left", "right"):
                sizes = hf[f"images_dict/{cam}/rgb_size"][:].astype(np.int64)
                ds = hf[f"images_dict/{cam}/rgb"]
                if len(sizes) != n:
                    raise ValueError(f"{cam} size mismatch {len(sizes)} != {n}")
                offsets = np.concatenate([[0], np.cumsum(sizes)])
                for check_i in (0, n // 2, n - 1):
                    buf = ds[offsets[check_i] : offsets[check_i + 1]]
                    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    if img is None:
                        raise ValueError(f"Decode failed on {cam} frame {check_i}")
        hdf5_ok = True
    except Exception as exc:
        hdf5_err = str(exc)

    checks = {
        "duration_ok": {
            "passed": duration_ok,
            "detail": f"{duration_s:.2f}s / {n}f (要求 5-8s / 150-240f)",
        },
        "torso_locked_ok": {
            "passed": torso_locked_ok,
            "detail": f"std={torso_std_mm:.3f}mm, drift={torso_drift_mm:.3f}mm (<1mm)",
        },
        "head_chassis_locked_ok": {
            "passed": head_chassis_locked_ok,
            "detail": f"head={head_drift_rad:.4f}rad, chassis={chassis_drift_mm:.2f}mm",
        },
        "motion_pacing_ok": {
            "passed": motion_pacing_ok,
            "detail": pacing_note,
        },
        "hdf5_readback_ok": {
            "passed": hdf5_ok,
            "detail": "data.py 19项键与JPEG切片校验通过" if hdf5_ok else f"失败: {hdf5_err}",
        },
    }
    passed_count = sum(1 for v in checks.values() if v["passed"])
    return {
        "all_passed": passed_count == len(checks),
        "passed_count": passed_count,
        "total_checks": len(checks),
        "duration_s": round(duration_s, 2),
        "frames": n,
        "torso_std_mm": round(torso_std_mm, 4),
        "checks": checks,
    }


class TeleopCollector:
    def __init__(self, demos_dir: Path) -> None:
        self.demos_dir = Path(demos_dir)
        TELEOP_DATASET_DIR.mkdir(parents=True, exist_ok=True)
        (TELEOP_DATASET_DIR / "train").mkdir(parents=True, exist_ok=True)
        (TELEOP_DATASET_DIR / "held_out_unseen").mkdir(parents=True, exist_ok=True)

    def save_teleop_episode(
        self,
        *,
        tier: str,
        object_id: str,
        layout_id: str,
        source_mode: str,
        times: np.ndarray,
        head_jpegs: list[bytes],
        left_jpegs: list[bytes],
        right_jpegs: list[bytes],
        torso_state7: np.ndarray,
        larm_state7: np.ndarray,
        lgrip_state1: np.ndarray,
        rarm_state7: np.ndarray,
        rgrip_state1: np.ndarray,
        torso_cmd7: np.ndarray,
        larm_cmd7: np.ndarray,
        lgrip_cmd1: np.ndarray,
        rarm_cmd7: np.ndarray,
        rgrip_cmd1: np.ndarray,
        joints_state25: np.ndarray,
        joints_cmd25: np.ndarray,
        also_register_prompt: bool = True,
        synthetic: bool = False,
    ) -> dict[str, Any]:
        split = resolve_safe_split(tier, object_id, source_mode)
        ep_dir = TELEOP_DATASET_DIR / split / object_id
        ep_dir.mkdir(parents=True, exist_ok=True)

        ts_tag = time.strftime("%Y%m%d_%H%M%S")
        ep_id = f"{'syn_' if synthetic else ''}ep_{ts_tag}_{uuid.uuid4().hex[:4]}"
        hdf5_path = ep_dir / f"{ep_id}.hdf5"
        mp4_path = ep_dir / f"{ep_id}_head.mp4"
        meta_path = ep_dir / f"{ep_id}_meta.json"

        with h5py.File(hdf5_path, "w") as hf:
            hf.create_dataset("time", data=np.asarray(times, dtype=np.float64))
            imgs = hf.create_group("images_dict")
            _write_jpeg_stream_dataset(imgs.create_group("head"), head_jpegs)
            _write_jpeg_stream_dataset(imgs.create_group("left"), left_jpegs)
            _write_jpeg_stream_dataset(imgs.create_group("right"), right_jpegs)

            poses = hf.create_group("poses_dict")
            poses.create_dataset("astribot_torso", data=np.asarray(torso_state7, dtype=np.float32))
            poses.create_dataset("astribot_arm_left", data=np.asarray(larm_state7, dtype=np.float32))
            poses.create_dataset("astribot_gripper_left", data=np.asarray(lgrip_state1, dtype=np.float32).reshape(-1, 1))
            poses.create_dataset("astribot_arm_right", data=np.asarray(rarm_state7, dtype=np.float32))
            poses.create_dataset("astribot_gripper_right", data=np.asarray(rgrip_state1, dtype=np.float32).reshape(-1, 1))

            cmds = hf.create_group("command_poses_dict")
            cmds.create_dataset("astribot_torso", data=np.asarray(torso_cmd7, dtype=np.float32))
            cmds.create_dataset("astribot_arm_left", data=np.asarray(larm_cmd7, dtype=np.float32))
            cmds.create_dataset("astribot_gripper_left", data=np.asarray(lgrip_cmd1, dtype=np.float32).reshape(-1, 1))
            cmds.create_dataset("astribot_arm_right", data=np.asarray(rarm_cmd7, dtype=np.float32))
            cmds.create_dataset("astribot_gripper_right", data=np.asarray(rgrip_cmd1, dtype=np.float32).reshape(-1, 1))

            jnts = hf.create_group("joints_dict")
            jnts.create_dataset("joints_position_state", data=np.asarray(joints_state25, dtype=np.float32))
            jnts.create_dataset("joints_position_command", data=np.asarray(joints_cmd25, dtype=np.float32))

        # Write 1280x720 @ 30fps head MP4 for 1-Shot prompt usage & preview
        writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
        try:
            for jb in head_jpegs:
                bgr = cv2.imdecode(np.frombuffer(jb, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is not None:
                    if bgr.shape[:2] != (720, 1280):
                        bgr = cv2.resize(bgr, (1280, 720))
                    writer.write(bgr)
        finally:
            writer.release()

        qa = validate_episode_quality(
            hdf5_path=hdf5_path,
            times=np.asarray(times, dtype=np.float64),
            torso_poses=np.asarray(torso_state7, dtype=np.float32),
            larm_poses=np.asarray(larm_state7, dtype=np.float32),
            rarm_poses=np.asarray(rarm_state7, dtype=np.float32),
            joints_state=np.asarray(joints_state25, dtype=np.float32),
            source_mode=source_mode,
        )

        prompt_demo_name = None
        if also_register_prompt and mp4_path.is_file():
            prompt_demo_name = f"{object_id}_{layout_id}_{ep_id}.mp4"
            shutil.copy2(mp4_path, self.demos_dir / prompt_demo_name)

        record = {
            "ep_id": ep_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "tier": tier,
            "split": split,
            "object_id": object_id,
            "layout_id": layout_id,
            "source_mode": source_mode,
            "synthetic": synthetic,
            "frames": qa["frames"],
            "duration_s": qa["duration_s"],
            "hdf5_rel": f"{split}/{object_id}/{ep_id}.hdf5",
            "head_mp4_rel": f"teleop/{split}/{object_id}/{ep_id}_head.mp4",
            "prompt_demo_name": prompt_demo_name,
            "hdf5_kb": round(hdf5_path.stat().st_size / 1024.0, 1),
            "qa": qa,
        }
        meta_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with MANIFEST_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def generate_synthetic_episode(
        self,
        *,
        tier: str = "tier_b",
        object_id: str = "cola_can",
        layout_id: str = "layout_01",
        source_mode: str = "teleop",
        also_register_prompt: bool = False,
    ) -> dict[str, Any]:
        """Generate a realistic 6s (180-frame @ 30 Hz) synthetic S1 pick-and-place episode for offline testing."""
        n = 180
        fps = 30.0
        times = np.arange(n, dtype=np.float64) / fps

        torso7 = np.tile(np.array([0.19, 0.0, 1.255, 0.0, 0.083, 0.0, 0.9965], dtype=np.float32), (n, 1))
        larm7 = np.tile(np.array([0.34, 0.25, 0.87, 0.0, 0.0, 0.707, 0.707], dtype=np.float32), (n, 1))
        rarm7 = np.tile(np.array([0.34, -0.20, 0.87, 0.0, 0.0, 0.707, 0.707], dtype=np.float32), (n, 1))
        lgrip = np.zeros((n, 1), dtype=np.float32)
        rgrip = np.zeros((n, 1), dtype=np.float32)

        if source_mode != "human_r3":
            # Active arm moves smoothly between 0.3s and 5.3s (150 frames), releases gripper near 4.5s
            t_norm = np.clip((times - 0.3) / 5.0, 0.0, 1.0)
            arc = np.sin(t_norm * np.pi)
            use_left = object_id in ("corn", "plush_carrot", "plush_banana")
            active_arm = larm7 if use_left else rarm7
            active_grip = lgrip if use_left else rgrip
            active_arm[:, 0] += (0.16 * arc).astype(np.float32)
            active_arm[:, 1] += ((-0.12 if use_left else 0.12) * t_norm * (1.0 - 0.3 * t_norm)).astype(np.float32)
            active_arm[:, 2] += (-0.05 * np.sin(t_norm * np.pi * 2.0)).astype(np.float32)
            close_mask = (times >= 2.2) & (times <= 4.4)
            active_grip[close_mask, 0] = 82.0

        joints_state = np.zeros((n, 25), dtype=np.float32)
        joints_state[:, 23] = -0.001
        joints_state[:, 24] = 0.908
        joints_cmd = joints_state.copy()

        head_jpegs: list[bytes] = []
        left_jpegs: list[bytes] = []
        right_jpegs: list[bytes] = []
        base_h = np.full((720, 1280, 3), (38, 44, 54), dtype=np.uint8)
        cv2.rectangle(base_h, (460, 180), (820, 440), (140, 125, 105), 3)
        base_w = np.full((360, 640, 3), (30, 36, 44), dtype=np.uint8)

        for i in range(n):
            fh = base_h.copy()
            cx = int(640 + 180 * np.sin(2.0 * np.pi * i / n))
            cy = int(380 - 90 * np.sin(np.pi * i / n))
            cv2.circle(fh, (cx, cy), 22, (40, 60, 220), -1)
            cv2.putText(fh, f"SYN {object_id} {layout_id} f={i}/{n}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 235, 250), 2)
            ok_h, bh = cv2.imencode(".jpg", fh, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            head_jpegs.append(bh.tobytes())

            fw = base_w.copy()
            cv2.putText(fw, f"WRIST f={i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 220, 240), 2)
            _, bw = cv2.imencode(".jpg", fw, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            left_jpegs.append(bw.tobytes())
            right_jpegs.append(bw.tobytes())

        return self.save_teleop_episode(
            tier=tier,
            object_id=object_id,
            layout_id=layout_id,
            source_mode=source_mode,
            times=times,
            head_jpegs=head_jpegs,
            left_jpegs=left_jpegs,
            right_jpegs=right_jpegs,
            torso_state7=torso7,
            larm_state7=larm7,
            lgrip_state1=lgrip,
            rarm_state7=rarm7,
            rgrip_state1=rgrip,
            torso_cmd7=torso7,
            larm_cmd7=larm7,
            lgrip_cmd1=lgrip,
            rarm_cmd7=rarm7,
            rgrip_cmd1=rgrip,
            joints_state25=joints_state,
            joints_cmd25=joints_cmd,
            also_register_prompt=also_register_prompt,
            synthetic=True,
        )

    def list_episodes(self, limit: int = 200) -> list[dict[str, Any]]:
        if not MANIFEST_FILE.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in MANIFEST_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        return list(reversed(rows[-limit:]))

    def delete_episode(self, ep_id: str) -> None:
        safe_id = Path(ep_id).name
        if not MANIFEST_FILE.exists():
            raise FileNotFoundError(f"Episode not found: {safe_id}")
        lines = MANIFEST_FILE.read_text(encoding="utf-8").splitlines()
        kept: list[str] = []
        removed: dict[str, Any] | None = None
        for line in lines:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("ep_id") == safe_id:
                removed = rec
            else:
                kept.append(json.dumps(rec, ensure_ascii=False))
        if removed is None:
            raise FileNotFoundError(f"Episode not found: {safe_id}")
        MANIFEST_FILE.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")

        ep_dir = TELEOP_DATASET_DIR / removed["split"] / removed["object_id"]
        for suffix in (f"{safe_id}.hdf5", f"{safe_id}_head.mp4", f"{safe_id}_meta.json"):
            p = ep_dir / suffix
            if p.is_file():
                p.unlink()
        if removed.get("prompt_demo_name"):
            dp = self.demos_dir / Path(removed["prompt_demo_name"]).name
            if dp.is_file():
                dp.unlink()

    def get_plan_summary(self) -> dict[str, Any]:
        eps = self.list_episodes(limit=1000)
        tier_a_counts: dict[str, int] = {}
        tier_b_train_counts: dict[str, int] = {o["object_id"]: 0 for o in TIER_B_TRAIN_OBJECTS}
        layout_counts: dict[str, list[str]] = {}

        for e in eps:
            oid = e.get("object_id", "")
            if e.get("tier") == "tier_a":
                tier_a_counts[oid] = tier_a_counts.get(oid, 0) + 1
            if e.get("split") == "train" and oid in tier_b_train_counts:
                tier_b_train_counts[oid] += 1
                lid = e.get("layout_id") or "layout_01"
                layout_counts.setdefault(lid, []).append(oid)

        return {
            "dataset_dir": str(TELEOP_DATASET_DIR),
            "tier_a_slots": [
                {**s, "collected": tier_a_counts.get(s["object_id"], 0)} for s in TIER_A_SLOTS
            ],
            "tier_b_train_objects": [
                {**o, "collected": tier_b_train_counts.get(o["object_id"], 0)} for o in TIER_B_TRAIN_OBJECTS
            ],
            "held_out_objects": HELD_OUT_OBJECTS,
            "layout_counts": layout_counts,
            "total_train": sum(1 for e in eps if e.get("split") == "train"),
            "total_held_out": sum(1 for e in eps if e.get("split") == "held_out_unseen"),
            "episodes": eps[:60],
        }
