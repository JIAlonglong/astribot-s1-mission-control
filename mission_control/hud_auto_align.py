from __future__ import annotations

import math
import time
from typing import Any, Callable

import cv2
import numpy as np

from deploy_client_example import AstribotS1HttpClient, s1_sdk_to_c34
if __package__:
    from .projection import project_sdk_points_to_head_uv
    from .s1_ik import solve_shifted_init_pose
else:
    from projection import project_sdk_points_to_head_uv
    from s1_ik import solve_shifted_init_pose


DEFAULT_DX_BOUNDS = (-3.0, 3.0)
DEFAULT_DY_BOUNDS = (-4.0, 4.0)


def hud_scores(metrics):
    overall = float(metrics.get("overall_alignment_score", 0.0))
    regions = metrics.get("regions", [])
    goal = next((float(r["score"]) for r in regions if r.get("role") == "goal"), overall)
    pick = next((float(r["score"]) for r in regions if r.get("role") == "pick"), None)
    return goal, overall, pick


def estimate_optimal_align_shift(
    live_rgb: np.ndarray,
    cur_c34: np.ndarray,
    base_targets: dict[str, list[float]],
    base_pose_info: dict[str, Any],
    server_url: str,
    *,
    objective: str = "goal",
    dx_bounds: tuple[float, float] = DEFAULT_DX_BOUNDS,
    dy_bounds: tuple[float, float] = DEFAULT_DY_BOUNDS,
    dz_bounds: tuple[float, float] = (-2.0, 4.0),
    plane_z_m: float = 0.85,
    center_offset_cm: tuple[float, float, float] | None = None,
    local_radius_cm: float | None = None,
    current_offset_cm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    stop_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    if objective not in ("goal", "overall"):
        raise ValueError("Expected goal or overall")
    bounds = (dx_bounds, dy_bounds, dz_bounds)
    if any(not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi) for lo, hi in bounds):
        raise ValueError("Invalid alignment bounds")
    client = AstribotS1HttpClient(server_url, timeout=15.0)
    pts3d = np.array([[0.35, 0.25, plane_z_m], [0.75, 0.25, plane_z_m],
                      [0.75, -0.25, plane_z_m], [0.35, -0.25, plane_z_m]], dtype=np.float64)

    def project(c34):
        uv = project_sdk_points_to_head_uv(pts3d, c34)
        if any(p is None for p in uv):
            return None
        return np.asarray(uv, dtype=np.float32).reshape(4, 2)

    def check_stop():
        if stop_check is not None and stop_check():
            raise RuntimeError("Auto-align stopped")

    check_stop()
    src4 = project(cur_c34)
    if src4 is None:
        raise RuntimeError("Cannot project all four tabletop corners into the live head camera")
    arm_q = [0, 0, 0.7071, 0.7071]
    c34_base = s1_sdk_to_c34(
        torso7=[*base_pose_info["torso_xyz"], 0, 0, 0, 1],
        larm7=[*base_pose_info["left_xyz"], *arm_q], lgrip1=0.0,
        rarm7=[*base_pose_info["right_xyz"], *arm_q], rgrip1=0.0,
        head2=base_targets.get("astribot_head", base_pose_info.get("head")),
        chassis3=cur_c34[31:34],
    )
    base_hud_rgb, base_metrics = client.hud(live_rgb)
    before_goal, before_overall, before_pick = hud_scores(base_metrics)
    cache = {}
    best = None
    best_hud_rgb = None

    def _eval_candidate(dx, dy, dz):
        nonlocal best, best_hud_rgb
        check_stop()
        key = tuple(max(lo, min(hi, round(float(v), 1)))
                    for v, (lo, hi) in zip((dx, dy, dz), bounds))
        if key in cache:
            return cache[key]
        dx, dy, dz = key
        cache[key] = None
        try:
            ik = solve_shifted_init_pose(base_targets, dx_cm=dx, dy_cm=dy, dz_cm=dz)
        except ValueError:
            return None
        c34_cand = c34_base.copy()
        c34_cand[:3] += np.asarray(key) * 0.01
        dst4 = project(c34_cand)
        if dst4 is None:
            return None
        H = cv2.getPerspectiveTransform(src4, dst4)
        warped_rgb = cv2.warpPerspective(live_rgb, H, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
        check_stop()
        hud_rgb, metrics = client.hud(warped_rgb)
        goal, overall, pick = hud_scores(metrics)
        primary = goal if objective == "goal" else overall
        penalized = primary - 0.0004 * math.sqrt(dx * dx + dy * dy + dz * dz)
        candidate = (penalized, key, goal, overall, pick, ik)
        cache[key] = candidate
        if best is None or penalized > best[0]:
            best, best_hud_rgb = candidate, hud_rgb
        return candidate

    _eval_candidate(0.0, 0.0, 0.0)
    current = _eval_candidate(*current_offset_cm)
    if local_radius_cm is None:
        for dx in (-3.0, -1.5, 0.0, 1.5, 3.0):
            for dz in (-2.0, 0.0, 2.0, 4.0):
                _eval_candidate(dx, 0.0, dz)
        if best is not None:
            dx, _, dz = best[1]
            for dy in (-4.0, -2.0, 0.0, 2.0, 4.0):
                _eval_candidate(dx, dy, dz)
        anchor = best
        steps = (1.0, 0.5)
    else:
        anchor = _eval_candidate(*(center_offset_cm or current_offset_cm)) or current or best
        steps = (float(local_radius_cm), round(float(local_radius_cm) * 0.5, 1))

    if anchor is None:
        raise RuntimeError("No IK-feasible, projectable alignment within bounds")
    for step in steps:
        for axis in (0, 2, 1):
            origin = anchor[1]
            for delta in (-step, step):
                trial = list(origin)
                trial[axis] += delta
                candidate = _eval_candidate(*trial)
                if candidate is not None and candidate[0] > anchor[0]:
                    anchor = candidate
    check_stop()
    _, offset, goal, overall, pick, ik = best
    limits = {}
    for axis, value, (lo, hi) in zip(("dx", "dy", "dz"), offset, bounds):
        limits[axis + "_low"] = value <= lo + 0.5
        limits[axis + "_high"] = value >= hi - 0.5
    guidance = []
    if limits["dx_low"]:
        guidance.append(f"ΔX 已达安全后退上限（{dx_bounds[0]:.1f} cm）：请勿继续后退腰部，直接把桌垫和编织篮整体往远离机器人方向推 3–6 cm")
    if limits["dx_high"]:
        guidance.append(f"ΔX 已达安全前伸上限（{dx_bounds[1]:+.1f} cm）：建议把桌垫和编织篮往机器人方向拉近 3–5 cm")
    if limits["dy_low"] or limits["dy_high"]:
        guidance.append("ΔY 已接近安全限位，请将桌垫和编织篮整体向左或向右微调")
    if limits["dz_low"] or limits["dz_high"]:
        guidance.append(f"ΔZ 已接近安全限位，安全范围为 [{dz_bounds[0]:.1f}, {dz_bounds[1]:.1f}] cm")
    return {
        "before": dict(goal_score=before_goal, overall_score=before_overall, pick_score=before_pick,
                       offset_cm=[round(float(x), 2) for x in current_offset_cm], metrics=base_metrics),
        "recommended": dict(
            dx_cm=offset[0], dy_cm=offset[1], dz_cm=offset[2],
            predicted_goal_score=goal, predicted_overall_score=overall, predicted_pick_score=pick,
            delta_goal=round(goal - before_goal, 4), delta_overall=round(overall - before_overall, 4),
            ik_errors=ik["errors"], torso_xyz=ik["torso_xyz"], left_xyz=ik["left_xyz"],
            right_xyz=ik["right_xyz"], head=ik["head"],
        ),
        "at_ik_limit": limits, "guidance": guidance, "eval_count": len(cache),
        "elapsed_s": round(time.time() - t0, 2), "objective": objective,
        "best_hud_rgb": best_hud_rgb if best_hud_rgb is not None else base_hud_rgb,
    }
