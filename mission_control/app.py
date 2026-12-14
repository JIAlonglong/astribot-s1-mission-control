#!/usr/bin/env python3
"""Flask Web Console & REST/MJPEG API for PureWAM-S1 Mission Control."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from robot_bridge import DEMOS_DIR, PROMPT_CACHE_DIR, ROLLOUTS_DIR, TELEOP_DATASET_DIR, MissionControlBridge

MC_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(MC_DIR / "templates"),
    static_folder=str(MC_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB max mp4 upload

bridge: MissionControlBridge | None = None


def _b() -> MissionControlBridge:
    assert bridge is not None, "Bridge not initialized"
    return bridge


def _err(exc: Exception, code: int = 400):
    return jsonify({"ok": False, "error": str(exc)}), code


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/stream/head")
def stream_head():
    return Response(
        _b().mjpeg_stream("cam_high"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/stream/left_wrist")
def stream_left_wrist():
    return Response(
        _b().mjpeg_stream("cam_left_wrist"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/stream/right_wrist")
def stream_right_wrist():
    return Response(
        _b().mjpeg_stream("cam_right_wrist"),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/stream/video_loop")
def stream_video_loop():
    src = request.args.get("src", "")
    fps = float(request.args.get("fps", 15.0))
    w = int(request.args.get("w", 640))
    try:
        _b()._resolve_media_path(src)
    except FileNotFoundError as exc:
        return _err(exc, 404)
    return Response(
        _b().mjpeg_video_loop(src, fps=fps, max_w=w),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/video/info")
def api_video_info():
    src = request.args.get("src", "")
    try:
        return jsonify({"ok": True, **_b().get_video_info(src)})
    except FileNotFoundError as exc:
        return _err(exc, 404)
    except Exception as exc:
        return _err(exc, 500)


@app.get("/api/video/frame")
def api_video_frame():
    src = request.args.get("src", "")
    idx = int(request.args.get("idx", 0))
    w = int(request.args.get("w", 640))
    try:
        jpg = _b().read_video_frame_jpeg(src, idx, max_w=w)
        return Response(
            jpg,
            mimetype="image/jpeg",
            headers={"Cache-Control": "public, max-age=60"},
        )
    except FileNotFoundError as exc:
        return _err(exc, 404)
    except Exception as exc:
        return _err(exc, 500)


@app.get("/api/hud_image")
def api_hud_image():
    jpg = _b().get_hud_jpeg()
    if jpg is None:
        return Response(status=204)
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/traj_bg_image")
def api_traj_bg_image():
    jpg = _b().get_traj_bg_jpeg()
    if jpg is None:
        return Response(status=204)
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/calib/refresh")
def api_calib_refresh():
    try:
        calib = _b().refresh_camera_calibration(try_ros=True)
        return jsonify({"ok": True, "camera_calib": calib})
    except Exception as exc:
        return _err(exc, 500)


@app.get("/demos/<path:filename>")
def serve_demo_file(filename: str):
    safe = Path(filename).name
    return send_from_directory(str(DEMOS_DIR), safe)


@app.get("/prompt_cache/<path:filename>")
def serve_prompt_cache_file(filename: str):
    safe = Path(filename).name
    return send_from_directory(str(PROMPT_CACHE_DIR), safe)


@app.get("/rollouts/<trial_id>/<path:filename>")
def serve_rollout_file(trial_id: str, filename: str):
    safe_tid = Path(trial_id).name
    safe_name = Path(filename).name
    return send_from_directory(str(ROLLOUTS_DIR / safe_tid), safe_name)


@app.get("/api/status")
def api_status():
    return jsonify({"ok": True, **_b().get_status()})


@app.post("/api/hud/refresh")
def api_hud_refresh():
    try:
        metrics = _b().refresh_hud()
        return jsonify({"ok": True, "metrics": metrics})
    except Exception as exc:
        return _err(exc, 500)


@app.post("/api/prompt/uid")
def api_prompt_uid():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    uid = body.get("episode_uid")
    if not uid:
        return _err(ValueError("episode_uid is required"), 400)
    cfg = body.get("cfg")
    try:
        res = _b().set_prompt_uid(str(uid), cfg=None if cfg is None else float(cfg))
        return jsonify({"ok": True, "result": res})
    except Exception as exc:
        return _err(exc, 500)


@app.post("/api/prompt/demo")
def api_prompt_demo():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    filename = body.get("filename")
    if not filename:
        return _err(ValueError("filename is required"), 400)
    cfg = body.get("cfg")
    try:
        res = _b().set_prompt_demo(str(filename), cfg=None if cfg is None else float(cfg))
        return jsonify({"ok": True, "result": res})
    except FileNotFoundError as exc:
        return _err(exc, 404)
    except Exception as exc:
        return _err(exc, 500)


@app.post("/api/prompt/ensure_video")
def api_prompt_ensure_video():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    uid = body.get("episode_uid")
    try:
        res = _b().ensure_prompt_video_cached(None if not uid else str(uid))
        return jsonify({"ok": True, **res})
    except Exception as exc:
        return _err(exc, 500)


@app.get("/api/demos")
def api_list_demos():
    return jsonify({"ok": True, "demos": _b().list_demos()})


@app.post("/api/demos/upload")
def api_upload_demo():
    if "file" not in request.files:
        return _err(ValueError("multipart field 'file' is required"), 400)
    f = request.files["file"]
    if not f.filename:
        return _err(ValueError("empty filename"), 400)
    activate = request.form.get("activate", "true").lower() in ("1", "true", "yes")
    cfg_raw = request.form.get("cfg")
    cfg = float(cfg_raw) if cfg_raw else None
    try:
        res = _b().save_uploaded_demo(f.filename, f.read(), activate=activate, cfg=cfg)
        return jsonify({"ok": True, **res})
    except Exception as exc:
        return _err(exc, 500)


@app.post("/api/demos/record")
def api_record_demo():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    name = str(body.get("name") or "demo")
    duration_s = float(body.get("duration_s", 6.0))
    fps = float(body.get("fps", 30.0))
    try:
        res = _b().start_record_demo(name=name, duration_s=duration_s, fps=fps)
        return jsonify({"ok": True, **res})
    except Exception as exc:
        return _err(exc, 409)


@app.delete("/api/demos/<path:filename>")
def api_delete_demo(filename: str):
    try:
        _b().delete_demo(filename)
        return jsonify({"ok": True})
    except FileNotFoundError as exc:
        return _err(exc, 404)
    except Exception as exc:
        return _err(exc, 500)


@app.get("/api/rollouts")
def api_list_rollouts():
    return jsonify({"ok": True, "rollouts": _b().list_rollouts()})


@app.delete("/api/rollouts/<trial_id>")
def api_delete_rollout(trial_id: str):
    try:
        _b().delete_rollout(trial_id)
        return jsonify({"ok": True})
    except FileNotFoundError as exc:
        return _err(exc, 404)
    except RuntimeError as exc:
        return _err(exc, 409)
    except Exception as exc:
        return _err(exc, 500)


@app.post("/api/rollouts/record_manual")
def api_record_manual_rollout():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    try:
        res = _b().record_manual_rollout(
            duration_s=float(body.get("duration_s", 1.5)),
            stage=str(body.get("stage", "stage0")),
            cfg=float(body.get("cfg", 2.0)),
        )
        return jsonify({"ok": True, **res})
    except Exception as exc:
        return _err(exc, 409)


@app.post("/api/dry_run")
def api_dry_run():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    try:
        res = _b().run_dry_run_single(
            cfg=float(body.get("cfg", 2.0)),
            exec_horizon=int(body.get("exec_horizon", 24)),
            dry_chunks=int(body.get("dry_chunks", 4)),
            dry_horizon=int(body.get("dry_horizon", 24)),
            video_denoise_steps=int(body.get("video_denoise_steps", 0)),
            action_steps=int(body.get("action_steps", 10)),
            stage=str(body.get("stage", "stage0")),
            layout_tag=str(body.get("layout_tag", "normal")),
            control_tag=str(body.get("control_tag", "guided")),
        )
        return jsonify({"ok": True, "result": res})
    except Exception as exc:
        return _err(exc, 500)


@app.post("/api/dry_run/compare")
def api_dry_run_compare():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    try:
        res = _b().run_dry_run_compare(
            cfg=float(body.get("cfg", 2.5)),
            exec_horizon=int(body.get("exec_horizon", 24)),
            dry_chunks=int(body.get("dry_chunks", 3)),
            dry_horizon=int(body.get("dry_horizon", 24)),
            video_denoise_steps=int(body.get("video_denoise_steps", 0)),
            action_steps=int(body.get("action_steps", 10)),
        )
        return jsonify({"ok": True, "result": res})
    except Exception as exc:
        return _err(exc, 500)


@app.post("/api/dry_run/ablation")
def api_dry_run_ablation():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    cfg_vals = body.get("cfg_values") or [0.0, 1.0, 2.0, 2.5]
    try:
        res = _b().run_dry_run_ablation(
            cfg_values=tuple(float(v) for v in cfg_vals),
            exec_horizon=int(body.get("exec_horizon", 24)),
            dry_chunks=int(body.get("dry_chunks", 3)),
            dry_horizon=int(body.get("dry_horizon", 24)),
            video_denoise_steps=int(body.get("video_denoise_steps", 0)),
            action_steps=int(body.get("action_steps", 10)),
        )
        return jsonify({"ok": True, "result": res})
    except Exception as exc:
        return _err(exc, 500)


@app.post("/api/dry_run/swap/baseline")
def api_swap_baseline():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    try:
        res = _b().capture_swap_baseline(
            cfg=float(body.get("cfg", 2.5)),
            exec_horizon=int(body.get("exec_horizon", 15)),
            video_denoise_steps=int(body.get("video_denoise_steps", 0)),
            action_steps=int(body.get("action_steps", 10)),
        )
        return jsonify({"ok": True, "baseline": res})
    except Exception as exc:
        return _err(exc, 500)


@app.post("/api/dry_run/swap/compare")
def api_swap_compare():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    try:
        res = _b().compare_swap_current(
            cfg=float(body.get("cfg", 2.5)),
            exec_horizon=int(body.get("exec_horizon", 15)),
            video_denoise_steps=int(body.get("video_denoise_steps", 0)),
            action_steps=int(body.get("action_steps", 10)),
        )
        return jsonify({"ok": True, "swap_state": res})
    except Exception as exc:
        return _err(exc, 500)


def _bool_field(body: dict[str, Any], key: str, default: bool = True) -> bool:
    value = body.get(key, default)
    if isinstance(value, bool):
        return value
    if str(value).lower() in ("true", "false", "1", "0"):
        return str(value).lower() in ("true", "1")
    raise ValueError(f"{key} must be a boolean")


@app.get("/api/align")
def api_align():
    try:
        return jsonify({"ok": True, "workspace_align": _b().get_workspace_align(),
                        "active_reset_pose": _b().resolve_reset_pose()})
    except ValueError as exc:
        return _err(exc)


@app.post("/api/align")
def api_set_align():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _err(ValueError("Expected a JSON object"))
    try:
        result = _b().set_workspace_align(
            dx_cm=float(body.get("dx_cm", 0.0)),
            dy_cm=float(body.get("dy_cm", 0.0)),
            dz_cm=float(body.get("dz_cm", 0.0)),
            apply_to_policy=_bool_field(body, "apply_to_policy", default=False),
        )
        return jsonify({"ok": True, **result})
    except (ValueError, TypeError, OverflowError) as exc:
        return _err(exc)


@app.post("/api/align/preview")
def api_preview_align():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _err(ValueError("Expected a JSON object"))
    try:
        preview = _b().preview_reset_pose_ik(
            prompt_id=body.get("prompt_id"),
            dx_cm=float(body["dx_cm"]) if body.get("dx_cm") is not None else None,
            dy_cm=float(body["dy_cm"]) if body.get("dy_cm") is not None else None,
            dz_cm=float(body["dz_cm"]) if body.get("dz_cm") is not None else None,
        )
        return jsonify({"ok": True, "preview": preview})
    except (ValueError, TypeError, OverflowError) as exc:
        return _err(exc)


def _auto_align_body():
    body = request.get_json(silent=True) if request.get_data() else {}
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object")
    return body, dict(objective=body.get("objective", "goal"),
                      dz_min=float(body.get("dz_min", -2.0)), dz_max=float(body.get("dz_max", 4.0)))


@app.post("/api/align/auto_preview")
def api_auto_align_preview():
    try:
        _, options = _auto_align_body()
        return jsonify({"ok": True, "result": _b().preview_auto_align_hud(**options)})
    except RuntimeError as exc:
        return _err(exc, 409)
    except Exception as exc:
        return _err(exc)


@app.get("/api/align/auto_preview_image")
def api_auto_align_preview_image():
    data = _b().get_auto_align_preview_jpeg()
    if data is None:
        return _err(RuntimeError("No auto-align preview available"), 404)
    return Response(data, mimetype="image/jpeg")


@app.post("/api/align/auto_run")
def api_auto_align_run():
    try:
        body, options = _auto_align_body()
        res = _b().start_auto_align_hud(
            **options, max_refine_rounds=int(body.get("max_refine_rounds", 1)),
            apply_to_policy=False,
        )
        return jsonify({"ok": True, **res})
    except RuntimeError as exc:
        return _err(exc, 409)
    except (ValueError, TypeError, OverflowError) as exc:
        return _err(exc)


@app.post("/api/robot/reset_init")
def api_robot_reset_init():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    try:
        res = _b().trigger_reset_upper_body(prompt_id=body.get("prompt_id"))
        return jsonify({"ok": True, **res})
    except Exception as exc:
        return _err(exc, 409)


@app.post("/api/robot/live_start")
def api_robot_live_start():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    try:
        res = _b().start_live_rollout(
            adaptive_horizon=_bool_field(body, "adaptive_horizon", default=False),
            pre_grasp_horizon=int(body.get("pre_grasp_horizon", 6)),
            post_grasp_horizon=int(body.get("post_grasp_horizon", 14)),
            grasp_threshold=float(body.get("grasp_threshold", 45.0)),
            stage=str(body.get("stage", "task1a")),
            cfg=float(body.get("cfg", 2.0)),
            exec_horizon=int(body.get("exec_horizon", 10)),
            max_chunks=int(body.get("max_chunks") if body.get("max_chunks") not in (None, "") else 16),
            speed=float(body.get("speed", 0.8)),
            deadline=float(body.get("deadline") if body.get("deadline") not in (None, "") else 0.0),
            cartesian_rate=float(body.get("cartesian_rate", 0.35)),
            layout_tag=str(body.get("layout_tag", "normal")),
            control_tag=str(body.get("control_tag", "guided")),
            video_denoise_steps=int(body.get("video_denoise_steps", 0)),
            action_steps=int(body.get("action_steps", 10)),
            record_local_video=bool(body.get("record_local_video", True)),
            take_control=bool(body.get("take_control", False)),
            safety_confirmed=bool(body.get("safety_confirmed", False)),
        )
        return jsonify({"ok": True, **res})
    except ValueError as exc:
        return _err(exc, 400)
    except Exception as exc:
        return _err(exc, 409)


@app.post("/api/robot/estop")
def api_robot_estop():
    return jsonify(_b().emergency_stop())


@app.get("/api/trials")
def api_list_trials():
    limit = int(request.args.get("limit", 100))
    return jsonify({"ok": True, "trials": _b().list_trials(limit=limit)})


@app.delete("/api/trials/<trial_id>")
def api_delete_trial(trial_id: str):
    try:
        return jsonify({"ok": True, **_b().delete_trial(trial_id, delete_files=True)})
    except FileNotFoundError as exc:
        return _err(exc, 404)
    except RuntimeError as exc:
        return _err(exc, 409)


@app.post("/api/trials/clear")
def api_clear_trials():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _err(ValueError("Expected a JSON object"))
    delete_files = body.get("delete_files", True)
    archive = body.get("archive", True)
    if not isinstance(delete_files, bool) or not isinstance(archive, bool):
        return _err(ValueError("delete_files and archive must be booleans"))
    try:
        result = _b().clear_trials(
            scope=body.get("scope", "dry_only"), delete_files=delete_files, archive=archive,
        )
        return jsonify({"ok": True, **result})
    except ValueError as exc:
        return _err(exc, 400)
    except RuntimeError as exc:
        return _err(exc, 409)


@app.get("/api/storage/stats")
def api_storage_stats():
    return jsonify({"ok": True, "storage": _b().get_storage_stats()})


@app.post("/api/storage/cleanup")
def api_cleanup_storage():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _err(ValueError("Expected a JSON object"))
    try:
        return jsonify(_b().cleanup_storage(body.get("actions", [])))
    except ValueError as exc:
        return _err(exc, 400)


@app.post("/api/trials/<trial_id>/label")
def api_label_trial(trial_id: str):
    body: dict[str, Any] = request.get_json(silent=True) or {}
    outcome = str(body.get("outcome", "pending"))
    notes = body.get("notes")
    try:
        rec = _b().label_trial(trial_id, outcome=outcome, notes=None if notes is None else str(notes))
        return jsonify({"ok": True, "trial": rec})
    except FileNotFoundError as exc:
        return _err(exc, 404)
    except ValueError as exc:
        return _err(exc, 400)


@app.get("/api/trials/export")
def api_export_trials():
    csv_text = _b().export_trials_csv()
    return Response(
        csv_text,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=purewam_s1_trials.csv"},
    )


@app.get("/api/trials/summary")
def api_trials_summary():
    return jsonify({"ok": True, "summary": _b().get_experiment_summary()})


@app.get("/api/teleop/plan")
def api_teleop_plan():
    return jsonify(
        {
            "ok": True,
            **_b().teleop.get_plan_summary(),
            "teleop_state": _b().get_status()["teleop_state"],
            "s1_web": _b().get_s1_web_status(),
        }
    )


@app.post("/api/teleop/vr_trigger")
def api_teleop_vr_trigger():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    st = _b().set_vr_trigger(bool(body.get("enabled", False)))
    return jsonify({"ok": True, "teleop_state": st})


@app.post("/api/teleop/start")
def api_teleop_start():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    try:
        st = _b().start_teleop_capture(
            tier=str(body.get("tier", "tier_a")),
            object_id=str(body.get("object_id", "cola_can")),
            layout_id=str(body.get("layout_id", "layout_01")),
            source_mode=str(body.get("source_mode", "teleop")),
        )
        return jsonify({"ok": True, "teleop_state": st})
    except Exception as exc:
        return _err(exc, 409)


@app.post("/api/teleop/stop")
def api_teleop_stop():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    try:
        res = _b().stop_teleop_capture(
            action=str(body.get("action", "save")),
            also_register_prompt=bool(body.get("also_register_prompt", True)),
        )
        return jsonify({"ok": True, **res})
    except Exception as exc:
        return _err(exc, 500)


@app.post("/api/teleop/simulate_episode")
def api_teleop_simulate():
    body: dict[str, Any] = request.get_json(silent=True) or {}
    try:
        ep = _b().simulate_teleop_episode(
            tier=str(body.get("tier", "tier_b")),
            object_id=str(body.get("object_id", "cola_can")),
            layout_id=str(body.get("layout_id", "layout_01")),
            source_mode=str(body.get("source_mode", "teleop")),
            also_register_prompt=bool(body.get("also_register_prompt", False)),
        )
        return jsonify({"ok": True, "episode": ep})
    except Exception as exc:
        return _err(exc, 500)


@app.post("/api/teleop/episode/<ep_id>/use_as_prompt")
def api_teleop_use_as_prompt(ep_id: str):
    body: dict[str, Any] = request.get_json(silent=True) or {}
    cfg = body.get("cfg")
    try:
        res = _b().use_teleop_episode_as_prompt(ep_id, cfg=None if cfg is None else float(cfg))
        return jsonify({"ok": True, "result": res})
    except FileNotFoundError as exc:
        return _err(exc, 404)
    except Exception as exc:
        return _err(exc, 500)


@app.delete("/api/teleop/episode/<ep_id>")
def api_teleop_delete_episode(ep_id: str):
    try:
        _b().teleop.delete_episode(ep_id)
        return jsonify({"ok": True})
    except FileNotFoundError as exc:
        return _err(exc, 404)
    except Exception as exc:
        return _err(exc, 500)


@app.get("/teleop_files/<split>/<obj>/<path:filename>")
def serve_teleop_file(split: str, obj: str, filename: str):
    safe_split = Path(split).name
    safe_obj = Path(obj).name
    safe_name = Path(filename).name
    return send_from_directory(str(TELEOP_DATASET_DIR / safe_split / safe_obj), safe_name)


@app.get("/api/s1_web/status")
def api_s1_web_status():
    return jsonify({"ok": True, **_b().get_s1_web_status()})


@app.post("/api/s1_web/start")
def api_s1_web_start():
    try:
        return jsonify({"ok": True, **_b().start_s1_web()})
    except Exception as exc:
        return _err(exc, 500)


def main() -> None:
    global bridge
    ap = argparse.ArgumentParser(description="PureWAM-S1 Mission Control Server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--server-url", default="http://127.0.0.1:8095")
    args = ap.parse_args()

    bridge = MissionControlBridge(server_url=args.server_url)
    print(f"[MissionControl] ROS_MASTER_URI={bridge.ros_master_uri} | ROS_IP={bridge.ros_ip}", flush=True)
    print(f"[MissionControl] Inference Server={args.server_url}", flush=True)
    print(f"[MissionControl] Web Console: http://127.0.0.1:{args.port}", flush=True)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
