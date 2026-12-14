# Web Evaluation Platform Blueprint (`mission_control/`)

Use this structure when scaffolding an evaluation / dry-run / paper-recording console for another Astribot S1 task or model.

---

## 1. File Architecture

```text
<project_root>/
├── start_mission_control.sh          # Sources core-wam/activate.sh, sets ROS_IP, launches app.py
├── deploy_client_example.py          # Zero-dependency HTTP client + c34/s1_sdk converters
├── reset_upper_body_to_init.py       # Subprocess smooth joint reset (supports --pose-id & --dx/dy/dz-cm)
├── auto_align_hud.py                 # Standalone CLI for HUD preview & bounded upper-body auto-align
├── stage0_offline_eval.py            # Offline single-shot safety + projection check CLI
├── build_paper_showcase.py           # Curates videos, contact-sheet strips, 3 main paper PNGs & README
└── mission_control/
    ├── app.py                        # Flask routes (read-only ROS polling proxy + job dispatch APIs)
    ├── robot_bridge.py               # Thread-safe state machine, ROS streams, MJPEG, video muxer, trials log
    ├── worker_rollout.py             # Isolated 250 Hz closed-loop executor (Cartesian29 -> Controller)
    ├── projection.py                 # ROS head calibration loader + SDK 3D -> 1280x720 UV projection
    ├── s1_ik.py                      # Offline URDF IK solver + universal 0.79m workspace Z clamp
    ├── hud_auto_align.py             # Homography warp search optimizing remote /hud score within safe bounds
    ├── pnp_0827_init_poses.json      # Per-prompt reference initial upper-body joint targets
    ├── templates/index.html          # Single-page 3-column Mission Control UI
    └── static/{app.js, style.css}    # Vanilla JS polling, Canvas 3D-on-2D trajectory viewer, dual replay modal
```

---

## 2. State Machine & Subprocess Isolation (`robot_bridge.py`)

Keep `self._job_state` strictly single-flight across 4 states:
- `IDLE`: Allows starting `RESETTING_POSE`, `AUTO_ALIGN`, or `LIVE_ROLLOUT`.
- `RESETTING_POSE`: Tracks `reset_upper_body_to_init.py` PID; reconciles back to `IDLE` on process exit.
- `AUTO_ALIGN`: Background thread running bounded global + `1.5 cm` local `/hud` homography optimization, spawning `reset_upper_body_to_init.py`, re-measuring real `/hud`, and monotonically rolling back if score drops (`> 0.005` within safe bounds).
- `LIVE_ROLLOUT`: Launches `worker_rollout.py` (`--record-dir`, `--status-file`, `--stop-file`, optional `--adaptive-horizon`, `--video-denoise-steps`) plus concurrent synchronized video recorder (`rollout_head.mp4`, `rollout_3view.mp4`, `rollout_side_by_side.mp4`, and `rollout_3panel.mp4` when `K > 0` `model_rollout.mp4` is generated).

### E-STOP Protocol
1. Signal all active flags (`_stop_file.touch()`, `_auto_align_stop_evt.set()`).
2. Terminate process group (`os.killpg(pid, SIGTERM)`).
3. If active state was `LIVE_ROLLOUT`, `RESETTING_POSE`, or `AUTO_ALIGN`, immediately spawn a short-lived Python subprocess importing `Astribot(freq=250, high_control_rights=True)` and calling `r.stop_robot()`.

---

## 3. High-Value Features Worth Reusing Per Task

1. **Offline Multi-Condition Dry-Run (`dry_run=True`)**
   - Support single-shot trajectory preview, `CFG = 0.0 vs > 0` ablation (`compare_cfg_ablation`), layout-swap invariance check (`pin_swap_baseline` / `compare_swap_current`), and future video denoising `video_denoise_steps = K > 0` directly from live camera frames.
   - Render predicted L/R `34D` trajectories overlaid directly onto the initial `1280×720` head camera image alongside top-down `XY` and `Z / Gripper` Canvas plots.
2. **Per-Trial Synchronized Recording & Dual-Screen Replay**
   - Archive `prompt_used_<uid>.mp4`, `rollout_head.mp4`, `rollout_3view.mp4`, synchronized `rollout_side_by_side.mp4` (`Prompt | Live`), and `rollout_3panel.mp4` (`Prompt | Live | Model Rollout K`) automatically on trial stop, indexed in `trials.jsonl`.
   - Include storage metrics and safe cleanup endpoints (clear dry-runs, pending, junk/orphans, old archives).
3. **One-Click Paper Asset Export (`build_paper_showcase.py`)**
   - Filter exclusively by `outcome == "success"` per stage, generate crisp white-background filmstrips + multi-row paper comparison PNGs (`Prompt -> Start -> Approach -> Grasp -> Place [-> Model Rollout K]`), probe video metadata (`manifest.json`), deduplicate `prompts/*.mp4`, and isolate optional diagnostic clips cleanly.
