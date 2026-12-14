---
name: astribot-s1-eval-platform
description: >-
  Architectural playbook, hardware contracts, safety invariants, and debugging
  knowledge for building or adapting an Astribot S1 real-robot & dry-run
  evaluation web platform (Flask + ROS1 + subprocess SDK isolation + HTTP policy
  server). Use when asked to build, port, debug, or customize a control/eval UI
  or closed-loop test harness for a new task or policy on Astribot S1.
---

# Astribot S1 Evaluation & Dry-Run Platform Playbook

Use this skill whenever building, porting, or debugging an interactive real-robot / offline dry-run evaluation platform for **Astribot S1** (`ROS1` + `250 Hz` WBC SDK + HTTP/remote GPU policy server).

## 1. Core Architecture (Never Break Isolation)

Split control across strictly separated processes:

1. **Read-Only Web Console (`mission_control/app.py` + `robot_bridge.py`)**
   - Polls `ROS1` camera topics and joint/cartesian states via `RosStreams` (`state_space="cartesian29"`) and read-only calibration services.
   - **CRITICAL INVARIANT**: **NEVER import or instantiate `Astribot`** inside the Flask web server process or helper libraries (`hud_auto_align.py`, `projection.py`). One node per process, and zero implicit control rights in the UI backend.
2. **Subprocess-Isolated Control Workers (`worker_rollout.py`, `reset_upper_body_to_init.py`)**
   - Launched on explicit operator action only, with `start_new_session=True` so **E-STOP** can `os.killpg(..., SIGTERM)` the entire process group and immediately run a standalone one-shot SDK `stop_robot()` subprocess.
   - Only one motion job runs at a time (`IDLE`, `RESETTING_POSE`, `AUTO_ALIGN`, `LIVE_ROLLOUT`), guarded by a single lock and `_reconcile_job_locked()`.
3. **Policy / World-Model HTTP Server (`deploy_client_example.py`)**
   - Communicates via HTTP (`127.0.0.1:8095`, usually over a persistent SSH tunnel to remote GPU) using `AstribotS1HttpClient` (`reset`, `step_chunk`, `record_obs`, `flush_recording`, `hud`, `set_prompt`, `upload_mp4_prompt`).

For the full file layout, UI modules, and API blueprint, see [Web Platform Blueprint](./references/web-platform-blueprint.md).

## 2. Non-Negotiable Hardware Safety Invariants

Before executing ANY robot motion on S1:

1. **Lock Waist, Head, and Chassis**:
   - In `34D` commands, force `torso[0:9]`, `head[29:31]`, and `chassis[31:34]` equal to initial locked values (`locked_max_delta == 0.0`).
   - Always pass `lock_torso=True, lock_head=True, lock_chassis=True` to `Controller`.
2. **Universal Tabletop Safety Floor (`0.79 m`) & Clamping**:
   - Even when `apply_to_policy=False`, pass **every** returned chunk through `clamp_robot_chunk_c34(chunk34, init_c34)` (or `model_chunk_to_robot_c34` if an explicit alignment offset is enabled) with `DEFAULT_ARM_XYZ_MIN = [0.08, -0.62, 0.79]`, `DEFAULT_ARM_XYZ_MAX = [0.82, 0.62, 1.38]`.
   - Record `z_clamped` and `min_arm_z_m` in telemetry; never push raw negative Z offsets down onto the tabletop.
3. **Single-Step Jump Guard (`<= 3.5 cm/frame`)**:
   - Verify `locked_max_delta < 1e-3` and finite trajectories before sending commands to `Controller`.
4. **Dry-Run Gate Before Live Rollout**:
   - Validate camera channels (`RGB` `uint8`), HUD alignment, trajectory projection overlay, and `dry_run=True` predictions (`locked_max_delta == 0.0`) before enabling `dry_run=False`.
5. **Fast Gripper Rate & Unlimited Operator Horizon**:
   - Pass `gripper_rate=200.0` (never slow default) and `cartesian_rate=0.35` to `Controller`, and allow `deadline=0.0`, `max_chunks=0` so tasks don't abort mid-grasp.

## 3. Porting to a New Task or Policy: Step-by-Step

1. **Check Environment & Networking**
   - Always source `/home/astribot/core-wam/activate.sh` (Python `3.8.10` venv at `/home/astribot/core-wam/.venv/bin/python`, which includes `cv2` FFmpeg codecs, `scipy`, `rospy`, and Astribot SDK).
   - Detect `ROS_IP` dynamically via `ip route get 192.168.0.10` and `unset ROS_HOSTNAME`; verify SSH tunnel on `127.0.0.1:8095` if GPU is remote.
   - Read exact state shapes, axis frames (`R_MJ_FROM_SDK`), and camera calibration rules in [S1 Hardware & Kinematics](./references/s1-hardware-kinematics.md).
2. **Define Initial Poses & Stage Experiment Catalog**
   - Record per-task joint targets (`pnp_0827_init_poses.json` pattern) verified with offline URDF IK (`s1_ik.py`: `resolve_shifted_init_pose`, `dx/dy ∈ [-10, 10] cm`, `dz ∈ [-10, +6] cm`, or safe auto-align `dx ∈ [-3, 3], dy ∈ [-4, 4], dz ∈ [-2, 4] cm`).
   - Put all task definitions and prompt catalogs in structured `STAGE_DEFS` / `PROMPT_CATALOG` dicts so switching a task updates: (a) UI stage guide, (b) active policy prompt, and (c) per-task reset pose automatically.
3. **Wire Offline Verification & Visualization First**
   - Calibrate head camera intrinsics dynamically via `/astribot_sensor_calib_info_server` (`projection.load_head_calibration`), falling back cleanly to `DEFAULT_S1_HEAD_K`.
   - Overlay predicted `3D` arm trajectories onto the initial `1280×720` head camera frame (`project_chunk_to_head_uv` with `DEFAULT_TIP_OFFSET_M = 0.13 m`).
   - Support multi-condition `dry_run=True` visualization (e.g., `CFG` ablation / layout comparison / future video denoising `K > 0`) without moving hardware.
4. **Match Action Chunk Execution Strictly to Server Blending**
   - **NEVER truncate returned chunks client-side**! If the policy server blends chunks continuously from `_prev_sent20 = exec20[-1]`, pass desired `exec_horizon` in the `/step_chunk` request and always execute `100%` of the returned `chunk34`.
5. **Consult Real Failure Playbook When Debugging**
   - Before tweaking thresholds blindly, check [Pitfalls & Debugging](./references/pitfalls-and-debugging.md) — covers sawtooth pullback, tabletop slamming, vision-vs-proprioception hesitation (`dx=-9` trap), short-horizon wind-up, slow grippers, light-object tipping, and Python `3.8`/OpenCV gotchas.

## 4. Mandatory Offline Verification Before Going Live

Run these checks using `/home/astribot/core-wam/.venv/bin/python` with **zero hardware motion**:

1. **Syntax & Compile Check**:
   ```bash
   /home/astribot/core-wam/.venv/bin/python -m py_compile deploy_client_example.py reset_upper_body_to_init.py \
     mission_control/app.py mission_control/robot_bridge.py mission_control/worker_rollout.py \
     mission_control/s1_ik.py mission_control/projection.py mission_control/hud_auto_align.py
   ```
2. **Frontend JS Syntax & DOM Audit** (when `node` is unavailable):
   - Validate `static/app.js` using `ctypes` + `libjavascriptcoregtk-4.0.so.18` (`JSCheckScriptSyntax`).
   - Audit every `$("id")` call in `static/app.js` against `templates/index.html` to ensure zero `null.addEventListener` runtime errors.
3. **Mocked Worker & Safety Tests**:
   - Verify full returned `chunk34` execution without silent slicing, universal `0.79 m` Z clamping, locked axes unchanged, and `apply_to_policy = False` defaults.
4. **Live Read-Only HTTP Check** (server running, robot untouched):
   - Verify `GET /api/status` reports `ok: true`, `ros_connected: true`, `server_ok: true`.
   - Verify dynamic `exec_horizon` continuity over HTTP using `dry_run=False, record_dir=None` in a `try ... finally` block (restoring `dry_run=True` on exit, ZERO robot SDK imported).
