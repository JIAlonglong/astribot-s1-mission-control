---
name: robot-eval-platform
description: >-
  Universal architectural playbook, adapter contracts, unconditional safety
  pipeline, and verification methodology for building, porting, or debugging
  web-based real-robot and simulation evaluation platforms (single-arm
  Franka/UR, dual-arm ALOHA/Astribot S1, humanoid Unitree G1; MuJoCo/Isaac/LIBERO;
  ROS1/ROS2/gRPC/REST/Python SDKs across any host OS or Python environment).
  Includes pluggable embodiment profiles with Astribot S1 as a complete worked
  reference.
---

# Robot & Simulator Evaluation Platform Playbook

Use this skill when designing, adapting, or debugging an interactive evaluation, dry-run, or closed-loop test console for **any** physical robot or simulator across **any** host machine.

---

## 1. Core Architecture (Universal, Embodiment-Agnostic)

Separate UI responsiveness, policy inference, safety validation, and hardware actuation into clean boundaries:

1. **Orchestrator / Web Console** (`Flask` / `FastAPI` / REST + MJPEG or WebRTC)
   - Reads telemetry and camera streams via read-only observers; dispatches single-flight jobs (`IDLE`, `RESETTING`, `DRY_RUN`, `LIVE_ROLLOUT`, `ERROR`).
   - **Isolation rule**: When a robot SDK is stateful, non-thread-safe, owns real-time control loops, or registers global signal handlers, **NEVER import or instantiate the actuator SDK inside the web server process**. Run actuation strictly inside isolated child worker processes (`start_new_session=True`).
2. **`PolicyAdapter`** (HTTP / gRPC / local inference worker)
   - Encapsulates model health, task/prompt switching, `reset()`, `predict_chunk()`, optional `record_obs()`, and optional video/trajectory recording.
   - Supports multi-condition offline `dry_run` diagnostics (e.g., guidance/CFG ablations, layout invariance checks, optional world-model/video rollouts) before commanding actuators.
3. **`RobotAdapter`** (real hardware SDK / ROS1 / ROS2 / MuJoCo / Isaac / LIBERO)
   - Exposes `get_observation()`, `get_state()`, `execute_chunk() -> ExecutionReport`, `reset()`, `stop()`, and a declared `capabilities` set.
   - Separates **software worker cancellation** (orchestrator kills worker process group) from **hardware stop** (`RobotAdapter.stop()`). **Clarification**: Software cancellation + `RobotAdapter.stop()` are software safety layers and are **not** a substitute for an independent physical E-STOP circuit.

For interface definitions, config layering, host runtime probing, and capability flags, read [Architecture & Adapters](./references/architecture-and-adapters.md).

---

## 2. Capability-Driven Onboarding Workflow

When onboarding a **new robot, simulator, or task**:

1. **Create a Profile from Template**: Copy [the blank robot profile template](./profiles/_template.md) to `profiles/<robot-or-sim>.md` (see [Astribot S1 Profile](./profiles/astribot-s1.md) as the complete worked reference).
2. **Declare Capabilities Explicitly**: Only render UI panels and enforce validation hooks for capabilities the embodiment actually supports (e.g., `multi_camera`, `cartesian_control`, `joint_control`, `gripper`, `camera_projection`, `hud_alignment`, `whole_body_ik`, `cfg_scale`, `adaptive_horizon`, `video_prompt`, `model_rollout`, `physical_reset`, `sim_reset`). A single-arm simulator with one RGB camera works cleanly with zero dual-arm or ROS1 baggage.
3. **Probe Host Environment Dynamically (Zero Hardcoded Paths or IPs)**:
   - Follow strict config precedence: **`CLI args > environment variables > local machine config (gitignored) > robot profile defaults`**.
   - Resolve `PYTHON_BIN` / virtualenv activation (`ROBOT_ENV_ACTIVATE`), `SERVER_URL`, `CONSOLE_HOST` / `CONSOLE_PORT`, SDK roots, and ROS/gRPC master routing IPs dynamically at startup rather than hardcoding workstation paths or subnet IPs.
   - Verify media codecs (`cv2` FFmpeg/GStreamer write), JS syntax validators (`node --check` or fallback), and file sync tools (`rsync` or `tar`-over-SSH) on the target host instead of assuming workstation tooling.
4. **Implement & Verify Adapters Offline First**: Wire `CalibrationProvider`, `SafetyEnvelope`, `dry_run` preview, and mocked unit tests before ever enabling physical motion.

---

## 3. Five Universal Safety & Correctness Invariants

Every robot or simulator evaluation console must preserve these five invariants:

1. **Control-Loop Isolation**: Never mix blocking actuator commands or real-time servo threads into HTTP handlers or read-only observation pollers. Enforce single-flight job transitions with PID/process-group reconciliation.
2. **Unconditional Post-Transform Safety Pipeline**:
   ```text
   Policy output -> Decode -> Transform frames -> Apply optional alignment
     -> Validate SafetyEnvelope (ALWAYS, even if alignment disabled)
     -> Execute -> Emit ExecutionReport
   ```
   Also inspect and log out-of-range **raw** model predictions before clamping masks pathological policy behavior, and document *which layer* enforces each check (Policy Server vs Client `SafetyEnvelope` vs Robot Controller/Firmware).
3. **Never Silently Desynchronize Planned & Executed Trajectories**:
   If a policy tracks chunk continuity or action history across calls, return a first-class `ExecutionReport` (`requested_steps`, `executed_steps`, `last_accepted_cmd`, `terminal_measured_state`, `clamped_dims`, `termination_reason`) and synchronize effective horizon/history explicitly with the policy server. Never silently truncate a returned chunk client-side.
4. **Decouple Episode Termination from Watchdogs & Safety Limits**:
   Allow operator-configured or unlimited episode duration when tasks require slow precision grasps, while keeping low-level communication heartbeats, tracking-error watchdogs, and workspace/velocity bounds always active.
5. **Strict Dry-Run Semantics & Offline Gate**:
   `dry_run` must exercise real decoding, coordinate transforms, and `SafetyEnvelope` validation without commanding actuators — while explicitly labeling offline approximations (e.g., static camera frames vs closed-loop visual feedback) so operators do not confuse open-loop checks with closed-loop safety.

For the 10 common failure classes across real robots and simulators, read [Universal Pitfalls](./references/universal-pitfalls.md).

---

## 4. Three-Target Portability Acceptance Test

Treat a platform implementation as truly generalized only when it passes design/config validation across all three targets **without editing core platform logic**:

- **Target A — Single-Arm Tabletop Simulator** (e.g., Franka Panda / UR5e in MuJoCo, Isaac Gym, or LIBERO): pure Python SDK, `1` RGB camera, `sim_reset`, no ROS, no HUD alignment, no whole-body IK.
- **Target B — Dual-Arm Physical Robot** (e.g., Astribot S1 or ALOHA): ROS1/ROS2 or vendor SDK, multi-camera streams, gripper rate tuning, locked torso/head/chassis DOFs, factory/local camera calibration, `physical_reset`, and synchronized multi-panel trial recording.
- **Target C — Cross-Machine Deployment**: Different OS/distro, different Python/venv path, different network subnet/VPN/SSH tunnel port, or remote GPU endpoint — switched strictly via CLI flags, environment variables, or local config files.

Follow [Testing & Showcase](./references/testing-and-showcase.md) to run zero-motion syntax/unit/continuity verification and curate synchronized paper qualitative assets.
