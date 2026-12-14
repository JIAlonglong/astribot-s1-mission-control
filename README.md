# Astribot S1 Mission Control & Evaluation Skill

An interactive **Astribot S1** real-robot & offline dry-run evaluation console built with Flask, ROS1, subprocess-isolated 250 Hz SDK workers, offline URDF IK, 3D-on-2D head camera projection, and synchronized multi-panel recording — bundled together with a reusable **Antigravity Skill** ([`.agents/skills/astribot-s1-eval-platform/`](.agents/skills/astribot-s1-eval-platform/SKILL.md)) for rapidly building future evaluation/simulation platforms for new tasks on Astribot S1.

---

## Repository Structure

```text
astribot-s1-mission-control/
├── .agents/skills/astribot-s1-eval-platform/   # Reusable Antigravity Skill (SKILL.md + references)
│   ├── SKILL.md                                # Architecture, safety invariants, porting steps, checks
│   └── references/
│       ├── s1-hardware-kinematics.md           # ROS1, 34D contract, factory calib, URDF IK limits
│       ├── pitfalls-and-debugging.md           # Verified root causes & fixes from real S1 debugging
│       └── web-platform-blueprint.md           # Mission Control state machine & UI/API blueprint
├── start_mission_control.sh                    # Env & ROS_IP setup + Flask launcher (port 8099)
├── deploy_client_example.py                    # Zero-repo HTTP client & 34D/SDK conversions
├── reset_upper_body_to_init.py                 # Isolated smooth upper-body reset worker
├── auto_align_hud.py                           # CLI for read-only HUD auto-align preview & bounded apply
├── stage0_offline_eval.py                      # Offline single-shot dry-run & safety-lock verifier
├── build_paper_showcase.py                     # Paper qualitative showcase & keyframe strip packager
└── mission_control/
    ├── app.py                                  # Flask REST & MJPEG streaming endpoints
    ├── robot_bridge.py                         # Thread-safe state machine, ROS streams & recording muxer
    ├── worker_rollout.py                       # Subprocess 250 Hz closed-loop executor (Cartesian29 WBC)
    ├── projection.py                           # Head camera intrinsics loader & 3D->2D UV projection
    ├── s1_ik.py                                # Offline upper-body IK & universal 0.79m Z floor clamp
    ├── hud_auto_align.py                       # Bounded homography-guided /hud alignment search
    ├── teleop_collector.py                     # Optional offline HDF5/MP4 teleop collector helper
    ├── pnp_0827_init_poses.json                # Reference initial joint poses per task UID
    ├── templates/index.html                    # 3-column Mission Control web UI
    └── static/{app.js, style.css}              # Canvas trajectory viewer, dual replay & alignment UI
```

---

## Core Hardware Safety Invariants

1. **Strict Process Isolation**: `app.py` / `robot_bridge.py` / `hud_auto_align.py` / `projection.py` NEVER import or instantiate `Astribot`. All SDK commands run exclusively inside explicit subprocess workers (`worker_rollout.py`, `reset_upper_body_to_init.py`) launched with `start_new_session=True`.
2. **Locked Torso, Head & Chassis**: `torso[0:9]`, `head[29:31]`, and `chassis[31:34]` stay locked (`locked_max_delta == 0.0`) throughout closed-loop rollout.
3. **Universal Tabletop Safety Floor (`0.79 m`) & Step Clamp (`<= 3.5 cm/frame`)**: Every returned chunk passes through `clamp_robot_chunk_c34` / `model_chunk_to_robot_c34` before reaching the 250 Hz controller, even with `apply_to_policy = False`.
4. **Full-Chunk Server Alignment**: Client executes 100% of returned `chunk34` frames and passes optional per-call `exec_horizon` to preserve C1 Hermite continuity across chunk boundaries (`0.04–0.19 cm` boundary deltas).
5. **E-STOP**: Immediately kills the active worker process group (`SIGTERM`) and invokes a dedicated SDK `stop_robot()` subprocess.

---

## Prerequisites & Quick Start

- **Dependencies**:
  - Astribot S1 runtime venv (`/home/astribot/core-wam/activate.sh`, Python `3.8.10` with `core.astribot_api`, `rospy`, `cv2` FFmpeg, `numpy`, `scipy`, `flask`).
  - Helper runtime scripts from `astribot_s1_deployment` (`s1_rollout_runtime.py`, `s1_tcp.py`) alongside the workspace (`<root>/astribot_s1_deployment/scripts`).
  - Remote or local policy inference server listening on `http://127.0.0.1:8095` (over SSH tunnel if running on a remote GPU).

```bash
# Start Mission Control on http://127.0.0.1:8099 (auto-detects ROS_IP)
./start_mission_control.sh

# Optional: Offline HUD auto-align preview without moving the robot
/home/astribot/core-wam/.venv/bin/python auto_align_hud.py --preview --out /tmp/hud_preview.jpg
```

---

## Reusing the Bundled Antigravity Skill

Copy `.agents/skills/astribot-s1-eval-platform/` either into a new project's `.agents/skills/` directory or machine-globally into `~/.gemini/config/skills/astribot-s1-eval-platform/` so Antigravity automatically discovers and loads it when building or debugging any new Astribot S1 evaluation or simulation platform.
