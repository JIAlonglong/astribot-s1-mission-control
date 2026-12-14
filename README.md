# Astribot S1 Mission Control & Universal Evaluation Skill

An interactive **Astribot S1** real-robot & offline dry-run evaluation console built with Flask, ROS1, subprocess-isolated 250 Hz SDK workers, offline URDF IK, 3D-on-2D head camera projection, and synchronized multi-panel recording — bundled with the generalized **Antigravity Skill** ([`.agents/skills/robot-eval-platform/`](.agents/skills/robot-eval-platform/SKILL.md)).

While the runnable codebase in this repository implements **Astribot S1** as a complete worked reference, the bundled `robot-eval-platform` skill is **robot-agnostic and machine-agnostic** — designed around capability flags, portable adapter contracts (`RobotAdapter`, `PolicyAdapter`, `SafetyEnvelope`, `CalibrationProvider`, `ExecutionReport`), and pluggable embodiment profiles ([`profiles/_template.md`](.agents/skills/robot-eval-platform/profiles/_template.md) & [`profiles/astribot-s1.md`](.agents/skills/robot-eval-platform/profiles/astribot-s1.md)).

---

## Repository Structure

```text
astribot-s1-mission-control/
├── .agents/skills/robot-eval-platform/       # Universal Antigravity Skill (robot & host agnostic)
│   ├── SKILL.md                              # Core architecture, capability onboarding, 5 safety invariants, 3-target test
│   ├── references/
│   │   ├── architecture-and-adapters.md      # Portable adapters, ExecutionReport, config precedence, runtime probing
│   │   ├── universal-pitfalls.md             # 10 universal failure classes across real robots & simulators
│   │   └── testing-and-showcase.md           # Zero-motion verification ladder, synced recording & paper export
│   └── profiles/
│       ├── _template.md                      # 1-page blank onboarding checklist for any new robot or simulator
│       └── astribot-s1.md                    # Complete worked Astribot S1 profile (34D, ROS1, IK, telemetry incidents)
├── start_mission_control.sh                  # Portable launcher (env-configurable venv, ROS master routing, server URL, port)
├── deploy_client_example.py                  # Zero-repo HTTP client & 34D/SDK conversions
├── reset_upper_body_to_init.py               # Isolated smooth upper-body reset worker
├── auto_align_hud.py                         # CLI for read-only HUD auto-align preview & bounded apply
├── stage0_offline_eval.py                    # Offline single-shot dry-run & safety-lock verifier
├── build_paper_showcase.py                   # Paper qualitative showcase & keyframe strip packager
└── mission_control/
    ├── app.py                                # Flask REST & MJPEG streaming endpoints
    ├── robot_bridge.py                       # Thread-safe state machine, ROS streams & recording muxer
    ├── worker_rollout.py                     # Subprocess 250 Hz closed-loop executor (Cartesian29 WBC)
    ├── projection.py                         # Head camera intrinsics loader & 3D->2D UV projection
    ├── s1_ik.py                              # Offline upper-body IK & universal 0.79m Z floor clamp
    ├── hud_auto_align.py                     # Bounded homography-guided /hud alignment search
    ├── teleop_collector.py                   # Optional offline HDF5/MP4 teleop collector helper
    ├── pnp_0827_init_poses.json              # Reference initial joint poses per task UID
    ├── templates/index.html                  # 3-column Mission Control web UI
    └── static/{app.js, style.css}            # Canvas trajectory viewer, dual replay & alignment UI
```

---

## Core Hardware Safety Invariants (Astribot S1 Reference)

1. **Strict Process Isolation**: `app.py` / `robot_bridge.py` / `hud_auto_align.py` / `projection.py` NEVER import or instantiate `Astribot`. All SDK commands run exclusively inside explicit subprocess workers (`worker_rollout.py`, `reset_upper_body_to_init.py`) launched with `start_new_session=True`.
2. **Locked Torso, Head & Chassis**: `torso[0:9]`, `head[29:31]`, and `chassis[31:34]` stay locked (`locked_max_delta == 0.0`) throughout closed-loop rollout.
3. **Universal Tabletop Safety Floor (`0.79 m`) & Step Clamp (`<= 3.5 cm/frame`)**: Every returned chunk passes through `clamp_robot_chunk_c34` / `model_chunk_to_robot_c34` before reaching the 250 Hz controller, even with `apply_to_policy = False`.
4. **Full-Chunk Server Alignment**: Client executes 100% of returned `chunk34` frames and passes optional per-call `exec_horizon` to preserve C1 Hermite continuity across chunk boundaries (`0.04–0.19 cm` boundary deltas).
5. **E-STOP**: Immediately kills the active worker process group (`SIGTERM`) and invokes a dedicated SDK `stop_robot()` subprocess (software stop; keep physical E-STOP within reach).

---

## Prerequisites & Portable Quick Start

- **Dependencies**:
  - S1 runtime Python venv (e.g. `core-wam`, Python `3.8.10` with `core.astribot_api`, `rospy`, `cv2` FFmpeg codecs, `numpy`, `scipy`, `flask`).
  - Helper runtime scripts from `astribot_s1_deployment` (`s1_rollout_runtime.py`, `s1_tcp.py`) alongside the workspace (`<root>/astribot_s1_deployment/scripts`).
  - Remote or local policy inference server listening on `SERVER_URL` (default `http://127.0.0.1:8095`).

### Configurable Environment Variables (`start_mission_control.sh`)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `ROBOT_ENV_ACTIVATE` | `/home/astribot/core-wam/activate.sh` | Optional env activation script (skipped cleanly if absent or empty) |
| `PYTHON_BIN` | `python` | Python binary used to launch `mission_control/app.py` |
| `ROS_MASTER_URI` | `http://192.168.0.10:11311` | ROS1 master URI; host IP is parsed dynamically for `ip route get` |
| `ROS_IP` | Auto-detected (fallback `192.168.0.75`) | Local interface IP advertised to ROS master |
| `SERVER_URL` | `http://127.0.0.1:8095` | Policy inference HTTP endpoint (health-probed on `${SERVER_URL}/health`) |
| `CONSOLE_HOST` / `CONSOLE_PORT` | `0.0.0.0` / `8099` | Web UI bind host and port |
| `ASTRIBOT_SDK_ROOT` / `PI05_SDK_ROOT` | Unset (auto-detected) | Optional override pointing to URDF/SDK assets for `s1_ik.py` |

```bash
# Default start on S1 workstation (http://0.0.0.0:8099)
./start_mission_control.sh

# Example override on another workstation / port / GPU tunnel
ROBOT_ENV_ACTIVATE="" PYTHON_BIN="/opt/s1-venv/bin/python" \
  ROS_MASTER_URI="http://10.0.0.50:11311" SERVER_URL="http://127.0.0.1:9001" \
  CONSOLE_PORT=8100 ./start_mission_control.sh

# Optional: Offline HUD auto-align preview without moving the robot
python auto_align_hud.py --preview --out /tmp/hud_preview.jpg
```

---

## Reusing the Bundled Antigravity Skill

Copy `.agents/skills/robot-eval-platform/` into any project's `.agents/skills/` directory or machine-globally into `~/.gemini/config/skills/robot-eval-platform/` so Antigravity automatically discovers and loads it when building or debugging evaluation consoles for **any** robot or simulator. To onboard a new embodiment, copy `profiles/_template.md` to `profiles/<your-robot>.md` and declare its `capabilities`.
