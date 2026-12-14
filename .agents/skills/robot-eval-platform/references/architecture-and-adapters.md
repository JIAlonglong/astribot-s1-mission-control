# Universal Architecture, Adapter Contracts & Portability Rules

This reference defines the embodiment-agnostic abstractions for an interactive evaluation platform and explains how runtime dependencies and UI capabilities adapt across robots, simulators, and host machines.

---

## 1. Config Precedence & Host Runtime Discovery

Never bake workstation paths, subnet IPs, or OS tools into core Python/shell modules. Enforce strict configuration precedence:

```text
CLI flags  >  Environment variables  >  Local machine config (gitignored)  >  Robot profile defaults
```

### Runtime & Host Probing Matrix

| Concern | Portable Strategy | Example Override / Fallback |
| :--- | :--- | :--- |
| **Python / Venv Activation** | Source optional env activation script only if present; invoke configurable interpreter | `ROBOT_ENV_ACTIVATE`, `PYTHON_BIN` (fallback: current `python3` / venv `python`) |
| **Policy Server URL** | Parameterize endpoint and health-probe the configured URL rather than localhost defaults | `SERVER_URL` -> probe `${SERVER_URL%/}/health` |
| **Web Console Bind** | Configurable bind host and port | `CONSOLE_HOST` (default `0.0.0.0`), `CONSOLE_PORT` (default `8099`) |
| **ROS1 / Network Routing IP** | Parse master host dynamically from `ROS_MASTER_URI` (or equivalent discovery URI) before running `ip route get` | `urlparse(ROS_MASTER_URI).hostname` + `ROS_IP` fallback |
| **SDK / URDF Assets** | Check explicit env vars first, then ordered optional fallback directories, failing with an actionable error | `ROBOT_SDK_ROOT` / `ASTRIBOT_SDK_ROOT` |
| **Video Codec Support** | Probe `cv2.VideoWriter` write support on startup/export rather than assuming system Python bundles FFmpeg | `mp4v` / `avc1` fallback or prompt user to switch venv Python |
| **JS Syntax Validation** | Prefer `node --check`; fall back to system JSC (`libjavascriptcoregtk`) or headless browser when `node` is absent | Documented in [Testing & Showcase](./testing-and-showcase.md) |
| **Remote Bundle Transfer** | Check `command -v rsync` on both ends; fall back cleanly to `tar -cf - ... \| ssh ... 'tar -xf - ...'` | Avoid assuming `rsync` exists in minimal GPU containers |

---

## 2. Minimal Portable Adapter Interfaces

Keep each interface narrow so adapters stay tiny (< 150–300 lines per robot/sim):

### 2.1 `RobotAdapter`

```python
class RobotAdapter:
    name: str
    capabilities: set[str]  # See capability flags in Section 3

    def get_state(self) -> dict: ...         # Proprioception, locked-axis flags, timestamps, health
    def get_observation(self) -> dict: ...   # Named RGB uint8 frames + timestamps + freshness check
    def execute_chunk(self, cmd_chunk, **opts) -> "ExecutionReport": ...
    def reset(self, target_spec: dict) -> dict: ...
    def stop(self) -> None: ...              # Hardware/sim controller stop (distinct from PID kill)
```

### 2.2 `PolicyAdapter`

```python
class PolicyAdapter:
    def health(self) -> dict: ...
    def set_task_or_prompt(self, spec: dict) -> dict: ...
    def reset(self, init_state, **opts) -> dict: ...
    def predict_chunk(self, obs, state, **opts) -> tuple[Any, dict]: ...
    def record_obs(self, obs, state, step: int) -> None: ...    # Optional (only if stateful/recording)
    def flush_recording(self) -> dict: ...                      # Optional artifact export
```

### 2.3 `SafetyEnvelope` & Verification Layers

Pipeline order (never reorder):

```text
raw_pred = policy.predict_chunk(...)
decoded  = decode_action(raw_pred, frame_convention)
validate_raw_sanity(raw_pred, decoded)        # Log/alert NaNs, Inf, or severe violations BEFORE clamp hides them
aligned  = apply_optional_alignment(decoded)  # Only if calibration/alignment explicitly enabled
safe_cmd, interventions = safety_envelope.clamp_and_verify(aligned, current_state, locked_dofs)
report   = robot.execute_chunk(safe_cmd)
```

Document clearly in every robot profile **where** each safety constraint lives:

| Constraint Type | Ideal Client (`SafetyEnvelope`) Check | Ideal Server / Controller Check |
| :--- | :--- | :--- |
| **Workspace / Collision Floor** | Hard clamp & `interventions` counter (always active) | Firmware/workspace soft limits (defense in depth) |
| **Locked DOFs** (waist/head/base) | Assert `locked_max_delta <= tol` before execution | Controller lock flags (`lock_torso`, etc.) |
| **Per-Step Velocity / Jump** | Assert finite & detect discontinuities | Hermite smoothing & step clamp in server/driver |
| **Timeout / Heartbeat** | Stall/heartbeat watchdog + operator stop signal | Low-level tracking-error & watchdog abort |

### 2.4 `CalibrationProvider`

Resolve sensor/camera calibration strictly in order, tagging `calib_source` explicitly in UI & logs:
1. Live hardware calibration service (e.g., ROS calibration service or simulator camera API)
2. Local machine calibration file (`calibration.local.json`, gitignored)
3. Versioned embodiment profile defaults (clearly flagged `"source": "default_fallback"`)

### 2.5 `ExecutionReport` (First-Class Accounting)

Every `execute_chunk()` call returns structured execution feedback so stateful policies, loggers, and safety monitors never guess what the robot actually ran:

- `requested_steps: int` — steps returned by policy / requested for execution
- `executed_steps: int` — steps actually acknowledged by actuator/sim
- `last_accepted_cmd` — final command vector sent (critical for server chunk-blending alignment)
- `terminal_measured_state` — measured robot state at end of chunk
- `max_step_delta: float` — peak Cartesian/joint increment observed
- `locked_max_delta: float` — peak drift on supposedly locked DOFs
- `interventions: dict` — e.g., `{"z_clamped": int, "min_z_m": float, "clamped_dims": [...]}`
- `termination_reason: str` — `"completed" | "operator_stop" | "watchdog" | "safety_abort" | "error"`
- `timestamps: dict` — wall-clock start/end, inference latency, control loop jitter

---

## 3. Capability Flags & Graceful UI/API Degradation

The platform core queries `capabilities` at startup and disables/hides unsupported panels automatically:

| Capability Flag | Enables | When Absent |
| :--- | :--- | :--- |
| `cartesian_control` / `joint_control` | Coordinate-space conversions & plot axes | Plot only active control space |
| `multi_camera` | Multi-view mosaic (`head + wrists`) | Single main camera viewport |
| `gripper` | Gripper open/close plot & `gripper_rate` tuning | Joint/pose plots only |
| `camera_projection` | 3D->2D predicted trajectory overlay on camera image | Top-down `XY` / `Z` charts only |
| `hud_alignment` | Bounded auto-align or visual placement guide | Hide alignment controls |
| `whole_body_ik` | Offline IK reach verification & shifted init poses | Direct target poses only |
| `video_prompt` | Video prompt upload/catalog & prompt-vs-live replay | Text/task-ID selector + single video |
| `model_rollout` | Future video denoising (`K > 0`) & 3-panel replay | Standard 2-panel or live replay |
| `cfg_scale` / `adaptive_horizon` | Guidance scale & dynamic horizon controls | Fixed step / deterministic policy |
| `physical_reset` / `sim_reset` | Dedicated subprocess smooth reset or instant sim reset | Manual reset prompt |

---

## 4. Orchestrator State Machine & Cancellation Semantics

Maintain a strict single-flight lock for mutating robot/sim state:
- **`IDLE`**: Allows read-only `DRY_RUN`, `RESETTING`, `ALIGNING` (if supported), or `LIVE_ROLLOUT`.
- **`RESETTING` / `ALIGNING`**: Runs bounded reset/alignment worker; reconciles back to `IDLE` on exit.
- **`DRY_RUN`**: Executes decoding, transforms, `SafetyEnvelope`, and optional projections with zero actuator dispatch.
- **`LIVE_ROLLOUT`**: Runs isolated `RobotAdapter` worker + synchronized media/telemetry recorder.
- **`ERROR` / `STOPPED`**: Entered on unexpected exit, safety intervention, or operator stop; blocks new rollouts until explicitly cleared or reset.

**Stop Protocol**:
1. Signal cooperative stop file/event so worker exits control loop cleanly and flushes artifacts.
2. Escalate to process-group termination (`os.killpg(..., SIGTERM)` -> `SIGKILL` after grace period).
3. Invoke `RobotAdapter.stop()` in a clean one-shot call so low-level servos halt regardless of worker exit state.
