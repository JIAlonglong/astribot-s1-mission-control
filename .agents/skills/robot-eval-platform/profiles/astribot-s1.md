# Robot Profile: Astribot S1 (Real Robot Reference Profile)

Complete hardware contracts, coordinate transforms, safety limits, verified debugging numbers, and host reference notes for **Astribot S1** (`ROS1` + `250 Hz` Cartesian29 WBC + remote/local HTTP policy server).

---

## 1. Embodiment Identity & Capabilities

- **Robot**: Astribot S1 (dual 7-DOF arms + 2-finger grippers + 4-DOF torso + 2-DOF head + 3-DOF omnidirectional chassis)
- **Primary Transport**: `ROS1` read-only telemetry (`RosStreams`, `state_space="cartesian29"`) + subprocess `core.astribot_api.Astribot(freq=250, high_control_rights=True)`
- **Strict Process Isolation**: NEVER import or instantiate `Astribot` inside `app.py`, `robot_bridge.py`, `hud_auto_align.py`, or `projection.py`. All actuation runs inside isolated child processes (`worker_rollout.py`, `reset_upper_body_to_init.py`) launched with `start_new_session=True`.
- **Declared `capabilities`**:
  `cartesian_control`, `multi_camera`, `gripper`, `camera_projection`, `hud_alignment`, `whole_body_ik`, `cfg_scale`, `adaptive_horizon`, `video_prompt`, `model_rollout`, `physical_reset`.

---

## 2. Config Overrides & Transport Defaults

| Setting | Env Var / Override | Default |
| :--- | :--- | :--- |
| Environment Activation | `ROBOT_ENV_ACTIVATE` | `/home/astribot/core-wam/activate.sh` (optional if already active) |
| Python Interpreter | `PYTHON_BIN` | `python` (expects `core-wam` Python `3.8.10` or compatible S1 SDK env) |
| Policy Server URL | `SERVER_URL` | `http://127.0.0.1:8095` |
| Web Console Bind | `CONSOLE_HOST`, `CONSOLE_PORT` | `0.0.0.0` : `8099` |
| ROS1 Master | `ROS_MASTER_URI` | `http://192.168.0.10:11311` (`unset ROS_HOSTNAME`) |
| Local ROS Interface IP | `ROS_IP` | Auto-detected via `ip route get <ROS_MASTER_HOST>` (`detect_robot_ros_ip()`), fallback `192.168.0.75` |
| SDK / URDF Root | `ASTRIBOT_SDK_ROOT` / `PI05_SDK_ROOT` | Checked before workstation fallback paths for `s1_tcp.MODEL` |

---

## 3. State & Action Contract (`34D` / `29D` / `joint25`)

### `34D` Policy Vector (`c34`)

| Slice | Dim | Quantity | Units & Conventions | Lock Status |
| :--- | :--- | :--- | :--- | :--- |
| `0:3` | 3 | Torso XYZ | Meters in SDK base frame | Locked (`locked_max_delta == 0.0`) |
| `3:9` | 6 | Torso rotation (`rot6d`) | Row-major `[row0(3), row1(3)]` via Gram-Schmidt | Locked |
| `9:12` | 3 | Left Arm XYZ | Meters in SDK base frame | Active |
| `12:18` | 6 | Left Arm `rot6d` | Gram-Schmidt orthonormal | Active |
| `18` | 1 | Left Gripper | `[0.0, 100.0]` (`0` = open, `100` = closed) | Active |
| `19:22` | 3 | Right Arm XYZ | Meters in SDK base frame | Active |
| `22:28` | 6 | Right Arm `rot6d` | Gram-Schmidt orthonormal | Active |
| `28` | 1 | Right Gripper | `[0.0, 100.0]` (`0` = open, `100` = closed) | Active |
| `29:31` | 2 | Head `[yaw, pitch]` | Radians (nominal tabletop pitch `~0.908 rad ≈ 52°`) | Locked |
| `31:34` | 3 | Chassis `[x, y, yaw]` | Stationary during tabletop manipulation | Locked |

- **`29D` Cartesian (`state_space="cartesian29"`)**: equals `c34[:29]`. Assemble full `34D` by concatenating `joint25[23:25]` (head) and `joint25[0:3]` (chassis).
- **Quaternion Sign-Lock**: When converting `rot6d -> quat_xyzw` via `c34_to_s1_sdk`, always pass `prev_l_quat` and `prev_r_quat` to enforce `dot(q, prev_q) >= 0` and avoid 360-degree wrist flips.
- **Controller Lock Flags**: Always instantiate `Controller` with `lock_torso=True, lock_head=True, lock_chassis=True`, `gripper_rate=200.0`, and `cartesian_rate=0.35`.

---

## 4. Coordinate Frames, Camera Projection & Offline IK

- **SDK Base vs MuJoCo World (`R_MJ_FROM_SDK`)**:
  - SDK base: `+X` forward, `+Y` left, `+Z` up.
  - MuJoCo world: `-Y` forward, `+X` left, `+Z` up (`p_mj = [y_sdk, -x_sdk, z_sdk]`).
  ```python
  R_MJ_FROM_SDK = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
  ```
- **Camera Image Contract**: `step_chunk`, `record_obs`, and `hud` expect **`uint8` `RGB`** (`1280×720`); convert ROS/OpenCV `BGR` frames with `cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)`.
- **Factory Camera Intrinsics (`projection.py`)**:
  1. Query live ROS1 service `/astribot_sensor_calib_info_server` (`std_srvs/Trigger`) when `rospy` is active; cache locally for offline dry-run.
  2. Fallback `DEFAULT_S1_HEAD_K` (`1280×720`): `fx=748.0288, fy=747.6880, cx=633.3759, cy=355.1975`.
  - Forward kinematics (`s1_head_twc_from_c34`) + OpenGL `-Z` camera projection (`depth = -pc[2]`, `xn = pc[0]/depth`, `yn = -pc[1]/depth`, distortion `(k1, k2, p1, p2, k3)`); offset gripper flange along `-R[:, 1]` by `DEFAULT_TIP_OFFSET_M = 0.13 m` (`sdk_arm_tip_xyz`) so overlays track finger pinch centers.
- **Offline Upper-Body IK (`s1_ik.py`)**:
  - URDF joint limits (`0.02 rad` margin) + `S1TCP` + `scipy.optimize.least_squares` chained across `astribot_torso` -> `astribot_arm_left` -> `astribot_arm_right` keeping both TCPs and torso orientation fixed and chassis locked.
  - Verified reach from `pnp_0827_ep000016` base (`torso_xyz ≈ [0.191, 0.0, 1.255]` m):
    - `dx ∈ [-10, +10] cm` (`<= 0.003 mm` error)
    - `dz ∈ [-10, +6] cm` (`<= 0.061 mm` error); `dz = +8 cm` **FAILS** (`torso = 19.04 mm`).
- **HUD Auto-Align Safe Bounds (`hud_auto_align.py`)**:
  - Restrict automatic shifts strictly to **`dx ∈ [-3.0, +3.0] cm`**, **`dy ∈ [-4.0, +4.0] cm`**, **`dz ∈ [-2.0, +4.0] cm`**.
  - Runs global + `1.5 cm` local `/hud` homography search, spawns `reset_upper_body_to_init.py`, re-measures `/hud`, rolls back monotonically if score drops `> 0.005`, and forces `apply_to_policy = False`.

---

## 5. Safety Envelope & Constraint Ownership

- **Universal Arm Workspace Box (`s1_ik.py`)**:
  - `DEFAULT_ARM_XYZ_MIN = [0.08, -0.62, 0.79]` m, `DEFAULT_ARM_XYZ_MAX = [0.82, 0.62, 1.38]` m.
  - Grasps contact objects around `0.812–0.845 m`; physical tabletop sits near `0.76–0.78 m`. Clamping Z at `0.79 m` unconditionally in `clamp_robot_chunk_c34` / `model_chunk_to_robot_c34` (even with `apply_to_policy = False`) prevents strikes while preserving grasps.
- **Where Each Limit Lives**:
  - **Policy Server (`deploy_server.py`)**: Enforces `<= 3.5 cm/frame` step clamping & Hermite C1 blending (`_prev_sent20 = exec20[-1]`) and reports `max_step_jump_cm` telemetry.
  - **Worker (`worker_rollout.py`)**: Unconditionally clamps workspace Z/XY via `s1_ik.py`, explicitly asserts `locked_max_delta < 1e-3`, sends full `chunk34` without truncation, and supports operator horizons (`deadline = 0.0`, `max_chunks <= 0`).
  - **Low-Level WBC Controller**: Enforces torso/tracking-error abort limits (`limit = 0.04 m`).
- **E-STOP Protocol**:
  1. Touch `_stop_file` / set stop event -> `os.killpg(pid, SIGTERM)` on active worker session.
  2. Immediately invoke one-shot subprocess `Astribot(freq=250, high_control_rights=True).stop_robot()`. *(Software stop only — still keep physical E-STOP within reach.)*

---

## 6. Verified Incident History & Empirical Tuning (S1 + PureWAM)

- **Sawtooth Pullback Fix (`0.04–0.19 cm` verified C1 continuity)**: Remote server updates `_prev_sent20 = exec20[-1]`; old client sliced `chunk34[:6]` from `14`-step responses causing `-3.5 cm` snaps. Passing per-call `exec_horizon` + executing `100%` of `chunk34` achieved `0.04–0.19 cm` boundary continuity across `6 -> 14 -> 6` transitions.
- **Tabletop Crash (`torso_m = 0.0485 > 0.04 m`)**: Caused by `workspace_align.json` `dz_cm = -5.5` with `apply_to_policy = True` pushing commanded `R_z = 0.8125 m` down to `0.7575 m` while old Z clamp sat at `0.58 m` and skipped clamping when alignment was off. Fixed by defaulting `apply_to_policy = False` everywhere and enforcing `0.79 m` floor unconditionally.
- **Vision-vs-Proprioception Hesitation (`dx_cm = -9.0`, `L_g_max ≈ 1.17`)**: Shifting torso `-9 cm` with `apply_to_policy = True` told the policy the gripper was already at `x = 0.485 m` while `x_real ≈ 0.39 m` hovered short of the target. Fixed via forced `apply_to_policy = False` and `dx ∈ [-3, 3] cm` auto-align clamp.
- **Domain-Shift Horizon / CFG Sweet Spot**: On unseen bright mat + layout swaps, `CFG = 2.5` pulled back on `5/5` trials; `CFG = 3.5, horizon = 12` stalled mid-approach (`4/4`); `CFG = 3.5` with fixed **`exec_horizon = 14–15`** committed cleanly (`4/4`, `x = 0.53–0.61 m`).
- **Dry-Run Jump Trap**: On server `dry_run=True`, `_prev_sent20` stays frozen at `init_c34` while predictions sit in `info["predicted_cmd34_chunk"]`, causing naive multi-chunk chaining to report artificial jumps (`3.5 -> 24.5 -> 45.4 cm`). Verify continuity on `predicted_cmd34_chunk` deltas or via pure-HTTP `dry_run=False, record_dir=None` in `try ... finally`.
- **Slow Gripper**: Fixed by setting `gripper_rate=200.0` (with `cartesian_rate=0.35`).
- **Physical Tabletop Setup**: Add `~100–150 g` weight to empty cola cans so slight finger touch won't tip them; keep `>= 18 cm` basket clearance; place elongated props (corn) `8–12 cm` inside safe zone at `30°–45°`; keep head pitch near `0.908 rad (~52°)` (drifted `0.84 rad` degrades framing/HUD).

---

## 7. Reference S1 Workstation Notes (Machine-Specific, Optional Elsewhere)

- Tested S1 control workstation ran Ubuntu `20.04`, Python `3.8.10` (`/home/astribot/core-wam/.venv/bin/python` — required there because system Python `cv2` lacked FFmpeg MP4 codecs, while `3.8.10` requires `from __future__ import annotations` and no backslashes inside f-string `{...}`), Git `2.25` (without `git init -b`), `libjavascriptcoregtk-4.0.so.18` for JS checking without `node`, and `tar`-over-SSH instead of missing `rsync` on the remote GPU container. Treat all of these as workstation-specific notes, not portable platform requirements.
