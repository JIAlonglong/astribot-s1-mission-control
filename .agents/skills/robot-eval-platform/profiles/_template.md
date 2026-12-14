# Robot / Simulator Profile Template

Copy this file to `profiles/<robot-or-sim>.md` when onboarding a new embodiment or simulator into `robot-eval-platform`. Fill every section concisely and delete non-applicable optional lines.

---

## 1. Embodiment Identity & Capabilities

- **Robot / Simulator Name**: `<e.g., Franka Emika Panda (MuJoCo) / Unitree G1 / ALOHA>`
- **Primary Transport**: `<ROS1 / ROS2 / gRPC / REST / Direct Python SDK / Sim Env>`
- **Control Frequency**: `<e.g., 20 Hz / 50 Hz / 250 Hz>`
- **Declared `capabilities` Set**:
  - Control space: `cartesian_control` / `joint_control`
  - Cameras: `multi_camera` (or single view)
  - End-effector: `gripper` (or dexterous hand / none)
  - Geometry & calibration: `camera_projection`, `hud_alignment`, `whole_body_ik`
  - Policy & prompt features: `cfg_scale`, `adaptive_horizon`, `video_prompt`, `model_rollout`
  - Reset mode: `physical_reset` / `sim_reset`

---

## 2. Runtime, Environment & Discovery Overrides

| Setting | Env Var / CLI Override | Default / Notes |
| :--- | :--- | :--- |
| Environment Activation | `ROBOT_ENV_ACTIVATE` | `<optional venv activate.sh>` |
| Python Interpreter | `PYTHON_BIN` | `<python3 or venv python>` |
| Policy Server URL | `SERVER_URL` | `<http://127.0.0.1:8095>` |
| Console Host / Port | `CONSOLE_HOST`, `CONSOLE_PORT` | `<0.0.0.0 : 8099>` |
| SDK / URDF Root | `ROBOT_SDK_ROOT` | `<path to URDF / XML / SDK>` |
| Transport Discovery | `<ROS_MASTER_URI / domain ID / sim host>` | `<never hardcode LAN IPs>` |

---

## 3. State & Action Contract

| Slice / Field | Dim | Quantity | Units & Conventions | Mutable / Locked |
| :--- | :--- | :--- | :--- | :--- |
| `<e.g., arm_pose>` | `<7>` | `<xyz + quat_xyzw>` | `<meters, robot base frame>` | `<active>` |
| `<e.g., gripper>` | `<1>` | `<width or norm [0,1]>` | `<0=open, 1=closed>` | `<active>` |
| `<e.g., base/torso>` | `<...>` | `<...>` | `<...>` | `<locked>` |

- **Orientation Continuity Rule**: `<e.g., enforce dot(q, q_prev) >= 0 or rot6d Gram-Schmidt>`
- **Camera Image Contract**: `<e.g., 1280x720 uint8 RGB; convert OpenCV BGR -> RGB>`

---

## 4. Coordinate Frames, Kinematics & Calibration

- **Robot Base Frame vs World/Policy Frame**: `<axis mapping / transform matrix>`
- **CalibrationProvider Order**:
  1. `<Live hardware/sim calibration API>`
  2. `<Local gitignored calibration JSON>`
  3. `<Fallback nominal intrinsics K / distortion>`
- **IK / Reach Bounds** (if `whole_body_ik` / `hud_alignment` enabled): `<reachable bounds & tip offset>`

---

## 5. Safety Envelope & Reset / Stop Semantics

- **Workspace Bounding Box / Collision Floor**: `<min/max XYZ, Z table floor in meters>`
- **Per-Step Velocity / Jump Clamp**: `<max linear cm/step & angular deg/step>`
- **Where Constraints Are Enforced**:
  - Policy Server: `<what server clamps/blends>`
  - Client `SafetyEnvelope`: `<what client clamps unconditionally & reports in ExecutionReport>`
  - Low-Level Controller / Firmware: `<tracking error limits, joint limits>`
- **Gripper / Auxiliary Rate Settings**: `<explicit rate/gain required so effector doesn't lag>`
- **Reset Protocol**: `<subprocess smooth joint reset vs simulator env.reset()>`
- **Stop / E-STOP Protocol**: `<cooperative flag -> process-group kill -> RobotAdapter.stop(); physical E-STOP note>`

---

## 6. Empirical Notes & Known Quirks

- `<Policy guidance / chunk horizon sweet spots observed for this robot>`
- `<Physical setup rules: table clearance, lighting, object weight/spacing>`
- `<Host OS / codec / SDK workarounds verified on this platform>`
