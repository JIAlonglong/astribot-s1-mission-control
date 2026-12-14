# Astribot S1 Hardware Contracts, Camera Calibration & IK

## 1. Python Runtime & ROS1 Networking

- **Required Python**: `/home/astribot/core-wam/.venv/bin/python` (**Python 3.8.10**).
  - Source `/home/astribot/core-wam/activate.sh` before starting Flask or workers.
  - **Python 3.8 syntax rules**: Always add `from __future__ import annotations` at top of module if using `X | Y` hints (or use `Optional`, `Dict`, `List` in runtime signatures), and never place backslashes inside `{...}` in f-strings.
  - **Video codecs**: System `python3` OpenCV often lacks GStreamer/FFmpeg MP4 write support; always run video read/encode/collage scripts with `/home/astribot/core-wam/.venv/bin/python`.
- **ROS1 Connection**:
  - Default master: `ROS_MASTER_URI=http://192.168.0.10:11311`, `unset ROS_HOSTNAME`.
  - Auto-detect local interface IP reaching master:
    ```bash
    ip route get 192.168.0.10 | sed -n 's/.*src \([0-9.]*\).*/\1/p'
    ```
  - Fallback `ROS_IP=192.168.0.75`.

---

## 2. State Vectors & Coordinate Frames

### `34D` Policy State / Action (`c34`)

| Slice | Dim | Quantity | Units / Conventions |
| :--- | :--- | :--- | :--- |
| `0:3` | 3 | Torso XYZ | Meters in SDK base frame |
| `3:9` | 6 | Torso rotation (`rot6d`) | Row-major `[row0(3), row1(3)]` via Gram-Schmidt |
| `9:12` | 3 | Left Arm XYZ | Meters in SDK base frame |
| `12:18` | 6 | Left Arm `rot6d` | Gram-Schmidt orthonormal |
| `18` | 1 | Left Gripper | `[0.0, 100.0]` (`0` = fully open, `100` = fully closed) |
| `19:22` | 3 | Right Arm XYZ | Meters in SDK base frame |
| `22:28` | 6 | Right Arm `rot6d` | Gram-Schmidt orthonormal |
| `28` | 1 | Right Gripper | `[0.0, 100.0]` |
| `29:31` | 2 | Head `[yaw, pitch]` | Radians (standard pitch `~0.908 rad ≈ 52°`) |
| `31:34` | 3 | Chassis `[x, y, yaw]` | Locked stationary during manipulation |

- **`29D` Cartesian (`state_space="cartesian29"`)**: equals `c34[:29]`. Read full `34D` by concatenating `joint25[23:25]` (head) and `joint25[0:3]` (chassis).
- **Quaternion Sign-Lock**: When converting `rot6d -> quat_xyzw` for SDK execution, pass `prev_l_quat` / `prev_r_quat` to `c34_to_s1_sdk` to enforce `dot(q, prev_q) >= 0` and prevent 360-degree wrist flip discontinuities.
- **SDK Base vs MuJoCo World (`R_MJ_FROM_SDK`)**:
  - SDK base: `+X` forward, `+Y` left, `+Z` up.
  - MuJoCo world: `-Y` forward, `+X` left, `+Z` up (`p_mj = [y_sdk, -x_sdk, z_sdk]`).
  ```python
  R_MJ_FROM_SDK = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
  ```

---

## 3. Camera Inputs & Factory Intrinsics Projection (`projection.py`)

- **Color Channels**: Policy server (`step_chunk`, `record_obs`, `hud`) strictly expects **`uint8` `RGB`** images. ROS/OpenCV frames are `BGR` -> always convert `cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)`.
- **Factory Intrinsics Service**:
  - Query read-only ROS1 service `/astribot_sensor_calib_info_server` (`std_srvs/Trigger`) ONLY when `rospy` is initialized; cache JSON locally for offline dry-run use.
  - Fallback `DEFAULT_S1_HEAD_K` (`1280×720`): `fx=748.0288, fy=747.6880, cx=633.3759, cy=355.1975`.
- **Forward Kinematics & OpenGL Projection (`s1_head_twc_from_c34`)**:
  - `torso[0:9]` + `head[29:31]` yield exact `4×4` `T_world_cam` in MuJoCo world.
  - OpenGL camera convention: look along `-Z`, image `+Y` down -> `depth = -pc[2]`, `xn = pc[0]/depth`, `yn = -pc[1]/depth`, apply radial/tangential distortion `(k1, k2, p1, p2, k3)` if non-zero.
  - Gripper flange poses sit low in frame; offset along `-R[:, 1]` by `DEFAULT_TIP_OFFSET_M = 0.13 m` (`sdk_arm_tip_xyz`) so projected `L/R` dots track the pinch center between the fingers.

---

## 4. Offline Upper-Body IK & Safe Workspace Bounds (`s1_ik.py`)

- **Solver**: Uses URDF joint limits (`0.02 rad` margin) + `S1TCP` + `scipy.optimize.least_squares` chained across `astribot_torso` → `astribot_arm_left` → `astribot_arm_right` while keeping both TCPs and torso orientation fixed and chassis locked.
- **Verified Kinematic Reach (`pnp_0827_ep000016` base `torso_xyz ≈ [0.191, 0.0, 1.255]`)**:
  - `dx ∈ [-10, +10] cm`: solves cleanly (`<= 0.003 mm` error).
  - `dz ∈ [-10, +6] cm`: solves cleanly (`<= 0.061 mm` error).
  - `dz = +8 cm`: **FAILS** IK tolerance (`torso = 19.04 mm`).
- **Auto-Align Operating Bounds (`hud_auto_align.py`)**:
  - Restrict automatic camera-alignment torso shifts strictly to **`dx ∈ [-3.0, +3.0] cm`**, **`dy ∈ [-4.0, +4.0] cm`**, **`dz ∈ [-2.0, +4.0] cm`**. Larger shifts deform the robot-to-tabletop distribution; prompt the operator to move the physical mat/objects instead.
- **Universal Arm Workspace Z Floor**:
  - `DEFAULT_ARM_XYZ_MIN = [0.08, -0.62, 0.79]` m, `DEFAULT_ARM_XYZ_MAX = [0.82, 0.62, 1.38]` m.
  - Physical grasp contacts occur around `0.812–0.845 m`; clamping Z at `0.79 m` allows grasping without colliding with the table (`~0.76–0.78 m`).
