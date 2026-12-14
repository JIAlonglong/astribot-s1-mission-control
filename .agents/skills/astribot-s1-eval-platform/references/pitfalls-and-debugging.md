# Real Engineering Pitfalls & Verified Fixes (Astribot S1)

Every issue below occurred during live S1 testing and was diagnosed from telemetry (`telemetry.jsonl`, `*_status.json`, 3-view videos) and fixed in this codebase.

---

## 1. Sawtooth Backward Pullback Across Chunks ("老是有回退")

- **Symptom**: Arm advances slightly for `0.2 s` then snaps backward every chunk boundary.
- **Root Cause**: Remote policy server uses C1 Hermite blending anchored at `self._prev_sent20 = exec20[-1]` (the **last step** of the returned chunk). Client passed `exec_horizon = 14` on `/reset` (`step_chunk` always returned length `14`), while `worker_rollout.py` silently truncated `exec_chunk = chunk34[:6]`. On the next call, the server blended outward from predicted step `13` while the real robot stopped at step `5`, creating repeated backward snaps (`-3.5 cm`).
- **Fix**:
  1. Add optional per-call `exec_horizon` to server `StepChunkRequest` and client `AstribotS1HttpClient.step_chunk`.
  2. Server cuts `exec20 = blended20[:eff_h]` and updates `_prev_sent20 = exec20[-1]`.
  3. Client **never silently slices** returned `chunk34` — always execute full `exec_chunk = chunk34`.
  4. Verified boundary continuity dropped from `-3.5 cm` snaps to **`0.04–0.19 cm`** even across dynamic `6 → 14 → 6` transitions.

---

## 2. Tabletop Collision & `torso_m = 0.0485` Safety Abort ("一直打到桌子")

- **Symptom**: Arm drives down into the table until `Controller` raises `Robot did not track commands: {'torso_m': 0.0485}` (`limit = 0.04 m`).
- **Root Cause**: `workspace_align.json` had `dz_cm = -5.5` with `apply_to_policy = true`. The model commanded normal grasp height `R_z = 0.8125–0.8209 m`, and `model_chunk_to_robot_c34` added `-0.055 m`, pushing `R_z` down to **`0.7575 m`** directly into the physical tabletop; meanwhile `s1_ik.py` clipped Z only at `0.58 m` and `use_align=False` skipped clamping completely.
- **Fix**:
  1. Default `apply_to_policy = False` everywhere (`_alignment`, `app.py`, UI, and forced `False` inside `AUTO_ALIGN`).
  2. Raise `DEFAULT_ARM_XYZ_MIN[2]` from `0.58` to **`0.79 m`** (`s1_ik.py`).
  3. Always apply `clamp_robot_chunk_c34` even when `use_align=False`, logging `z_clamped` and `min_arm_z_m`.

---

## 3. Vision vs. Proprioception Conflict Causing Hover/Hesitation ("犹豫不往前抓")

- **Symptom**: Left arm hovers at table edge (`x ≈ 0.39 m`), hesitates for 15+ chunks, gripper never closes (`L_g_max ≈ 1.17`).
- **Root Cause**: Auto-align backed torso up by `dx_cm = -9.0` (`torso_x = 0.098 m`) while `apply_to_policy = True` added `+9 cm` to state X sent to the policy. The policy thought the gripper had already reached `x = 0.485 m` while the camera image clearly showed the target still `15 cm` away. Additionally, `-9 cm` subtracted from model X outputs prevented the arm from reaching forward.
- **Fix**:
  - Force `apply_to_policy = False` during auto-align (physical camera framing alignment only).
  - Clamp automatic torso shifts to **`dx ∈ [-3, 3], dy ∈ [-4, 4], dz ∈ [-2, 4] cm`** (`hud_auto_align.py`) and emit clear Chinese guidance telling the operator to slide the tabletop mat/basket physically when larger offset is needed.

---

## 4. Short Horizon + Weak CFG Loop Under Domain Shift ("一直往后退")

- **Symptom**: Under large domain shift (seen dark patterned mat -> unseen bright mat + cross-arm layout swap), `CFG = 2.5` or short horizons (`6 / 10 / 12`) repeatedly pulled back after the first few steps.
- **Empirical Finding**:
  - `CFG = 2.5`: pulled back to resting wait pose on `5/5` trials.
  - `CFG = 3.5` + fixed `exec_horizon = 12`: stalled mid-approach on `4/4` trials.
  - `CFG = 3.5` + fixed **`exec_horizon = 14–15`**: committed cleanly forward to `x = 0.53–0.61 m` on `4/4` trials.
- **Rule of Thumb**: When domain gap is high, uncheck adaptive horizon and use fixed `exec_horizon = 14–15` with `CFG = 3.0–3.5`.

---

## 5. Slow / Non-Closing Gripper

- **Symptom**: Arm moves into grasp pose, policy outputs `gripper = 100`, physical fingers barely move before lifting.
- **Root Cause**: Default `Controller` `gripper_rate` was throttled too low.
- **Fix**: Explicitly pass `gripper_rate=200.0` (with `cartesian_rate=0.35`) when instantiating `Controller` in `worker_rollout.py`.

---

## 6. Execution Cutting Off Mid-Task ("超时直接暂停")

- **Root Cause**: Hardcoded episode deadline (`~15–20 s`) / small `max_chunks`.
- **Fix**: Support `deadline = 0.0` (disables wall-clock abort) and `max_chunks <= 0` (`itertools.count()`) so the operator controls stop timing manually or completes long grasps smoothly.

---

## 7. Verification Trap: `dry_run=True` Masks True `max_step_jump_cm` Across Chunks

- **Behavior**: On `deploy_server.py`, when `dry_run=True`, returned `cmd34_chunk` and `self._prev_sent20` remain frozen at `init_c34`, while actual predictions sit in `info["predicted_cmd34_chunk"]`. Chaining `cur_c34 = pred[-1]` across multiple `dry_run=True` calls causes `max_step_jump_cm` to grow artificially (`3.5 → 24.5 → 45.4 cm`).
- **Fix**: Check multi-chunk continuity in `dry_run=True` on `predicted_cmd34_chunk` boundary deltas, OR test pure HTTP `dry_run=False, record_dir=None` (with ZERO robot SDK loaded) inside a `try ... finally` that resets `dry_run=True` afterward.

---

## 8. Physical Tabletop & Object Gotchas

- **Lightweight Tall Cylinders (Empty Cola Can)**: If slightly off-center by `1–2 cm` on a slick mat, one finger tip nudges and tips the can before closure. Add base weight (`~100–150 g`) and keep `>= 18 cm` clearance from the basket rim so fingers aren't blocked during wrap.
- **Edge Placement**: Placing elongated objects (corn) right along the front edge of the safe zone parallel to the fingers leaves zero approach runway; push `8–12 cm` deeper and angle `30°–45°`.
- **Head Pitch Consistency**: Keep head pitch near training nominal `0.908 rad (~52°)` via one-click upper-body reset before starting trials; drifted pitch (`0.84 rad`) lowers HUD alignment and object framing.

---

## 9. Environment Gotchas (OpenCV, JS Syntax, SSH)

- **System Python vs Venv Python**: Always use `/home/astribot/core-wam/.venv/bin/python` for `cv2.VideoCapture` / `VideoWriter`; system `/usr/bin/python3` triggers GStreamer missing-codec errors on MP4 files.
- **JS Check Without `node`**: Validate `static/app.js` using `ctypes` -> `CDLL("libjavascriptcoregtk-4.0.so.18")` -> `JSCheckScriptSyntax`.
- **Remote Server Has No `rsync`**: Transfer large bundles via `tar -cf - ... | ssh ... 'tar -xf - ...'` instead of `rsync`.
