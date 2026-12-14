# Universal Evaluation Platform Pitfalls (Real Robot & Simulator)

The failure classes below generalize lessons learned across real-world robot evaluation, teleoperation/in-context-learning pipelines, and simulation harnesses. Each item separates **Broadly Universal** principles from **Conditionally Transferable** details specific to particular model families or embodiments.

---

## 1. Stateful Chunk / Horizon Desynchronization (Sawtooth Pullback)
- **Universal**: If a policy server, smoother, or controller assumes continuous state across chunks (e.g., Hermite blending from the last returned step, temporal ensemble buffers, or recurrent hidden states), **never silently truncate the chunk client-side**.
- **Symptom**: Smooth motion within a chunk followed by periodic snap-backs ("sawtooth") or velocity spikes at every chunk boundary.
- **Fix**: Synchronize requested vs actual executed horizon (`exec_horizon`) explicitly via protocol, always report executed steps in `ExecutionReport`, and never slice away unexecuted tail steps behind the policy's back.

## 2. Conditional or Bypassed Safety Validation
- **Universal**: Safety bounds (workspace bounding boxes, collision floors, locked-axis assertions, per-step jump guards) must **never** live exclusively inside an optional coordinate-transform or alignment branch (`if use_align: clamp(...)`).
- **Symptom**: Disabling alignment or switching tasks accidentally bypasses workspace collision checks, causing table strikes or limit aborts.
- **Fix**: Place `SafetyEnvelope.clamp_and_verify()` unconditionally at the end of the post-transform pipeline, check raw predictions for NaNs/extremes before clamping hides them, and log every clamp intervention.

## 3. Observation-Proprioception & Frame Mismatch
- **Universal**: Policies fail silently (hovering, drifting, oscillating) whenever visual observations and proprioceptive vectors disagree on coordinate frames, units, or sensor order.
- **Common Causes**:
  - Camera RGB vs OpenCV BGR channel swap (`uint8` ordering).
  - Unflagged alignment offsets injected into `state` / `action` without matching camera perspective shifts ("vision sees target 15 cm away while masked proprioception claims gripper already arrived").
  - Quaternion `q` vs `-q` sign flips causing sudden 360-degree wrist rotations; base vs world frame axis swaps (`R_world_from_robot`); stale buffered camera frames.
- **Fix**: Enforce strict frame-contract unit tests, quaternion sign continuity (`dot(q, q_prev) >= 0`), timestamp freshness assertions, and default optional spatial offsets sent to policy inputs to disabled (`apply_to_policy = False`) unless physically calibrated.

## 4. Policy Hyperparameter Sensitivity (Conditionally Transferable)
- **Principle**: Generative/diffusion/flow/VLA policies often expose inference parameters (guidance/CFG scale, denoising steps, action-chunk horizon) whose balance shifts markedly under visual or physical domain gap.
- **Conditionally Transferable Pattern**: Under larger domain shift, weak guidance or overly short open-loop execution horizons can produce repetitive hesitation or early pullbacks before contact; stronger guidance + slightly longer committed chunk horizons can help commit past initial uncertainty, at the cost of reduced reactivity during contact. Always provide live UI toggles for these condition parameters (when `cfg_scale` / `adaptive_horizon` capability is present) so operators can ablate rather than hardcode them.

## 5. Actuator Rate / Bandwidth Mismatch
- **Universal**: Gripper or auxiliary actuators often use different internal rate limits or PID stiffness than arm Cartesian/joint controllers.
- **Symptom**: Policy commands full gripper closure (`100` or `1.0`), but the arm begins lifting before slow fingers close, dropping the object.
- **Fix**: Expose and verify per-actuator rate parameters in the robot profile (and controller startup logs) during pre-deployment bench tests, and verify closure timing in synchronized telemetry.

## 6. Confusing Operator Episode Limits with Low-Level Watchdogs
- **Universal**: Hard wall-clock episode timeouts meant to stop runaway runs often abort slow, valid grasps mid-contact when policies move cautiously.
- **Fix**: Keep **safety watchdogs** (heartbeat loss, excessive tracking error, workspace breach) unconditionally armed, while letting **episode horizon / deadline** be operator-configurable (including manual stop / unlimited for interactive debugging).

## 7. Misleading `dry_run` Semantics
- **Universal**: Two opposite mistakes break `dry_run` confidence:
  1. **Too fake**: Skipping frame conversions or `SafetyEnvelope` checks during `dry_run`, so real bugs only appear when live.
  2. **Too misleading**: Chaining predicted actions back into static initial camera frames across multiple chunks while pretending it is a realistic closed-loop rollout — or missing server-side `dry_run` mocks that freeze state buffers and inflate apparent inter-chunk jump telemetry.
- **Fix**: Always run full decoding + transforms + `SafetyEnvelope` during `dry_run`, clearly label static-image single-shot / open-loop plots in UI, and run multi-chunk continuity verification against the actual stateful endpoint (`record_dir=None`, zero actuators connected).

## 8. Workspace, Contact & Clearance Geometry
- **Universal**: Policies trained in a reference rig assume comparable object clearance, graspable geometry, and unobstructed approach corridors.
- **Practical Guardrails**:
  - Maintain explicit safety margin above rigid table/fixture surfaces.
  - Keep minimum spacing between target objects, containers, and obstacles to avoid dual-finger collisions during approach.
  - Ensure long/cylindrical objects sit inside reachable approach corridors rather than flush against workspace boundaries; stabilize ultra-light slippery props if slight pre-contact finger touch tips them.

## 9. Sensor Calibration & Extrinsics Drift
- **Universal**: Hardcoded "golden machine" camera intrinsics/extrinsics drift noticeably across hardware units, lens swaps, or subtle head/mount pitch changes.
- **Symptom**: Trajectory overlays and visual prompts sit 20–50 px off real objects; grasps systematically overshoot or undershoot along camera depth.
- **Fix**: Query live hardware/sim calibration services first (`CalibrationProvider`), cache locally for offline reuse, tag UI overlays with active calibration provenance (`live_service` vs `local_file` vs `default_fallback`), and align physical reset poses (especially camera head pitch) to nominal before evaluation.

## 10. Host Environment, Runtime & Media Toolchain Traps
- **Universal**: Evaluation code built on one workstation routinely breaks on another due to silent host differences:
  - System Python's `cv2` lacking FFmpeg/GStreamer codecs needed to write MP4s, whereas the robot SDK virtualenv includes them.
  - Missing `node` binary blocking frontend syntax checks, or minimal remote GPU containers lacking `rsync`.
  - Older system `git` versions rejecting newer flags (e.g., `git init -b` failing on Ubuntu 20.04 Git `2.25`).
  - Hardcoded venv activation scripts, subnet IPs (`192.168.x.y`), or `ROS_IP` assumptions breaking across laboratories.
- **Fix**: Derive network routing from configured URIs, parameterize paths/ports cleanly, and probe codecs/validators explicitly at startup or in CI.
