# Verification Ladder, Synchronized Recording & Paper Showcase Guide

Run all offline & zero-motion checks before touching actuators, then package reproducible evaluation assets cleanly.

---

## 1. Zero-Motion Verification Ladder

Execute steps 1–3 with **zero physical robot motion** whenever editing platform code, adapters, or safety logic:

### Stage 1 — Static & Syntax Checks (Target Host Portable)
1. **Shell scripts**:
   ```bash
   bash -n start_mission_control.sh
   ```
2. **Python compile**:
   Run with the platform's configured `$PYTHON_BIN` (not necessarily system `python3`):
   ```bash
   "$PYTHON_BIN" -m py_compile <all_project_py_files>
   ```
3. **Frontend JavaScript syntax & DOM ID audit**:
   - If `node` is installed:
     ```bash
     node --check mission_control/static/app.js
     ```
   - Fallback when `node` is unavailable on Linux (JavaScriptCore via GTK):
     ```python
     import ctypes
     jsc = ctypes.CDLL("libjavascriptcoregtk-4.0.so.18")
     # Create JSGlobalContextCreate(None), JSStringCreateWithUTF8CString(src),
     # and call JSCheckScriptSyntax(ctx, js_str, None, 1, None)
     ```
   - Also scan every `$("id")` / `document.getElementById("id")` in `app.js` against `id="..."` attributes in `templates/index.html` to catch missing DOM hooks before runtime.

### Stage 2 — Mocked Adapter & Safety Unit Tests
Build lightweight unit tests using `MockRobotAdapter` and `MockPolicyAdapter`:
1. Assert `SafetyEnvelope.clamp_and_verify()` runs **unconditionally**, even when optional spatial alignment / offset compensation flags are `False`.
2. Assert raw NaN/Inf/extreme predictions are flagged prior to clamping.
3. Assert `ExecutionReport` tracks `requested_steps == executed_steps` (no silent chunk slicing) and preserves locked DOFs (`locked_max_delta == 0.0`).
4. Assert URL/network helpers derive routing hosts dynamically from configured URIs (e.g., `ROS_MASTER_URI`) and respect `CLI > env > config > default`.

### Stage 3 — Remote Policy Continuity Check (Zero Actuators)
If the policy server is stateful across chunks (e.g., Hermite action blending or recurrent state), run a pure-HTTP smoke test against the live inference endpoint:
- Query `reset(..., dry_run=False, record_dir=None)` inside a `try ... finally` block (always resetting `dry_run=True` on exit).
- Step across dynamic horizon changes (e.g., short -> long -> short) using dummy static observations and verify `chunk_boundary_delta` remains smooth.
- Import **zero** robot/hardware SDK modules in this test.

### Stage 4 — Live Read-Only Console Check
With telemetry streaming and actuators idle:
- Query `/api/status` and verify adapter health, sensor freshness, active `CalibrationProvider` provenance tag, and default safety flags (`apply_to_policy = false`, `dry_run = true`).
- Run one UI `dry_run` preview (plus optional projection / ablations) and confirm zero actuator writes occurred.

---

## 2. Synchronized Trial Recording & Replay

For quantitative debugging and qualitative paper videos, record **synchronized** artifacts per trial rather than loose disconnected clips:

1. **Per-Trial Bundle**:
   - Active task/prompt video or task descriptor (`prompt_used.*`)
   - Live primary view (`rollout_head.mp4` or `rollout_sim.mp4`) and optional multi-view mosaic (`rollout_3view.mp4`)
   - Composite side-by-side comparisons synced frame-for-frame (`rollout_side_by_side.mp4`: `Prompt | Live`, or `rollout_3panel.mp4`: `Prompt | Live | Model Rollout`)
   - Telemetry log (`telemetry.jsonl`) + `ExecutionReport` summaries + trial index (`trials.jsonl`)
2. **Lifecycle & Storage Hygiene**:
   - Provide UI/API cleanup controls to purge old dry-runs, empty/pending stubs, junk orphans, or archived trials so evaluation disks do not fill silently during marathon sessions.
   - Probe video write codecs once via `$PYTHON_BIN` before long sessions so silent `VideoWriter` failures never discard whole trials.

---

## 3. Paper Showcase Packaging Rules

When assembling qualitative figures or supplementary videos (`build_paper_showcase.py` pattern):

1. **Curate Strictly by Outcome**: Filter `trials.jsonl` on explicit verified outcomes; keep representative failures strictly separated in `optional_failure_refs/` rather than mixing them into success showcases.
2. **Deduplicate Shared Prompt Assets**: Store each unique prompt video once under `prompts/` and reference it from `manifest.json` instead of duplicating MP4s per rollout.
3. **Self-Contained Reproducibility Bundle**:
   - Export `manifest.json` (resolution, FPS, durations, frame counts, outcome, prompt ID, inference hyperparameters)
   - Export high-DPI contact-sheet strips & composite comparison PNGs (`Prompt -> Start -> Approach -> Grasp -> Place`)
   - Write an `EXPERIMENT_GUIDE.md` explaining real-robot experiments vs follow-up simulation ablations clearly.
4. **Repository Safety Hygiene**: Scan before any `git push` to verify zero SSH keys, API tokens, passwords, or private internal IPs/credentials were committed.
