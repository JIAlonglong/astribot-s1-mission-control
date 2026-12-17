"""Offline verification tests for S1 π0.5 deployment runtime and session manager."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
from PIL import Image
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import pi05_cup_session as session_mod  # noqa: E402
import s1_rollout_runtime as rt  # noqa: E402


def _make_jpeg_bytes(color=(80, 120, 160), size=(64, 48)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


class FakeStreams:
    def __init__(self, robot=None, state=None):
        self.robot = robot
        self._state = (
            np.zeros(25, dtype=np.float64)
            if state is None
            else np.asarray(state, dtype=np.float64).copy()
        )
        self._jpeg = _make_jpeg_bytes()
        self.capture_calls = 0
        self.closed = False

    def _current_state(self) -> np.ndarray:
        if self.robot is not None:
            return self.robot.state.copy()
        return self._state.copy()

    def wait_ready(self, timeout=10.0, max_age=1.0, max_skew=0.25, stop_check=None):
        if stop_check is not None and stop_check():
            raise rt.StopRequested()

    def capture(
        self,
        timeout=10.0,
        max_age=1.0,
        max_skew=0.25,
        include_images=True,
        cam_delay=0.0,
        stop_check=None,
    ):
        if stop_check is not None and stop_check():
            raise rt.StopRequested()
        self.capture_calls += 1
        q = self._current_state().tolist()
        now_m = time.monotonic()
        images = {}
        if include_images:
            b64 = base64.b64encode(self._jpeg).decode("ascii")
            images = {k: b64 for k in rt.DEFAULT_CAMERA_TOPICS}
        streams_meta = {
            k: {"topic": t, "stamp": time.time(), "names": None, "age_s": 0.005}
            for k, t in rt.DEFAULT_CAMERA_TOPICS.items()
        }
        return {
            "images": images,
            "state": q,
            "capture": {
                "wall_time": time.time(),
                "monotonic_time": now_m,
                "receipt_skew_s": 0.005,
                "joint_state": q,
                "cam_delay_s": cam_delay,
                "timing_basis": "fake-in-process",
                "gripper_outside_nominal_range": {},
                "streams": streams_meta,
            },
        }

    def latest_joint_state_and_ages(self):
        return self._current_state(), {name: 0.005 for name in rt.PART_NAMES}

    def raw_camera_frames(self):
        return (
            time.time(),
            time.monotonic(),
            {k: self._jpeg for k in rt.DEFAULT_CAMERA_TOPICS},
        )

    def close(self):
        self.closed = True


class FakeSDKRobot:
    def __init__(self, initial_state=None, drop_rights_after_cmds=None):
        self.state = (
            np.zeros(25, dtype=np.float64)
            if initial_state is None
            else np.asarray(initial_state, dtype=np.float64).copy()
        )
        self.desired = self.state.copy()
        self.control_rights = True
        self.drop_rights_after_cmds = drop_rights_after_cmds
        self.commands = []
        self.moves = []
        self.stops = 0
        self._lock = threading.Lock()

    def get_control_rights_status(self):
        with self._lock:
            return self.control_rights

    def get_joints_position_limit(self, names):
        dofs = dict(rt.PARTS)
        lowers = [[-10.0] * dofs[n] for n in names]
        uppers = [[100.0 if "gripper" in n else 10.0] * dofs[n] for n in names]
        return lowers, uppers

    def get_desired_joints_position(self, names):
        with self._lock:
            by_name = dict(zip(rt.PART_NAMES, rt.unpack_joints(self.desired)))
            return [by_name[n] for n in names]

    def get_current_joints_position(self, names):
        with self._lock:
            by_name = dict(zip(rt.PART_NAMES, rt.unpack_joints(self.state)))
            return [by_name[n] for n in names]

    def move_joints_position(self, names, positions, duration=1.0, **kwargs):
        with self._lock:
            self.moves.append((list(names), positions, duration, kwargs))
            # Update non-chassis joints immediately to target.
            by_name = dict(zip(names, positions))
            for part, sl in zip(rt.PART_NAMES, rt.JOINT_SLICES):
                if part in by_name:
                    self.desired[sl] = by_name[part]
                    self.state[sl] = by_name[part]

    def set_joints_position(self, names, positions, **kwargs):
        with self._lock:
            flat = np.concatenate([np.asarray(p, dtype=np.float64) for p in positions])
            self.commands.append((time.monotonic(), flat.copy(), kwargs))
            self.desired = flat.copy()
            self.state = flat.copy()
            if (
                self.drop_rights_after_cmds is not None
                and len(self.commands) >= self.drop_rights_after_cmds
            ):
                self.control_rights = False

    def stop_robot(self):
        with self._lock:
            self.stops += 1


class _FakePolicyServer:
    def __init__(self, checkpoint="/fake/ckpt/50000", step_delta=0.002, gripper_end=80.0):
        self.checkpoint = checkpoint
        self.step_delta = step_delta
        self.gripper_end = gripper_end
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code, data):
                raw = json.dumps(data).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/health":
                    self._send(
                        200,
                        {
                            "ready": True,
                            "checkpoint": outer.checkpoint,
                            "device": "cuda:0",
                            "action_space": "absolute_joint25",
                            "state_dim": 25,
                            "norm_stats": None,
                            "rtc": "joint25_guidance_v1",
                        },
                    )
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                size = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(size))
                outer.requests.append(payload)
                state = np.asarray(payload["state"], dtype=np.float64)
                actions = np.tile(state, (32, 1))
                for k in range(32):
                    actions[k, 18] = state[18] + outer.step_delta * (k + 1) / 32.0
                    actions[k, 22] = min(
                        100.0,
                        state[22] + (outer.gripper_end - state[22]) * ((k + 1) / 32.0),
                    )
                rtc = payload.get("rtc")
                skip = len(rtc["prefix"]) if isinstance(rtc, dict) else 0
                self._send(
                    200,
                    {
                        "actions": actions.tolist(),
                        "shape": [32, 25],
                        "action_space": "absolute_joint25",
                        "gripper_indices": [14, 22],
                        "seed": payload.get("seed", 11),
                        "prompt": payload["prompt"],
                        "checkpoint": outer.checkpoint,
                        "inference_ms": 5.0,
                        "request_ms": 6.0,
                        "executed": False,
                        "rtc_prefix_steps": skip,
                    },
                )

            def log_message(self, fmt, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_make_plan_gripper_rate_removes_arm_slowdown():
    start = np.zeros(25, dtype=float)
    actions = np.zeros((25, 25), dtype=float)
    # Ramp right gripper from 0 (open) to 90 (closed) over 25 steps at 30 Hz.
    actions[:, 22] = np.linspace(0.0, 90.0, 25)

    _, ends_legacy = rt.make_plan(start, actions, "joint25", fps=30.0, speed=0.6, gripper_rate=40.0)
    _, ends_fixed = rt.make_plan(start, actions, "joint25", fps=30.0, speed=0.6, gripper_rate=200.0)

    # Step 0 holds 0->0 (1/(30*0.6)=0.0556s) + 24 steps ramping 90 units @ 24 u/s = 3.8056s.
    assert ends_legacy[-1] == pytest.approx(3.75 + 1.0 / (30.0 * 0.6), abs=1e-4)
    # Fixed 200 units/s @ 0.6x = 120 units/s -> stays right at nominal 25 / (30 * 0.6) = 1.389s!
    assert ends_fixed[-1] == pytest.approx(25.0 / (30.0 * 0.6), abs=0.02)


def test_make_plan_allows_smooth_carry_arc_and_blocks_discontinuity():
    start = np.zeros(25, dtype=float)
    smooth = np.zeros((25, 25), dtype=float)
    # Smooth 0.65 rad wrist/elbow sweep over 25 steps (0.026 rad/step): must pass!
    smooth[:, 10] = np.linspace(0.026, 0.65, 25)
    pts, ends = rt.make_plan(start, smooth, "joint25", fps=30.0, speed=0.6)
    assert pts.shape == (25, 25)
    assert ends[-1] > 0

    # Sudden 0.45 rad first-step jump: must fail!
    bad_first = np.zeros((25, 25), dtype=float)
    bad_first[:, 10] = 0.45
    with pytest.raises(ValueError, match="First joint step jumps"):
        rt.make_plan(start, bad_first, "joint25", fps=30.0, speed=0.6)

    # Sudden 0.45 rad mid-chunk adjacent-step jump: must fail!
    bad_mid = np.zeros((25, 25), dtype=float)
    bad_mid[10:, 10] = 0.45
    with pytest.raises(ValueError, match="Adjacent joint step jumps"):
        rt.make_plan(start, bad_mid, "joint25", fps=30.0, speed=0.6)


def test_load_start_pose_supports_json_npy_hdf5_and_parquet(tmp_path):
    import importlib.util
    import h5py

    pose = np.linspace(-0.5, 0.5, 25)
    pose[14] = 0.0
    pose[22] = 0.0

    json_path = tmp_path / "pose.json"
    json_path.write_text(json.dumps({"joint25": pose.tolist()}))
    loaded_json = rt.load_start_pose_joint25(json_path)
    assert np.allclose(loaded_json["joint25"], pose)

    npy_path = tmp_path / "pose.npy"
    np.save(npy_path, pose)
    loaded_npy = rt.load_start_pose_joint25(npy_path)
    assert np.allclose(loaded_npy["joint25"], pose)

    hdf5_path = tmp_path / "pose.hdf5"
    with h5py.File(hdf5_path, "w") as root:
        root.create_dataset(rt.JOINT_COMMAND_DATASET, data=np.stack([pose, pose + 0.1]))
    loaded_hdf5 = rt.load_start_pose_joint25(hdf5_path)
    assert np.allclose(loaded_hdf5["joint25"], pose)

    pnp = Path("/home/baifuhuang/bys_projects/initial_poses/pnp.parquet")
    if pnp.is_file() and importlib.util.find_spec("pyarrow") is not None:
        loaded_pq = rt.load_start_pose_joint25(pnp)
        assert len(loaded_pq["joint25"]) == 25
        assert np.isfinite(loaded_pq["joint25"]).all()


def test_controller_locks_chassis_torso_and_head_while_moving_arms():
    init = np.zeros(25, dtype=float)
    init[3:7] = [0.6, -0.8, 0.37, 0.0]
    init[23:25] = [0.0, 1.0]
    robot = FakeSDKRobot(initial_state=init)
    streams = FakeStreams(robot=robot)
    ctrl = rt.Controller(
        robot,
        "joint25",
        robot.state,
        robot.state,
        hz=100.0,
        streams=streams,
        lock_chassis=True,
        lock_torso=True,
        lock_head=True,
    )
    try:
        actions = np.tile(init, (5, 1))
        actions[:, :3] += 0.05
        actions[:, 3:7] += 0.2
        actions[:, 23:25] -= 0.3
        actions[:, 10] += 0.1  # left arm moves
        actions[:, 14] = 80.0  # left gripper closes
        ctrl.execute(actions, fps=30.0, speed=1.0, chunk=0)
    finally:
        ctrl.close()

    last_cmd = robot.commands[-1][1]
    assert np.allclose(last_cmd[:3], init[:3])
    assert np.allclose(last_cmd[3:7], init[3:7])
    assert np.allclose(last_cmd[23:25], init[23:25])
    assert last_cmd[10] > init[10] + 0.05
    assert last_cmd[14] > 50.0


def test_controller_enforces_in_thread_monotonic_deadline(tmp_path):
    robot = FakeSDKRobot()
    streams = FakeStreams(robot=robot)
    deadline = time.monotonic() + 0.25
    ctrl = rt.Controller(
        robot,
        "joint25",
        robot.state,
        robot.state,
        hz=100.0,
        streams=streams,
        episode_deadline=deadline,
    )
    try:
        actions = np.tile(robot.state, (25, 1))
        actions[:, 18] += np.linspace(0.01, 0.2, 25)
        with pytest.raises(rt.DeadlineReached):
            ctrl.execute(actions, fps=30.0, speed=0.2, chunk=0)
    finally:
        ctrl.close()

    assert ctrl.deadline_reached
    assert ctrl.last_command_monotonic is not None
    # No command may be sent after the monotonic deadline.
    assert ctrl.last_command_monotonic <= deadline + 0.015
    assert robot.stops >= 1


def test_controller_detects_control_rights_loss_takeover():
    robot = FakeSDKRobot(drop_rights_after_cmds=5)
    streams = FakeStreams(robot=robot)
    ctrl = rt.Controller(robot, "joint25", robot.state, robot.state, hz=200.0, streams=streams)
    try:
        time.sleep(0.15)
        with pytest.raises(rt.ControlRightsLostError):
            ctrl.check_active()
    finally:
        ctrl.close()

    assert ctrl.takeover_detected


def test_end_to_end_session_completes_with_video_and_continuous_feedback(tmp_path):
    pose_path = tmp_path / "start.json"
    start_q = np.zeros(25, dtype=float)
    start_q[3] = 0.2
    pose_path.write_text(json.dumps({"joint25": start_q.tolist()}))

    robot = FakeSDKRobot(initial_state=np.zeros(25))
    streams = FakeStreams(robot=robot)
    run_dir = tmp_path / "run_ok"
    run_dir.mkdir()

    with _FakePolicyServer() as srv:
        summary = rt.run_robot_session(
            run_dir=run_dir,
            url=srv.url,
            prompt="Pick up the purple block.",
            execute=True,
            init_pose=pose_path,
            max_chunks=2,
            execute_steps=5,
            fps=30.0,
            speed=1.0,
            control_hz=100.0,
            gripper_rate=200.0,
            settle_s=0.02,
            rtc=False,
            deadline_seconds=10.0,
            record_video=True,
            video_fps=15.0,
            streams_factory=lambda _space: streams,
            robot_factory=lambda _hz, _take: robot,
        )

    assert summary["termination_reason"] == "completed"
    assert summary["chunks_completed"] == 2
    assert summary["sdk_commands_total"] > 0
    assert summary["takeover_detected"] is False
    assert summary["final_feedback_saved"] is True
    assert (run_dir / "pose_check.json").is_file()
    assert json.loads((run_dir / "pose_check.json").read_text())["status"] == "arrived"
    assert (run_dir / "rollout" / "sdk_commands.jsonl").is_file()
    assert (run_dir / "rollout" / "measured_states.jsonl").is_file()
    assert (run_dir / "rollout" / "events.jsonl").is_file()
    assert (run_dir / "rollout" / "final_feedback.json").is_file()
    assert (run_dir / "rollout" / "episode_summary.json").is_file()
    assert summary["video"]["frames"] >= 1
    assert (run_dir / "cameras.mp4").is_file()
    assert robot.stops >= 1


def test_end_to_end_session_stops_on_stop_request_file(tmp_path):
    robot = FakeSDKRobot(initial_state=np.zeros(25))
    streams = FakeStreams(robot=robot)
    run_dir = tmp_path / "run_stop"
    run_dir.mkdir()
    stop_file = run_dir / "stop.request"

    def trigger_stop():
        time.sleep(0.2)
        stop_file.touch()

    threading.Thread(target=trigger_stop, daemon=True).start()

    with _FakePolicyServer() as srv:
        summary = rt.run_robot_session(
            run_dir=run_dir,
            url=srv.url,
            prompt="Pick up the purple block.",
            execute=True,
            init_pose=None,
            max_chunks=20,
            execute_steps=25,
            fps=30.0,
            speed=0.5,
            control_hz=100.0,
            settle_s=0.05,
            deadline_seconds=10.0,
            record_video=False,
            stop_file=stop_file,
            streams_factory=lambda _space: streams,
            robot_factory=lambda _hz, _take: robot,
        )

    assert summary["termination_reason"] == "stop_requested"
    assert robot.stops >= 1


def test_session_label_subcommand_and_server_health_validation(tmp_path):
    run_dir = tmp_path / "trial_1"
    run_dir.mkdir()
    session_mod.save_json(
        run_dir / "session_result.json",
        {"termination_reason": "deadline", "semantic_success": None, "mode": "execute"},
    )
    rc = session_mod.cmd_label(
        [
            str(run_dir),
            "--success",
            "true",
            "--takeover",
            "false",
            "--arm",
            "right",
            "--prop-layout",
            "purple left of cup",
            "--notes",
            "clean grasp",
        ]
    )
    assert rc == 0
    labeled = json.loads((run_dir / "session_result.json").read_text())
    assert labeled["semantic_success"] is True
    assert labeled["human_takeover"] is False
    assert labeled["human_label"]["arm_used"] == "right"
    assert labeled["human_label"]["notes"] == "clean grasp"

    with _FakePolicyServer(checkpoint=str(tmp_path / "ckpt")) as srv:
        health = session_mod.probe_health(srv.url)
        assert health is not None
        session_mod.validate_health(health, tmp_path / "ckpt", "cuda:0", None, require_rtc=True)
        with pytest.raises(RuntimeError):
            session_mod.validate_health(health, tmp_path / "other", "cuda:0", None, require_rtc=False)
