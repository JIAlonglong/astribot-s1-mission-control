"""Offline tests for 30 Hz LeRobot dataset recording, VLM/HSV judging, and action replay."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import threading
import time
import unittest

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import episode_judge
import pi05_cup_session
import rollout_dataset
import s1_rollout_runtime as rt

HAS_PYARROW = find_spec("pyarrow") is not None


def _make_jpeg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return buf.tobytes()


def _synthetic_tabletop_bgr(*, include_purple_block: bool) -> np.ndarray:
    """Create a synthetic white tabletop with an upright yellow cup and optional purple block."""
    img = np.full((360, 640, 3), (60, 60, 60), dtype=np.uint8)
    # White tabletop
    cv2.rectangle(img, (40, 60), (600, 340), (225, 225, 225), thickness=cv2.FILLED)
    # Yellow cup (BGR approx (40, 175, 190) -> HSV hue ~28, sat ~200, val ~190)
    cv2.rectangle(img, (210, 140), (275, 225), (40, 175, 190), thickness=cv2.FILLED)
    if include_purple_block:
        # Purple block outside cup (BGR approx (165, 95, 130) -> HSV hue ~140, sat ~108, val ~165)
        cv2.rectangle(img, (390, 210), (435, 250), (165, 95, 130), thickness=cv2.FILLED)
    return img


class FakeSDKRobot:
    def __init__(self, init_q: np.ndarray):
        self.q = np.asarray(init_q, dtype=np.float64).copy()
        self.rights = True
        self.stopped = False
        self.commands_sent = 0
        self.move_calls = 0

    def get_control_rights_status(self) -> bool:
        return self.rights

    def get_desired_joints_position(self, names):
        return rt.unpack_joints(self.q)

    def get_current_joints_position(self, names):
        return rt.unpack_joints(self.q)

    def get_joints_position_limit(self, names):
        low_all = np.full(25, -3.5, dtype=np.float64)
        high_all = np.full(25, 3.5, dtype=np.float64)
        low_all[[14, 22]] = 0.0
        high_all[[14, 22]] = 100.0
        low_list = rt.unpack_joints(low_all)
        high_list = rt.unpack_joints(high_all)
        part_map = {n: i for i, n in enumerate(rt.PART_NAMES)}
        return [low_list[part_map[n]] for n in names], [high_list[part_map[n]] for n in names]

    def move_joints_position(self, names, targets, duration=4.0, use_wbc=False, add_default_torso=False):
        self.move_calls += 1
        unpacked = rt.unpack_joints(self.q)
        part_map = {n: i for i, n in enumerate(rt.PART_NAMES)}
        for n, tgt in zip(names, targets):
            unpacked[part_map[n]] = list(tgt)
        self.q = np.array([v for grp in unpacked for v in grp], dtype=np.float64)

    def set_joints_position(self, names, targets, control_way="direct", use_wbc=False, add_default_torso=False):
        self.commands_sent += 1
        self.q = np.array([v for grp in targets for v in grp], dtype=np.float64)

    def stop_robot(self):
        self.stopped = True


class FakeStreams:
    def __init__(self, robot: FakeSDKRobot):
        self.robot = robot
        self.head_jpg = _make_jpeg(_synthetic_tabletop_bgr(include_purple_block=False))
        self.wrist_jpg = _make_jpeg(np.full((180, 320, 3), (120, 140, 160), dtype=np.uint8))

    def wait_ready(self, timeout=10.0, stop_check=None):
        return None

    def capture(self, timeout=10.0, include_images=True, cam_delay=0.0, stop_check=None):
        now = time.monotonic()
        images = {}
        if include_images:
            images = {
                "cam_high": base64.b64encode(self.head_jpg).decode("ascii"),
                "cam_left_wrist": base64.b64encode(self.wrist_jpg).decode("ascii"),
                "cam_right_wrist": base64.b64encode(self.wrist_jpg).decode("ascii"),
            }
        return {
            "images": images,
            "state": self.robot.q.tolist(),
            "capture": {
                "wall_time": time.time(),
                "monotonic_time": now,
                "receipt_skew_s": 0.002,
                "joint_state": self.robot.q.tolist(),
                "cam_delay_s": float(cam_delay),
                "timing_basis": "live_latest",
                "gripper_outside_nominal_range": {},
                "streams": {},
            },
        }

    def latest_joint_state_and_ages(self):
        return self.robot.q.copy(), {p: 0.005 for p in rt.PART_NAMES}

    def raw_camera_frames(self):
        return (
            time.time(),
            time.monotonic(),
            {
                "cam_high": self.head_jpg,
                "cam_left_wrist": self.wrist_jpg,
                "cam_right_wrist": self.wrist_jpg,
            },
        )

    def close(self):
        return None


def _start_mock_server(handler_cls):
    server = HTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, f"http://127.0.0.1:{server.server_port}"


class EpisodeJudgeTests(unittest.TestCase):
    def setUp(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_hsv_fallback_distinguishes_success_and_failure(self):
        init_img = self.tmp / "init.jpg"
        final_ok = self.tmp / "final_ok.jpg"
        final_fail = self.tmp / "final_fail.jpg"
        cv2.imwrite(str(init_img), _synthetic_tabletop_bgr(include_purple_block=True))
        cv2.imwrite(str(final_ok), _synthetic_tabletop_bgr(include_purple_block=False))
        cv2.imwrite(str(final_fail), _synthetic_tabletop_bgr(include_purple_block=True))

        ok_res = episode_judge.judge_episode(
            final_ok, "put the purple block into the cup.", init_image=init_img, mode="heuristic"
        )
        fail_res = episode_judge.judge_episode(
            final_fail, "put the purple block into the cup.", init_image=init_img, mode="heuristic"
        )
        self.assertTrue(ok_res["success"])
        self.assertEqual(ok_res["method"], "hsv_cup_fallback")
        self.assertFalse(fail_res["success"])

    def test_openai_vlm_judge_protocol(self):
        final_img = self.tmp / "final.jpg"
        cv2.imwrite(str(final_img), _synthetic_tabletop_bgr(include_purple_block=False))

        class MockOpenAI(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                assert body["messages"][0]["role"] == "user"
                resp = {
                    "choices": [
                        {
                            "message": {
                                "content": '{"success": true, "confidence": 0.96, "reason": "purple block is inside yellow cup"}'
                            }
                        }
                    ]
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server, url = _start_mock_server(MockOpenAI)
        try:
            res = episode_judge.judge_episode(
                final_img,
                "put the purple block into the cup.",
                mode="vlm",
                vlm_url=url,
                vlm_model="mock-vlm",
            )
            self.assertEqual(res["method"], "vlm_openai")
            self.assertTrue(res["success"])
            self.assertAlmostEqual(res["confidence"], 0.96, places=2)
        finally:
            server.shutdown()
            server.server_close()

    def test_anthropic_vlm_judge_protocol(self):
        final_img = self.tmp / "final.jpg"
        cv2.imwrite(str(final_img), _synthetic_tabletop_bgr(include_purple_block=True))

        class MockAnthropic(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = json.loads(self.rfile.read(length).decode("utf-8"))
                resp = {
                    "content": [
                        {
                            "type": "text",
                            "text": '```json\n{"success": false, "confidence": 0.91, "reason": "purple block is still on the table"}\n```',
                        }
                    ]
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server, url = _start_mock_server(MockAnthropic)
        try:
            res = episode_judge.judge_via_anthropic_vlm(
                final_img,
                "put the purple block into the cup.",
                base_url=url,
                api_key="test-key",
                model="mock-claude",
            )
            self.assertEqual(res["method"], "vlm_anthropic")
            self.assertFalse(res["success"])
            self.assertAlmostEqual(res["confidence"], 0.91, places=2)
        finally:
            server.shutdown()
            server.server_close()


@unittest.skipUnless(HAS_PYARROW, "pyarrow required for LeRobot parquet dataset tests")
class DatasetAndReplayTests(unittest.TestCase):
    def setUp(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_session_collect_verify_judge_label_and_replay_roundtrip(self):
        init_q = np.zeros(25, dtype=np.float64)
        init_q[7:14] = [0.2, 0.1, -1.2, 1.4, -0.1, 0.3, 0.1]
        init_q[15:22] = [-0.2, 0.1, 1.2, 1.4, 0.1, 0.2, -0.1]
        init_q[23:25] = [0.05, 0.85]
        robot = FakeSDKRobot(init_q)
        streams = FakeStreams(robot)

        class MockPolicyServer(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/health":
                    raw = json.dumps(
                        {
                            "ready": True,
                            "action_space": "absolute_joint25",
                            "state_dim": 25,
                            "checkpoint": "/mock/ckpt/112088",
                            "device": "cuda:0",
                            "rtc": "joint25_guidance_v1",
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(raw)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                st = np.asarray(req["state"], dtype=np.float64)
                # Generate a smooth 32-step trajectory moving left arm + closing left gripper.
                actions = np.tile(st, (32, 1))
                for t in range(32):
                    alpha = (t + 1) / 32.0
                    actions[t, 7] += 0.12 * alpha
                    actions[t, 8] += 0.08 * alpha
                    actions[t, 14] = min(100.0, 90.0 * alpha)
                raw = json.dumps(
                    {
                        "action_space": "absolute_joint25",
                        "checkpoint": "/mock/ckpt/112088",
                        "actions": actions.tolist(),
                        "inference_ms": 12.5,
                        "rtc_prefix_steps": 0,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

        server, url = _start_mock_server(MockPolicyServer)
        dataset_dir = self.tmp / "collected_episodes"
        run_dir = self.tmp / "run_00"
        run_dir.mkdir()
        try:
            summary = rt.run_robot_session(
                run_dir=run_dir,
                url=url,
                prompt="put the purple block into the cup.",
                execute=True,
                init_pose=None,
                max_chunks=2,
                execute_steps=20,
                fps=30.0,
                speed=1.0,
                control_hz=100.0,
                settle_s=0.02,
                deadline_seconds=10.0,
                record_video=False,
                dataset_dir=dataset_dir,
                dataset_fps=30.0,
                streams_factory=lambda _space: streams,
                robot_factory=lambda _hz, _tc: robot,
            )
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(summary["termination_reason"], "completed")
        ep = summary["dataset_episode"]
        self.assertIsNotNone(ep)
        self.assertEqual(ep["episode_index"], 0)
        self.assertGreaterEqual(ep["length"], 32)
        self.assertTrue(Path(ep["final_head_jpg"]).is_file())

        # Verify Parquet + 3 H.264 MP4s read back identically
        ver = rollout_dataset.verify_episode_dataset(dataset_dir, 0)
        self.assertTrue(ver["ok"])
        self.assertEqual(ver["frames"], ep["length"])
        self.assertEqual(len(ver["videos"]), 3)

        # VLM auto judgment updates manifest, and human label overrides VLM!
        rec_vlm = rollout_dataset.update_episode_record(
            dataset_dir, 0, vlm_judgment={"method": "vlm_openai", "success": True, "confidence": 0.9}
        )
        self.assertTrue(rec_vlm["final_verdict"])
        self.assertTrue(rec_vlm["eligible_for_rft"])
        manifest = json.loads((dataset_dir / "s1_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["eligible_episode_indices"], [0])

        # Human label overrides to false -> removed from s1_manifest.json
        sr_path = run_dir / "session_result.json"
        sr_path.write_text(
            json.dumps(
                {
                    "termination_reason": "completed",
                    "semantic_success": None,
                    "dataset_dir": str(dataset_dir),
                    "dataset_episode": rec_vlm,
                }
            ),
            encoding="utf-8",
        )
        rc = pi05_cup_session.cmd_label([str(run_dir), "--success", "false", "--notes", "human override"])
        self.assertEqual(rc, 0)
        manifest_after = json.loads((dataset_dir / "s1_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest_after["eligible_episode_indices"], [])

        # Replay dry-run validation
        replay_dry = self.tmp / "replay_dry"
        rep_dry = rt.run_episode_replay(
            source=Path("0"),
            run_dir=replay_dry,
            execute=False,
            dataset_dir=dataset_dir,
            speed=1.0,
        )
        self.assertEqual(rep_dry["status"], "validated")
        self.assertEqual(rep_dry["frames"], ep["length"])

        # Replay execute roundtrip on FakeSDKRobot
        replay_robot = FakeSDKRobot(init_q + 0.05)
        replay_streams = FakeStreams(replay_robot)
        replay_exec = self.tmp / "replay_exec"
        # Shorten reset wait during test by monkeypatching time? No, reset_to_start_pose uses
        # duration=max(4.0, ...); instead test with monkeypatched reset_to_start_pose duration or let's
        # check fast reset: let's test the real run_episode_replay end-to-end (4.4s total, totally fine!).
        rep_exec = rt.run_episode_replay(
            source=Path(ep["parquet"]),
            run_dir=replay_exec,
            execute=True,
            speed=1.0,
            control_hz=100.0,
            record_video=False,
            streams_factory=lambda _space: replay_streams,
            robot_factory=lambda _hz, _tc: replay_robot,
        )
        self.assertEqual(rep_exec["termination_reason"], "completed")
        self.assertGreater(rep_exec["sdk_commands_total"], 0)
        self.assertLess(rep_exec["tracking_summary"]["max_joints_rad"], 0.05)
        self.assertTrue(replay_robot.stopped)

        # Verify comparison PNG renders cleanly via OpenCV
        png = pi05_cup_session._render_replay_comparison_png(
            Path(ep["parquet"]),
            replay_exec / "replay" / "measured_states.jsonl",
            replay_exec / "replay_comparison.png",
        )
        self.assertIsNotNone(png)
        self.assertTrue(png.is_file())


if __name__ == "__main__":
    unittest.main()
