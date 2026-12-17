#!/usr/bin/env python3
"""HTTP inference-only server for S1 joint25 or Cartesian29 Pi0.5 checkpoints.

POST /infer JSON:
  {"images":{"cam_high":"<base64 JPEG>","cam_left_wrist":"...",
   "cam_right_wrist":"..."},"state":[25 floats],"prompt":"...","seed":11}

Returns one absolute action chunk [32,25] or [32,29]. This server never
connects to, or sends commands to, robot hardware.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import json
import logging
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "openpi" / "src"))
sys.path.insert(0, str(HERE / "openpi_client" / "src"))
os.environ.setdefault("OPENPI_DATA_HOME", str(HERE / ".cache"))
os.environ.setdefault("S1_MANIFEST", str(HERE / "s1_manifest.json"))
os.environ.setdefault("S1_CONFIG_NAME", "pi05_s1_joint25")
os.environ.setdefault("S1_REPO_ID", "local_s1_joint25")

DEFAULT_CHECKPOINT = "/kpfs-intern/henleysu/lumo-mva/policy/checkpoints/pi05_s1_joint25/pi05_lumo_50k/50000"
CAMERA_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
MAX_BODY_BYTES = 32 * 1024 * 1024


def decode_image(value: str, key: str) -> np.ndarray:
    if not isinstance(value, str):
        raise ValueError(f"images.{key} must be a base64 encoded JPEG/PNG string")
    if value.startswith("data:"):
        try:
            value = value.split(",", 1)[1]
        except IndexError as exc:
            raise ValueError(f"images.{key} has an invalid data URI") from exc
    try:
        raw = base64.b64decode(value, validate=True)
        with Image.open(__import__("io").BytesIO(raw)) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except (binascii.Error, OSError, ValueError) as exc:
        raise ValueError(f"images.{key} is not valid base64 encoded RGB image data") from exc
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 32:
        raise ValueError(f"images.{key} has invalid dimensions {rgb.shape}")
    # S1Inputs expects CHW. It converts uint8 input to HWC and the model
    # transforms then resize/normalize it exactly as in training.
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def build_observation(payload: dict, state_dim: int = 25) -> tuple[dict, int]:
    images = payload.get("images")
    if not isinstance(images, dict):
        raise ValueError("images must be an object with cam_high, cam_left_wrist, cam_right_wrist")
    missing = [key for key in CAMERA_KEYS if key not in images]
    if missing:
        raise ValueError(f"missing camera images: {', '.join(missing)}")
    state = np.asarray(payload.get("state"), dtype=np.float32)
    if state.shape != (state_dim,) or not np.isfinite(state).all():
        raise ValueError(f"state must contain {state_dim} finite values; got shape {state.shape}")
    prompt = payload.get("prompt", payload.get("instruction"))
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt (or instruction) must be a non-empty string")
    if len(prompt) > 2048:
        raise ValueError("prompt exceeds 2048 characters")
    seed = payload.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed >= 2**63:
        raise ValueError("seed must be an integer in [0, 2^63)")
    obs = {
        "images": {key: decode_image(images[key], key) for key in CAMERA_KEYS},
        "state": state,
        "prompt": prompt.strip(),
    }
    return obs, seed


class InferenceApp:
    def __init__(self, checkpoint: Path, device: str, exp_name: str, config_steps: int, norm_stats=None):
        if not (checkpoint / "model.safetensors").is_file():
            raise FileNotFoundError(f"model.safetensors not found in checkpoint: {checkpoint}")
        os.environ["PI05_CHECKPOINT_BASE_DIR"] = str(HERE / "unused_checkpoints")
        os.environ["PI05_WEIGHTS_DIR"] = str(HERE / "unused_base_weights")
        from s1_pi05 import make_config
        from openpi.policies.policy_config import create_trained_policy
        from checkpoint_profile import detect_profile, create_cartesian_policy

        config = make_config(exp_name, steps=config_steps, batch_size=1, workers=0)
        self.profile = detect_profile(checkpoint, norm_stats)
        logging.info('Checkpoint contract: %s; normalization: %s', self.profile.action_space, self.profile.norm_path)
        logging.info("Loading checkpoint %s on %s", checkpoint, device)
        self.policy = (create_cartesian_policy(config, checkpoint, self.profile, device)
                       if self.profile.space == 'cartesian29'
                       else create_trained_policy(config, str(checkpoint), pytorch_device=device))
        self.checkpoint = str(checkpoint)
        self.device = device
        self.rtc_action_stats = None
        if self.profile.space == 'joint25':
            from openpi.shared.normalize import deserialize_json
            stats_path = checkpoint / 'assets' / 'local_s1_joint25' / 'norm_stats.json'
            self.rtc_action_stats = deserialize_json(stats_path.read_text())['actions']
        self.lock = threading.Lock()
        logging.info("Pi0.5 inference policy ready")

    def infer(self, payload: dict) -> dict:
        obs, seed = build_observation(payload, self.profile.dimension)
        rtc = payload.get('rtc')
        rtc_kwargs = {}
        if rtc is not None:
            if self.profile.space != 'joint25':
                raise ValueError('RTC currently supports joint25 checkpoints only')
            if not isinstance(rtc, dict):
                raise ValueError('rtc must be an object')
            prefix = np.asarray(rtc.get('prefix'), dtype=np.float32)
            if prefix.ndim != 2 or prefix.shape[1:] != (25,) or not 1 <= len(prefix) <= 31 or not np.isfinite(prefix).all():
                raise ValueError('rtc.prefix must contain 1..31 finite joint25 absolute actions')
            guidance = rtc.get('max_guidance', 5.0)
            if isinstance(guidance, bool) or not isinstance(guidance, (int, float)) or not np.isfinite(guidance) or not 0 < guidance <= 10:
                raise ValueError('rtc.max_guidance must be finite and in (0, 10]')
            from s1_action import relative_actions
            relative = relative_actions(obs['state'], prefix)
            stats = self.rtc_action_stats
            q01, q99 = stats.q01[:25], stats.q99[:25]
            normalized = (relative - q01) / (q99 - q01 + 1e-6) * 2 - 1
            target = np.zeros((32, 32), dtype=np.float32)
            target[:len(prefix), :25] = normalized
            weights = np.zeros((32, 32), dtype=np.float32)
            weights[:len(prefix), :25] = 1
            rtc_kwargs = dict(rtc_prefix=target, rtc_weights=weights, rtc_max_guidance=float(guidance))
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((32, 32), dtype=np.float32)
        started = time.perf_counter()
        # Serialize calls: one checkpoint/GPU, deterministic request-level
        # noise, and no concurrent mutation of the shared policy.
        with self.lock:
            result = self.policy.infer(obs, noise=noise, **rtc_kwargs)
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.shape != (32, self.profile.dimension) or not np.isfinite(actions).all():
            raise RuntimeError(f"Pi0.5 returned invalid action chunk {actions.shape}")
        actions[:, list(self.profile.grippers)] = np.clip(actions[:, list(self.profile.grippers)], 0.0, 100.0)
        return {
            "actions": actions.tolist(),
            "shape": [32, self.profile.dimension],
            "action_space": self.profile.action_space,
            "gripper_indices": list(self.profile.grippers),
            "seed": seed,
            "prompt": obs["prompt"],
            "checkpoint": self.checkpoint,
            "inference_ms": float(result.get("policy_timing", {}).get("infer_ms", 0.0)),
            "request_ms": (time.perf_counter() - started) * 1000.0,
            "executed": False,
            "rtc_prefix_steps": len(prefix) if rtc is not None else 0,
        }


def serve(app: InferenceApp, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        server_version = "Pi05S1Inference/1.0"

        def send_json(self, code: int, data: dict) -> None:
            encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):  # noqa: N802
            if urlparse(self.path).path != "/health":
                self.send_json(404, {"error": "not found"})
                return
            self.send_json(200, {"ready": True, "checkpoint": app.checkpoint, "device": app.device,
                                 "action_space": app.profile.action_space, "state_dim": app.profile.dimension,
                                 "norm_stats": app.profile.norm_path,
                                 "rtc": "joint25_guidance_v1" if app.profile.space == 'joint25' else None})

        def do_POST(self):  # noqa: N802
            if urlparse(self.path).path != "/infer":
                self.send_json(404, {"error": "not found"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > MAX_BODY_BYTES:
                    raise ValueError(f"request body must be between 1 and {MAX_BODY_BYTES} bytes")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("request body must be a JSON object")
                self.send_json(200, app.infer(payload))
            except (ValueError, json.JSONDecodeError) as exc:
                self.send_json(400, {"error": str(exc)})
            except Exception as exc:  # return a useful server error without killing the process
                logging.exception("Inference request failed")
                self.send_json(500, {"error": f"inference failed: {exc}"})

        def log_message(self, fmt, *args):
            logging.info("%s - %s", self.client_address[0], fmt % args)

    httpd = ThreadingHTTPServer((host, port), Handler)
    logging.info("Listening on http://%s:%d; endpoints: GET /health, POST /infer", host, port)
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        logging.info("Shutting down")
    finally:
        httpd.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT), help="Pi0.5 checkpoint directory containing model.safetensors and assets/")
    parser.add_argument("--device", default="cuda:0", help="PyTorch device, e.g. cuda:0 or cpu")
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 only on a trusted robot network")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument('--norm-stats', type=Path, help='Original Cartesian checkpoint normalization JSON')
    parser.add_argument("--exp-name", default="pi05_lumo_50k")
    parser.add_argument("--config-steps", type=int, default=50000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535")
    if args.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA requested but torch.cuda.is_available() is false")
    app = InferenceApp(args.checkpoint.expanduser().resolve(), args.device, args.exp_name, args.config_steps, args.norm_stats)
    serve(app, args.host, args.port)


if __name__ == "__main__":
    main()
