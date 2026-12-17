#!/usr/bin/env python3
"""Send one observation to the Pi0.5 server and save the returned chunk."""
import argparse
import base64
import json
import subprocess
import math
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:8765')
    p.add_argument('--source', choices=('files', 'robot'), default='files')
    p.add_argument('--head', type=Path)
    p.add_argument('--left-wrist', type=Path)
    p.add_argument('--right-wrist', type=Path)
    p.add_argument('--state-json', type=Path, help='JSON file containing a 25-element state array, or {"state": [...]}')
    p.add_argument('--ros-python', default='/usr/bin/python3', help='Python with ROS1 rospy installed')
    p.add_argument('--capture-timeout', type=float, default=20)
    p.add_argument('--max-age', type=float, default=1.0, help='Maximum age since local receipt, seconds')
    p.add_argument('--max-skew', type=float, default=0.25, help='Maximum local receipt spread, seconds')
    p.add_argument('--head-topic', default='/astribot_camera/head_rgbd/color_compress/compressed')
    p.add_argument('--left-wrist-topic', default='/astribot_camera/left_wrist_rgbd/color_compress/compressed')
    p.add_argument('--right-wrist-topic', default='/astribot_camera/right_wrist_rgbd/color_compress/compressed')
    p.add_argument('--save-observation', type=Path, help='Save actual request and capture metadata for replay')
    p.add_argument('--prompt', required=True)
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--output', type=Path, default=Path('pi05_chunk.json'))
    a = p.parse_args()
    file_args = (a.head, a.left_wrist, a.right_wrist, a.state_json)
    metadata = None
    if a.source == 'robot':
        if any(file_args):
            p.error('--source robot cannot be combined with local image/state files')
        if any(not math.isfinite(v) or v <= 0 for v in (a.capture_timeout, a.max_age, a.max_skew)):
            p.error('capture-timeout, max-age and max-skew must be positive and finite')
        with build_opener(ProxyHandler({})).open(a.url.rstrip('/') + '/health', timeout=5) as response:
            health = json.load(response)
        space = {'absolute_joint25': 'joint25', 'absolute_cartesian29': 'cartesian29'}.get(health.get('action_space', 'absolute_joint25'))
        if space is None:
            p.error('Unsupported server action space')
        command = [a.ros_python, str(Path(__file__).with_name('robot_observation.py')),
                   '--state-space', space,
                   '--timeout', str(a.capture_timeout), '--max-age', str(a.max_age),
                   '--max-skew', str(a.max_skew), '--head-topic', a.head_topic,
                   '--left-wrist-topic', a.left_wrist_topic, '--right-wrist-topic', a.right_wrist_topic]
        try:
            captured = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                      timeout=a.capture_timeout + 10)
        except subprocess.CalledProcessError as exc:
            p.exit(1, (exc.stderr or f'Robot capture exited with status {exc.returncode}').rstrip() + '\n')
        except (subprocess.TimeoutExpired, OSError) as exc:
            p.exit(1, f'Robot capture failed: {exc}\n')
        observation = json.loads(captured.stdout)
        metadata = observation.pop('capture')
    else:
        if not all(file_args):
            p.error('files source requires --head, --left-wrist, --right-wrist and --state-json')
        state_doc = json.loads(a.state_json.read_text())
        state = state_doc.get('state') if isinstance(state_doc, dict) else state_doc
        observation = {
            'images': {
                'cam_high': base64.b64encode(a.head.read_bytes()).decode('ascii'),
                'cam_left_wrist': base64.b64encode(a.left_wrist.read_bytes()).decode('ascii'),
                'cam_right_wrist': base64.b64encode(a.right_wrist.read_bytes()).decode('ascii'),
            },
            'state': state,
        }
    payload = {
        **observation,
        'prompt': a.prompt,
        'seed': a.seed,
    }
    if a.save_observation:
        a.save_observation.write_text(json.dumps({'request': payload, 'capture': metadata}, ensure_ascii=False, indent=2) + '\n')
    req = Request(a.url.rstrip('/') + '/infer', data=json.dumps(payload).encode(),
                  headers={'Content-Type': 'application/json'}, method='POST')
    with build_opener(ProxyHandler({})).open(req, timeout=300) as response:
        result = json.loads(response.read())
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(f"saved {result['shape']} chunk to {a.output}; seed={result['seed']} infer={result['inference_ms']:.1f}ms")


if __name__ == '__main__':
    main()
