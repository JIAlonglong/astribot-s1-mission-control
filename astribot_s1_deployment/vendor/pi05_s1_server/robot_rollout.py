#!/usr/bin/env python3
"""Bounded observe/infer/execute loop, run in the system ROS/SDK Python."""
import argparse
import concurrent.futures
import json
import math
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from robot_geometry import POSE_STARTS, rotation_matrix, so3_to_pose, pose_to_so3
from robot_observation import PARTS

HERE = Path(__file__).resolve().parent
JOINT_SLICES = (slice(0, 3), slice(3, 7), slice(7, 14), slice(14, 15),
                slice(15, 22), slice(22, 23), slice(23, 25))
POSE_NAMES = ['astribot_torso', 'astribot_arm_left', 'astribot_arm_right']


def default_log_dir(seed, prompt):
    instruction = re.sub(r'[^\w-]+', '_', prompt.strip(), flags=re.UNICODE).strip('_-')[:80] or 'instruction'
    return HERE / 'action_record' / ('seed{}_{}_{}_{}'.format(
        seed, instruction, time.strftime('%Y%m%d_%H%M%S'), uuid.uuid4().hex[:8]))


class CommandRecorder:
    """Write SDK commands off the control thread, without silently dropping samples."""
    def __init__(self, path):
        self.file = path.open('w', encoding='utf-8', buffering=1)
        self.queue = queue.Queue(maxsize=10000)
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        try:
            while True:
                record = self.queue.get()
                if record is None:
                    break
                self.file.write(json.dumps(record, separators=(',', ':')) + '\n')
        except Exception as exc:
            self.error = exc
        finally:
            self.file.close()

    def record(self, target, chunk):
        if self.error:
            raise RuntimeError('Cannot write action record: {}'.format(self.error))
        try:
            self.queue.put_nowait({'wall_time': time.time(), 'monotonic_time': time.monotonic(),
                                   'chunk': chunk, 'target': target.tolist()})
        except queue.Full:
            raise RuntimeError('Action record queue is full; execution stopped')

    def close(self):
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=.1)
                break
            except queue.Full:
                continue
        self.thread.join()
        if self.error:
            raise RuntimeError('Cannot write action record: {}'.format(self.error))


def sdk_observation(robot, observation, space, state_type):
    """Match astribot_eval AstribotControlBase._set_obs_state.

    Even its 'current' mode uses desired torso pose; WBC coordinates the arms
    against the torso command. Keep the fully measured state for diagnostics.
    """
    observation['capture']['measured_state'] = list(observation['state'])
    if space == 'joint25':
        if state_type == 'desired':
            observation['state'] = np.concatenate(robot.get_desired_joints_position(
                [name for name, _ in PARTS])).tolist()
    elif state_type == 'desired':
        poses = robot.get_desired_wbc_pose(POSE_NAMES)
        grippers = robot.get_desired_joints_position(['astribot_gripper_left', 'astribot_gripper_right'])
        observation['state'] = np.r_[pose_to_so3(poses[0]), pose_to_so3(poses[1]), grippers[0],
                                     pose_to_so3(poses[2]), grippers[1]].tolist()
    else:
        poses = [robot.get_desired_cartesian_pose(['astribot_torso'])[0]] + robot.get_current_cartesian_pose(POSE_NAMES[1:])
        grippers = robot.get_current_joints_position(['astribot_gripper_left', 'astribot_gripper_right'])
        observation['state'] = np.r_[pose_to_so3(poses[0]), pose_to_so3(poses[1]), grippers[0],
                                     pose_to_so3(poses[2]), grippers[1]].tolist()
    if not np.isfinite(observation['state']).all():
        raise ValueError('SDK observation contains non-finite values')
    observation['capture']['state_type'] = state_type
    observation['capture']['sdk_state_wall_time'] = time.time()
    return observation


def check_cartesian_solver(robot, state):
    """SDK query only: refuse execution when even the hold pose has no solution."""
    poses = [so3_to_pose(np.asarray(state)[i:i+9]).tolist() for i in POSE_STARTS]
    valid, joints = robot.get_inverse_kinematics(POSE_NAMES, poses)
    if not valid or joints is None:
        raise RuntimeError('SDK WBC cannot solve the initial hold pose. Check SDK/robot model, '
                           'joint limits and initial pose; no policy actions were sent.')


def unpack_joints(row):
    return [np.asarray(row)[block].tolist() for block in JOINT_SLICES]


def interpolate(start, end, fraction, space):
    result = start + (end - start) * fraction
    if space == 'cartesian29':
        for i in POSE_STARTS:
            rotations = Rotation.from_matrix(np.stack([rotation_matrix(start[i+3:i+9]),
                                                       rotation_matrix(end[i+3:i+9])]))
            result[i+3:i+9] = Slerp([0, 1], rotations)(fraction).as_matrix()[:2].reshape(6)
    return result


def make_plan(start, actions, space, fps, speed):
    """Validate the entire prefix before any command; stretch time to bound speed."""
    start = np.asarray(start, dtype=float)
    actions = np.asarray(actions, dtype=float)
    dim = 29 if space == 'cartesian29' else 25
    if actions.ndim != 2 or actions.shape[1] != dim or not len(actions) or not np.isfinite(actions).all():
        raise ValueError('Invalid action prefix')
    grippers = (18, 28) if space == 'cartesian29' else (14, 22)
    actions = actions.copy()
    actions[:, list(grippers)] = np.clip(actions[:, list(grippers)], 0, 100)
    # A prefix that jumps far from the observed scene usually indicates an
    # incompatible checkpoint, initial pose or unit convention.
    if space == 'cartesian29':
        for i in POSE_STARTS:
            distance = np.linalg.norm(actions[:, i:i+3] - start[i:i+3], axis=-1)
            angle = Rotation.from_matrix(rotation_matrix(actions[:, i+3:i+9]) @
                                         rotation_matrix(start[i+3:i+9]).T).magnitude()
            if distance.max() > 0.15 or angle.max() > 0.8:
                raise ValueError('Pose block {} jumps {:.3f}m/{:.3f}rad; align initial pose/checkpoint before execution'.format(i, distance.max(), angle.max()))
    else:
        mask = np.ones(25, dtype=bool)
        mask[list(grippers)] = False
        if np.max(np.abs(actions[:, mask] - start[mask])) > 0.5:
            raise ValueError('Joint prefix exceeds 0.5 native units from current command; check initial pose')
    durations = []
    previous = start.copy()
    for action in actions:
        duration = 1.0 / (fps * speed)
        if space == 'cartesian29':
            for i in POSE_STARTS:
                duration = max(duration, np.linalg.norm(action[i:i+3] - previous[i:i+3]) / (0.1 * speed))
                delta = rotation_matrix(action[i+3:i+9]) @ rotation_matrix(previous[i+3:i+9]).T
                duration = max(duration, Rotation.from_matrix(delta).magnitude() / (0.6 * speed))
        else:
            limits = np.full(25, 0.8 * speed)
            limits[:2] = 0.1 * speed
            limits[list(grippers)] = 40 * speed
            duration = max(duration, float(np.max(np.abs(action - previous) / limits)))
        duration = max(duration, float(np.max(np.abs(action[list(grippers)] - previous[list(grippers)]))) / (40 * speed))
        durations.append(duration)
        previous = action
    return actions, np.cumsum(durations)


def tracking_errors(target, measured, space):
    target, measured = np.asarray(target), np.asarray(measured)
    if measured.shape != target.shape or not np.isfinite(measured).all():
        raise ValueError('Invalid measured feedback')
    errors = {}
    if space == 'cartesian29':
        for name, i in zip(('torso', 'left_arm', 'right_arm'), POSE_STARTS):
            errors[name + '_m'] = float(np.linalg.norm(target[i:i+3] - measured[i:i+3]))
            errors[name + '_rad'] = float(Rotation.from_matrix(
                rotation_matrix(target[i+3:i+9]) @ rotation_matrix(measured[i+3:i+9]).T).magnitude())
        for name, i in (('left_gripper', 18), ('right_gripper', 28)):
            errors[name] = float(abs(target[i] - measured[i]))
    else:
        delta = np.abs(target - measured)
        errors['chassis_m'] = float(np.max(delta[:2]))
        errors['joints_rad'] = float(np.max(np.delete(delta, [0, 1, 14, 22])))
        errors['left_gripper'], errors['right_gripper'] = float(delta[14]), float(delta[22])
    return errors


def check_tracking(errors, final=False):
    limits = {'_m': .008 if final else .04, '_rad': .12 if final else .3}
    # A gripper can legitimately stop on a grasped object before reaching its
    # target. Record its error without treating contact as a servo failure.
    failed = {name: value for name, value in errors.items()
              if any(name.endswith(suffix) and value > limit for suffix, limit in limits.items())}
    if failed:
        raise RuntimeError('Robot did not track commands: {}. Execution stopped.'.format(failed))


class Controller:
    """Keep commanding the last target while capture/HTTP runs in the main thread."""
    def __init__(self, robot, space, state, joint_state, hz, recorder=None):
        self.robot, self.space, self.hz = robot, space, hz
        self.command = np.asarray(state, dtype=float)
        self.command[list((18, 28) if space == 'cartesian29' else (14, 22))] = np.clip(
            self.command[list((18, 28) if space == 'cartesian29' else (14, 22))], 0, 100)
        self.held_joints = np.asarray(joint_state, dtype=float)
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.plan = None
        self.error = None
        self.sent = 0
        self.recorder = recorder
        self.chunk = None
        self.tracking_bad_since = None
        self.feedback_subscribers = []
        self.feedback_times = None
        self.names = [part for part, _ in PARTS]
        self.lower, self.upper = robot.get_joints_position_limit(self.names)
        self.lower = np.concatenate(self.lower)
        self.upper = np.concatenate(self.upper)
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def send(self, target, chunk=None):
        if self.feedback_times is not None:
            stale = [name for name, stamp in self.feedback_times.items() if time.monotonic()-stamp > 1.0]
            if stale:
                raise RuntimeError('Joint feedback stopped: {}'.format(stale))
        if not self.robot.get_control_rights_status():
            raise RuntimeError('Robot control rights lost')
        if self.space == 'joint25':
            if np.any(target < self.lower - 0.05) or np.any(target > self.upper + 0.05):
                raise ValueError('Target exceeds SDK joint limits')
            target = np.clip(target, self.lower, self.upper)
            self.robot.set_joints_position(self.names, unpack_joints(target),
                                           control_way='direct', use_wbc=False, add_default_torso=False)
        else:
            commands = [so3_to_pose(target[:9]).tolist(), so3_to_pose(target[9:18]).tolist(),
                        [float(target[18])], so3_to_pose(target[19:28]).tolist(), [float(target[28])],
                        self.held_joints[23:25].tolist(), self.held_joints[:3].tolist()]
            self.robot.set_different_type_command(
                ['astribot_torso', 'astribot_arm_left', 'astribot_gripper_left', 'astribot_arm_right',
                 'astribot_gripper_right', 'astribot_head', 'astribot_chassis'],
                ['cartesian', 'cartesian', 'joints', 'cartesian', 'joints', 'joints', 'joints'],
                commands, control_way='direct', use_wbc=True)
        if self.recorder:
            self.recorder.record(target, chunk)
        self.sent += 1
        # The SDK's native solvers can fail without raising a Python exception.
        # Check actual poses as well as message freshness and ownership.
        if self.sent % max(1, int(self.hz / 20)) == 0 and self.feedback_times is not None:
            if self.space == 'cartesian29':
                poses = self.robot.get_current_cartesian_pose(
                    ['astribot_torso', 'astribot_arm_left', 'astribot_arm_right'])
                from robot_geometry import pose_to_so3
                joints = np.concatenate(self.robot.get_current_joints_position(self.names))
                measured = np.r_[pose_to_so3(poses[0]), pose_to_so3(poses[1]), joints[14],
                                 pose_to_so3(poses[2]), joints[22]]
            else:
                measured = np.concatenate(self.robot.get_current_joints_position(self.names))
            try:
                check_tracking(tracking_errors(target, measured, self.space))
                self.tracking_bad_since = None
            except RuntimeError:
                if self.tracking_bad_since is None:
                    self.tracking_bad_since = time.monotonic()
                elif time.monotonic() - self.tracking_bad_since > .5:
                    raise

    def monitor_feedback(self):
        import rospy
        self.feedback_times = {name: time.monotonic() for name in self.names}
        def callback(_message, name):
            self.feedback_times[name] = time.monotonic()
        self.feedback_subscribers = [rospy.Subscriber('/'+name+'/joint_space_states', rospy.AnyMsg,
                                                      callback, callback_args=name, queue_size=1) for name in self.names]

    def run(self):
        next_tick = time.monotonic()
        try:
            while not self.stop.is_set():
                with self.condition:
                    if self.plan is not None:
                        points, ends, began, origin = self.plan
                        elapsed = time.monotonic() - began
                        index = int(np.searchsorted(ends, elapsed, side='right'))
                        if index >= len(points):
                            self.command = points[-1].copy()
                            self.plan = None
                            self.condition.notify_all()
                        else:
                            begin = 0 if index == 0 else ends[index-1]
                            fraction = min(1., max(0., (elapsed-begin)/(ends[index]-begin)))
                            self.command = interpolate(origin if index == 0 else points[index-1], points[index], fraction, self.space)
                    command = self.command.copy()
                    chunk = self.chunk
                self.send(command, chunk)
                next_tick = max(next_tick + 1/self.hz, time.monotonic())
                self.stop.wait(max(0., next_tick-time.monotonic()))
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.stop.set()
                self.condition.notify_all()
            if self.robot.get_control_rights_status():
                self.robot.stop_robot()

    def execute(self, actions, fps, speed, started=None, chunk=None):
        with self.condition:
            if self.error:
                raise self.error
            origin = self.command.copy()
            points, ends = make_plan(origin, actions, self.space, fps, speed)
            if self.space == 'joint25' and (np.any(points < self.lower - 0.05) or np.any(points > self.upper + 0.05)):
                raise ValueError('Action prefix exceeds SDK joint limits')
            self.chunk = chunk
            self.plan = (points, ends, time.monotonic(), origin)
            self.condition.notify_all()
            if started is not None:
                started.set()
            while self.plan is not None:
                if self.error:
                    raise self.error
                self.condition.wait(.05)
        return float(ends[-1])

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        for subscriber in self.feedback_subscribers:
            subscriber.unregister()
        # SDK stop is also used on a normal bounded run, exceptions and Ctrl+C.
        if self.robot.get_control_rights_status():
            self.robot.stop_robot()


def request_json(opener, url, payload=None):
    request = Request(url, data=None if payload is None else json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json'})
    with opener.open(request, timeout=15) as response:
        return json.load(response)


def capture(space, timeout):
    command = [sys.executable, str(HERE/'robot_observation.py'), '--state-space', space, '--timeout', str(timeout)]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout+10)
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return json.loads(result.stdout)


def prefetch_rtc(controller, space, state_type, args, opener, started):
    """Capture and infer during the tail of the currently executing plan."""
    while not started.wait(.05):
        if controller.stop.is_set():
            raise controller.error or RuntimeError('Controller stopped before RTC prefetch')
    with controller.condition:
        if controller.stop.is_set():
            raise controller.error or RuntimeError('Controller stopped before RTC prefetch')
        if controller.plan is not None:
            points, ends, began, _ = controller.plan
            trigger = 0 if len(points) <= args.rtc_lead else ends[len(points) - args.rtc_lead - 1]
        while controller.plan is not None and not controller.stop.is_set():
            delay = began + trigger - time.monotonic()
            if delay <= 0:
                break
            controller.condition.wait(min(.05, delay))
        if controller.stop.is_set():
            raise controller.error or RuntimeError('Controller stopped during RTC prefetch')
    observation = sdk_observation(controller.robot, capture(space, args.capture_timeout), space, state_type)
    with controller.condition:
        if controller.error:
            raise controller.error
        if controller.plan is None:
            prefix = np.empty((0, 25), dtype=float)
        else:
            points, ends, began, _ = controller.plan
            index = int(np.searchsorted(ends, time.monotonic() - began, side='right'))
            prefix = points[index:].copy()
    payload = {k: observation[k] for k in ('images', 'state')}
    payload.update(prompt=args.prompt, seed=args.seed)
    if len(prefix):
        payload['rtc'] = {'prefix': prefix.tolist(), 'max_guidance': args.rtc_guidance}
    result = request_json(opener, args.url.rstrip('/')+'/infer', payload)
    return observation, payload, result, len(prefix)


def refresh_stale_rtc(observation, payload, controller, space, state_type, args, opener, index):
    age = time.time() - observation['capture']['wall_time']
    print('RTC observation for chunk {} is {:.2f}s old; recapturing and inferring without RTC'.format(
        index + 1, age), flush=True)
    discarded = {'request': payload, 'capture': observation['capture'], 'age_s': age,
                 'reason': 'stale RTC prefetch'}
    (args.log_dir/'observation_{:04d}_discarded_rtc.json'.format(index)).write_text(
        json.dumps(discarded, ensure_ascii=False)+'\n')
    if controller.error:
        raise controller.error
    observation = sdk_observation(controller.robot, capture(space, args.capture_timeout), space, state_type)
    if controller.error:
        raise controller.error
    payload = {k: observation[k] for k in ('images', 'state')}
    payload.update(prompt=args.prompt, seed=args.seed)
    result = request_json(opener, args.url.rstrip('/')+'/infer', payload)
    return observation, payload, result, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8765')
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--max-chunks', type=int, default=10, help='Bounded number of replans')
    parser.add_argument('--execute-steps', type=int, default=8, help='Prefix length from each 32-step prediction')
    parser.add_argument('--fps', type=float, default=30)
    parser.add_argument('--speed', type=float, default=.25)
    parser.add_argument('--control-hz', type=float, default=250)
    parser.add_argument('--state-type', choices=['desired', 'current'], default=None,
                        help='SDK observation mode; default desired for Cartesian, current for joint25')
    parser.add_argument('--capture-timeout', type=float, default=20)
    parser.add_argument('--take-control', action='store_true', help='Explicitly transfer control from an existing SDK owner')
    parser.add_argument('--dry-run', action='store_true', help='Capture, infer and validate without SDK control initialization')
    parser.add_argument('--rtc', action='store_true', help='Prefetch the next chunk while executing the current one')
    parser.add_argument('--rtc-lead', type=int, default=5, help='Start prefetch this many action steps before the end')
    parser.add_argument('--rtc-guidance', type=float, default=5.0, help='Maximum RTC continuity guidance (0, 10]')
    parser.add_argument('--output', type=Path, default=Path('chunk_seed11.json'))
    parser.add_argument('--observation', type=Path, default=Path('observation_seed11.json'))
    parser.add_argument('--log-dir', type=Path, default=None)
    args = parser.parse_args()
    if args.log_dir is None:
        args.log_dir = default_log_dir(args.seed, args.prompt)
    if not 1 <= args.execute_steps <= 32 or args.max_chunks < 1 or not 0 <= args.seed < 2**63:
        parser.error('execute-steps must be 1..32, max-chunks positive and seed in [0, 2^63)')
    if any(not math.isfinite(v) or v <= 0 for v in (args.fps, args.speed, args.control_hz, args.capture_timeout)) or args.speed > 1:
        parser.error('Timing values must be positive and finite; speed must be <=1')
    if args.rtc and (args.dry_run or not 1 <= args.rtc_lead <= min(args.execute_steps, 32-args.execute_steps)):
        parser.error('RTC requires SDK execution and 1 <= rtc-lead <= min(execute-steps, 32 - execute-steps)')
    if not math.isfinite(args.rtc_guidance) or not 0 < args.rtc_guidance <= 10:
        parser.error('rtc-guidance must be in (0, 10]')
    opener = build_opener(ProxyHandler({}))
    health = request_json(opener, args.url.rstrip('/')+'/health')
    spaces = {'absolute_joint25': 'joint25', 'absolute_cartesian29': 'cartesian29'}
    if health.get('action_space') not in spaces:
        raise ValueError('Server lacks a supported action-space contract; restart with current code')
    space = spaces[health['action_space']]
    if args.rtc and (space != 'joint25' or health.get('rtc') != 'joint25_guidance_v1'):
        raise ValueError('RTC requires a joint25 checkpoint and a server with joint25_guidance_v1 support')
    state_type = args.state_type or ('desired' if space == 'cartesian29' else 'current')
    dimension = health['state_dim']
    if dimension != (29 if space == 'cartesian29' else 25):
        raise ValueError('Inconsistent server state contract')
    args.log_dir.mkdir(parents=True, exist_ok=False)
    controller = None
    robot = None
    recorder = None
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1) if args.rtc else None
    pending = None
    try:
        (args.log_dir/'run.json').write_text(json.dumps({
            'prompt': args.prompt, 'seed': args.seed, 'server': health,
            'parameters': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'command_record': 'sdk_commands.jsonl', 'action_space': space,
        }, ensure_ascii=False, indent=2)+'\n')
        print('Action record: {}'.format(args.log_dir.resolve()), flush=True)
        observation = capture(space, args.capture_timeout)
        if not args.dry_run:
            import rosgraph
            services = rosgraph.Master('/pi05_execution_check').getSystemState()[2]
            owners = [nodes for name, nodes in services if name == '/astribot/control_rights']
            if owners and not args.take_control:
                raise RuntimeError('An SDK already owns robot control ({}). Stop that controller, or explicitly pass --take-control.'.format(owners))
            from core.astribot_api.astribot_client import Astribot
            robot = Astribot(freq=args.control_hz, high_control_rights=args.take_control)
            if not robot.get_control_rights_status():
                raise RuntimeError('SDK did not acquire robot control')
            # Re-read after SDK initialization before forming the first command.
            observation = capture(space, args.capture_timeout)
            observation = sdk_observation(robot, observation, space, state_type)
            # Initialize the hold target like the reference client, regardless
            # of which observation mode is selected for inference.
            held_joints = np.concatenate(robot.get_desired_joints_position([n for n, _ in PARTS]))
            held_state = held_joints
            if space == 'cartesian29':
                poses = robot.get_desired_wbc_pose(POSE_NAMES)
                held_state = np.r_[pose_to_so3(poses[0]), pose_to_so3(poses[1]), held_joints[14],
                                   pose_to_so3(poses[2]), held_joints[22]]
                report = {'state': observation['state'], 'capture': observation['capture'],
                          'sdk_joint_limits': robot.get_joints_position_limit(POSE_NAMES)}
                try:
                    check_cartesian_solver(robot, held_state)
                    report['status'] = 'passed'
                except Exception as exc:
                    report.update(status='failed', error=str(exc))
                    raise
                finally:
                    (args.log_dir/'execution_check.json').write_text(json.dumps(report, indent=2)+'\n')
                # The solver query can update its internal desired state.
                held_joints = np.concatenate(robot.get_desired_joints_position([n for n, _ in PARTS]))
            recorder = CommandRecorder(args.log_dir/'sdk_commands.jsonl')
            controller = Controller(robot, space, held_state, held_joints, args.control_hz, recorder)
            controller.monitor_feedback()
        else:
            observation['capture']['state_type'] = 'measured (read-only dry-run)'
        print('Rollout: {} mode={} chunks={} steps={} speed={}'.format(space, 'dry-run' if args.dry_run else 'EXECUTE', args.max_chunks, args.execute_steps, args.speed), flush=True)
        for index in range(args.max_chunks):
            prefetched = pending is not None
            if pending is not None:
                observation, payload, result, skip = pending.result()
                pending = None
            else:
                skip = 0
            if index and skip == 0 and not args.rtc:
                observation = capture(space, args.capture_timeout)
                if controller:
                    observation = sdk_observation(robot, observation, space, state_type)
                else:
                    observation['capture']['state_type'] = 'measured (read-only dry-run)'
            if controller and controller.error:
                raise controller.error
            if index == 0 or not args.rtc:
                payload = {k: observation[k] for k in ('images', 'state')}
                payload.update(prompt=args.prompt, seed=args.seed)
                result = request_json(opener, args.url.rstrip('/')+'/infer', payload)
            while True:
                record = {'request': payload, 'capture': observation['capture']}
                args.observation.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
                (args.log_dir/'observation_{:04d}.json'.format(index)).write_text(json.dumps(record)+'\n')
                if result.get('action_space') != health['action_space'] or result.get('checkpoint') != health['checkpoint']:
                    raise ValueError('Inference response checkpoint/action space changed')
                actions = np.asarray(result['actions'], dtype=float)
                if actions.shape != (32, dimension) or not np.isfinite(actions).all():
                    raise ValueError('Invalid inference response')
                if result.get('rtc_prefix_steps', 0) != skip or skip + args.execute_steps > len(actions):
                    raise ValueError('RTC prefix alignment mismatch')
                if time.time() - observation['capture']['wall_time'] <= 3:
                    break
                if not prefetched:
                    raise RuntimeError('Observation is over 3 seconds old; refusing stale inference')
                observation, payload, result, skip = refresh_stale_rtc(
                    observation, payload, controller, space, state_type, args, opener, index)
                prefetched = False
            selected_actions = actions[skip:skip + args.execute_steps]
            result['execution'] = {'status': 'pending', 'steps': args.execute_steps, 'mode': 'dry-run' if args.dry_run else 'SDK'}
            result['execution']['rtc_prefix_skipped'] = skip
            path = args.log_dir/'chunk_{:04d}.json'.format(index)
            path.write_text(json.dumps(result, indent=2)+'\n')
            result['executed'] = False
            try:
                if controller:
                    started = None
                    if args.rtc and index + 1 < args.max_chunks:
                        started = threading.Event()
                        pending = executor.submit(prefetch_rtc, controller, space, state_type, args, opener, started)
                    duration = controller.execute(selected_actions, args.fps, args.speed, started, index)
                    # Give the low-level servo time to settle while holding the target.
                    if controller.stop.wait(.3):
                        raise controller.error or RuntimeError('Controller stopped')
                    feedback = capture(space, args.capture_timeout)
                    errors = tracking_errors(controller.command, feedback['state'], space)
                    (args.log_dir/'feedback_{:04d}.json'.format(index)).write_text(
                        json.dumps({'state': feedback['state'], 'capture': feedback['capture'],
                                    'tracking_errors': errors}, indent=2)+'\n')
                    result['execution']['tracking_errors'] = errors
                    if controller.error:
                        raise controller.error
                    check_tracking(errors, final=True)
                else:
                    _, ends = make_plan(np.asarray(observation['state']), selected_actions, space, args.fps, args.speed)
                    duration = float(ends[-1])
            except Exception as exc:
                result['execution'].update(status='failed', error=str(exc),
                                           sdk_commands_total=controller.sent if controller else 0)
                path.write_text(json.dumps(result, indent=2)+'\n')
                args.output.write_text(json.dumps(result, indent=2)+'\n')
                raise
            result['executed'] = controller is not None
            result['execution'].update(status='completed' if controller else 'validated', duration_s=duration,
                                       sdk_commands_total=controller.sent if controller else 0)
            path.write_text(json.dumps(result, indent=2)+'\n')
            args.output.write_text(json.dumps(result, indent=2)+'\n')
            print('chunk {}/{} shape={} infer={:.1f}ms steps={} rtc_skipped={} duration={:.2f}s {}'.format(
                index+1, args.max_chunks, list(actions.shape), result['inference_ms'], args.execute_steps, skip,
                duration,
                'executed' if controller else 'validated'), flush=True)
        print('Rollout finished; logs: {}'.format(args.log_dir), flush=True)
    finally:
        if controller:
            controller.close()
        elif robot and robot.get_control_rights_status():
            robot.stop_robot()
        if executor:
            executor.shutdown(wait=True)
        if recorder:
            recorder.close()


if __name__ == '__main__':
    def interrupted(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        main()
    except KeyboardInterrupt:
        print('Execution interrupted; SDK stop requested.', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print('Rollout failed: {}'.format(exc), file=sys.stderr)
        sys.exit(1)
