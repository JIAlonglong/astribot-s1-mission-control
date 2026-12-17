#!/usr/bin/env python3
"""Read-only ROS1 observation bridge. Run with the system ROS Python.

Decode custom messages using their publisher's connection definition, so no
generated astribot_msgs package or robot SDK/control initialization is needed.
Freshness/synchronization bounds use local monotonic receipt times; ROS header
timestamps are saved for inspection, not assumed to share a clock.
"""
import argparse
import base64
import json
import math
import sys
import threading
import time


PARTS = (
    ('astribot_chassis', 3), ('astribot_torso', 4),
    ('astribot_arm_left', 7), ('astribot_gripper_left', 1),
    ('astribot_arm_right', 7), ('astribot_gripper_right', 1),
    ('astribot_head', 2),
)


def joint_values(message, count):
    values = [float(v) for v in message.position]
    if len(values) != count or not all(math.isfinite(v) for v in values):
        raise ValueError('expected {} finite joint positions, got {}'.format(count, values))
    return values


def capture(args):
    import rospy
    from genpy.dynamic import generate_dynamic

    rospy.init_node('pi05_observation', anonymous=True, disable_signals=True)
    condition = threading.Condition()
    latest, errors, classes = {}, {}, {}
    topics = {
        'cam_high': args.head_topic,
        'cam_left_wrist': args.left_wrist_topic,
        'cam_right_wrist': args.right_wrist_topic,
    }
    counts = dict(PARTS)
    camera_keys = tuple(topics)
    pose_parts = ('astribot_torso', 'astribot_arm_left', 'astribot_arm_right')
    topics.update({part: '/' + part + '/joint_space_states' for part, _ in PARTS})
    if getattr(args, 'state_space', 'joint25') == 'cartesian29':
        topics.update({part + '_pose': '/' + part + '/endpoint_current_states' for part in pose_parts})

    def callback(raw, key):
        received = time.monotonic()
        try:
            connection = raw._connection_header
            msg_type = connection['type']
            expected = ('astribot_msgs/RobotJointState' if key in counts else
                        'astribot_msgs/RobotCartesianState' if key.endswith('_pose') else 'sensor_msgs/CompressedImage')
            if msg_type != expected:
                raise ValueError('expected {}, got {}'.format(expected, msg_type))
            with condition:
                class_key = (msg_type, connection['md5sum'])
                if class_key not in classes:
                    classes[class_key] = generate_dynamic(msg_type, connection['message_definition'])[msg_type]
                message = classes[class_key]().deserialize(raw._buff)
                if key in counts:
                    value = joint_values(message, counts[key])
                elif key.endswith('_pose'):
                    from robot_geometry import pose_to_so3
                    pose = message.pose
                    value = pose_to_so3([pose.position.x, pose.position.y, pose.position.z,
                                         pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]).tolist()
                else:
                    image = bytes(message.data)
                    if not (image.startswith(b'\xff\xd8') or image.startswith(b'\x89PNG\r\n\x1a\n')):
                        raise ValueError('camera must publish JPEG or PNG')
                    value = base64.b64encode(image).decode('ascii')
                latest[key] = (received, value, {
                    'topic': topics[key], 'stamp': message.header.stamp.to_sec(),
                    'names': list(message.name) if key in counts else None,
                })
                errors.pop(key, None)
                condition.notify_all()
        except Exception as exc:
            with condition:
                latest.pop(key, None)
                errors[key] = str(exc)
                condition.notify_all()

    subscribers = []
    deadline = time.monotonic() + args.timeout
    try:
        for key, topic in topics.items():
            subscribers.append(rospy.Subscriber(topic, rospy.AnyMsg, callback, callback_args=key,
                                                queue_size=1, buff_size=16 * 1024 * 1024))
        with condition:
            while not rospy.is_shutdown():
                now = time.monotonic()
                if len(latest) == len(topics):
                    times = [latest[key][0] for key in topics]
                    if now - min(times) <= args.max_age and max(times) - min(times) <= args.max_skew:
                        state = [v for part, _ in PARTS for v in latest[part][1]]
                        joint_state = state
                        if getattr(args, 'state_space', 'joint25') == 'cartesian29':
                            state = (latest['astribot_torso_pose'][1] + latest['astribot_arm_left_pose'][1]
                                     + latest['astribot_gripper_left'][1] + latest['astribot_arm_right_pose'][1]
                                     + latest['astribot_gripper_right'][1])
                        return {
                            'images': {key: latest[key][1] for key in camera_keys},
                            'state': state,
                            'capture': {
                                'wall_time': time.time(), 'receipt_skew_s': max(times) - min(times),
                                'joint_state': joint_state,
                                'timing_basis': 'local monotonic receipt (not hardware synchronization)',
                                # Feedback can slightly exceed command limits at
                                # the end stops. Preserve it as measured state.
                                'gripper_outside_nominal_range': {
                                    part: latest[part][1][0] for part, _ in PARTS
                                    if 'gripper' in part and not 0 <= latest[part][1][0] <= 100
                                },
                                'streams': {key: dict(latest[key][2], age_s=now - latest[key][0]) for key in topics},
                            },
                        }
                if now >= deadline:
                    missing = [key for key in topics if key not in latest]
                    ages = {key: round(now - entry[0], 3) for key, entry in latest.items()}
                    connections = {key: sub.get_num_connections() for key, sub in zip(topics, subscribers)}
                    raise TimeoutError('ROS capture timed out: missing={}, ages_s={}, errors={}, connections={}. '
                                       'Check errors for rejected messages; connected streams without messages need their publisher checked. '
                                       'Check ROS_MASTER_URI, ROS_IP and robot connectivity.'.format(missing, ages, errors, connections))
                condition.wait(min(0.05, deadline - now))
        raise RuntimeError('ROS shut down during capture')
    finally:
        for subscriber in subscribers:
            subscriber.unregister()
        rospy.signal_shutdown('observation captured')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Print a compact observation summary, without inference')
    parser.add_argument('--state-space', choices=['joint25', 'cartesian29'], default='joint25')
    parser.add_argument('--timeout', type=float, default=20)
    parser.add_argument('--max-age', type=float, default=1.0)
    parser.add_argument('--max-skew', type=float, default=0.25)
    for name, camera in [('head', 'head_rgbd'), ('left-wrist', 'left_wrist_rgbd'), ('right-wrist', 'right_wrist_rgbd')]:
        parser.add_argument('--' + name + '-topic', default='/astribot_camera/' + camera + '/color_compress/compressed')
    args = parser.parse_args()
    if any(not math.isfinite(v) or v <= 0 for v in (args.timeout, args.max_age, args.max_skew)):
        parser.error('timing arguments must be positive and finite')
    try:
        result = capture(args)
    except Exception as exc:
        print('Robot observation failed: {}'.format(exc), file=sys.stderr)
        return 1
    if args.check:
        print(json.dumps({'ready': True, 'camera_keys': list(result['images']),
                          'state': result['state'], 'capture': result['capture']}, indent=2, allow_nan=False))
    else:
        print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
