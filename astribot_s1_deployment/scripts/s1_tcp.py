"""Convert recorded S1 joint25 positions to chassis-frame arm TCP poses."""

import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


SDK_ROOT = Path(
    os.environ.get("PI05_SDK_ROOT")
    or os.environ.get("ASTRIBOT_SDK_ROOT")
    or "/home/baifuhuang/ref/astribot_sdk_ros1"
)
MODEL = "astribot_config/robot_config/astribot_s1/model/astribot_whole_body_with_head.urdf"
LINKS = ("astribot_torso_end_effector", "astribot_arm_left_end_effector",
         "astribot_arm_right_end_effector")
JOINT_INDICES = {
    f"astribot_{part}_joint_{number}": start + number - 1
    for part, start, count in (("torso", 3, 4), ("arm_left", 7, 7), ("arm_right", 15, 7))
    for number in range(1, count + 1)
}


class S1TCP:
    def __init__(self, sdk_root=SDK_ROOT):
        self.model_path = sdk_root / MODEL
        joints = {joint.find("child").get("link"): joint
                  for joint in ET.parse(self.model_path).findall("joint")}
        self.chains = []
        for link in LINKS:
            chain = []
            while link in joints:
                joint = joints[link]
                origin = joint.find("origin")
                offset = np.eye(4)
                offset[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
                offset[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
                axis = joint.find("axis")
                index = JOINT_INDICES[joint.get("name")] if axis is not None else None
                chain.append((offset, index, None if axis is None else
                              np.fromstring(axis.get("xyz"), sep=" ")))
                link = joint.find("parent").get("link")
            self.chains.append(tuple(reversed(chain)))

    def poses(self, joints):
        """Return torso, left TCP and right TCP as (..., 3, 4, 4) transforms."""
        source = np.asarray(joints, dtype=float)
        if source.shape[-1] != 25 or not np.isfinite(source).all():
            raise ValueError("Expected finite absolute joint25 positions")
        rows = source.reshape(-1, 25)
        poses = []
        for chain in self.chains:
            transform = np.broadcast_to(np.eye(4), (len(rows), 4, 4)).copy()
            # The SDK URDF starts at the torso base, 97 mm above the chassis origin.
            transform[:, 2, 3] = 0.097
            for offset, index, axis in chain:
                transform = transform @ offset
                if index is not None:
                    transform[:, :3, :3] = (
                        transform[:, :3, :3]
                        @ Rotation.from_rotvec(rows[:, index, None] * axis).as_matrix())
            poses.append(transform)
        return np.stack(poses, axis=1).reshape(*source.shape[:-1], 3, 4, 4)
