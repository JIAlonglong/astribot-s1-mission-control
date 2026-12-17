"""S1 row-based SO3 representation, shared by ROS and model adapters."""
import numpy as np
from scipy.spatial.transform import Rotation

POSE_STARTS = (0, 9, 19)


def rotation_matrix(six):
    six = np.asarray(six, dtype=np.float64)
    x = six[..., :3]
    nx = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(nx < 1e-6):
        raise ValueError('Degenerate SO3 first row')
    x = x / nx
    z = np.cross(x, six[..., 3:6])
    nz = np.linalg.norm(z, axis=-1, keepdims=True)
    if np.any(nz < 1e-6):
        raise ValueError('Degenerate SO3 second row')
    z = z / nz
    return np.stack([x, np.cross(z, x), z], axis=-2)


def pose_to_so3(pose):
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError('Expected finite xyz + xyzw pose')
    return np.concatenate([pose[:3], Rotation.from_quat(pose[3:]).as_matrix()[:2].reshape(6)])


def so3_to_pose(block):
    block = np.asarray(block)
    return np.concatenate([block[:3], Rotation.from_matrix(rotation_matrix(block[3:9])).as_quat()])


def restore_cartesian_actions(state, relative):
    """Match the training AbsoluteActionsSO3: R_abs = R_delta @ R_state."""
    result = np.asarray(relative).copy()
    for start in POSE_STARTS:
        result[..., start:start + 3] += state[start:start + 3]
        rotation = rotation_matrix(relative[..., start + 3:start + 9]) @ rotation_matrix(state[start + 3:start + 9])
        result[..., start + 3:start + 9] = rotation[..., :2, :].reshape(*rotation.shape[:-2], 6)
    return result
