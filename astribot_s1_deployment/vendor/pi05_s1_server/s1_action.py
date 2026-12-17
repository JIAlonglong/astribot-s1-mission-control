"""S1 joint-space action mapping shared by training and inference.

The 25 dimensions are chassis(3), torso(4), left arm(7), left gripper(1),
right arm(7), right gripper(1), head(2). Joint targets are relative to the
current observed position; the two gripper targets stay absolute.
"""

import numpy as np

ACTION_DIM = 25
MODEL_ACTION_DIM = 32
GRIPPER_INDICES = (14, 22)
DELTA_MASK = np.ones(ACTION_DIM, dtype=bool)
DELTA_MASK[list(GRIPPER_INDICES)] = False


def relative_actions(state: np.ndarray, actions: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    if state.shape[-1] != ACTION_DIM or actions.shape[-1] != ACTION_DIM:
        raise ValueError("S1 joint state and actions must each have 25 dimensions")
    result = actions.copy()
    result[..., DELTA_MASK] -= state[..., DELTA_MASK]
    return result


def absolute_actions(state: np.ndarray, relative: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=np.float32)[..., :ACTION_DIM]
    relative = np.asarray(relative, dtype=np.float32)[..., :ACTION_DIM]
    result = relative.copy()
    result[..., DELTA_MASK] += state[..., DELTA_MASK]
    return result
