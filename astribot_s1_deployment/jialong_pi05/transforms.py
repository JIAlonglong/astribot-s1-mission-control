"""Numpy transforms with explicit action-mask propagation."""

from __future__ import annotations

import numpy as np


def masked_mse(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if prediction.shape != target.shape or prediction.shape != mask.shape:
        raise ValueError("prediction, target and mask must have identical shapes")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("prediction and target must be finite")
    count = int(mask.sum())
    if count == 0:
        raise ValueError("cannot reduce a loss with an empty action mask")
    return float(np.square(prediction[mask] - target[mask]).mean())


def batch_from_samples(samples: list[object]) -> dict[str, np.ndarray]:
    """Stack sample fields while retaining the action-valid mask end to end."""
    if not samples:
        raise ValueError("samples must not be empty")
    return {
        "state": np.stack([sample.state for sample in samples]),
        "actions": np.stack([sample.actions for sample in samples]),
        "action_valid_mask": np.stack([sample.action_valid_mask for sample in samples]),
    }
