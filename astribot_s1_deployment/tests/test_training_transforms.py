import numpy as np
import pytest

from jialong_pi05.dataset import SyntheticDataset, make_demo_manifest
from jialong_pi05.training import train_stage
from jialong_pi05.transforms import masked_mse


def test_masked_mse_ignores_invalid_actions():
    prediction = np.array([[1.0, 100.0]], dtype=np.float32)
    target = np.array([[0.0, 0.0]], dtype=np.float32)
    mask = np.array([[True, False]])

    assert masked_mse(prediction, target, mask) == 1.0


def test_masked_mse_rejects_empty_mask():
    with pytest.raises(ValueError, match="empty action mask"):
        masked_mse(np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2), dtype=bool))


def test_training_uses_exact_update_budget_and_reduces_loss():
    data = SyntheticDataset.create(make_demo_manifest(), seed=4)
    result = train_stage(data, steps=12, seed=4, learning_rate=0.08)

    assert result.updates == 12
    assert result.samples == 48
    assert result.final_loss < result.initial_loss
    assert result.model.deltas.shape == (2, 25)
