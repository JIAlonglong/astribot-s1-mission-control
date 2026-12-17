import pytest
import torch

from openpi.models_pytorch.future_modality_adapter import FutureModalityAdapter


def test_equal_token_budget_and_gradients():
    adapter = FutureModalityAdapter(policy_width=64, token_count=32, hidden_dim=48)
    rgb = torch.randn(2, 4, 3, 96, 128, requires_grad=True)
    q4dit = torch.randn(2, 128, 4, 3, requires_grad=True)
    uv = torch.rand(2, 128, 2)
    rgb_tokens, rgb_mask = adapter(modality="rgb", future_rgb=rgb)
    q_tokens, q_mask = adapter(modality="q4dit", q4dit=q4dit, queries_uv=uv)
    assert rgb_tokens.shape == q_tokens.shape == (2, 32, 64)
    assert rgb_mask.shape == q_mask.shape == (2, 32)
    (rgb_tokens.square().mean() + q_tokens.square().mean()).backward()
    assert rgb.grad is not None and torch.isfinite(rgb.grad).all()
    assert q4dit.grad is not None and torch.isfinite(q4dit.grad).all()


def test_grouped_shuffle_is_explicit_and_time_shift_changes_order():
    value = torch.arange(3 * 4 * 2).reshape(3, 4, 2)
    permutation = torch.tensor([1, 0, 2])
    shuffled = FutureModalityAdapter.apply_ablation(value, "shuffle", permutation=permutation)
    assert torch.equal(shuffled[0], value[1])
    assert torch.equal(shuffled[2], value[2])
    shifted = FutureModalityAdapter.apply_ablation(value, "time_shift", time_dim=1)
    assert torch.equal(shifted[:, 0], value[:, -1])
    with pytest.raises(ValueError, match="explicit grouped permutation"):
        FutureModalityAdapter.apply_ablation(value, "shuffle")


def test_q4dit_mask_disables_invalid_samples():
    adapter = FutureModalityAdapter(policy_width=32, token_count=8, hidden_dim=24)
    q4dit = torch.randn(2, 4, 3, 3)
    valid = torch.ones(2, 4, 3, dtype=torch.bool)
    valid[1] = False
    _, mask = adapter(modality="q4dit", q4dit=q4dit, valid_mask=valid)
    assert mask[0].all()
    assert not mask[1].any()


def test_both_mode_keeps_equal_per_modality_budget():
    adapter = FutureModalityAdapter(policy_width=32, token_count=8, hidden_dim=24)
    rgb = torch.randn(2, 4, 3, 32, 32)
    q4dit = torch.randn(2, 16, 4, 3)
    tokens, mask = adapter(modality="both", future_rgb=rgb, q4dit=q4dit)
    assert tokens.shape == (2, 16, 32)
    assert mask.shape == (2, 16)
