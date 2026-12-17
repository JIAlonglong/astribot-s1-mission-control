import torch
from torch import nn

from openpi.q4dit.consequence import ActionSpaceBridge, FrozenConsequenceLoss


class _RGBWorld(nn.Module):
    def forward(self, scene, action):
        return action.mean(dim=1) + scene[:, :1, : action.shape[-1]].squeeze(1)


class _Q4DITWorld(nn.Module):
    def forward(self, scene, action, query):
        value = action.mean(dim=(1, 2))[:, None, None, None]
        return value.expand(query.shape[0], query.shape[1], query.shape[2], 3)


def _bridge():
    return ActionSpaceBridge(
        pi_q01=[-2.0] * 14,
        pi_q99=[2.0] * 14,
        world_mean=[1.0] * 14,
        world_std=[2.0] * 14,
    )


def test_action_bridge_is_differentiable_and_uses_16x14_slice():
    action = torch.zeros(2, 50, 32, requires_grad=True)
    mapped = _bridge()(action)
    assert mapped.shape == (2, 16, 14)
    assert torch.allclose(mapped, torch.full_like(mapped, -0.5))
    mapped.sum().backward()
    assert action.grad[:, :16, :14].abs().sum() > 0
    assert action.grad[:, 16:, :].abs().sum() == 0
    assert action.grad[:, :, 14:].abs().sum() == 0


def test_rgb_consequence_only_updates_predicted_action():
    loss_fn = FrozenConsequenceLoss("rgb", _RGBWorld(), _bridge())
    scene = torch.zeros(2, 1, 14)
    predicted = torch.zeros(2, 50, 32, requires_grad=True)
    expert = torch.ones(2, 50, 32, requires_grad=True)
    loss_fn(scene, predicted, expert).backward()
    assert predicted.grad is not None and predicted.grad.abs().sum() > 0
    assert expert.grad is None
    assert all(not parameter.requires_grad for parameter in loss_fn.world_model.parameters())


def test_q4dit_mask_excludes_invalid_queries():
    loss_fn = FrozenConsequenceLoss("q4dit", _Q4DITWorld(), _bridge())
    predicted = torch.zeros(1, 50, 32, requires_grad=True)
    expert = torch.ones(1, 50, 32)
    query = torch.zeros(1, 2, 4, 3)
    valid = torch.tensor([[[True, False, False, False], [False, False, False, False]]])
    confidence = torch.ones(1, 2, 4)
    loss = loss_fn(torch.zeros(1, 1, 1), predicted, expert, query_time=query, valid_mask=valid, confidence=confidence)
    assert torch.isfinite(loss)
    loss.backward()
    assert predicted.grad is not None and predicted.grad.abs().sum() > 0
