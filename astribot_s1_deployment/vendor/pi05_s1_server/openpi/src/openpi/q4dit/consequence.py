"""Frozen FlowWAM consequence losses for differentiable pi0.5 actions.

The policy is trained in OpenPI's quantile-normalized, padded action space.
The frozen RGB and Q4DIT heads were trained with z-scored 16x14 numerical
actions.  This module performs the differentiable conversion between them and
compares the consequence of a predicted action with that of the demonstration
action.  Future RGB is never an input to the Q4DIT branch.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F


class ActionSpaceBridge(nn.Module):
    """Map pi0.5-normalized actions into a frozen FlowWAM head's action space."""

    def __init__(
        self,
        pi_q01,
        pi_q99,
        world_mean,
        world_std,
        *,
        action_steps: int = 16,
        action_dim: int = 14,
    ) -> None:
        super().__init__()
        self.action_steps = action_steps
        self.action_dim = action_dim
        for name, value in {
            "pi_q01": pi_q01,
            "pi_q99": pi_q99,
            "world_mean": world_mean,
            "world_std": world_std,
        }.items():
            tensor = torch.as_tensor(value, dtype=torch.float32)[:action_dim]
            if tensor.shape != (action_dim,):
                raise ValueError(f"{name} must contain at least {action_dim} values, got {tuple(tensor.shape)}")
            self.register_buffer(name, tensor)

    def forward(self, pi_normalized_action: torch.Tensor) -> torch.Tensor:
        if pi_normalized_action.ndim != 3:
            raise ValueError(f"expected action [B,T,D], got {tuple(pi_normalized_action.shape)}")
        if pi_normalized_action.shape[1] < self.action_steps or pi_normalized_action.shape[2] < self.action_dim:
            raise ValueError(
                f"action must provide at least {self.action_steps} steps and {self.action_dim} dimensions, "
                f"got {tuple(pi_normalized_action.shape)}"
            )
        action = pi_normalized_action[:, : self.action_steps, : self.action_dim].float()
        raw_action = (action + 1.0) * 0.5 * (self.pi_q99 - self.pi_q01 + 1e-6) + self.pi_q01
        return (raw_action - self.world_mean) / self.world_std.clamp_min(1e-6)


class FrozenConsequenceLoss(nn.Module):
    """Compare frozen-world-model outcomes under predicted and expert actions."""

    def __init__(
        self,
        kind: Literal["q4dit", "rgb"],
        world_model: nn.Module,
        action_bridge: ActionSpaceBridge,
        *,
        q4dit_beta: float = 0.01,
        rgb_epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if kind not in ("q4dit", "rgb"):
            raise ValueError(f"unknown consequence kind: {kind}")
        self.kind = kind
        self.world_model = world_model.eval().requires_grad_(False)
        self.action_bridge = action_bridge
        self.q4dit_beta = q4dit_beta
        self.rgb_epsilon = rgb_epsilon

    def train(self, mode: bool = True):
        super().train(mode)
        # The teacher consequence model remains deterministic and frozen even
        # while the containing policy trainer is in train mode.
        self.world_model.eval()
        return self

    def forward(
        self,
        scene_tokens: torch.Tensor,
        predicted_pi_action: torch.Tensor,
        expert_pi_action: torch.Tensor,
        *,
        query_time: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        confidence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        predicted_action = self.action_bridge(predicted_pi_action)
        expert_action = self.action_bridge(expert_pi_action.detach())

        if self.kind == "q4dit":
            if query_time is None or valid_mask is None or confidence is None:
                raise ValueError("Q4DIT consequence loss requires query_time, valid_mask, and confidence")
            predicted_outcome = self.world_model(scene_tokens, predicted_action, query_time)
            with torch.no_grad():
                expert_outcome = self.world_model(scene_tokens, expert_action, query_time)
            raw = F.smooth_l1_loss(
                predicted_outcome.float(), expert_outcome.float(), beta=self.q4dit_beta, reduction="none"
            ).mean(dim=-1)
            valid = valid_mask.bool()
            valid_confidence = confidence.float()[valid]
            confidence_scale = valid_confidence.mean().clamp_min(1e-6)
            weights = valid.float() * (confidence.float() / confidence_scale).clamp(0.5, 2.0)
            return (raw * weights).sum() / weights.sum().clamp_min(1.0)

        predicted_outcome = self.world_model(scene_tokens, predicted_action)
        with torch.no_grad():
            expert_outcome = self.world_model(scene_tokens, expert_action)
        return torch.sqrt((predicted_outcome.float() - expert_outcome.float()).square() + self.rgb_epsilon).mean()
