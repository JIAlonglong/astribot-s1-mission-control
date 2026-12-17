"""Equal-budget adapters for future RGB video and Q4DIT trajectories.

Both inputs are reduced to the same number of tokens and passed through the
same fusion block before entering the pi0.5 action expert.  This makes
inference-time shuffle, time-shift and drop ablations possible without changing
the policy backbone or token budget.
"""
from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F  # noqa: N812


FutureModality = Literal["rgb", "q4dit", "both"]
AblationMode = Literal["full", "shuffle", "time_shift", "drop"]


class FutureModalityAdapter(nn.Module):
    """Encode either future modality into `[B, token_count, policy_width]`."""

    def __init__(self, policy_width: int, token_count: int = 32, hidden_dim: int = 256) -> None:
        super().__init__()
        if token_count <= 0:
            raise ValueError("token_count must be positive")
        self.policy_width = policy_width
        self.token_count = token_count
        self.rgb_encoder = nn.Sequential(
            nn.Conv2d(3, 64, 5, 2, 2), nn.GELU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(),
            nn.Conv2d(128, hidden_dim, 3, 2, 1), nn.GELU(),
        )
        # q4dit feature = ΔXYZ + query UV + normalized future time.
        self.q4dit_encoder = nn.Sequential(
            nn.Linear(6, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
        )
        # Deliberately shared: modality-specific encoders get the same final
        # capacity and the action expert always sees the same token interface.
        self.shared_fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, policy_width),
            nn.GELU(),
            nn.LayerNorm(policy_width),
        )
        self.rgb_type = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.q4dit_type = nn.Parameter(torch.zeros(1, 1, hidden_dim))

    @staticmethod
    def apply_ablation(
        value: Tensor,
        mode: AblationMode,
        *,
        permutation: Tensor | None = None,
        time_dim: int = 1,
        time_shift: int = 1,
    ) -> Tensor:
        """Apply a deterministic corruption supplied by the evaluation harness.

        For same-task shuffle, the harness constructs ``permutation`` within
        task/phase groups. Keeping grouping outside this module prevents hidden
        task-label assumptions in the model.
        """
        if mode == "full":
            return value
        if mode == "drop":
            return torch.zeros_like(value)
        if mode == "shuffle":
            if permutation is None:
                raise ValueError("shuffle requires an explicit grouped permutation")
            if permutation.ndim != 1 or len(permutation) != len(value):
                raise ValueError("permutation must have shape [batch]")
            return value.index_select(0, permutation.to(value.device))
        if mode == "time_shift":
            if value.shape[time_dim] < 2:
                raise ValueError("time_shift requires at least two future steps")
            return torch.roll(value, shifts=time_shift, dims=time_dim)
        raise ValueError(f"unknown ablation mode: {mode}")

    def _pool_tokens(self, tokens: Tensor) -> Tensor:
        # Adaptive pooling gives both modalities exactly the configured token
        # count without padding one branch more than the other.
        return F.adaptive_avg_pool1d(tokens.transpose(1, 2), self.token_count).transpose(1, 2)

    def encode_rgb(self, future_rgb: Tensor) -> Tensor:
        if future_rgb.ndim != 5:
            raise ValueError(f"future_rgb must be [B,T,3,H,W] or [B,T,H,W,3], got {future_rgb.shape}")
        if future_rgb.shape[-1] == 3:
            future_rgb = future_rgb.permute(0, 1, 4, 2, 3)
        if future_rgb.shape[2] != 3:
            raise ValueError("future_rgb channel dimension must equal 3")
        batch, steps, channels, height, width = future_rgb.shape
        frames = future_rgb.reshape(batch * steps, channels, height, width).float()
        # Accept uint-like [0,255], float [0,1], or policy-style [-1,1].
        if frames.detach().amax() > 2:
            frames = frames / 127.5 - 1.0
        features = self.rgb_encoder(frames)
        features = features.flatten(2).transpose(1, 2)
        spatial_tokens, channels = features.shape[1:]
        features = features.reshape(batch, steps * spatial_tokens, channels)
        return self._pool_tokens(features) + self.rgb_type

    def encode_q4dit(self, q4dit: Tensor, queries_uv: Tensor | None = None) -> Tensor:
        if q4dit.ndim != 4 or q4dit.shape[-1] != 3:
            raise ValueError(f"q4dit must be [B,N,K,3], got {q4dit.shape}")
        batch, queries, times, _ = q4dit.shape
        if queries_uv is None:
            queries_uv = torch.zeros(batch, queries, 2, dtype=q4dit.dtype, device=q4dit.device)
        if queries_uv.shape != (batch, queries, 2):
            raise ValueError(f"queries_uv must be {(batch, queries, 2)}, got {queries_uv.shape}")
        uv = queries_uv[:, :, None].expand(-1, -1, times, -1)
        tau = torch.linspace(0, 1, times, dtype=q4dit.dtype, device=q4dit.device)
        tau = tau[None, None, :, None].expand(batch, queries, -1, -1)
        features = torch.cat((q4dit, uv, tau), dim=-1)
        features = self.q4dit_encoder(features.float()).reshape(batch, queries * times, -1)
        return self._pool_tokens(features) + self.q4dit_type

    def forward(
        self,
        *,
        modality: FutureModality,
        future_rgb: Tensor | None = None,
        q4dit: Tensor | None = None,
        queries_uv: Tensor | None = None,
        valid_mask: Tensor | None = None,
        sample_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if modality == "rgb":
            if future_rgb is None or q4dit is not None:
                raise ValueError("RGB mode requires only future_rgb")
            tokens = self.encode_rgb(future_rgb)
            sample_valid = torch.ones(len(tokens), dtype=torch.bool, device=tokens.device)
        elif modality == "q4dit":
            if q4dit is None or future_rgb is not None:
                raise ValueError("Q4DIT mode requires only q4dit")
            tokens = self.encode_q4dit(q4dit, queries_uv)
            if valid_mask is None:
                sample_valid = torch.ones(len(tokens), dtype=torch.bool, device=tokens.device)
            else:
                if valid_mask.shape != q4dit.shape[:-1]:
                    raise ValueError(f"valid_mask must be {q4dit.shape[:-1]}, got {valid_mask.shape}")
                sample_valid = valid_mask.reshape(len(tokens), -1).any(dim=1)
        elif modality == "both":
            if future_rgb is None or q4dit is None:
                raise ValueError("both mode requires future_rgb and q4dit")
            rgb_tokens = self.encode_rgb(future_rgb)
            q_tokens = self.encode_q4dit(q4dit, queries_uv)
            tokens = torch.cat((rgb_tokens, q_tokens), dim=1)
            if valid_mask is None:
                q_valid = torch.ones(len(tokens), dtype=torch.bool, device=tokens.device)
            else:
                if valid_mask.shape != q4dit.shape[:-1]:
                    raise ValueError(f"valid_mask must be {q4dit.shape[:-1]}, got {valid_mask.shape}")
                q_valid = valid_mask.reshape(len(tokens), -1).any(dim=1)
            rgb_valid = torch.ones_like(q_valid)
            sample_valid = torch.stack((rgb_valid, q_valid), dim=1)
            sample_valid = sample_valid[:, :, None].expand(-1, -1, self.token_count).reshape(len(tokens), -1)
        else:
            raise ValueError(f"unknown modality: {modality}")
        tokens = self.shared_fusion(tokens)
        if modality != "both":
            mask = sample_valid[:, None].expand(-1, self.token_count)
        else:
            mask = sample_valid
        if sample_mask is not None:
            if sample_mask.shape != (len(tokens),):
                raise ValueError(f"sample_mask must be {(len(tokens),)}, got {sample_mask.shape}")
            mask = mask & sample_mask.bool()[:, None]
        return tokens, mask
