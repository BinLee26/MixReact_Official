#!/usr/bin/env python3
"""Student policy with separate closed-loop history and next-frame GT inputs."""

import torch
import torch.nn as nn


class RunningMeanStdNormalizer(nn.Module):
    """rl-games style input normalization loaded from a PHC checkpoint."""

    def __init__(
        self,
        mean: torch.Tensor,
        var: torch.Tensor,
        epsilon: float = 1e-5,
        clip: float = 5.0,
    ):
        super().__init__()
        self.register_buffer("mean", mean.detach().float().clone())
        self.register_buffer("var", var.detach().float().clone())
        self.epsilon = float(epsilon)
        self.clip = float(clip)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        normalized = (obs - self.mean) / torch.sqrt(self.var + self.epsilon)
        return torch.clamp(normalized, -self.clip, self.clip)


class DualObsActionBlock(nn.Module):
    """Fuse an action query with two independent observation contexts."""

    def __init__(self, dim: int = 512, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.history_norm = nn.LayerNorm(dim)
        self.history_attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.next_norm = nn.LayerNorm(dim)
        self.next_attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
        )

    def forward(
        self,
        query: torch.Tensor,
        history_context: torch.Tensor,
        next_gt_context: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.self_norm(query)
        query = query + self.self_attn(
            hidden, hidden, hidden, need_weights=False
        )[0]

        hidden = self.history_norm(query)
        query = query + self.history_attn(
            hidden, history_context, history_context, need_weights=False
        )[0]

        hidden = self.next_norm(query)
        query = query + self.next_attn(
            hidden, next_gt_context, next_gt_context, need_weights=False
        )[0]

        return query + self.ff(self.ff_norm(query))


class HistoryAwareActionTransformer(nn.Module):
    """Predict one 69D action from 16-frame history and one next GT frame."""

    def __init__(
        self,
        action_dim: int = 69,
        obs_dim: int = 358,
        history_length: int = 16,
        next_obs_length: int = 1,
        dim: int = 512,
        layers: int = 4,
        heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        if next_obs_length != 1:
            raise ValueError("next_obs_length must be 1 for this student policy")

        self.action_dim = int(action_dim)
        self.obs_dim = int(obs_dim)
        self.history_length = int(history_length)
        self.next_obs_length = int(next_obs_length)
        self.dim = int(dim)
        self.layers = int(layers)
        self.heads = int(heads)
        self.dropout = float(dropout)

        # Keep the two observation sources separate through their projections.
        self.history_in = nn.Sequential(
            nn.Linear(self.obs_dim, self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim),
        )
        self.next_gt_in = nn.Sequential(
            nn.Linear(self.obs_dim, self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim),
        )
        self.history_position = nn.Parameter(
            torch.zeros(1, self.history_length, self.dim)
        )
        self.next_gt_position = nn.Parameter(
            torch.zeros(1, self.next_obs_length, self.dim)
        )
        self.action_query = nn.Parameter(torch.zeros(1, 1, self.dim))
        self.blocks = nn.ModuleList(
            [
                DualObsActionBlock(
                    dim=self.dim,
                    heads=self.heads,
                    dropout=self.dropout,
                )
                for _ in range(self.layers)
            ]
        )
        self.out = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.action_dim),
        )

    def forward(
        self,
        history_obs: torch.Tensor,
        next_gt_obs: torch.Tensor,
    ) -> torch.Tensor:
        expected_history = (self.history_length, self.obs_dim)
        expected_next = (self.next_obs_length, self.obs_dim)
        if tuple(history_obs.shape[1:]) != expected_history:
            raise ValueError(
                "history_obs must be [B, "
                f"{expected_history[0]}, {expected_history[1]}], "
                f"got {tuple(history_obs.shape)}"
            )
        if tuple(next_gt_obs.shape[1:]) != expected_next:
            raise ValueError(
                "next_gt_obs must be [B, "
                f"{expected_next[0]}, {expected_next[1]}], "
                f"got {tuple(next_gt_obs.shape)}"
            )
        if history_obs.shape[0] != next_gt_obs.shape[0]:
            raise ValueError(
                "history_obs and next_gt_obs must have the same batch size"
            )

        history_context = self.history_in(history_obs)
        history_context = (
            history_context
            + self.history_position[:, : history_context.shape[1]]
        )
        next_gt_context = self.next_gt_in(next_gt_obs)
        next_gt_context = (
            next_gt_context
            + self.next_gt_position[:, : next_gt_context.shape[1]]
        )

        query = self.action_query.expand(history_obs.shape[0], -1, -1)
        for block in self.blocks:
            query = block(query, history_context, next_gt_context)
        return self.out(query)

    def get_optim_groups(self, weight_decay: float):
        decay, no_decay = [], []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if (
                name.endswith("bias")
                or "norm" in name
                or "position" in name
                or "query" in name
            ):
                no_decay.append(parameter)
            else:
                decay.append(parameter)
        return [
            {"params": decay, "weight_decay": float(weight_decay)},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def model_args(self) -> dict:
        return {
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "history_length": self.history_length,
            "next_obs_length": self.next_obs_length,
            "dim": self.dim,
            "layers": self.layers,
            "heads": self.heads,
            "dropout": self.dropout,
        }


HAT = DualObsTransformerPolicy = HistoryAwareActionTransformer
