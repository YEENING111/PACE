"""Factorized trajectory scoring with eight waypoints and three ego tokens."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .layers import GatedCrossBlock
from .policy import HEAD_NAMES


class WaypointEncoder(nn.Module):
    def __init__(self, d_model, dropout, dt=0.5):
        super().__init__()
        self.dt = dt
        self.pt_mlp = nn.Sequential(
            nn.Linear(3, d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.pos_embed = nn.Parameter(torch.zeros(8, d_model))
        self.cmd_proj = nn.Linear(4, d_model)
        self.state_proj = nn.Linear(4, d_model)
        self.history_proj = nn.Linear(12, d_model)

    def forward(self, trajs, ego_state):
        batch, count, length, _ = trajs.shape
        t = torch.arange(length, device=trajs.device, dtype=trajs.dtype) * self.dt
        t = t.view(1, 1, length, 1).expand(batch, count, length, 1)
        waypoints = self.pt_mlp(torch.cat([trajs, t], dim=-1)) + self.pos_embed
        ego = torch.stack(
            [
                self.cmd_proj(ego_state[:, :4]).unsqueeze(1).expand(batch, count, -1),
                self.state_proj(ego_state[:, 4:8]).unsqueeze(1).expand(batch, count, -1),
                self.history_proj(ego_state[:, 8:20]).unsqueeze(1).expand(batch, count, -1),
            ],
            dim=2,
        )
        return torch.cat([waypoints, ego], dim=2)


class TrajVitGatedScorer(nn.Module):
    """Predict submetric logits for every candidate trajectory in a scene."""

    def __init__(
        self, d_model=256, d_ffn=1024, num_heads=8, num_layers=8,
        dropout=0.0, vit_dim=1024, prepool_layers=4,
    ):
        super().__init__()
        self.prepool_layers = prepool_layers
        self.encoder = WaypointEncoder(d_model, dropout)
        self.blocks = nn.ModuleList(
            GatedCrossBlock(d_model, num_heads, d_ffn, dropout, vit_dim)
            for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(d_model, d_ffn // 4), nn.ReLU(), nn.Linear(d_ffn // 4, 1)
            )
            for name in HEAD_NAMES
        })

    def forward(self, trajectories, ego_state, scene, use_checkpoint=False):
        seq = self.encoder(trajectories, ego_state)
        for i, block in enumerate(self.blocks):
            visual = scene["vit_prepool" if i < self.prepool_layers else "vit_pooled"]
            if use_checkpoint and self.training:
                seq = checkpoint(block, seq, visual, use_reentrant=False)
            else:
                seq = block(seq, visual)
        features = self.final_norm(seq.mean(dim=2))
        return {name: head(features).squeeze(-1) for name, head in self.heads.items()}
