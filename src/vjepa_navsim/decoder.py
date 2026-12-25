"""One-step latent trajectory proposal generator."""

import torch
from torch import nn

from .layers import GatedCrossBlock, SinusoidalPosEmb


class VitCrossDecoder(nn.Module):
    """Four tokens per proposal encode noise, command, state and history."""

    def __init__(
        self, d=256, num_layers=4, prepool_layers=2, num_heads=8,
        d_ffn=1024, dropout=0.0, vit_dim=1024, alpha_max=2.0,
    ):
        super().__init__()
        self.d = d
        self.alpha_max = alpha_max
        self.prepool_layers = prepool_layers
        self.alpha_mlp = nn.Sequential(
            SinusoidalPosEmb(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)
        )
        self.cmd_proj = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.state_proj = nn.Sequential(
            nn.Linear(4, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d)
        )
        self.history_proj = nn.Sequential(
            nn.Linear(12, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d)
        )
        self.blocks = nn.ModuleList(
            GatedCrossBlock(d, num_heads, d_ffn, dropout, vit_dim, conditioned=True)
            for _ in range(num_layers)
        )
        self.final_ln = nn.LayerNorm(d)
        self.final_adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.com_head = nn.Linear(d, 8)

    def forward(self, noise, alpha, *, input_state, vit_prepool, vit_pooled, expand=None):
        """Map [B*K, D] noise and B scene features to [B*K, 8] latent codes."""
        batch = input_state.shape[0]
        count = expand if expand is not None else noise.shape[0] // batch
        total = batch * count
        ego = torch.stack(
            [
                self.cmd_proj(input_state[:, :4]),
                self.state_proj(input_state[:, 4:8]),
                self.history_proj(input_state[:, 8:20]),
            ],
            dim=1,
        )
        seq = torch.cat(
            [
                noise.view(batch, count, 1, self.d),
                ego.unsqueeze(1).expand(batch, count, 3, self.d),
            ],
            dim=2,
        )
        if alpha.shape[0] != total:
            alpha = alpha.repeat_interleave(count)
        emb = self.alpha_mlp(alpha / (self.alpha_max + 1e-6))
        for i, block in enumerate(self.blocks):
            visual = vit_prepool if i < self.prepool_layers else vit_pooled
            seq = block(seq, visual, emb.view(batch, count, self.d))
        proposal = seq[:, :, 0].reshape(total, self.d)
        scale, shift = self.final_adaLN_modulation(emb).chunk(2, dim=-1)
        return self.com_head(self.final_ln(proposal) * (1 + scale) + shift)
