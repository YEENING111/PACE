"""Decode eight latent values into XY waypoints in the ego frame."""

import torch
from torch import nn


class MixerBlock(nn.Module):
    """Mix across steps, then across feature channels."""

    def __init__(self, seq_len, channels, dropout=0.0):
        super().__init__()
        self.token_norm = nn.LayerNorm(channels)
        self.token_mix = nn.Sequential(
            nn.Linear(seq_len, seq_len * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(seq_len * 4, seq_len), nn.Dropout(dropout),
        )
        self.channel_norm = nn.LayerNorm(channels)
        self.channel_mix = nn.Sequential(
            nn.Linear(channels, channels * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(channels * 4, channels), nn.Dropout(dropout),
        )

    def forward(self, x):
        steps = self.token_norm(x).transpose(1, 2)
        x = x + self.token_mix(steps).transpose(1, 2)
        return x + self.channel_mix(self.channel_norm(x))


class SeqSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm(x)
        h, _ = self.attn(h, h, h)
        return x + self.drop(h)


class TrajectoryVAE(nn.Module):
    """Decoder half of the displacement VAE used by the proposal network."""

    def __init__(self):
        super().__init__()
        self.dec_expand = nn.Sequential(nn.Linear(1, 128), nn.LayerNorm(128), nn.GELU())
        self.dec_blocks = nn.ModuleList()
        for _ in range(4):
            self.dec_blocks.append(MixerBlock(8, 128))
            self.dec_blocks.append(SeqSelfAttention(128, num_heads=4))
        self.dec_step_proj = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 2))

    def decode(self, z):
        """Convert [N, 8] latents into [N, 8, 2] positions relative to the ego origin."""
        x = self.dec_expand(z.unsqueeze(-1))
        for block in self.dec_blocks:
            x = block(x)
        displacements = self.dec_step_proj(x)
        return torch.cumsum(displacements, dim=1)

    def forward(self, z):
        return self.decode(z)
