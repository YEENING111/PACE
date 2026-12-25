"""Attention layers shared by the trajectory proposal and scoring networks."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SDPAttention(nn.Module):
    """Separate projections for each input to scaled dot-product attention."""

    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def _heads(self, x):
        return x.view(*x.shape[:2], self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, query, key, value):
        q = self._heads(self.q_proj(query))
        k = self._heads(self.k_proj(key))
        v = self._heads(self.v_proj(value))
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out_proj(out.transpose(1, 2).contiguous().view_as(query))


class SinusoidalPosEmb(nn.Module):
    """Embed scalar guidance values with sinusoidal features."""

    def __init__(self, dim, scale=1000.0):
        super().__init__()
        self.dim = dim
        self.scale = scale

    def forward(self, x):
        half = self.dim // 2
        step = math.log(10000) / (half - 1)
        freq = torch.exp(torch.arange(half, device=x.device) * -step)
        phase = (x * self.scale)[:, None] * freq[None, :]
        return torch.cat((phase.sin(), phase.cos()), dim=-1)


class GatedCrossBlock(nn.Module):
    """Within-candidate self-attention, gated visual cross-attention and FFN."""

    def __init__(self, d_model, num_heads, d_ffn, dropout, vit_dim, conditioned=False):
        super().__init__()
        self.self_attn = SDPAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.vit_mlp = nn.Sequential(
            nn.Linear(vit_dim, d_model), nn.GELU(),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model),
        )
        self.cross_attn = SDPAttention(d_model, num_heads, dropout)
        self.norm_q = nn.LayerNorm(d_model)
        self.gate = nn.Sequential(nn.Linear(d_model, d_model), nn.Sigmoid())
        self.alpha_mod = None
        if conditioned:
            self.alpha_mod = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model), nn.Dropout(dropout),
        )

    def forward(self, seq, visual, alpha_emb=None):
        batch, count, length, dim = seq.shape
        x = seq.reshape(batch * count, length, dim)
        x = x + self.self_attn(self.norm1(x), x, x)
        x = x.reshape(batch, count * length, dim)
        q = self.norm_q(x)
        kv = self.vit_mlp(visual)
        x = x + self.cross_attn(q, kv, kv) * self.gate(q)
        if self.alpha_mod is not None:
            shift, scale = self.alpha_mod(alpha_emb).chunk(2, dim=-1)
            h = self.norm2(x).view(batch, count, length, dim)
            h = h * (1 + scale.unsqueeze(2)) + shift.unsqueeze(2)
            h = h.reshape(batch, count * length, dim)
        else:
            h = self.norm2(x)
        x = x + self.ffn(h)
        return x.reshape(batch, count, length, dim)
