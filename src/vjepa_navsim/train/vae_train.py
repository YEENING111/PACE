"""Displacement Trajectory VAE with smoothness regularization (Stage 0)."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..vae import MixerBlock, SeqSelfAttention, TrajectoryVAE
from .geometry import from_displacement, smooth3, to_displacement


class FullTrajectoryVAE(TrajectoryVAE):
    """Full displacement VAE extending the inference decoder with an encoder and regularizers."""

    def __init__(self, seq_len=8, coord_dim=2, latent_dim=8, base_dim=128,
                 num_blocks=4, num_heads=4, num_classes=13, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.coord_dim = coord_dim
        self.latent_dim = latent_dim

        self.enc_step_embed = nn.Sequential(
            nn.Linear(coord_dim, base_dim), nn.LayerNorm(base_dim), nn.GELU()
        )
        self.enc_pos_emb = nn.Parameter(torch.randn(1, seq_len, base_dim) * 0.02)
        self.enc_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.enc_blocks.append(SeqSelfAttention(base_dim, num_heads=num_heads, dropout=dropout))
            self.enc_blocks.append(MixerBlock(seq_len, base_dim, dropout=dropout))
        self.enc_compress = nn.Sequential(nn.LayerNorm(base_dim), nn.Linear(base_dim, 1))
        self.fc_mu = nn.Identity()
        self.fc_logvar = nn.Sequential(
            nn.Linear(seq_len, seq_len), nn.LayerNorm(seq_len), nn.GELU(),
            nn.Linear(seq_len, seq_len),
        )

        self.dec_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.dec_blocks.append(MixerBlock(seq_len, base_dim, dropout=dropout))
            self.dec_blocks.append(SeqSelfAttention(base_dim, num_heads=num_heads, dropout=dropout))

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.GELU(), nn.Linear(32, num_classes)
        )
        self.zig_head = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.GELU(), nn.Linear(32, 2)
        )
        self.register_buffer("zig_pos_weight", torch.tensor(1.0))

    def encode_disp(self, disp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc_step_embed(disp) + self.enc_pos_emb[:, :disp.shape[1], :]
        for block in self.enc_blocks:
            h = block(h)
        h = self.enc_compress(h).squeeze(-1)
        return self.fc_mu(h), self.fc_logvar(h)

    def encode_xy(self, xy: torch.Tensor) -> torch.Tensor:
        """Return deterministic posterior means [N, 8] for ego-frame waypoints."""
        mu, _ = self.encode_disp(to_displacement(xy))
        return mu

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            return mu + torch.randn_like(logvar) * torch.exp(0.5 * logvar)
        return mu

    def decode_disp(self, z: torch.Tensor) -> torch.Tensor:
        x = self.dec_expand(z.unsqueeze(-1))
        for block in self.dec_blocks:
            x = block(x)
        return self.dec_step_proj(x)

    def compute_loss(
        self, xy: torch.Tensor, zigzag: torch.Tensor, *,
        step: int = 20000, warmup_steps: int = 20000, beta: float = 1e-3,
        zig_weight: float = 1.0, margin_weight: float = 1.0, margin_ratio: float = 0.15,
        maneuver_labels: torch.Tensor | None = None, class_weight: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        disp = to_displacement(xy)
        mu, logvar = self.encode_disp(disp)
        z = self.reparameterize(mu, logvar)
        recon_disp = self.decode_disp(z)
        recon_xy = from_displacement(recon_disp)

        recon_acc = recon_disp[:, 1:] - recon_disp[:, :-1]
        true_acc = disp[:, 1:] - disp[:, :-1]
        recon_loss = (
            2.0 * F.l1_loss(recon_xy, xy)
            + 1.0 * F.l1_loss(recon_disp, disp)
            + 0.5 * F.l1_loss(recon_acc, true_acc)
            + 1.0 * F.l1_loss(recon_xy[:, -1], xy[:, -1])
        )

        kl_scale = beta * min(1.0, step / max(1, warmup_steps))
        kl_loss = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()

        zig_logits = self.zig_head(mu)
        zig_ce = F.cross_entropy(zig_logits, zigzag.long())
        if zigzag.float().mean() < 0.5:
            zig_ce = zig_ce * self.zig_pos_weight.to(mu.dtype)

        if zigzag.any():
            mu_smooth = self.encode_xy(smooth3(xy[zigzag]))
            sep = (mu[zigzag] - mu_smooth).norm(dim=-1)
            cloud_scale = (mu.detach().std(dim=0).norm() * math.sqrt(2.0)).clamp(min=1e-3)
            margin_loss = (margin_ratio * cloud_scale - sep).clamp(min=0.0).mean()
        else:
            margin_loss = mu.new_zeros(())

        total = recon_loss + kl_scale * kl_loss + zig_weight * zig_ce + margin_weight * margin_loss
        metrics = {
            "loss": total.detach(),
            "recon": recon_loss.detach(),
            "kl": kl_loss.detach(),
            "zig_ce": zig_ce.detach(),
            "margin": margin_loss.detach(),
            "ade": (recon_xy - xy).norm(dim=-1).mean().detach(),
            "fde": (recon_xy[:, -1] - xy[:, -1]).norm(dim=-1).mean().detach(),
        }
        if maneuver_labels is not None:
            cls_loss = F.cross_entropy(self.classifier(z), maneuver_labels.long())
            total = total + class_weight * cls_loss
            metrics["cls"] = cls_loss.detach()
            metrics["loss"] = total.detach()
        return total, metrics

    def decoder_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract the standalone decoder weights used at inference."""
        return {k: v.detach().contiguous() for k, v in self.state_dict().items()
                if k.startswith("dec_")}
