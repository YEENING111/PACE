"""Shared V-JEPA 2.1 visual encoder, one-step latent generator and trajectory scorer."""
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from . import rope
from .weights import verify_file
from .decoder import VitCrossDecoder
from .policy import ALPHA, HEAD_NAMES, CANDIDATES, make_noise, select
from .scorer import TrajVitGatedScorer
from .vae import TrajectoryVAE
from .vjepa2.vision_transformer import vit_large


class VideoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_encoder = vit_large(
            patch_size=16, img_size=(384, 672), num_frames=4, tubelet_size=2,
            use_sdpa=True, use_SiLU=False, wide_SiLU=True, uniform_power=False,
            use_rope=True, img_temporal_dim_size=None, modality_embedding=False,
            interpolate_rope=True, use_activation_checkpointing=False,
        )
        self.avg_pool = nn.AvgPool2d(2, 2)
        self.register_buffer("_norm_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("_norm_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, clips):
        b = len(clips)
        raw = self.image_encoder(clips.permute(0, 2, 1, 3, 4).contiguous())
        x = raw.view(b, 2, 24, 42, 1024).permute(0, 1, 4, 2, 3).reshape(b * 2, 1024, 24, 42)
        pooled = self.avg_pool(x).flatten(-2, -1).reshape(b, -1, 1024)
        return raw, pooled


class Front(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.cam_embed = nn.Parameter(torch.zeros(4, 1, 1024))
        self.scorer = TrajVitGatedScorer(
            num_layers=8, prepool_layers=4, d_model=256, d_ffn=1024,
            num_heads=8, dropout=dropout,
        )
        self.vit_encoder = VideoEncoder()

    def encode(self, rgb):
        v = self.vit_encoder
        batches = []
        for chunk in rgb.split(8):
            b = len(chunk)
            x = chunk.float().div_(255).sub_(v._norm_mean.view(3)).div_(v._norm_std.view(3))
            x = x.view(b, 4, 4, 384, 672, 3).permute(0, 1, 2, 5, 3, 4).half().float().contiguous()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw, pooled = v(x.reshape(b * 4, 4, 3, 384, 672))

            def add_camera(t):
                return (t.reshape(b, 4, -1, 1024) + self.cam_embed).flatten(1, 2).bfloat16()

            batches.append((add_camera(raw), add_camera(pooled)))
        pre, post = batches[0] if len(batches) == 1 else tuple(torch.cat(vs) for vs in zip(*batches))
        return {"vit_prepool": pre, "vit_pooled": post}


def _restore(model, filename, root, device):
    path = verify_file(root, filename)
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.eval().requires_grad_(False).to(device)


class Planner:
    """Single-pass V-JEPA 2.1 planner for NAVSIM v1."""

    def __init__(self, weights, device="cuda:0"):
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Inference requires CUDA with BF16 support")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(self.device)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Native CUDA BF16 support is required")
        torch.backends.cuda.matmul.allow_tf32 = True
        root = Path(weights)
        decoder = VitCrossDecoder(d=256, num_layers=4, prepool_layers=2, num_heads=8,
                                  d_ffn=1024, alpha_max=2.0, vit_dim=1024)
        policy = nn.ModuleDict({"front": Front(), "decoder": decoder})
        _restore(policy, "pace.safetensors", root, self.device)
        self.front, self.decoder = policy["front"], policy["decoder"]
        self.vae = _restore(TrajectoryVAE(), "vae_decoder.safetensors", root, self.device)
        rope.install(self.front)

    @torch.no_grad()
    def predict(self, tokens, rgb, ego, *, noise=None):
        """Return selected XY waypoints, selected candidate indices and raw logits on CUDA."""
        with torch.cuda.device(self.device):
            return self._predict(tokens, rgb, ego, noise)

    def _predict(self, tokens, rgb, ego, noise):
        b = len(tokens)
        if not b or rgb.shape != (b, 16, 384, 672, 3) or rgb.dtype != torch.uint8:
            raise ValueError("Expected uint8 RGB with shape [B,16,384,672,3]")
        if ego.shape != (b, 20) or not torch.isfinite(ego).all():
            raise ValueError("Expected finite ego states [B,20]")
        draws = make_noise(tokens) if noise is None else noise
        if draws.shape != (b, CANDIDATES, 256) or draws.dtype != torch.float32:
            raise ValueError("Expected FP32 noise [B,768,256]")
        scene = self.front.encode(rgb.to(self.device, non_blocking=True))
        ego = ego.to(device=self.device, dtype=torch.float32, non_blocking=True)
        nt = draws.to(self.device, non_blocking=True).reshape(-1, 256)
        alpha = torch.full((b,), ALPHA, device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            latent = self.decoder(nt, alpha, input_state=ego, **scene, expand=CANDIDATES)
        xy = self.vae.decode(latent.float()).reshape(b, CANDIDATES, 8, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            heads = self.front.scorer(xy, ego, scene)
        logits = torch.stack([heads[h].float() for h in HEAD_NAMES], dim=-1)
        if not (torch.isfinite(xy).all() and torch.isfinite(logits).all()):
            raise FloatingPointError("Non-finite trajectory or score")
        index = select(logits)
        rows = torch.arange(b, device=self.device)
        return {"xy": xy[rows, index], "index": index, "logits": logits[rows, index]}
