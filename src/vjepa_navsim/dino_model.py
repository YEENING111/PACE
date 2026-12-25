"""Four-frame DINOv2 planner with temporal fusion and camera-ray scoring."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .decoder import VitCrossDecoder
from .dino_policy import ALPHA, CANDIDATES, WIDTH, make_noise, select
from .dino_rays import RAY_DIM, ray_tables
from .layers import SDPAttention
from .model import _restore
from .policy import HEAD_NAMES
from .scorer import TrajVitGatedScorer
from .vae import TrajectoryVAE


class _AdaptedQKV(nn.Module):
    """Low-rank query and value adapters on attention QKV projections."""

    def __init__(self, qkv):
        super().__init__()
        self.qkv = qkv
        self.a_q = nn.Linear(384, 64, bias=False)
        self.b_q = nn.Linear(64, 384, bias=False)
        self.a_v = nn.Linear(384, 64, bias=False)
        self.b_v = nn.Linear(64, 384, bias=False)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return torch.cat((q + self.b_q(self.a_q(x)), k, v + self.b_v(self.a_v(x))), dim=-1)


class _ImageAttention(nn.Module):
    """ViT attention block with FP32 scaled dot-product attention."""

    def __init__(self, attention, adapted):
        super().__init__()
        self.num_heads = attention.num_heads
        self.head_dim = attention.head_dim
        self.qkv = _AdaptedQKV(attention.qkv) if adapted else attention.qkv
        self.q_norm = attention.q_norm
        self.k_norm = attention.k_norm
        self.norm = attention.norm
        self.proj = attention.proj
        self.proj_drop = attention.proj_drop

    def forward(self, x, attn_mask=None, is_causal=False):
        b, n, dim = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        with torch.autocast("cuda", enabled=False):
            attn = F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), attn_mask=attn_mask, is_causal=is_causal
            )
        context = attn.to(x.dtype).transpose(1, 2).reshape(b, n, dim)
        return self.proj_drop(self.proj(self.norm(context)))


class _ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        import timm

        self.image_encoder = timm.create_model(
            "vit_small_patch14_reg4_dinov2", pretrained=False, img_size=(392, 672),
            num_classes=0, dynamic_img_size=False,
        )
        for i, block in enumerate(self.image_encoder.blocks):
            block.attn = _ImageAttention(block.attn, adapted=i < 8)
        self.avg_pool = nn.AdaptiveAvgPool2d((14, 24))
        self.register_buffer("_norm_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("_norm_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images):
        fine = self.image_encoder.forward_features(images)[:, 5:]
        grid = fine.view(len(images), 28, 48, 384).permute(0, 3, 1, 2)
        pooled = self.avg_pool(grid).flatten(2).transpose(1, 2)
        return fine.reshape(-1, 4, 1344, 384), pooled.reshape(-1, 4, 336, 384)


class _TemporalFusion(nn.Module):
    """Current-minus-history residuals at both scales and coarse temporal attention."""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.fine_diff_weight = nn.Parameter(torch.zeros(384, 3 * 384))
        self.coarse_diff_weight = nn.Parameter(torch.zeros(384, 3 * 384))
        self.norm_q = nn.LayerNorm(384)
        self.norm_kv = nn.LayerNorm(384)
        self.pos_2d = nn.Parameter(torch.zeros(1, 336, 384))
        self.time_embed_k = nn.Parameter(torch.zeros(1, 4, 1, 384))
        self.time_embed_v = nn.Parameter(torch.zeros(1, 4, 1, 384))
        self.cross_attn = SDPAttention(384, num_heads=6, dropout=dropout)
        self.attn_gate = nn.Parameter(torch.zeros(384))

    @staticmethod
    def _residual(frames, weight):
        cur = frames[:, 3]
        diff = torch.cat([cur - frames[:, t] for t in (2, 1, 0)], dim=-1)
        return cur + F.linear(diff, weight).to(cur.dtype)

    def forward(self, fine, coarse):
        current = coarse[:, 3]
        q = self.norm_q(current) + self.pos_2d.to(current.dtype)
        kv = self.norm_kv(coarse)
        key = kv + self.time_embed_k.to(kv.dtype) + self.pos_2d.unsqueeze(1).to(kv.dtype)
        value = kv + self.time_embed_v.to(kv.dtype)
        with torch.autocast("cuda", enabled=False):
            context = self.cross_attn(q.float(), key.flatten(1, 2).float(), value.flatten(1, 2).float())
        context = context.to(current.dtype)
        raw = self._residual(fine, self.fine_diff_weight)
        pooled = self._residual(coarse, self.coarse_diff_weight) + context * self.attn_gate.to(context.dtype)
        return raw, pooled


class _RayScorer(TrajVitGatedScorer):
    def __init__(self, dropout=0.0):
        super().__init__(d_model=384, d_ffn=1536, num_heads=8, num_layers=8,
                         dropout=dropout, vit_dim=384, prepool_layers=4)
        for block in self.blocks:
            block.ray_weight = nn.Parameter(torch.zeros(384, RAY_DIM))

    @staticmethod
    def _block_forward(block, seq, visual, ray):
        b, n, length, dim = seq.shape
        x = seq.reshape(b * n, length, dim)
        x = x + block.self_attn(block.norm1(x), x, x)
        x = x.reshape(b, n * length, dim)
        q = block.norm_q(x)
        value = block.vit_mlp(visual)
        key = value + F.linear(ray, block.ray_weight).to(value.dtype)
        x = x + block.cross_attn(q, key, value) * block.gate(q)
        return (x + block.ffn(block.norm2(x))).reshape(b, n, length, dim)

    def forward(self, xy, ego, scene, rays, use_checkpoint=False):
        seq = self.encoder(xy, ego)
        for i, block in enumerate(self.blocks):
            fine = i < self.prepool_layers
            visual = scene["vit_prepool" if fine else "vit_pooled"]
            ray = rays[0 if fine else 1]
            if use_checkpoint and self.training:
                seq = checkpoint(self._block_forward, block, seq, visual, ray, use_reentrant=False)
            else:
                seq = self._block_forward(block, seq, visual, ray)
        features = self.final_norm(seq.mean(dim=2))
        return torch.stack([self.heads[name](features).squeeze(-1).float() for name in HEAD_NAMES], dim=-1)


class Front(nn.Module):
    """Shared DINOv2 encoder with temporal fusion and ray-augmented trajectory scorer."""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.cam_embed = nn.Parameter(torch.zeros(4, 1, 384))
        self.scorer = _RayScorer(dropout=dropout)
        self.temporal_fusion = _TemporalFusion(dropout=dropout)
        self.vit_encoder = _ImageEncoder()

    def _encode(self, rgb):
        b = len(rgb)
        v = self.vit_encoder
        x = rgb.float().div_(255).sub_(v._norm_mean.view(3)).div_(v._norm_std.view(3))
        x = x.permute(0, 1, 4, 2, 3).half().float().contiguous()
        images = F.pad(x.reshape(b * 16, 3, 384, 672), (0, 0, 4, 4))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.temporal_fusion(*v(images))

        def add_camera(tensor):
            return (tensor.reshape(b, 4, -1, 384) + self.cam_embed).flatten(1, 2).bfloat16()

        return tuple(add_camera(t) for t in outputs)

    def encode(self, rgb):
        chunks = [self._encode(part) for part in rgb.split(4)]
        pre, post = chunks[0] if len(chunks) == 1 else tuple(torch.cat(ts) for ts in zip(*chunks))
        return {"vit_prepool": pre, "vit_pooled": post}


def build_model():
    """Create the DINOv2 policy structure."""
    decoder = VitCrossDecoder(
        d=384, num_layers=6, prepool_layers=3, num_heads=8, d_ffn=1536, alpha_max=2.0, vit_dim=384
    )
    return nn.ModuleDict({"front": Front(), "decoder": decoder})


class Planner:
    """Single-pass DINOv2 planner for NAVSIM v1."""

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
        policy = _restore(build_model(), "pace_dino.safetensors", root, self.device)
        self.front, self.decoder = policy["front"], policy["decoder"]
        self.vae = _restore(TrajectoryVAE(), "vae_decoder.safetensors", root, self.device)

    @torch.no_grad()
    def candidates(self, tokens, rgb, ego, calibration, *, noise=None):
        """Return all trajectory coordinates [B,K,8,2] and raw score logits [B,K,5]."""
        with torch.cuda.device(self.device):
            return self._candidates(tokens, rgb, ego, calibration, noise)

    def _candidates(self, tokens, rgb, ego, calibration, noise):
        b = len(tokens)
        if not b or rgb.shape != (b, 16, 384, 672, 3) or rgb.dtype != torch.uint8:
            raise ValueError("Expected uint8 RGB with shape [B,16,384,672,3]")
        if ego.shape != (b, 20) or not torch.isfinite(ego).all():
            raise ValueError("Expected finite ego states [B,20]")
        if len(calibration) != b:
            raise ValueError("Each scene requires its own calibration")
        draws = make_noise(tokens) if noise is None else noise
        if draws.shape != (b, CANDIDATES, WIDTH) or draws.dtype != torch.float32:
            raise ValueError(f"Expected FP32 noise [B,{CANDIDATES},{WIDTH}]")
        rays = tuple(t.to(device=self.device, dtype=torch.bfloat16) for t in ray_tables(calibration))
        scene = self.front.encode(rgb.to(self.device, non_blocking=True))
        ego = ego.to(device=self.device, dtype=torch.float32, non_blocking=True)
        alpha = torch.full((b,), ALPHA, device=self.device)
        nt = draws.to(self.device, non_blocking=True).reshape(-1, WIDTH)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            latent = self.decoder(nt, alpha, input_state=ego, **scene, expand=CANDIDATES)
        xy = self.vae.decode(latent.float()).reshape(b, CANDIDATES, 8, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.front.scorer(xy.float(), ego, scene, rays)
        if not (torch.isfinite(xy).all() and torch.isfinite(logits).all()):
            raise FloatingPointError("Non-finite trajectory or score")
        return xy, logits

    @torch.no_grad()
    def predict(self, tokens, rgb, ego, calibration, *, noise=None):
        """Return selected XY waypoints, selected candidate indices and raw logits on CUDA."""
        with torch.cuda.device(self.device):
            xy, logits = self._candidates(tokens, rgb, ego, calibration, noise)
            index = select(logits)
            rows = torch.arange(len(tokens), device=self.device)
            return {"xy": xy[rows, index], "index": index, "logits": logits[rows, index]}
