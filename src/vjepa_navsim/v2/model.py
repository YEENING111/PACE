"""NAVSIM v2 proposal generation and eight-head submetric scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import MethodType

import torch
from safetensors.torch import load_file
from torch import nn

from .. import rope
from ..weights import FILES as WEIGHT_FILES, verify_file
from ..decoder import VitCrossDecoder
from ..layers import GatedCrossBlock
from ..model import Front
from ..scorer import WaypointEncoder
from ..vae import TrajectoryVAE


HEAD_NAMES = ("NC", "DAC", "DDC", "TLC", "EP", "TTC", "LK", "HC")
FILES = WEIGHT_FILES["v2"]
BLOCK_SIZE = 64
BLOCKS = 4
SEED_STRIDE = 1_000_003


def utility(logits: torch.Tensor) -> torch.Tensor:
    """Log predicted raw eight-component score. EC is applied separately."""
    p = logits.float().sigmoid()
    tiny = torch.finfo(p.dtype).tiny
    weighted = 5. * p[..., 4] + 5. * p[..., 5] + 2. * p[..., 6] + 2. * p[..., 7]
    return (p[..., :4].clamp_min(tiny).log().sum(-1)
            + (weighted / 14.).clamp_min(tiny).log())


class ScorerV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = WaypointEncoder(256, dropout=0.1, dt=0.5)
        self.blocks = nn.ModuleList(
            GatedCrossBlock(256, 8, 1024, dropout=0.1, vit_dim=1024) for _ in range(8)
        )
        self.final_norm = nn.LayerNorm(256)
        self.heads = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))
            for name in HEAD_NAMES
        })

    def forward(self, xy, ego, scene, use_checkpoint=False):
        from torch.utils.checkpoint import checkpoint
        seq = self.encoder(xy, ego)
        for i, block in enumerate(self.blocks):
            visual = scene["vit_prepool" if i < 4 else "vit_pooled"]
            if use_checkpoint and self.training:
                seq = checkpoint(block, seq, visual, use_reentrant=False)
            else:
                seq = block(seq, visual)
        features = self.final_norm(seq.mean(dim=2))
        return torch.cat([self.heads[name](features) for name in HEAD_NAMES], dim=-1).float()


class FrontV2(Front):
    """Share the video encoder, camera embeddings and RGB preprocessing with PACE."""

    def __init__(self):
        super().__init__()
        self.scorer = ScorerV2()


def _project_video(layer, x):
    """Reproduce the frozen BF16 patch projection for the 2 x 24 x 42 grid."""
    n = len(x)
    with torch.autocast("cuda", enabled=False):
        cols = (x.bfloat16().view(n, 3, 2, 2, 24, 16, 42, 16)
                .permute(0, 1, 3, 5, 7, 2, 4, 6).reshape(n, 1536, 2016))
        weight = layer.weight.view(1024, 1536).bfloat16()
        y = layer.bias.bfloat16().view(1, 1024, 1).expand(n, 1024, 2016).contiguous()
        y.baddbmm_(weight.expand(n, -1, -1), cols)
        return y.view(n, 1024, 2, 24, 42)


def _restore(model, root, filename, device):
    path = verify_file(root, filename)
    weights = load_file(str(path), device="cpu")
    if any(t.dtype != torch.float32 for t in weights.values()):
        raise ValueError(f"Expected FP32 weights in {filename}")
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False).to(device)


class Planner:
    """Load the bare front, proposal decoder and trajectory VAE state dictionaries."""

    def __init__(self, weights, device="cuda:0"):
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is required for video inference")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("Native CUDA BF16 support is required")
            torch.backends.cuda.matmul.allow_tf32 = True
        elif self.device.type != "cpu":
            raise ValueError("Use a CUDA device for inference or CPU for the structure check")
        root = Path(weights)
        self.front = _restore(FrontV2(), root, FILES[0], self.device)
        decoder = VitCrossDecoder(d=256, num_layers=4, prepool_layers=2, num_heads=8,
                                  d_ffn=1024, alpha_max=2.0, dropout=0.1, vit_dim=1024)
        self.decoder = _restore(decoder, root, FILES[1], self.device)
        self.vae = _restore(TrajectoryVAE(), root, FILES[2], self.device)
        if self.device.type == "cuda":
            vision = self.front.vit_encoder.image_encoder
            vision.out_layers_distillation = []
            rope.install(self.front)
            proj = vision.patch_embed.proj
            if proj.kernel_size != (2, 16, 16) or proj.stride != proj.kernel_size:
                raise ValueError("Unexpected video patch layout")
            proj.forward = MethodType(_project_video, proj)

    @torch.no_grad()
    def predict(self, rgb, ego, seed):
        """Return FP32 xy [B,256,8,2], logits [B,256,8] and utility [B,256].

        Frames are camera-major (front, left, right, back), oldest to newest.
        Both inputs must be tensors. The outputs stay on the inference device.
        """
        if self.device.type != "cuda":
            raise RuntimeError("Use check_cpu for a CPU-only structure check")
        b = len(rgb)
        if not b or rgb.shape != (b, 16, 384, 672, 3) or rgb.dtype != torch.uint8:
            raise ValueError("Expected uint8 RGB [B,16,384,672,3]")
        if ego.shape != (b, 20) or not torch.isfinite(ego).all():
            raise ValueError("Expected finite ego states [B,20]")
        with torch.cuda.device(self.device), torch.autocast("cuda", enabled=False):
            ego = ego.to(device=self.device, dtype=torch.float32)
            scene = self.front.encode(rgb.to(self.device, non_blocking=True))
            alpha = torch.ones(b, device=self.device, dtype=torch.float32)
            proposals, scores, values = [], [], []
            for block in range(BLOCKS):
                generator = torch.Generator(device=self.device).manual_seed(int(seed) + block * SEED_STRIDE)
                noise = torch.randn(b * BLOCK_SIZE, 256, generator=generator,
                                    dtype=torch.float32, device=self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    latent = self.decoder(noise, alpha, input_state=ego, **scene,
                                          expand=BLOCK_SIZE)
                xy = self.vae.decode(latent.float().reshape(-1, 8)).reshape(b, BLOCK_SIZE, 8, 2)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.front.scorer(xy, ego, scene)
                proposals.append(xy)
                scores.append(logits)
                values.append(utility(logits))
            output = {"xy": torch.cat(proposals, dim=1), "logits": torch.cat(scores, dim=1),
                      "utility": torch.cat(values, dim=1)}
            if not all(torch.isfinite(t).all() for t in output.values()):
                raise FloatingPointError("Non-finite proposal or prediction")
            return output


@torch.no_grad()
def check_cpu(weights) -> dict:
    """Strict CPU load and a small synthetic decoder, VAE and scorer pass."""
    model = Planner(weights, device="cpu")
    counts = {name: len(module.state_dict()) for name, module in
              zip(FILES, (model.front, model.decoder, model.vae))}
    if tuple(counts.values()) != (618, 170, 80):
        raise ValueError(f"Unexpected tensor counts {counts}")
    ego = torch.zeros(1, 20)
    scene = {"vit_prepool": torch.zeros(1, 8, 1024), "vit_pooled": torch.zeros(1, 2, 1024)}
    latent = model.decoder(torch.zeros(2, 256), torch.ones(1), input_state=ego, **scene, expand=2)
    xy = model.vae.decode(latent).reshape(1, 2, 8, 2)
    logits = model.front.scorer(xy, ego, scene)
    rank = utility(logits)
    if logits.shape != (1, 2, 8) or rank.shape != (1, 2):
        raise ValueError("Unexpected output shape")
    if not all(torch.isfinite(t).all() for t in (xy, logits, rank)):
        raise FloatingPointError("Non-finite CPU check output")
    torch.testing.assert_close(utility(torch.zeros_like(logits)), torch.full_like(rank, -5 * 0.6931471805599453))
    return {"tensors": counts, "heads": HEAD_NAMES, "cpu_check": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", "--check-cpu", type=Path, default=Path("weights"))
    torch.set_num_threads(2)
    print(json.dumps(check_cpu(parser.parse_args().weights), indent=2))


if __name__ == "__main__":
    main()
