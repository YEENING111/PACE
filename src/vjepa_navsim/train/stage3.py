"""Stage 3: Align a fresh one-step latent proposal decoder on frozen visual features."""
import argparse
import math
import os
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from ..decoder import VitCrossDecoder
from .data import PositivePoolDataset
from .grid_mask import GridMask
from .losses import drift_loss
from .vae_train import FullTrajectoryVAE
from .vocab import BalancedVocabulary


def build_decoder_and_front(planner: str, front_weights: Path):
    if planner == "dino":
        from ..dino_model import Front
        front = Front()
        decoder = VitCrossDecoder(d=384, num_layers=6, prepool_layers=3, num_heads=8,
                                  d_ffn=1536, alpha_max=2.0, dropout=0.1, vit_dim=384)
    elif planner == "v2":
        from ..v2.model import FrontV2
        front = FrontV2()
        decoder = VitCrossDecoder(d=256, num_layers=4, prepool_layers=2, num_heads=8,
                                  d_ffn=1024, alpha_max=2.0, dropout=0.1, vit_dim=1024)
    elif planner == "v1":
        from ..model import Front
        front = Front()
        decoder = VitCrossDecoder(d=256, num_layers=4, prepool_layers=2, num_heads=8,
                                  d_ffn=1024, alpha_max=2.0, dropout=0.1, vit_dim=1024)
    else:
        raise ValueError(f"Unknown planner {planner!r}")

    sd = load_file(str(front_weights))
    if any(k.startswith("front.") for k in sd):
        sd = {k.removeprefix("front."): v for k, v in sd.items() if k.startswith("front.")}
    front.load_state_dict(sd, strict=True)
    front.eval().requires_grad_(False)
    return front, decoder


def decoder_optimizer(decoder: VitCrossDecoder, lr: float = 1e-4,
                      weight_decay: float = 1e-3) -> torch.optim.Optimizer:
    """Exclude guidance conditioning projections from weight decay."""
    decay, no_decay = [], []
    for name, param in decoder.named_parameters():
        if any(k in name for k in ("alpha_mlp", "adaLN", "alpha_mod")):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr)


@torch.no_grad()
def encode_masked_scene(front, planner: str, rgb: torch.Tensor, mask: GridMask) -> dict[str, torch.Tensor]:
    b = rgb.shape[0]
    v = front.vit_encoder
    use_cuda = rgb.is_cuda
    dtype = torch.bfloat16 if use_cuda else torch.float32
    if planner == "dino":
        x = rgb.float().div_(255.0).sub_(v._norm_mean.view(3)).div_(v._norm_std.view(3))
        x = x.permute(0, 1, 4, 2, 3).half().float().contiguous().view(b, 4, 12, 384, 672)
        x = mask(x)
        images = F.pad(x.reshape(b * 16, 3, 384, 672), (0, 0, 4, 4))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            fine, coarse = front.temporal_fusion(*v(images))
        return {
            "vit_prepool": (fine.reshape(b, 4, -1, 384) + front.cam_embed).flatten(1, 2).to(dtype),
            "vit_pooled": (coarse.reshape(b, 4, -1, 384) + front.cam_embed).flatten(1, 2).to(dtype),
        }

    x = rgb.float().div_(255.0).sub_(v._norm_mean.view(3)).div_(v._norm_std.view(3))
    x = x.view(b, 4, 4, 384, 672, 3).permute(0, 1, 2, 5, 3, 4).half().float().contiguous()
    x = mask(x.flatten(2, 3)).reshape(b * 4, 4, 3, 384, 672)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        raw, pooled = v(x)
    return {
        "vit_prepool": (raw.reshape(b, 4, -1, 1024) + front.cam_embed).flatten(1, 2).to(dtype),
        "vit_pooled": (pooled.reshape(b, 4, -1, 1024) + front.cam_embed).flatten(1, 2).to(dtype),
    }


def cosine_lr(step: int, steps_per_epoch: int, schedule_epochs: int,
              peak_lr: float = 1e-4, min_lr: float = 1e-6) -> float:
    if step < steps_per_epoch:
        return min_lr + (peak_lr - min_lr) * (step / max(1, steps_per_epoch))
    denom = max(1, (schedule_epochs - 1) * steps_per_epoch - 1)
    progress = min(1.0, (step - steps_per_epoch) / denom)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def export_inference_bundle(planner: str, front, decoder: VitCrossDecoder, output_dir: Path) -> Path:
    """Export weights in the exact safetensors layout consumed by the inference planners."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if planner == "v2":
        target = output_dir / "decoder_v2.safetensors"
        state = {k: v.detach().cpu().contiguous() for k, v in decoder.state_dict().items()}
    else:
        name = "pace_dino.safetensors" if planner == "dino" else "pace.safetensors"
        target = output_dir / name
        policy = torch.nn.ModuleDict({"front": front, "decoder": decoder})
        state = {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}
    save_file(state, str(target))
    return target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--planner", choices=("v1", "dino", "v2"), required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--positive-bank", type=Path, required=True, help="Consolidated positive pool NPZ")
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--front-weights", type=Path, required=True, help="Frozen Stage 2 front safetensors")
    p.add_argument("--vae-weights", type=Path, required=True, help="Frozen Stage 0 FullTrajectoryVAE safetensors")
    p.add_argument("--vocab-anchors", type=Path, required=True)
    p.add_argument("--vocab-labels", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    distributed = "LOCAL_RANK" in os.environ
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        dist.init_process_group("nccl")
        rank = dist.get_rank()
    else:
        rank = 0
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + rank)
    vocab = BalancedVocabulary.from_files(args.vocab_anchors, args.vocab_labels, sample_size=32)
    jpeg_q = 95 if args.planner == "v2" else 90
    dataset = PositivePoolDataset(args.metadata, args.images, vocab,
                                  pool_bank_npz=args.positive_bank, jpeg_quality=jpeg_q)
    sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=(sampler is None),
                        sampler=sampler, num_workers=args.workers, pin_memory=True)

    front, decoder = build_decoder_and_front(args.planner, args.front_weights)
    front.to(device)
    decoder.to(device)

    vae = FullTrajectoryVAE()
    vae.load_state_dict(load_file(str(args.vae_weights)), strict=True)
    vae.eval().requires_grad_(False).to(device)

    optimizer = decoder_optimizer(decoder, lr=args.lr, weight_decay=args.weight_decay)
    grid_mask = GridMask(prob=0.7).to(device).train()
    net = DDP(decoder, device_ids=[device.index]) if distributed else decoder

    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)

    steps_per_epoch = max(1, len(loader))
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        net.train()
        loss_sum, ade_sum, count = 0.0, 0.0, 0
        for batch in loader:
            lr_now = cosine_lr(global_step, steps_per_epoch, max(args.epochs, 30), peak_lr=args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr_now
            global_step += 1

            rgb = batch["rgb"].to(device, non_blocking=True)
            ego = batch["ego"].to(device, non_blocking=True)
            cond_xy = batch["cond"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            unc_xy = batch["unc"].to(device, non_blocking=True)
            b = len(rgb)

            scene = encode_masked_scene(front, args.planner, rgb, grid_mask)
            with torch.no_grad():
                cond_z = vae.encode_xy(cond_xy.reshape(-1, 8, 2)).reshape(b, -1, 8)
                unc_z = vae.encode_xy(unc_xy.reshape(-1, 8, 2)).reshape(b, -1, 8)

            alpha = torch.rand(b, device=device) * decoder.alpha_max
            noise = torch.randn(b * args.samples, decoder.d, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                z = net(noise, alpha, input_state=ego, **scene, expand=args.samples)
            z = z.float().reshape(b, args.samples, 8)
            loss, _ = drift_loss(z, cond_z, unc_z, alpha, valid)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                xy = vae.decode(z.detach().reshape(-1, 8)).reshape(b, args.samples, 8, 2)
                min_ade = (xy - cond_xy[:, :1]).norm(dim=-1).mean(dim=-1).amin(dim=-1).mean()
            loss_sum += float(loss.detach()) * b
            ade_sum += float(min_ade) * b
            count += b

        if rank == 0:
            save_file({k: v.detach().cpu().contiguous() for k, v in decoder.state_dict().items()},
                      str(args.output / f"decoder_ep{epoch:02d}.safetensors"))
            print(f"Stage 3 Epoch {epoch:02d}/{args.epochs:02d} | drift={loss_sum / max(1, count):.5f} "
                  f"| minADE={ade_sum / max(1, count):.4f}", flush=True)

    if rank == 0:
        saved = export_inference_bundle(args.planner, front, decoder, args.output)
        print("Exported inference weights:", saved, flush=True)

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
