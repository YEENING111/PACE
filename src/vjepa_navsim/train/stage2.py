"""Stage 2: Jointly train the shared visual encoder and factorized trajectory scorer."""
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

from ..dino_rays import ray_tables
from .data import ScorerRolloutDataset
from .grid_mask import GridMask
from .losses import scorer_loss


def build_front_and_groups(planner: str, init_weights: Path | None, lr_vit: float, lr_scorer: float):
    if planner == "v1":
        from ..model import Front
        front = Front(dropout=0.1)
        if init_weights is not None:
            sd = load_file(str(init_weights)) if init_weights.suffix == ".safetensors" else torch.load(
                init_weights, map_location="cpu", weights_only=True
            )
            if "target_encoder" in sd or "ema_encoder" in sd:
                raw = sd.get("target_encoder") or sd["ema_encoder"]
                raw = {k.removeprefix("module.backbone."): v for k, v in raw.items()
                       if not k.startswith(("module.backbone.patch_embed_img.", "module.backbone.img_mod_embed"))}
                front.vit_encoder.image_encoder.load_state_dict(raw, strict=False)
            else:
                front.load_state_dict(sd, strict=False)
        enc = front.vit_encoder.image_encoder
        enc.requires_grad_(False)
        enc.blocks[16:].requires_grad_(True)
        enc.norms_block[-1].requires_grad_(True)
        groups = [
            {"params": list(enc.blocks[16:20].parameters()), "lr": lr_vit * 0.5},
            {"params": list(enc.blocks[20:].parameters()) + list(enc.norms_block[-1].parameters()), "lr": lr_vit},
            {"params": list(front.scorer.parameters()) + [front.cam_embed], "lr": lr_scorer},
        ]
        return front, groups, "v1"

    if planner == "dino":
        from ..dino_model import Front
        front = Front(dropout=0.1)
        if init_weights is not None:
            sd = load_file(str(init_weights)) if init_weights.suffix == ".safetensors" else torch.load(
                init_weights, map_location="cpu", weights_only=True
            )
            front.load_state_dict(sd, strict=False)
        enc = front.vit_encoder.image_encoder
        enc.requires_grad_(False)
        for i, blk in enumerate(enc.blocks):
            if i < 8:
                for name, p in blk.attn.qkv.named_parameters():
                    if name.startswith(("a_q", "b_q", "a_v", "b_v")):
                        p.requires_grad_(True)
            else:
                blk.requires_grad_(True)
        enc.norm.requires_grad_(True)
        vit_params = [p for p in enc.parameters() if p.requires_grad]
        head_params = (list(front.temporal_fusion.parameters())
                       + list(front.scorer.parameters()) + [front.cam_embed])
        groups = [
            {"params": vit_params, "lr": lr_vit},
            {"params": head_params, "lr": lr_scorer},
        ]
        return front, groups, "v1"

    if planner == "v2":
        from ..v2.model import FrontV2
        front = FrontV2()
        if init_weights is not None:
            sd = load_file(str(init_weights)) if init_weights.suffix == ".safetensors" else torch.load(
                init_weights, map_location="cpu", weights_only=True
            )
            if "target_encoder" in sd or "ema_encoder" in sd:
                raw = sd.get("target_encoder") or sd["ema_encoder"]
                raw = {k.removeprefix("module.backbone."): v for k, v in raw.items()
                       if not k.startswith(("module.backbone.patch_embed_img.", "module.backbone.img_mod_embed"))}
                front.vit_encoder.image_encoder.load_state_dict(raw, strict=False)
            else:
                front.load_state_dict(sd, strict=False)
        enc = front.vit_encoder.image_encoder
        for norm in enc.norms_block[:-1]:
            norm.requires_grad_(False)
        vit_params = [p for p in enc.parameters() if p.requires_grad]
        groups = [
            {"params": vit_params, "lr": lr_vit},
            {"params": list(front.scorer.parameters()) + [front.cam_embed], "lr": lr_scorer},
        ]
        return front, groups, "v2"

    raise ValueError(f"Unknown planner {planner!r}")


def forward_front_train(front, planner: str, rgb: torch.Tensor, ego: torch.Tensor,
                        xy: torch.Tensor, mask: GridMask, cal: torch.Tensor | None = None,
                        grad_ckpt: bool = True):
    b = rgb.shape[0]
    v = front.vit_encoder
    use_cuda = rgb.is_cuda
    if planner == "dino":
        x = rgb.float().div_(255.0).sub_(v._norm_mean.view(3)).div_(v._norm_std.view(3))
        x = x.permute(0, 1, 4, 2, 3).half().float().contiguous().view(b, 4, 12, 384, 672)
        x = mask(x)
        images = F.pad(x.reshape(b * 16, 3, 384, 672), (0, 0, 4, 4))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            fine, coarse = front.temporal_fusion(*v(images))
        dtype = torch.bfloat16 if use_cuda else torch.float32
        scene = {
            "vit_prepool": (fine.reshape(b, 4, -1, 384) + front.cam_embed).flatten(1, 2).to(dtype),
            "vit_pooled": (coarse.reshape(b, 4, -1, 384) + front.cam_embed).flatten(1, 2).to(dtype),
        }
        rays = tuple(t.to(device=rgb.device, dtype=dtype) for t in ray_tables(cal))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            return front.scorer(xy, ego, scene, rays, use_checkpoint=grad_ckpt)

    x = rgb.float().div_(255.0).sub_(v._norm_mean.view(3)).div_(v._norm_std.view(3))
    x = x.view(b, 4, 4, 384, 672, 3).permute(0, 1, 2, 5, 3, 4).half().float().contiguous()
    x = mask(x.flatten(2, 3)).reshape(b * 4, 4, 3, 384, 672)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        raw, pooled = v(x)
    dtype = torch.bfloat16 if use_cuda else torch.float32
    scene = {
        "vit_prepool": (raw.reshape(b, 4, -1, 1024) + front.cam_embed).flatten(1, 2).to(dtype),
        "vit_pooled": (pooled.reshape(b, 4, -1, 1024) + front.cam_embed).flatten(1, 2).to(dtype),
    }
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        return front.scorer(xy, ego, scene, use_checkpoint=grad_ckpt)


class _Stage2Model(torch.nn.Module):
    def __init__(self, front: torch.nn.Module, planner: str, mask: GridMask, grad_ckpt: bool = True):
        super().__init__()
        self.front = front
        self.planner = planner
        self.mask = mask
        self.grad_ckpt = grad_ckpt

    def forward(self, rgb: torch.Tensor, ego: torch.Tensor, xy: torch.Tensor,
                cal: torch.Tensor | None = None):
        return forward_front_train(self.front, self.planner, rgb, ego, xy, self.mask,
                                   cal=cal, grad_ckpt=self.grad_ckpt)


def lr_multiplier(step: int, steps_per_epoch: int, total_epochs: int) -> float:
    if step < steps_per_epoch:
        return 0.01 + 0.99 * (step / max(1, steps_per_epoch))
    denom = max(1, (total_epochs - 1) * steps_per_epoch - 1)
    progress = min(1.0, (step - steps_per_epoch) / denom)
    return 0.01 + 0.495 * (1.0 + math.cos(math.pi * progress))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--planner", choices=("v1", "dino", "v2"), required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--rollouts", type=Path, required=True, help="Directory of per-scene labeled rollouts")
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--init-weights", type=Path, help="Pretrained backbone or front weights")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--candidates", type=int, default=512)
    p.add_argument("--lr-vit", type=float, default=2e-5)
    p.add_argument("--lr-scorer", type=float, default=1e-4)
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
    jpeg_q = 95 if args.planner == "v2" else 90
    dataset = ScorerRolloutDataset(args.metadata, args.rollouts, args.images,
                                   num_candidates=args.candidates, jpeg_quality=jpeg_q)
    sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=(sampler is None),
                        sampler=sampler, num_workers=args.workers, pin_memory=True)

    front, groups, benchmark = build_front_and_groups(
        args.planner, args.init_weights, args.lr_vit, args.lr_scorer
    )
    front.to(device)
    base_lrs = [g["lr"] for g in groups]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    grid_mask = GridMask(prob=0.7).to(device).train()
    wrapper = _Stage2Model(front, args.planner, grid_mask).to(device)
    net = DDP(wrapper, device_ids=[device.index], find_unused_parameters=False) if distributed else wrapper

    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)

    steps_per_epoch = max(1, len(loader))
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        net.train()
        total_loss, total_rank, count = 0.0, 0.0, 0
        for batch in loader:
            mult = lr_multiplier(global_step, steps_per_epoch, args.epochs)
            for group, base_lr in zip(optimizer.param_groups, base_lrs):
                group["lr"] = base_lr * mult
            global_step += 1

            rgb = batch["rgb"].to(device, non_blocking=True)
            ego = batch["ego"].to(device, non_blocking=True)
            xy = batch["xy"].to(device, non_blocking=True)
            subs = batch["subs"].to(device, non_blocking=True)
            scores = batch["scores"].to(device, non_blocking=True)
            cal = batch["cal"] if "cal" in batch else None

            optimizer.zero_grad(set_to_none=True)
            logits = net(rgb, ego, xy, cal)
            loss, metrics = scorer_loss(logits, subs, scores, benchmark=benchmark)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(front.parameters(), 1.0)
            optimizer.step()

            n = len(rgb)
            total_loss += float(metrics["loss"]) * n
            total_rank += float(metrics["rank"]) * n
            count += n

        if rank == 0:
            state = {k: v.detach().cpu().contiguous() for k, v in front.state_dict().items()}
            save_file(state, str(args.output / f"front_ep{epoch:02d}.safetensors"))
            print(f"Stage 2 Epoch {epoch:02d}/{args.epochs:02d} | loss={total_loss / max(1, count):.5f} "
                  f"| rank={total_rank / max(1, count):.5f}", flush=True)

    if rank == 0:
        final_name = "front_v2.safetensors" if args.planner == "v2" else f"front_{args.planner}.safetensors"
        state = {k: v.detach().cpu().contiguous() for k, v in front.state_dict().items()}
        save_file(state, str(args.output / final_name))

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
