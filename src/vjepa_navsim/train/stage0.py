"""Stage 0: Train the smooth displacement VAE and build the 13-class reference index."""
import argparse
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch
from torch.utils.data import DataLoader, TensorDataset

from .geometry import zigzag_mask
from .vae_train import FullTrajectoryVAE
from .vocab import assign_maneuver_classes


def load_trajectories(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if path.suffix == ".pt":
        data = torch.load(path, map_location="cpu", weights_only=True)
        xy = data["trajs"].float()
        zz = data["zz"].bool() if "zz" in data else zigzag_mask(xy)
        cls = data["labels"].long() if "labels" in data else None
    else:
        with np.load(path, allow_pickle=False) as data:
            xy = torch.from_numpy(data["trajs"].astype(np.float32))
            zz = (torch.from_numpy(data["zz"].astype(bool))
                  if "zz" in data else zigzag_mask(xy))
            cls = (torch.from_numpy(data["labels"].astype(np.int64))
                   if "labels" in data else None)
    if xy.ndim != 3 or xy.shape[1:] != (8, 2):
        raise ValueError("Expected trajectories of shape [N, 8, 2]")
    return xy, zz, cls


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Training trajectory archive (.pt or .npz)")
    p.add_argument("--output", type=Path, required=True, help="Output directory for VAE weights")
    p.add_argument("--reference-anchors", type=Path, help="Optional reference trajectory library [V,8,2] to partition")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--beta", type=float, default=1e-3)
    p.add_argument("--margin-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    xy, zz, cls = load_trajectories(args.data)
    tensors = (xy, zz) if cls is None else (xy, zz, cls)
    loader = DataLoader(TensorDataset(*tensors), batch_size=args.batch_size,
                        shuffle=True, drop_last=len(xy) >= args.batch_size)

    model = FullTrajectoryVAE().to(device)
    pos_ratio = (~zz).float().sum() / zz.float().sum().clamp_min(1.0)
    model.zig_pos_weight.copy_(pos_ratio.clamp(0.3, 3.0))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = {}
        count = 0
        for batch in loader:
            step += 1
            bx = batch[0].to(device, non_blocking=True)
            bz = batch[1].to(device, non_blocking=True)
            bc = batch[2].to(device, non_blocking=True) if len(batch) == 3 else None
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = model.compute_loss(
                bx, bz, step=step, beta=args.beta,
                margin_ratio=args.margin_ratio, maneuver_labels=bc,
            )
            loss.backward()
            optimizer.step()
            n = len(bx)
            count += n
            for k, v in metrics.items():
                running[k] = running.get(k, 0.0) + float(v) * n
        scheduler.step()
        summary = " ".join(f"{k}={v / max(1, count):.4f}" for k, v in running.items())
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | {summary}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    full_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(full_state, str(args.output / "vae_full.safetensors"))
    save_file(model.cpu().decoder_state_dict(), str(args.output / "vae_decoder.safetensors"))

    if args.reference_anchors is not None:
        anchors = (torch.load(args.reference_anchors, map_location="cpu", weights_only=True)
                   if args.reference_anchors.suffix == ".pt"
                   else torch.from_numpy(np.load(args.reference_anchors, allow_pickle=False)))
        labels = assign_maneuver_classes(anchors.float(), model)
        np.save(args.output / "vocab_labels.npy", labels, allow_pickle=False)
        print("Saved 13-class reference index:", np.bincount(labels, minlength=13).tolist(), flush=True)


if __name__ == "__main__":
    main()
