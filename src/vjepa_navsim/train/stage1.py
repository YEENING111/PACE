"""Stage 1: Self-evolving certified positive exploration and positive pool construction."""
import argparse
import lzma
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.utils.data import DataLoader

from ..decoder import VitCrossDecoder
from ..evaluate import cache_paths, central_poses
from .data import PositivePoolDataset
from .geometry import zigzag_mask
from .losses import drift_loss
from .vae_train import FullTrajectoryVAE
from .vocab import BalancedVocabulary


class PositivePool:
    """Scene-specific reward-gated positive pool with smoothness certification."""

    def __init__(self, tolerance: float = 1e-3, max_anchors: int = 31):
        self.tolerance = float(tolerance)
        self.max_anchors = int(max_anchors)
        self.entries: dict[str, torch.Tensor] = {}

    def admit(self, token: str, candidates_xy: torch.Tensor, scores: torch.Tensor) -> int:
        """Admit smooth proposals satisfying R_s(tau) >= 1 - tolerance."""
        xy = candidates_xy.detach().cpu().float()
        sc = scores.detach().cpu().float()
        passed = torch.nan_to_num(sc, nan=-1.0) >= (1.0 - self.tolerance)
        idx = torch.nonzero(passed, as_tuple=False).squeeze(1)
        if idx.numel() > 0:
            smooth = ~zigzag_mask(xy[idx])
            idx = idx[smooth]
        if idx.numel() == 0:
            return 0
        admitted = xy[idx]
        if token in self.entries:
            merged = torch.cat([self.entries[token], admitted], dim=0)
            rounded = np.round(merged.numpy(), 4).reshape(len(merged), -1)
            _, unique_idx = np.unique(rounded, axis=0, return_index=True)
            self.entries[token] = merged[np.sort(unique_idx)]
        else:
            self.entries[token] = admitted
        return int(idx.numel())

    def anchor_batch(
        self, tokens: list[str], gt_xy: torch.Tensor, *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct anchor sets A_s = {GT} U S(Q_s) with a boolean validity mask."""
        b = len(tokens)
        total = 1 + self.max_anchors
        cond = torch.zeros((b, total, 8, 2), dtype=torch.float32, device=gt_xy.device)
        valid = torch.zeros((b, total), dtype=torch.bool, device=gt_xy.device)
        cond[:, 0] = gt_xy
        valid[:, 0] = True
        for i, tok in enumerate(tokens):
            pool = self.entries.get(tok)
            if pool is not None and len(pool) > 0:
                take = min(self.max_anchors, len(pool))
                perm = torch.randperm(len(pool), generator=generator)[:take]
                cond[i, 1:1 + take] = pool[perm].to(gt_xy.device)
                valid[i, 1:1 + take] = True
        return cond, valid

    def export_bank(self, tokens: list[str], output_npz: Path, max_per_scene: int = 256) -> None:
        """Consolidate the archive into a bounded CSR-indexed positive bank."""
        offsets = [0]
        chunks = []
        for tok in tokens:
            pool = self.entries.get(tok)
            if pool is not None and len(pool) > 0:
                if len(pool) > max_per_scene:
                    pool = pool[torch.randperm(len(pool))[:max_per_scene]]
                chunks.append(pool.numpy().astype(np.float32))
                offsets.append(offsets[-1] + len(pool))
            else:
                offsets.append(offsets[-1])
        xy = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 8, 2), dtype=np.float32)
        output_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_npz,
            tokens=np.asarray(tokens),
            offsets=np.asarray(offsets, dtype=np.int64),
            xy=xy,
        )


def filter_bidirectional_ec_chain(
    candidates_per_frame: list[np.ndarray],
    compatibility_edges: list[np.ndarray],
) -> list[np.ndarray]:
    """Filter smooth full-score NAVSIM v2 candidates for bidirectional EC consistency.

    For consecutive frames t = 0..T-1, each edge matrix M_t has shape
    [N_t + 1, N_{t+1} + 1], where the final row/column represents the logged GT
    demonstration of that frame and boolean entries denote two-frame EC satisfaction.
    """
    if len(candidates_per_frame) != len(compatibility_edges) + 1:
        raise ValueError("Expected T-1 compatibility matrices for T consecutive frames")
    forward_ok = [np.ones(len(x), dtype=bool) for x in candidates_per_frame]
    backward_ok = [np.ones(len(x), dtype=bool) for x in candidates_per_frame]
    for t, edge in enumerate(compatibility_edges):
        active_left = np.r_[forward_ok[t], True]
        forward_ok[t + 1] = edge[active_left, :-1].any(axis=0)
    for t in reversed(range(len(compatibility_edges))):
        edge = compatibility_edges[t]
        active_right = np.r_[backward_ok[t + 1], True]
        backward_ok[t] = edge[:-1, active_right].any(axis=1)
    return [x[f & b] for x, f, b in zip(candidates_per_frame, forward_ok, backward_ok)]


def _score_scene_v1(job) -> tuple[np.ndarray, np.ndarray]:
    """Batch-evaluate candidate trajectories in NAVSIM v1 with human-relative EP."""
    cache_path, proposals = job
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import fast_transform_trajectory, get_trajectory_as_array
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
        PDMScorer, PDMScorerConfig,
    )
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
        PDMSimulator,
    )
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
        MultiMetricIndex as M, WeightedMetricIndex as W,
    )

    with lzma.open(cache_path, "rb") as stream:
        cache = pickle.load(stream)
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    cfg = PDMScorerConfig()
    ego = cache.ego_state
    human = get_trajectory_as_array(cache.trajectory, sampling, ego.time_point)
    rows = [human]
    for xy in proposals:
        ts = fast_transform_trajectory(Trajectory(central_poses(xy)), sampling, ego)
        pad = np.zeros((len(ts), 11), dtype=np.float64)
        pad[:, :3] = ts
        rows.append(pad)
    max_len = max(len(r) for r in rows)
    states = np.zeros((len(rows), max_len, 11), dtype=np.float64)
    for i, r in enumerate(rows):
        states[i, :len(r)] = r
    simulated = PDMSimulator(sampling).simulate_proposals(states, ego)
    scorer = PDMScorer(sampling, cfg)
    scorer.score_proposals(simulated, cache.observation, cache.centerline,
                           cache.route_lane_ids, cache.drivable_area_map)
    gate = scorer._multi_metrics.prod(axis=0)
    raw = scorer._progress_raw * gate
    pair_max = np.maximum(raw[1:], raw[0])
    ep = np.where(pair_max > cfg.progress_distance_threshold,
                  raw[1:] / np.maximum(pair_max, 1e-9),
                  np.where(gate[1:] == 0.0, 0.0, 1.0)).clip(max=1.0)
    subs = np.stack([
        scorer._multi_metrics[M.NO_COLLISION, 1:],
        scorer._multi_metrics[M.DRIVABLE_AREA, 1:],
        ep,
        scorer._weighted_metrics[W.TTC, 1:],
        scorer._weighted_metrics[W.COMFORTABLE, 1:],
    ], axis=-1).astype(np.float32)
    pdms = (subs[:, 0] * subs[:, 1] * (5.0 * (subs[:, 2] + subs[:, 3]) + 2.0 * subs[:, 4]) / 12.0).astype(np.float32)
    return subs, pdms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--planner", choices=("v1", "dino"), default="v1")
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--metric-index", type=Path, required=True)
    p.add_argument("--navsim-root", type=Path)
    p.add_argument("--front-weights", type=Path, required=True, help="Frozen visual front safetensors")
    p.add_argument("--vae-weights", type=Path, required=True, help="Frozen FullTrajectoryVAE safetensors")
    p.add_argument("--vocab-anchors", type=Path, required=True)
    p.add_argument("--vocab-labels", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--drift-samples", type=int, default=64)
    p.add_argument("--explore-samples", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--export-rollouts", action="store_true", help="Save simulation-labeled rollouts D_scr")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    if args.navsim_root is not None:
        sys.path.insert(0, str(args.navsim_root.resolve()))

    device = torch.device(args.device)
    vocab = BalancedVocabulary.from_files(args.vocab_anchors, args.vocab_labels, sample_size=32)
    dataset = PositivePoolDataset(args.metadata, args.images, vocab)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    mc_map = dict(zip(dataset.tokens, cache_paths(args.metric_index, dataset.tokens)))

    if args.planner == "dino":
        from ..dino_model import Front
        front = Front()
        decoder = VitCrossDecoder(d=384, num_layers=6, prepool_layers=3, num_heads=8,
                                  d_ffn=1536, alpha_max=2.0, dropout=0.1, vit_dim=384)
    else:
        from ..model import Front
        front = Front()
        decoder = VitCrossDecoder(d=256, num_layers=4, prepool_layers=2, num_heads=8,
                                  d_ffn=1024, alpha_max=2.0, dropout=0.1, vit_dim=1024)

    front_sd = load_file(str(args.front_weights))
    if any(k.startswith("front.") for k in front_sd):
        front_sd = {k.removeprefix("front."): v for k, v in front_sd.items() if k.startswith("front.")}
    front.load_state_dict(front_sd, strict=True)
    front.eval().requires_grad_(False).to(device)

    vae = FullTrajectoryVAE()
    vae.load_state_dict(load_file(str(args.vae_weights)), strict=True)
    vae.eval().requires_grad_(False).to(device)

    decoder.to(device)
    decay, no_decay = [], []
    for name, param in decoder.named_parameters():
        (no_decay if any(k in name for k in ("alpha_mlp", "adaLN", "alpha_mod")) else decay).append(param)
    optimizer = torch.optim.AdamW([
        {"params": decay, "weight_decay": 1e-3},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.lr)

    pool = PositivePool()
    args.output.mkdir(parents=True, exist_ok=True)
    rollouts_dir = args.output / "rollouts"
    if args.export_rollouts:
        rollouts_dir.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=args.workers) as sim_pool:
        for epoch in range(1, args.epochs + 1):
            decoder.train()
            added_total = 0
            loss_sum = 0.0
            seen = 0
            for batch in loader:
                tokens = list(batch["token"])
                rgb = batch["rgb"].to(device, non_blocking=True)
                ego = batch["ego"].to(device, non_blocking=True)
                gt = batch["gt"].to(device, non_blocking=True)
                unc_xy = batch["unc"].to(device, non_blocking=True)
                b = len(tokens)

                with torch.no_grad():
                    scene = front.encode(rgb)
                    ke = args.explore_samples
                    noise_e = torch.randn(b * ke, decoder.d, device=device)
                    alpha_e = torch.cat([
                        torch.ones(b * (ke // 4), device=device),
                        torch.full((b * (ke - ke // 4),), 0.5, device=device),
                    ])
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        z_e = decoder(noise_e, alpha_e, input_state=ego, **scene, expand=ke)
                    xy_e = vae.decode(z_e.float()).reshape(b, ke, 8, 2).cpu().numpy()

                jobs = [(mc_map[t], xy_e[i]) for i, t in enumerate(tokens)]
                scored = list(sim_pool.map(_score_scene_v1, jobs))
                for i, (tok, (subs, pdms)) in enumerate(zip(tokens, scored)):
                    added_total += pool.admit(tok, torch.from_numpy(xy_e[i]), torch.from_numpy(pdms))
                    if args.export_rollouts and epoch == args.epochs:
                        np.savez_compressed(rollouts_dir / f"{tok}.npz",
                                            xy=xy_e[i], subs=subs, scores=pdms)

                cond_xy, valid = pool.anchor_batch(tokens, gt)
                with torch.no_grad():
                    cond_z = vae.encode_xy(cond_xy.reshape(-1, 8, 2)).reshape(b, -1, 8)
                    unc_z = vae.encode_xy(unc_xy.reshape(-1, 8, 2)).reshape(b, -1, 8)

                alpha = torch.rand(b, device=device) * decoder.alpha_max
                noise = torch.randn(b * args.drift_samples, decoder.d, device=device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    z = decoder(noise, alpha, input_state=ego, **scene, expand=args.drift_samples)
                loss, _ = drift_loss(z.float().view(b, args.drift_samples, 8), cond_z, unc_z, alpha, valid)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
                optimizer.step()
                loss_sum += float(loss.detach()) * b
                seen += b

            covered = sum(1 for v in pool.entries.values() if len(v) > 0)
            print(f"Stage 1 Epoch {epoch:02d}/{args.epochs:02d} | drift={loss_sum / max(1, seen):.5f} "
                  f"| added={added_total} | covered_scenes={covered}/{len(dataset)}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    pool.export_bank(dataset.tokens, args.output / "positive_bank.npz")
    save_file({k: v.detach().cpu().contiguous() for k, v in decoder.state_dict().items()},
              str(args.output / "explore_decoder.safetensors"))


if __name__ == "__main__":
    main()
