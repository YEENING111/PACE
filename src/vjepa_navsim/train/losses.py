"""Set-anchored multi-bandwidth latent drifting and factorized scorer losses."""
import torch
from torch.nn import functional as F

from ..policy import HEAD_NAMES as V1_HEADS
from ..v2.model import HEAD_NAMES as V2_HEADS


def drift_loss(
    z: torch.Tensor,
    cond: torch.Tensor,
    unc: torch.Tensor,
    alpha: torch.Tensor,
    valid: torch.Tensor | None = None,
    temperatures: tuple[float, ...] = (0.3, 0.8, 2.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Guidance-conditioned multi-bandwidth latent drifting loss.

    Args:
        z: Generated latent codes [B, N, D].
        cond: Scene positive anchor codes [B, M, D] (GT + certified positives).
        unc: Class-balanced unconditional reference codes [B, M_ref, D].
        alpha: Per-scene guidance scalar [B].
        valid: Optional boolean mask [B, M] marking valid anchors per scene.
        temperatures: Normalized kernel bandwidths prior to sqrt(D) scaling.
    """
    b, k, d = z.shape
    if valid is None:
        valid = torch.ones((b, cond.shape[1]), device=z.device, dtype=torch.bool)
    if not valid.any(dim=1).all():
        raise ValueError("Every scene must have at least one valid positive anchor")

    with torch.no_grad():
        valid_f = valid[:, None, :].float()
        mean_dist = ((torch.cdist(z, cond) * valid_f).sum(dim=-1) / valid_f.sum(dim=-1)).mean()
        scale = (mean_dist / (d ** 0.5 + 1e-6)).clamp_min(1e-4)

        xn = z.detach() / scale
        neg_dist = torch.cdist(xn, xn)
        neg_dist.masked_fill_(torch.eye(k, device=z.device, dtype=torch.bool)[None], torch.inf)

        def compute_field(anchors: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
            yn = anchors / scale
            dist = torch.cat((torch.cdist(xn, yn), neg_dist), dim=2)
            m = yn.shape[1]
            pad = F.pad(~mask[:, None, :], (0, k), value=False) if mask is not None else None
            field = torch.zeros_like(xn)
            for tau in temperatures:
                logits = -dist / (tau * (d ** 0.5))
                col = F.softmax(logits, dim=1)
                if pad is not None:
                    logits = logits.masked_fill(pad, -torch.inf)
                row = F.softmax(logits, dim=2)
                weights = (col * row).sqrt()
                w_pos, w_neg = weights.split([m, k], dim=2)
                mu_pos = torch.bmm(w_pos / (w_pos.sum(dim=-1, keepdim=True) + 1e-6), yn)
                mu_neg = torch.bmm(w_neg / (w_neg.sum(dim=-1, keepdim=True) + 1e-6), xn)
                field = field + (mu_pos - mu_neg)
            return field

        a = alpha.view(b, 1, 1)
        v_cond = compute_field(cond, valid)
        v_ref = compute_field(unc, None)
        v = v_ref + a * (v_cond - v_ref)
        energy = v.square().sum(dim=-1).mean() / d
        lam = (energy + 1e-6).sqrt().clamp_min(1e-4)
        target = xn + v / lam

    x = z / scale
    return F.mse_loss(x, target), energy


def aggregate_v1_pdms(probs: torch.Tensor) -> torch.Tensor:
    """Predicted NAVSIM v1 PDMS from [B, N, 5] probabilities in V1_HEADS order."""
    nc, dac, ep, ttc, com = probs.unbind(dim=-1)
    return nc * dac * (5.0 * (ep + ttc) + 2.0 * com) / 12.0


def aggregate_v2_single_frame(probs: torch.Tensor) -> torch.Tensor:
    """Predicted raw eight-term NAVSIM v2 single-frame score from [B, N, 8] probabilities."""
    gate = probs[..., :4].prod(dim=-1)
    weighted = 5.0 * probs[..., 4] + 5.0 * probs[..., 5] + 2.0 * probs[..., 6] + 2.0 * probs[..., 7]
    return gate * (weighted / 14.0)


def pairwise_margin_loss(pred_score: torch.Tensor, true_score: torch.Tensor,
                         margin: float = 0.02) -> torch.Tensor:
    """Pairwise margin ranking loss over candidate pairs separated by > margin."""
    finite = torch.isfinite(true_score)
    pair_valid = finite.unsqueeze(-1) & finite.unsqueeze(-2)
    valid = (true_score.unsqueeze(-1) - true_score.unsqueeze(-2) > margin) & pair_valid
    count = valid.sum(dim=(1, 2))
    gap = pred_score.unsqueeze(-1) - pred_score.unsqueeze(-2)
    hinge = (F.relu(margin - gap) * valid).sum(dim=(1, 2)) / count.clamp_min(1)
    active = (count > 0).sum()
    if active == 0:
        return pred_score.new_zeros(())
    return hinge.sum() / active


def scorer_loss(
    logits: torch.Tensor | dict[str, torch.Tensor],
    subs: torch.Tensor,
    scores: torch.Tensor | None = None,
    *,
    benchmark: str = "v1",
    margin: float = 0.02,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Factorized submetric BCE plus pairwise margin ranking objective."""
    heads = V1_HEADS if benchmark == "v1" else V2_HEADS
    if isinstance(logits, dict):
        out = torch.stack([logits[h].float() for h in heads], dim=-1)
    else:
        out = logits.float()
    if out.shape != subs.shape or out.shape[-1] != len(heads):
        raise ValueError(f"Expected logits and targets with trailing head count {len(heads)}")

    target = subs.float().clone()
    if benchmark == "v1":
        target[..., 0].masked_fill_(target[..., 0] == 0.5, 0.0)
        target[..., 2].clamp_(max=1.0)

    finite = torch.isfinite(target)
    clean_target = torch.where(finite, target, torch.zeros_like(target))
    raw_bce = F.binary_cross_entropy_with_logits(out, clean_target, reduction="none")
    denom = finite.sum(dim=(0, 1)).clamp_min(1)
    per_head_bce = (raw_bce * finite).sum(dim=(0, 1)) / denom
    bce_total = per_head_bce.sum()

    probs = out.sigmoid()
    if benchmark == "v1":
        pred_agg = aggregate_v1_pdms(probs)
        true_agg = aggregate_v1_pdms(clean_target) if scores is None else scores.float()
    elif benchmark == "v2":
        pred_agg = aggregate_v2_single_frame(probs)
        true_agg = aggregate_v2_single_frame(clean_target) if scores is None else scores.float()
    else:
        raise ValueError(f"Unsupported benchmark {benchmark!r}")

    rank = pairwise_margin_loss(pred_agg, true_agg, margin=margin)
    total = bce_total + rank
    return total, {"loss": total.detach(), "bce": bce_total.detach(), "rank": rank.detach()}
