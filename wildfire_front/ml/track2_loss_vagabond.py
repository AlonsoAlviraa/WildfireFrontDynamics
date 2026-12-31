"""Track 2 E3-clean asymmetric causal loss operator (`prog-vagabond-emu`, AlphaEvolve `exp-aquamarine-skunk`).

Implements the verified non-hacked mathematical mechanism discovered in Google Labs
`exp-aquamarine-skunk` (100/100 evaluations, SYNTHETIC_VERIFIER_ONLY -> MUST be validated
on real-GPU Track 2 Fold-0 VAL 2020 before any 12-fold promotion!).

Key mathematical properties:
1. Positive-pixel BCE weight is STRICTLY UNIFORM (`pos_weight * pos_mask`) across fire sizes,
   preventing the cross-stratum Bayes bias and `1/P_i` gradient explosion seen with per-tile
   soft-Dice (`252x` at 10 px vs 4,000 px).
2. Smooth inverse-root causal weights derived strictly from observable pre-step fire size
   `obs_ch39_px` (`0.72 + 0.78 * rsqrt(1 + 0.025 * obs_ch39_px)`) act ONLY on negative-pixel
   false-alarm suppression, modulated by a per-tile-normalized TSDF perimeter halo
   (`1 + 0.45 * exp(-3 * |tsdf|)`).
3. Zero-bin `O(N)` separable logit-partition ranking surrogate concentrates gradient mass
   directly near the Bayes decision boundary (`~+ln(pos_weight)`), eliminating the wasted
   empty bins of 32-bin probability-space FastAP under ~0.24% positive prevalence.

Strictly disjoint from the 3 SHA-256 frozen Track 2 E1 files.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def compute_causal_neg_weights(obs_ch39_px: torch.Tensor) -> torch.Tensor:
    """Return smooth inverse-root weights for negative-pixel suppression from observable ch39 only.

    Args:
        obs_ch39_px: Tensor of shape ``[B]`` or ``[B, 1, 1, 1]`` holding strictly pre-step
            burned-pixel count (never derived from target ``y``).
    """
    px = obs_ch39_px.to(dtype=torch.float32).clamp_min(0.0)
    return 0.72 + 0.78 * torch.rsqrt(1.0 + 0.025 * px)


def _broadcast_per_sample(vec: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if vec.ndim == 1:
        return vec.view(vec.shape[0], *([1] * (ref.ndim - 1)))
    return vec


class VagabondAsymLogitPartLoss(nn.Module):
    """Pure-PyTorch FP32/BF16-safe loss combining uniform-positive BCE, causal halo hinge, and O(N) logit ranking."""

    def __init__(
        self,
        *,
        pos_weight: float = 10.0,
        tsdf_weight: float = 0.02,
        neg_hinge_weight: float = 0.14,
        rank_weight: float = 0.30,
        halo_amp: float = 0.45,
        halo_decay: float = 3.0,
        neg_hinge_slope: float = 1.4,
        neg_hinge_offset: float = 0.8,
        rank_scale: float = 5.0,
        rank_pos_offset: float = 1.0,
        rank_neg_offset: float = 1.2,
    ) -> None:
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.tsdf_weight = float(tsdf_weight)
        self.neg_hinge_weight = float(neg_hinge_weight)
        self.rank_weight = float(rank_weight)
        self.halo_amp = float(halo_amp)
        self.halo_decay = float(halo_decay)
        self.neg_hinge_slope = float(neg_hinge_slope)
        self.neg_hinge_offset = float(neg_hinge_offset)
        self.rank_scale = float(rank_scale)
        self.rank_pos_offset = float(rank_pos_offset)
        self.rank_neg_offset = float(rank_neg_offset)
        self.bayes_shift = math.log(max(self.pos_weight, 1e-6))

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        obs_ch39_px: torch.Tensor | None = None,
        tsdf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute scalar loss in FP32 for numerical parity across FP32/BF16 AMP."""
        z = logits.float()
        y = targets.float().clamp(0.0, 1.0)
        w_map = torch.ones_like(z) if valid_mask is None else valid_mask.float().clamp(0.0, 1.0)

        denom = w_map.sum().clamp_min(1.0)
        pos_mask = (y > 0.5).float()
        neg_mask = 1.0 - pos_mask

        # 1) Strictly uniform-positive weighted BCE (zero 1/P_i amplification across fire sizes)
        bce_raw = F.binary_cross_entropy_with_logits(
            z,
            y,
            pos_weight=z.new_tensor(self.pos_weight),
            reduction="none",
        )
        loss_bce = (bce_raw * w_map).sum() / denom

        # 2) Causal inverse-root negative-pixel false-alarm hinge + TSDF perimeter halo
        if obs_ch39_px is None:
            neg_w = torch.ones_like(z)
        else:
            neg_w = _broadcast_per_sample(compute_causal_neg_weights(obs_ch39_px), z)

        if tsdf is not None:
            halo = 1.0 + self.halo_amp * torch.exp(-self.halo_decay * tsdf.float().abs())
            halo_norm = halo / (
                (halo * w_map).sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
                / w_map.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
            ).clamp_min(1e-3)
        else:
            halo_norm = 1.0

        neg_pen = F.softplus(self.neg_hinge_slope * (z + self.neg_hinge_offset)).pow(2)
        loss_neg_hinge = (w_map * neg_mask * neg_w * halo_norm * neg_pen).sum() / denom

        # 3) Zero-bin O(N) separable logit-partition ranking surrogate around Bayes gauge
        pos_w_sum = (w_map * pos_mask).sum()
        neg_w_sum = (w_map * neg_mask).sum()
        if pos_w_sum.item() > 0.0 and neg_w_sum.item() > 0.0:
            p_part = (
                w_map * pos_mask * torch.sigmoid(-(z - (self.bayes_shift - self.rank_pos_offset)))
            ).sum() / pos_w_sum.clamp_min(1.0)
            n_part = (
                w_map * neg_mask * torch.sigmoid(z - (self.bayes_shift - self.rank_neg_offset))
            ).sum() / neg_w_sum.clamp_min(1.0)
            loss_rank = torch.log1p(self.rank_scale * p_part * n_part)
        else:
            loss_rank = z.new_zeros(())

        # 4) Optional mild TSDF boundary alignment (same scale as E3-clean bce_tsdf)
        loss_tsdf = z.new_zeros(())
        if tsdf is not None and self.tsdf_weight > 0.0:
            probs = torch.sigmoid(z)
            # Soft alignment: push high prob inside burned side (tsdf < 0), low prob far outside
            tsdf_t = tsdf.float().clamp(-1.0, 1.0)
            loss_tsdf = (w_map * probs * tsdf_t.clamp_min(0.0)).sum() / denom

        return (
            loss_bce
            + self.neg_hinge_weight * loss_neg_hinge
            + self.rank_weight * loss_rank
            + self.tsdf_weight * loss_tsdf
        )


class VagabondVerbatimLoss(nn.Module):
    """Exact verbatim `prog-vagabond-emu #23` loss harvested from Google Labs thread `64ae4372`.

    Key differences vs `VagabondAsymLogitPartLoss` (enabling clean 1-variable A/B on real GPU):
    - Batch-mean normalized causal weights (`weights / weights.mean()`).
    - Per-tile mean-normalized TSDF-halo negative weighting.
    - Softplus global partition ranking surrogate (`softplus(-1.2*(z-1.0))` & `softplus(1.6*(z+1.2))`).
    - Auxiliary `smooth_l1_loss(tsdf_pred, tsdf_target)` regression instead of `probs * relu(tsdf)`.
    """

    def __init__(self, *, pos_weight: float = 10.0, tsdf_weight: float = 0.02) -> None:
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.tsdf_weight = float(tsdf_weight)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        obs_ch39_px: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        tsdf_pred: torch.Tensor | None = None,
        tsdf_target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lg_f = logits[:, 0].float() if logits.ndim == 4 else logits.float()
        tg_f = targets[:, 0].float() if targets.ndim == 4 else targets.float()
        lg_clamped = torch.nan_to_num(lg_f, nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
        tg_safe = torch.clamp(torch.nan_to_num(tg_f, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        if valid_mask is not None:
            vm = valid_mask[:, 0].float() if valid_mask.ndim == 4 else valid_mask.float()
            vm = torch.clamp(torch.nan_to_num(vm, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        else:
            vm = None

        weights = compute_causal_neg_weights(obs_ch39_px).to(device=lg_f.device, dtype=torch.float32)
        if weights.numel() > 0:
            weights = weights / weights.mean().clamp_min(1e-6)
        w_norm = weights / weights.sum().clamp_min(1e-6)
        w_map = weights.view(-1, 1, 1)

        pos_mask = (tg_safe > 0.5).to(dtype=torch.float32)
        neg_mask = 1.0 - pos_mask
        if vm is not None:
            pos_mask = pos_mask * vm
            neg_mask = neg_mask * vm

        if tsdf_target is not None:
            t_tsdf = torch.nan_to_num(
                tsdf_target[:, 0].float() if tsdf_target.ndim == 4 else tsdf_target.float(),
                nan=1.0,
                posinf=10.0,
                neginf=-10.0,
            )
            halo = 1.0 + 0.45 * torch.exp(-3.0 * torch.abs(t_tsdf))
            neg_w = neg_mask * halo
            neg_w = neg_w / neg_w.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        else:
            t_tsdf = None
            neg_w = neg_mask

        # 1. Unified BCE + causal hard-negative suppression around universal Bayes gauge
        bce = F.binary_cross_entropy_with_logits(lg_clamped, tg_safe, reduction="none")
        neg_hinge = F.softplus(1.4 * (lg_clamped + 0.8)) ** 2
        per_px = (self.pos_weight * pos_mask + neg_w) * bce + 0.14 * w_map * neg_w * neg_hinge
        total = per_px.sum() / vm.sum().clamp_min(1.0) if vm is not None else per_px.mean()

        # 2. Single-line global partition ranking surrogate (zero branching, O(N))
        p_part = (F.softplus(-1.2 * (lg_clamped - 1.0)) * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)
        n_part = (F.softplus(1.6 * (lg_clamped + 1.2)) * neg_w * w_map).sum() / neg_w.sum().clamp_min(1.0)
        total = total + 0.30 * torch.log1p(5.0 * p_part * n_part)

        # 3. Auxiliary TSDF regression
        if tsdf_pred is not None and t_tsdf is not None and self.tsdf_weight > 0.0:
            p_tsdf = torch.nan_to_num(
                tsdf_pred[:, 0].float() if tsdf_pred.ndim == 4 else tsdf_pred.float(),
                nan=0.0,
                posinf=10.0,
                neginf=-10.0,
            )
            sl1_per = F.smooth_l1_loss(p_tsdf, t_tsdf, reduction="none").mean(dim=(-2, -1))
            total = total + self.tsdf_weight * (w_norm * sl1_per).sum()

        return total


class VagabondSampleRankLoss(nn.Module):
    """E3.1 candidate (additive — does NOT alter VagabondVerbatimLoss): fixes small-fire rank dilution.

    Two targeted changes motivated by real-GPU Fold-04/Fold-10 diagnostics:
    1. Caps negative halo normalization so large-fire tiles (~40% positive) do not silently
       amplify negative weights up to 1/(1-pos_frac) = 1.67x (divides by mean of ``halo * vm``
       rather than ``neg_mask * halo``).
    2. Replaces pooled-pixel positive ranking with capped per-tile positive averaging
       (``p_part_i`` weighted across active tiles with mild inverse-root dampening), so a 20 px
       small fire is no longer drowned 100:1 by a 2,000 px fire in the same batch — while
       keeping positive BCE weights strictly uniform across fire sizes to preserve AR@0.5 ~ 1.0.

    STATUS: CANDIDATE_UNVERIFIED_ON_GPU (must pass Fold-00 VAL 2020 before any 12-fold promotion).
    """

    def __init__(
        self,
        *,
        pos_weight: float = 10.0,
        tsdf_weight: float = 0.02,
        rank_weight: float = 0.30,
        sample_rank_mix: float = 0.35,
        halo_amp: float = 0.45,
        halo_decay: float = 3.0,
    ) -> None:
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.tsdf_weight = float(tsdf_weight)
        self.rank_weight = float(rank_weight)
        self.sample_rank_mix = max(0.0, min(1.0, float(sample_rank_mix)))
        self.halo_amp = float(halo_amp)
        self.halo_decay = float(halo_decay)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        obs_ch39_px: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        tsdf_pred: torch.Tensor | None = None,
        tsdf_target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lg_f = logits[:, 0].float() if logits.ndim == 4 else logits.float()
        tg_f = targets[:, 0].float() if targets.ndim == 4 else targets.float()
        lg_clamped = torch.nan_to_num(lg_f, nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
        tg_safe = torch.clamp(torch.nan_to_num(tg_f, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        if valid_mask is not None:
            vm = valid_mask[:, 0].float() if valid_mask.ndim == 4 else valid_mask.float()
            vm = torch.clamp(torch.nan_to_num(vm, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        else:
            vm = torch.ones_like(tg_safe)

        weights = compute_causal_neg_weights(obs_ch39_px).to(device=lg_f.device, dtype=torch.float32)
        if weights.numel() > 0:
            weights = weights / weights.mean().clamp_min(1e-6)
        w_norm = weights / weights.sum().clamp_min(1e-6)
        w_map = weights.view(-1, 1, 1)

        pos_mask = (tg_safe > 0.5).to(dtype=torch.float32) * vm
        neg_mask = (1.0 - (tg_safe > 0.5).to(dtype=torch.float32)) * vm

        if tsdf_target is not None:
            t_tsdf = torch.nan_to_num(
                tsdf_target[:, 0].float() if tsdf_target.ndim == 4 else tsdf_target.float(),
                nan=1.0,
                posinf=10.0,
                neginf=-10.0,
            )
            halo = 1.0 + self.halo_amp * torch.exp(-self.halo_decay * torch.abs(t_tsdf))
            # Normalize over ALL valid pixels (never neg_mask alone) to prevent large-fire inflation.
            halo_denom = (halo * vm).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6) / vm.sum(
                dim=(-2, -1), keepdim=True
            ).clamp_min(1e-6)
            neg_w = neg_mask * (halo / halo_denom.clamp_min(1e-3))
        else:
            t_tsdf = None
            neg_w = neg_mask

        bce = F.binary_cross_entropy_with_logits(lg_clamped, tg_safe, reduction="none")
        neg_hinge = F.softplus(1.4 * (lg_clamped + 0.8)) ** 2
        per_px = (self.pos_weight * pos_mask + neg_w) * bce + 0.14 * w_map * neg_w * neg_hinge
        total = per_px.sum() / vm.sum().clamp_min(1.0)

        # Blend pooled-pixel positive ranking with tile-balanced positive ranking (bounded!).
        p_term = F.softplus(-1.2 * (lg_clamped - 1.0)) * pos_mask
        p_pooled = p_term.sum() / pos_mask.sum().clamp_min(1.0)
        p_cnt_i = pos_mask.sum(dim=(-2, -1))
        has_pos = (p_cnt_i > 0.0).float()
        # Dampened per-tile contribution: count^0.75 lifts small fires smoothly without gradient explosion.
        p_mean_i = p_term.sum(dim=(-2, -1)) / p_cnt_i.clamp_min(1.0)
        tile_w = has_pos * torch.clamp(p_cnt_i, min=1.0, max=400.0).pow(0.75)
        p_sample = (p_mean_i * tile_w).sum() / tile_w.sum().clamp_min(1.0)
        p_part = (1.0 - self.sample_rank_mix) * p_pooled + self.sample_rank_mix * p_sample

        n_part = (F.softplus(1.6 * (lg_clamped + 1.2)) * neg_w * w_map).sum() / neg_w.sum().clamp_min(1.0)
        total = total + self.rank_weight * torch.log1p(5.0 * p_part * n_part)

        if tsdf_pred is not None and t_tsdf is not None and self.tsdf_weight > 0.0:
            p_tsdf = torch.nan_to_num(
                tsdf_pred[:, 0].float() if tsdf_pred.ndim == 4 else tsdf_pred.float(),
                nan=0.0,
                posinf=10.0,
                neginf=-10.0,
            )
            sl1_per = F.smooth_l1_loss(p_tsdf, t_tsdf, reduction="none").mean(dim=(-2, -1))
            total = total + self.tsdf_weight * (w_norm * sl1_per).sum()

        return total
