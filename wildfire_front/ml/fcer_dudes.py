"""Boundary-aware UQ calibration: FCER (1x ASD) and single-pass DUDES distillation.

Implements Jonas V. Funk (May 2026, arXiv:2605.03148):
- Fire-Centered Evaluation Region (FCER): evaluates probability calibration and
  uncertainty error ranking strictly within a dilated ground-truth perimeter band
  at radius r_d = 1 * Average Surface Distance (ASD) so overwhelming unburned
  background pixels cannot hide front miscalibration (breaking the 0.6990 floor).
- DUDES (Deep Uncertainty Distillation using Ensembles for Segmentation): distills
  a multi-member ensemble's mean probability + predictive entropy/epistemic variance
  into a single-pass student at 1x inference latency, plus event-grouped temperature
  calibration bound via `wildfire_front.ml.calibration_fit_contract.fit_contract`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as functional

from wildfire_front.ml.calibration_fit_contract import fit_contract


def _boundary_pixels(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return m
    return m ^ binary_erosion(m)


def compute_asd_and_fcer_mask(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    *,
    radius_multiplier: float = 1.0,
    min_radius_px: int = 2,
    max_radius_px: int = 24,
    miss_fcer_radius_px: int | None = None,
) -> tuple[float, np.ndarray]:
    """Compute Average Surface Distance (px) and boolean dilated FCER perimeter region."""
    gt_b = np.asarray(gt_mask, dtype=bool)
    pred_b = np.asarray(pred_mask, dtype=bool)
    if gt_b.shape != pred_b.shape or gt_b.ndim != 2:
        raise ValueError("pred_mask and gt_mask must share 2D shape [H, W]")

    bp = _boundary_pixels(pred_b)
    bt = _boundary_pixels(gt_b)
    if not bt.any():
        return float("nan"), np.zeros_like(gt_b)
    dt = distance_transform_edt(~bt)
    if not bp.any():
        asd = float(max_radius_px)
        dp = None
        if miss_fcer_radius_px is not None:
            rad = int(np.clip(int(miss_fcer_radius_px), min_radius_px, max_radius_px))
        else:
            rad = int(np.clip(round(asd * radius_multiplier), min_radius_px, max_radius_px))
    else:
        dp = distance_transform_edt(~bp)
        asd = float(0.5 * (dp[bt].mean() + dt[bp].mean()))
        rad = int(np.clip(round(asd * radius_multiplier), min_radius_px, max_radius_px))

    fcer = (dt <= rad) if dp is None else ((dt <= rad) | (dp <= rad))
    return asd, fcer


def compute_gt_fixed_band_mask(
    gt_mask: np.ndarray,
    *,
    radius_px: int = 6,
) -> np.ndarray:
    """Compute prediction-independent fixed-radius GT perimeter evaluation band."""
    gt_b = np.asarray(gt_mask, dtype=bool)
    if gt_b.ndim != 2:
        raise ValueError("gt_mask must have 2D shape [H, W]")
    bt = _boundary_pixels(gt_b)
    if not bt.any():
        return np.zeros_like(gt_b)
    dt = distance_transform_edt(~bt)
    return dt <= int(max(1, radius_px))


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log1p(-pc))


def _compute_fcer_region(
    probs: np.ndarray,
    gt_masks: np.ndarray,
    *,
    threshold: float = 0.5,
    radius_multiplier: float = 1.0,
    miss_fcer_radius_px: int | None = None,
) -> tuple[np.ndarray, list[float]]:
    fcer_masks = []
    asd_vals = []
    for idx in range(probs.shape[0]):
        asd, mask = compute_asd_and_fcer_mask(
            probs[idx] >= threshold,
            gt_masks[idx],
            radius_multiplier=radius_multiplier,
            miss_fcer_radius_px=miss_fcer_radius_px,
        )
        fcer_masks.append(mask)
        if math.isfinite(asd):
            asd_vals.append(asd)
    region = np.stack(fcer_masks, axis=0)
    if not region.any():
        region = np.ones_like(gt_masks, dtype=bool)
    return region, asd_vals


def evaluate_fcer_metrics(
    probs: np.ndarray,
    uncertainty: np.ndarray,
    gt_masks: np.ndarray,
    *,
    threshold: float = 0.5,
    radius_multiplier: float = 1.0,
    num_ece_bins: int = 10,
    precomputed_region: tuple[np.ndarray, list[float]] | None = None,
) -> dict[str, float]:
    """Evaluate Brier, NLL, ECE, and uncertainty error-ranking AUROC/AUPRC inside FCER."""
    p_arr = np.asarray(probs, dtype=np.float64)
    u_arr = np.asarray(uncertainty, dtype=np.float64)
    y_arr = np.asarray(gt_masks, dtype=bool)
    if p_arr.shape != y_arr.shape or u_arr.shape != y_arr.shape or p_arr.ndim != 3:
        raise ValueError("probs, uncertainty, gt_masks must share 3D shape [N, H, W]")

    if precomputed_region is not None:
        region, asd_vals = precomputed_region
    else:
        region, asd_vals = _compute_fcer_region(
            p_arr, y_arr, threshold=threshold, radius_multiplier=radius_multiplier
        )

    pf = np.clip(p_arr[region], 1e-6, 1.0 - 1e-6)
    uf = u_arr[region]
    yf = y_arr[region].astype(np.float64)

    brier = float(np.mean((pf - yf) ** 2))
    nll = float(-np.mean(yf * np.log(pf) + (1.0 - yf) * np.log1p(-pf)))

    # Expected Calibration Error inside active perimeter region wrt decision boundary `threshold`
    pred_pos = pf >= threshold
    conf = np.where(pred_pos, pf, 1.0 - pf)
    correct = (pred_pos == (yf > 0.5)).astype(np.float64)
    ece = 0.0
    edges = np.linspace(min(0.5, threshold, 1.0 - threshold), 1.0, num_ece_bins + 1)
    for b_idx in range(num_ece_bins):
        lo, hi = edges[b_idx], edges[b_idx + 1]
        in_bin = (conf >= lo) & (conf <= hi if b_idx == num_ece_bins - 1 else conf < hi)
        if in_bin.any():
            ece += float(in_bin.mean()) * abs(
                float(correct[in_bin].mean()) - float(conf[in_bin].mean())
            )

    # Error-detection AUROC / AUPRC: does uncertainty identify misclassified pixels?
    errors = ((pf >= threshold) != (yf > 0.5)).astype(np.int64)
    if 0 < errors.sum() < errors.size and np.std(uf) > 1e-12:
        err_auroc = float(roc_auc_score(errors, uf))
        err_auprc = float(average_precision_score(errors, uf))
    else:
        err_auroc = float("nan")
        err_auprc = float("nan")

    return {
        "fcer_pixels": float(region.sum()),
        "mean_asd_px": float(np.mean(asd_vals)) if asd_vals else float("nan"),
        "fcer_brier": brier,
        "fcer_nll": nll,
        "fcer_ece": float(ece),
        "fcer_error_auroc": err_auroc,
        "fcer_error_auprc": err_auprc,
    }


def ensemble_predictive_uncertainty(
    member_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ensemble mean probability and mutual-information epistemic uncertainty [B, 1, H, W]."""
    if member_logits.ndim != 5:
        raise ValueError("Expected member_logits shape [M, B, 1, H, W]")
    probs = torch.sigmoid(member_logits).clamp(1e-6, 1.0 - 1e-6)
    mean_p = probs.mean(dim=0)
    total_ent = -(mean_p * torch.log(mean_p) + (1.0 - mean_p) * torch.log1p(-mean_p))
    member_ent = -(probs * torch.log(probs) + (1.0 - probs) * torch.log1p(-probs)).mean(dim=0)
    epistemic_mi = (total_ent - member_ent).clamp_min(0.0)
    return mean_p, epistemic_mi


class DUDESStudentWrapper(nn.Module):
    """Single-pass student predicting calibrated spread logit + boundary epistemic uncertainty."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        uncertainty_hidden: int = 32,
        decouple_uq_head: bool = True,
        feature_channels: int = 0,
        dual_uq_heads: bool = False,
        delta_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.decouple_uq_head = bool(decouple_uq_head)
        self.feature_channels = int(feature_channels)
        self.dual_uq_heads = bool(dual_uq_heads)
        self.delta_scale = float(delta_scale)
        self.last_aux: dict[str, torch.Tensor] = {}

        in_uq_ch = 4 + max(0, self.feature_channels)
        out_uq_ch = 3 if self.dual_uq_heads else 2
        if self.feature_channels > 0 or self.dual_uq_heads:
            # Multi-scale un-detached boundary + representation head: [delta_logit, aleatoric/raw_uq, (epistemic)]
            self.uq_head = nn.Sequential(
                nn.Conv2d(in_uq_ch, uncertainty_hidden, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(min(8, uncertainty_hidden), uncertainty_hidden),
                nn.SiLU(inplace=True),
                nn.Conv2d(
                    uncertainty_hidden,
                    uncertainty_hidden,
                    kernel_size=3,
                    padding=2,
                    dilation=2,
                    bias=False,
                ),
                nn.GroupNorm(min(8, uncertainty_hidden), uncertainty_hidden),
                nn.SiLU(inplace=True),
                nn.Conv2d(
                    uncertainty_hidden, uncertainty_hidden, kernel_size=3, padding=1, bias=False
                ),
                nn.GroupNorm(min(8, uncertainty_hidden), uncertainty_hidden),
                nn.SiLU(inplace=True),
                nn.Conv2d(uncertainty_hidden, out_uq_ch, kernel_size=1),
            )
        else:
            # Legacy 4-channel lightweight head: [delta_logit, raw_log_uq]
            self.uq_head = nn.Sequential(
                nn.Conv2d(4, uncertainty_hidden, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(min(8, uncertainty_hidden), uncertainty_hidden),
                nn.SiLU(inplace=True),
                nn.Conv2d(
                    uncertainty_hidden, uncertainty_hidden, kernel_size=3, padding=1, bias=False
                ),
                nn.GroupNorm(min(8, uncertainty_hidden), uncertainty_hidden),
                nn.SiLU(inplace=True),
                nn.Conv2d(uncertainty_hidden, 2, kernel_size=1),  # [delta_logit, raw_log_uq]
            )
        # Zero-init channel 0 (delta_logit) so student starts cleanly on base_model logits
        out_conv = self.uq_head[-1]
        assert isinstance(out_conv, nn.Conv2d)
        nn.init.zeros_(out_conv.weight[0])
        if out_conv.bias is not None:
            nn.init.zeros_(out_conv.bias[0])

    def forward(self, x: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        raw_out = self.base_model(x, **kwargs)
        feat: torch.Tensor | None = None
        if isinstance(raw_out, dict):
            logits = raw_out["logits"]
            feat = raw_out.get("features")
        elif isinstance(raw_out, tuple):
            logits, feat = raw_out[0], raw_out[1]
        else:
            logits = raw_out
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError(
                f"Expected single-channel logits [B, 1, H, W], got {tuple(logits.shape)}"
            )

        logits_u = logits.detach() if self.decouple_uq_head else logits
        prob = torch.sigmoid(logits_u)
        gx = functional.pad(logits_u[:, :, :, 1:] - logits_u[:, :, :, :-1], (0, 1, 0, 0))
        gy = functional.pad(logits_u[:, :, 1:, :] - logits_u[:, :, :-1, :], (0, 0, 0, 1))
        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
        local_avg = functional.avg_pool2d(prob, kernel_size=5, stride=1, padding=2)
        local_var = (prob - local_avg).abs()

        parts = [logits_u, prob, grad_mag, local_var]
        if self.feature_channels > 0:
            if feat is None or feat.ndim != 4 or feat.shape[1] != self.feature_channels:
                raise ValueError(
                    f"Expected base_model feature map [B, {self.feature_channels}, H, W], got "
                    f"{None if feat is None else tuple(feat.shape)}"
                )
            parts.append(feat.detach() if self.decouple_uq_head else feat)

        uq_in = torch.cat(parts, dim=1)
        out = self.uq_head(uq_in)
        refined_logits = logits + self.delta_scale * out[:, 0:1]
        if self.dual_uq_heads:
            p_ref = torch.sigmoid(
                refined_logits.detach() if self.decouple_uq_head else refined_logits
            ).clamp(1e-6, 1.0 - 1e-6)
            pred_ent = -(p_ref * torch.log(p_ref) + (1.0 - p_ref) * torch.log1p(-p_ref))
            aleatoric_res = functional.softplus(out[:, 1:2])
            epistemic_comp = functional.softplus(out[:, 2:3])
            combined_uq = 0.50 * pred_ent + 0.50 * aleatoric_res + epistemic_comp
            self.last_aux = {
                "pred_entropy": pred_ent,
                "aleatoric_uq": aleatoric_res,
                "epistemic_uq": epistemic_comp,
            }
            return refined_logits, combined_uq
        epistemic_uq = functional.softplus(out[:, 1:2])
        self.last_aux = {"epistemic_uq": epistemic_uq}
        return refined_logits, epistemic_uq


class DUDESDistillationLoss(nn.Module):
    """Joint boundary-weighted distillation from deep ensemble mean + epistemic uncertainty."""

    def __init__(
        self,
        *,
        w_prob: float = 1.0,
        w_uq: float = 1.0,
        fcer_weight: float = 3.0,
        w_rank: float = 0.0,
        w_gt_bce: float = 0.0,
        w_epistemic: float = 0.0,
        rank_margin_scale: float = 8.0,
    ) -> None:
        super().__init__()
        self.w_prob = float(w_prob)
        self.w_uq = float(w_uq)
        self.fcer_weight = float(fcer_weight)
        self.w_rank = float(w_rank)
        self.w_gt_bce = float(w_gt_bce)
        self.w_epistemic = float(w_epistemic)
        self.rank_margin_scale = float(rank_margin_scale)

    def forward(
        self,
        student_logits: torch.Tensor,
        student_uq: torch.Tensor,
        teacher_mean_prob: torch.Tensor,
        teacher_epistemic_uq: torch.Tensor,
        *,
        fcer_region: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        student_epistemic_uq: torch.Tensor | None = None,
        teacher_epistemic_mi: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        weights = (
            1.0 + (self.fcer_weight - 1.0) * fcer_region.to(dtype=student_logits.dtype)
            if fcer_region is not None
            else torch.ones_like(student_logits)
        )
        prob_bce = functional.binary_cross_entropy_with_logits(
            student_logits,
            teacher_mean_prob.clamp(1e-6, 1.0 - 1e-6),
            reduction="none",
        )
        prob_loss = (prob_bce * weights).mean() / weights.mean().clamp_min(1e-6)

        uq_loss_map = functional.smooth_l1_loss(
            torch.log1p(student_uq * 10.0),
            torch.log1p(teacher_epistemic_uq * 10.0),
            reduction="none",
        )
        uq_loss = (uq_loss_map * weights).mean() / weights.mean().clamp_min(1e-6)
        total = self.w_prob * prob_loss + self.w_uq * uq_loss

        gt_bce = student_logits.sum() * 0.0
        if self.w_gt_bce > 0.0 and targets is not None:
            tgt_f = targets.to(dtype=student_logits.dtype)
            gt_bce_map = functional.binary_cross_entropy_with_logits(
                student_logits, tgt_f, reduction="none"
            )
            gt_bce = (gt_bce_map * weights).mean() / weights.mean().clamp_min(1e-6)
            total = total + self.w_gt_bce * gt_bce

        ep_loss = student_logits.sum() * 0.0
        if (
            self.w_epistemic > 0.0
            and student_epistemic_uq is not None
            and teacher_epistemic_mi is not None
        ):
            ep_map = functional.smooth_l1_loss(
                torch.log1p(student_epistemic_uq * 10.0),
                torch.log1p(teacher_epistemic_mi * 10.0),
                reduction="none",
            )
            ep_loss = (ep_map * weights).mean() / weights.mean().clamp_min(1e-6)
            total = total + self.w_epistemic * ep_loss

        rank_loss = student_logits.sum() * 0.0
        if self.w_rank > 0.0 and targets is not None:
            with torch.amp.autocast(student_logits.device.type, enabled=False):
                reg_m = (
                    (fcer_region > 0.5)
                    if fcer_region is not None
                    else torch.ones_like(student_logits, dtype=torch.bool)
                )
                lg_f = student_logits.detach().float()
                y_f = targets.float() > 0.5
                errs = ((lg_f >= 0.0) != y_f) & reg_m
                corrs = ((lg_f >= 0.0) == y_f) & reg_m
                u_f = student_uq.float()
                u_err = u_f[errs]
                u_corr = u_f[corrs]
                if u_err.numel() > 0 and u_corr.numel() > 0:
                    k_max = 192
                    if u_err.numel() > k_max:
                        idx_e = torch.randperm(u_err.numel(), device=u_err.device)[:k_max]
                        u_err = u_err[idx_e]
                    if u_corr.numel() > k_max:
                        idx_c = torch.randperm(u_corr.numel(), device=u_corr.device)[:k_max]
                        u_corr = u_corr[idx_c]
                    diff = u_err.unsqueeze(1) - u_corr.unsqueeze(0)
                    rank_loss = functional.softplus(-diff * self.rank_margin_scale).mean()
                    total = total + self.w_rank * rank_loss

        return {
            "total": total,
            "prob_kl": prob_loss,
            "uq_l1": uq_loss,
            "gt_bce": gt_bce,
            "epistemic_l1": ep_loss,
            "uq_rank": rank_loss,
        }


def _build_event_patches(
    logits: np.ndarray,
    targets: np.ndarray,
    event_ids: Sequence[str],
    event_masks: Sequence[np.ndarray],
) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    ev_patches: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for idx, e_name in enumerate(event_ids):
        reg = event_masks[idx]
        if not reg.any():
            continue
        ev_patches.setdefault(str(e_name), []).append(
            (np.asarray(logits[idx][reg], dtype=np.float64), targets[idx][reg].astype(np.float64))
        )
    return ev_patches


def _fit_grouped_temperature(
    ev_patches: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    fit_events: Sequence[str],
) -> float:
    if not fit_events:
        return 1.0

    def grouped_nll(log_temp: float) -> float:
        temp = math.exp(log_temp)
        per_ev = []
        for ev in fit_events:
            patches = ev_patches.get(ev)
            if not patches:
                continue
            ev_losses = []
            for z0, y in patches:
                z = z0 / temp
                ev_losses.append(
                    float((np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))).mean())
                )
            if ev_losses:
                per_ev.append(float(np.mean(ev_losses)))
        return float(np.mean(per_ev)) if per_ev else 0.0

    opt = minimize_scalar(grouped_nll, bounds=(math.log(0.2), math.log(8.0)), method="bounded")
    return float(math.exp(opt.x))


def _populate_fcer_confidence_metrics(
    metrics: dict[str, float],
    probs: np.ndarray,
    targets: np.ndarray,
    mask_threshold: float,
    *,
    precomputed_region: np.ndarray | None = None,
) -> None:
    if precomputed_region is not None:
        region = precomputed_region
    else:
        region, _ = _compute_fcer_region(probs, targets, threshold=mask_threshold)
    certainty = 1.0 - _binary_entropy(probs) / math.log(2.0)
    certainty_fcer = certainty[region]
    metrics["min_calibrated_confidence"] = float(np.min(certainty_fcer))
    metrics["max_calibrated_confidence"] = float(np.max(certainty_fcer))
    metrics["p05_calibrated_confidence"] = float(np.percentile(certainty_fcer, 5.0))
    metrics["fcer_abstain_fraction_045"] = float(np.mean(certainty_fcer < 0.45))
    metrics["min_calibrated_prob"] = float(np.min(probs))
    metrics["max_calibrated_prob"] = float(np.max(probs))


def calibrate_event_grouped_oof_probs(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    event_ids: Sequence[str],
    *,
    mask_threshold: float = 0.5,
    fixed_masks: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, float, list[float]]:
    """Compute OOF + full-fit event-grouped temperature calibrated probabilities."""
    logits = np.asarray(val_logits, dtype=np.float64)
    targets = np.asarray(val_targets, dtype=bool)
    unique_events = sorted({str(e) for e in event_ids})
    event_strs = [str(e) for e in event_ids]
    if fixed_masks is not None:
        event_masks = [np.asarray(fixed_masks[i], dtype=bool) for i in range(logits.shape[0])]
    else:
        logit_cut = math.log(mask_threshold / max(1e-6, 1.0 - mask_threshold))
        base_pred = logits >= logit_cut
        event_masks = [
            compute_asd_and_fcer_mask(base_pred[i], targets[i])[1] for i in range(logits.shape[0])
        ]
    ev_patches = _build_event_patches(logits, targets, event_strs, event_masks)
    temp_star = _fit_grouped_temperature(ev_patches, unique_events)
    if len(unique_events) >= 2:
        n_folds = min(5, len(unique_events))
        fold_of_ev = {ev: idx % n_folds for idx, ev in enumerate(unique_events)}
        probs_oof = np.empty_like(logits, dtype=np.float64)
        fold_temps: list[float] = []
        for f_idx in range(n_folds):
            train_evs = [ev for ev in unique_events if fold_of_ev[ev] != f_idx]
            temp_f = _fit_grouped_temperature(ev_patches, train_evs)
            fold_temps.append(temp_f)
            for idx, ev_name in enumerate(event_strs):
                if fold_of_ev[ev_name] == f_idx:
                    probs_oof[idx] = 1.0 / (
                        1.0 + np.exp(-np.clip(logits[idx] / temp_f, -40.0, 40.0))
                    )
        return probs_oof, temp_star, fold_temps
    probs_full = 1.0 / (1.0 + np.exp(-np.clip(logits / temp_star, -40.0, 40.0)))
    return probs_full, temp_star, []


def fit_event_grouped_temperature_and_contract(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    event_ids: Sequence[str],
    *,
    binding: dict[str, str],
    val_paths: Sequence[Path],
    student_uq: np.ndarray | None = None,
    tau_iou: float = 0.5,
    mask_threshold: float = 0.5,
    fixed_region: tuple[np.ndarray, list[float]] | None = None,
) -> dict[str, Any]:
    """Fit out-of-fold + deployable event-grouped temperature in FCER bound to `wfd_calibration_fit_contract_v1`."""
    logits = np.asarray(val_logits, dtype=np.float64)
    targets = np.asarray(val_targets, dtype=bool)
    if len(event_ids) != logits.shape[0]:
        raise ValueError("event_ids length must match batch count of val_logits")

    unique_events = sorted({str(e) for e in event_ids})
    event_strs = [str(e) for e in event_ids]
    logit_cut = math.log(mask_threshold / max(1e-6, 1.0 - mask_threshold))
    base_pred = logits >= logit_cut
    if fixed_region is not None:
        region_stack, asd_vals = fixed_region
        event_masks = [region_stack[i] for i in range(logits.shape[0])]
        pre_region: tuple[np.ndarray, list[float]] = (region_stack, list(asd_vals))
    else:
        asd_and_masks = [
            compute_asd_and_fcer_mask(base_pred[i], targets[i]) for i in range(logits.shape[0])
        ]
        event_masks = [m for _, m in asd_and_masks]
        region_stack = np.stack(event_masks, axis=0)
        if not region_stack.any():
            region_stack = np.ones_like(targets, dtype=bool)
        pre_region = (
            region_stack,
            [asd for asd, _ in asd_and_masks if math.isfinite(asd)],
        )
    ev_patches = _build_event_patches(logits, targets, event_strs, event_masks)

    temp_star = _fit_grouped_temperature(ev_patches, unique_events)
    probs_in_sample = 1.0 / (1.0 + np.exp(-np.clip(logits / temp_star, -40.0, 40.0)))

    oof_evaluated = len(unique_events) >= 2
    oof_fold_temps: list[float] = []
    if oof_evaluated:
        n_folds = min(5, len(unique_events))
        fold_of_ev = {ev: idx % n_folds for idx, ev in enumerate(unique_events)}
        probs_oof = np.empty_like(logits, dtype=np.float64)
        for f_idx in range(n_folds):
            train_evs = [ev for ev in unique_events if fold_of_ev[ev] != f_idx]
            temp_f = _fit_grouped_temperature(ev_patches, train_evs)
            oof_fold_temps.append(temp_f)
            for idx, ev_name in enumerate(event_strs):
                if fold_of_ev[ev_name] == f_idx:
                    probs_oof[idx] = 1.0 / (
                        1.0 + np.exp(-np.clip(logits[idx] / temp_f, -40.0, 40.0))
                    )
        probs_eval = probs_oof
    else:
        probs_eval = probs_in_sample

    if fixed_region is not None:
        eval_pre: tuple[np.ndarray, list[float]] | None = pre_region
        in_pre: tuple[np.ndarray, list[float]] | None = pre_region
    else:
        eval_pre = pre_region if np.array_equal(probs_eval >= mask_threshold, base_pred) else None
        in_pre = (
            pre_region if np.array_equal(probs_in_sample >= mask_threshold, base_pred) else None
        )

    uq_eval = (
        np.asarray(student_uq, dtype=np.float64)
        if student_uq is not None
        else _binary_entropy(probs_eval)
    )
    metrics_cal = evaluate_fcer_metrics(
        probs_eval, uq_eval, targets, threshold=mask_threshold, precomputed_region=eval_pre
    )
    _populate_fcer_confidence_metrics(
        metrics_cal,
        probs_eval,
        targets,
        mask_threshold,
        precomputed_region=eval_pre[0] if eval_pre is not None else None,
    )

    uq_in_sample = (
        np.asarray(student_uq, dtype=np.float64)
        if student_uq is not None
        else _binary_entropy(probs_in_sample)
    )
    metrics_in_sample = evaluate_fcer_metrics(
        probs_in_sample, uq_in_sample, targets, threshold=mask_threshold, precomputed_region=in_pre
    )
    _populate_fcer_confidence_metrics(
        metrics_in_sample,
        probs_in_sample,
        targets,
        mask_threshold,
        precomputed_region=in_pre[0] if in_pre is not None else None,
    )

    contract = fit_contract(
        binding,
        list(val_paths),
        tau_iou=tau_iou,
        mask_threshold=mask_threshold,
    )
    return {
        "schema": "wfd_fcer_dudes_calibration_v1",
        "temperature": temp_star,
        "oof_evaluated": oof_evaluated,
        "oof_fold_temperatures": oof_fold_temps,
        "fcer_metrics": metrics_cal,
        "in_sample_fcer_metrics": metrics_in_sample,
        "fit_contract": contract,
    }


def fit_omega_band_card_calibrator(
    probs: np.ndarray,
    uncertainty: np.ndarray,
    targets: np.ndarray,
    event_ids: Sequence[str],
    band_mask: np.ndarray,
    *,
    brier_good_cutoff: float = 0.08,
    n_splits: int = 5,
    stratify_empty_band: bool = False,
    include_extended_features: bool = False,
    conformal_risk_alphas: Sequence[float] = (0.08, 0.10, 0.12),
) -> dict[str, Any]:
    """Fit L2-Platt card-level calibrator over Omega_band with optional empty/active stratification & CRC."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    p_arr = np.asarray(probs, dtype=np.float64)
    u_arr = np.asarray(uncertainty, dtype=np.float64)
    y_arr = np.asarray(targets, dtype=bool)
    b_arr = np.asarray(band_mask, dtype=bool)
    n = int(p_arr.shape[0])
    if n == 0 or len(event_ids) != n:
        raise ValueError("probs and event_ids must be non-empty with equal length")

    feat_names = (
        ["mean_u", "q95_u", "mean_entropy", "band_area_log", "max_prob", "is_empty_band"]
        if include_extended_features
        else ["mean_u", "q95_u", "is_empty_band"]
    )
    n_feats = len(feat_names)
    feats = np.zeros((n, n_feats), dtype=np.float64)
    has_band_arr = np.zeros((n,), dtype=bool)
    y_card = np.zeros((n,), dtype=np.int64)
    brier_vals = np.zeros((n,), dtype=np.float64)
    ev_arr = np.asarray([str(e) for e in event_ids], dtype=object)

    for i in range(n):
        m_i = b_arr[i]
        has_band = bool(m_i.any()) and bool((p_arr[i] >= 0.5).any())
        has_band_arr[i] = has_band
        vals = u_arr[i][m_i] if has_band else u_arr[i].reshape(-1)
        pf = np.clip(p_arr[i][m_i] if has_band else p_arr[i].reshape(-1), 1e-6, 1.0 - 1e-6)
        yf = (y_arr[i][m_i] if has_band else y_arr[i].reshape(-1)).astype(np.float64)
        brier_i = float(np.mean((pf - yf) ** 2))
        brier_vals[i] = brier_i
        y_card[i] = 1 if brier_i <= float(brier_good_cutoff) else 0
        if include_extended_features:
            ent_vals = -(pf * np.log(pf) + (1.0 - pf) * np.log1p(-pf))
            feats[i, 0] = float(np.mean(vals))
            feats[i, 1] = float(np.percentile(vals, 95.0))
            feats[i, 2] = float(np.mean(ent_vals))
            feats[i, 3] = math.log1p(float(m_i.sum())) if has_band else 0.0
            feats[i, 4] = float(np.max(pf))
            feats[i, 5] = 0.0 if has_band else 1.0
        else:
            feats[i, 0] = float(np.mean(vals))
            feats[i, 1] = float(np.percentile(vals, 95.0))
            feats[i, 2] = 0.0 if has_band else 1.0

    def _fit_pred_lr(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray) -> np.ndarray:
        if x_tr.shape[0] == 0 or len(np.unique(y_tr)) < 2:
            fill = 0.5 if x_tr.shape[0] == 0 else float(np.clip(np.mean(y_tr), 0.02, 0.98))
            return np.full((x_va.shape[0],), fill, dtype=np.float64)
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(x_tr, y_tr)
        return clf.predict_proba(x_va)[:, 1]

    def _ece_5bin(p_vec: np.ndarray, y_vec: np.ndarray) -> float:
        bins = np.linspace(0.0, 1.0, 6)
        ece_v = 0.0
        for b_i in range(5):
            lo, hi = bins[b_i], bins[b_i + 1]
            in_b = (p_vec >= lo) & (p_vec <= hi if b_i == 4 else p_vec < hi)
            if in_b.any():
                ece_v += float(in_b.mean()) * abs(
                    float(y_vec[in_b].mean()) - float(p_vec[in_b].mean())
                )
        return float(ece_v)

    unique_ev = sorted({str(e) for e in event_ids})
    k = min(int(n_splits), len(unique_ev))
    oof_conf = np.zeros((n,), dtype=np.float64)
    use_cols = slice(0, n_feats - 1) if stratify_empty_band else slice(0, n_feats)

    if k >= 2:
        gkf = GroupKFold(n_splits=k)
        for tr_idx, va_idx in gkf.split(feats, y_card, groups=ev_arr):
            if not stratify_empty_band:
                oof_conf[va_idx] = _fit_pred_lr(feats[tr_idx], y_card[tr_idx], feats[va_idx])
            else:
                for band_state in (True, False):
                    tr_s = tr_idx[has_band_arr[tr_idx] == band_state]
                    va_s = va_idx[has_band_arr[va_idx] == band_state]
                    if va_s.size == 0:
                        continue
                    if tr_s.size >= 8 and len(np.unique(y_card[tr_s])) >= 2:
                        oof_conf[va_s] = _fit_pred_lr(
                            feats[tr_s, use_cols], y_card[tr_s], feats[va_s, use_cols]
                        )
                    else:
                        # Fall back smoothly if stratum lacks positives/negatives in training fold
                        oof_conf[va_s] = (
                            float(np.clip(np.mean(y_card[tr_s]), 0.02, 0.98))
                            if tr_s.size > 0
                            else _fit_pred_lr(feats[tr_idx], y_card[tr_idx], feats[va_idx])[
                                has_band_arr[va_idx] == band_state
                            ]
                        )
    else:
        oof_conf[:] = float(np.clip(np.mean(y_card), 0.05, 0.95))

    deploy_coef = [0.0] * n_feats
    deploy_intercept = 0.0
    if len(np.unique(y_card)) >= 2:
        full_clf = LogisticRegression(C=1.0, max_iter=500)
        full_clf.fit(feats, y_card)
        deploy_coef = [float(v) for v in full_clf.coef_[0].tolist()]
        deploy_intercept = float(full_clf.intercept_[0])

    strata_deploy: dict[str, Any] = {}
    if stratify_empty_band:
        for s_name, band_state in (("active_band", True), ("empty_band", False)):
            mask_s = has_band_arr == band_state
            if mask_s.any() and len(np.unique(y_card[mask_s])) >= 2:
                s_clf = LogisticRegression(C=1.0, max_iter=500)
                s_clf.fit(feats[mask_s, use_cols], y_card[mask_s])
                strata_deploy[s_name] = {
                    "n_samples": int(mask_s.sum()),
                    "positive_rate": float(np.mean(y_card[mask_s])),
                    "oof_ece": _ece_5bin(oof_conf[mask_s], y_card[mask_s]),
                    "coef": [float(v) for v in s_clf.coef_[0].tolist()],
                    "intercept": float(s_clf.intercept_[0]),
                }

    oof_ece = _ece_5bin(oof_conf, y_card)

    # Strictly nested, event-grouped OOF Split-Conformal Risk Control (Angelopoulos et al.)
    # Bounded monotone loss per event e: L_e(tau) = mean_{i in e}(brier_i * 1[conf_i >= tau]) in [0, 1].
    # Finite-sample UCB uses independent event count n_ev_tr (NOT correlated card count n_tr).
    crc_reports: dict[str, Any] = {}
    if k >= 2 and conformal_risk_alphas:
        gkf_crc = GroupKFold(n_splits=k)
        tau_grid = np.linspace(0.05, 0.95, 91)
        # Precompute strictly nested per-fold (c_tr_inner_oof, c_va) once per outer fold.
        nested_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for tr_idx, va_idx in gkf_crc.split(feats, y_card, groups=ev_arr):
            ev_tr = ev_arr[tr_idx]
            u_ev_tr = np.unique(ev_tr)
            k_in = min(int(n_splits), int(u_ev_tr.size))
            c_tr_in = np.zeros((tr_idx.size,), dtype=np.float64)
            if k_in >= 2:
                gkf_in = GroupKFold(n_splits=k_in)
                for in_tr, in_va in gkf_in.split(feats[tr_idx], y_card[tr_idx], groups=ev_tr):
                    if not stratify_empty_band:
                        c_tr_in[in_va] = _fit_pred_lr(
                            feats[tr_idx[in_tr]], y_card[tr_idx[in_tr]], feats[tr_idx[in_va]]
                        )
                    else:
                        for band_state in (True, False):
                            itr_s = in_tr[has_band_arr[tr_idx[in_tr]] == band_state]
                            iva_s = in_va[has_band_arr[tr_idx[in_va]] == band_state]
                            if iva_s.size == 0:
                                continue
                            if itr_s.size >= 8 and len(np.unique(y_card[tr_idx[itr_s]])) >= 2:
                                c_tr_in[iva_s] = _fit_pred_lr(
                                    feats[tr_idx[itr_s], use_cols],
                                    y_card[tr_idx[itr_s]],
                                    feats[tr_idx[iva_s], use_cols],
                                )
                            else:
                                c_tr_in[iva_s] = (
                                    float(np.clip(np.mean(y_card[tr_idx[itr_s]]), 0.02, 0.98))
                                    if itr_s.size > 0
                                    else _fit_pred_lr(
                                        feats[tr_idx[in_tr]],
                                        y_card[tr_idx[in_tr]],
                                        feats[tr_idx[iva_s]],
                                    )
                                )
            else:
                c_tr_in[:] = float(np.clip(np.mean(y_card[tr_idx]), 0.05, 0.95))

            if not stratify_empty_band:
                c_va = _fit_pred_lr(feats[tr_idx], y_card[tr_idx], feats[va_idx])
            else:
                c_va = np.zeros((va_idx.size,), dtype=np.float64)
                for band_state in (True, False):
                    tr_s = tr_idx[has_band_arr[tr_idx] == band_state]
                    va_local = np.nonzero(has_band_arr[va_idx] == band_state)[0]
                    if va_local.size == 0:
                        continue
                    va_s = va_idx[va_local]
                    if tr_s.size >= 8 and len(np.unique(y_card[tr_s])) >= 2:
                        c_va[va_local] = _fit_pred_lr(
                            feats[tr_s, use_cols], y_card[tr_s], feats[va_s, use_cols]
                        )
                    else:
                        c_va[va_local] = (
                            float(np.clip(np.mean(y_card[tr_s]), 0.02, 0.98))
                            if tr_s.size > 0
                            else _fit_pred_lr(feats[tr_idx], y_card[tr_idx], feats[va_s])
                        )
            nested_folds.append((tr_idx, va_idx, c_tr_in, c_va))

        for alpha in conformal_risk_alphas:
            alpha_f = float(alpha)
            oof_accept = np.zeros((n,), dtype=bool)
            fold_taus: list[float] = []
            fold_n_ev: list[int] = []
            for tr_idx, va_idx, c_tr, c_va in nested_folds:
                b_tr = brier_vals[tr_idx]
                ev_tr = ev_arr[tr_idx]
                u_ev_tr = np.unique(ev_tr)
                n_ev_tr = float(u_ev_tr.size)
                fold_n_ev.append(int(u_ev_tr.size))
                ev_masks = [ev_tr == e for e in u_ev_tr]
                chosen_tau = float(tau_grid[-1])
                for cand_t in tau_grid:
                    acc_tr = c_tr >= float(cand_t)
                    # Monotone event-level bounded loss: mean accepted Brier loss per event.
                    ev_losses = [
                        float(np.mean(b_tr[m_e] * acc_tr[m_e].astype(np.float64)))
                        for m_e in ev_masks
                    ]
                    risk_ucb = (float(sum(ev_losses)) + 1.0) / (n_ev_tr + 1.0)
                    if risk_ucb <= alpha_f:
                        chosen_tau = float(cand_t)
                        break
                fold_taus.append(chosen_tau)
                oof_accept[va_idx] = c_va >= chosen_tau
            acc_count = int(oof_accept.sum())
            ev_oof_risks = [
                float(np.mean(brier_vals[ev_arr == e] * oof_accept[ev_arr == e].astype(np.float64)))
                for e in unique_ev
            ]
            crc_reports[f"alpha_{alpha_f:.2f}"] = {
                "alpha": alpha_f,
                "crc_granularity": "event_grouped_nested_oof",
                "mean_train_events": float(np.mean(fold_n_ev)),
                "mean_oof_tau": float(np.mean(fold_taus)),
                "oof_abstain_fraction": float(1.0 - (acc_count / max(1, n))),
                "oof_accepted_fraction": float(acc_count / max(1, n)),
                "oof_event_mean_risk": float(np.mean(ev_oof_risks)) if ev_oof_risks else 0.0,
                "oof_accepted_mean_brier": float(np.mean(brier_vals[oof_accept]))
                if acc_count > 0
                else 0.0,
                "oof_accepted_pass_rate": float(np.mean(y_card[oof_accept]))
                if acc_count > 0
                else 0.0,
            }

    return {
        "schema": "wfd_omega_band_l2_platt_v1",
        "features": feat_names,
        "stratified_empty_band": bool(stratify_empty_band),
        "strata": strata_deploy,
        "brier_good_cutoff": float(brier_good_cutoff),
        "n_samples": n,
        "n_events": len(unique_ev),
        "positive_rate": float(np.mean(y_card)),
        "mean_card_brier": float(np.mean(brier_vals)),
        "oof_card_brier": float(np.mean((oof_conf - y_card.astype(np.float64)) ** 2)),
        "oof_card_ece": float(oof_ece),
        "oof_min_confidence": float(np.min(oof_conf)),
        "oof_p10_confidence": float(np.percentile(oof_conf, 10.0)),
        "oof_max_confidence": float(np.max(oof_conf)),
        "oof_abstain_fraction_035": float(np.mean(oof_conf < 0.35)),
        "oof_abstain_fraction_045": float(np.mean(oof_conf < 0.45)),
        "breaks_045_abstain_gate": bool(float(np.min(oof_conf)) < 0.45),
        "conformal_risk_control": crc_reports,
        "coef": deploy_coef,
        "intercept": deploy_intercept,
    }


def dudes_card_to_ml_live_metrics(
    card_confidence: float,
    *,
    mean_entropy: float,
    member_disagreement: float,
    mean_margin: float,
    abstain_below: float = 0.45,
    calibrator_id: str = "omega_band_l2_platt_v1",
    product_id: str = "dudes_single_pass_v1",
    n_members: int = 1,
) -> dict[str, Any]:
    """Emit strict `ml_live_metrics_v1` payload for `wildfire_front.incident.pipeline`."""
    conf = float(min(1.0, max(0.0, float(card_confidence))))
    return {
        "schema": "ml_live_metrics_v1",
        "confidence": conf,
        "abstain": bool(conf < float(abstain_below)),
        "mean_entropy": float(mean_entropy),
        "member_disagreement": float(member_disagreement),
        "mean_margin": float(mean_margin),
        "calibrator_id": str(calibrator_id),
        "product_id": str(product_id),
        "n_members": int(n_members),
    }


__all__ = [
    "DUDESDistillationLoss",
    "DUDESStudentWrapper",
    "calibrate_event_grouped_oof_probs",
    "compute_asd_and_fcer_mask",
    "compute_gt_fixed_band_mask",
    "dudes_card_to_ml_live_metrics",
    "ensemble_predictive_uncertainty",
    "evaluate_fcer_metrics",
    "fit_event_grouped_temperature_and_contract",
    "fit_omega_band_card_calibrator",
]
