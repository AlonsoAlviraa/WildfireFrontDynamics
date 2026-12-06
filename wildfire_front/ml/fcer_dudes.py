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
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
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
    if not bp.any():
        asd = float(max_radius_px)
    else:
        dp = distance_transform_edt(~bp)
        dt = distance_transform_edt(~bt)
        asd = float(0.5 * (dp[bt].mean() + dt[bp].mean()))

    rad = int(np.clip(round(asd * radius_multiplier), min_radius_px, max_radius_px))
    yy, xx = np.ogrid[-rad : rad + 1, -rad : rad + 1]
    struct = (xx * xx + yy * yy) <= (rad * rad)
    fcer = binary_dilation(bt, structure=struct) | binary_dilation(bp, structure=struct)
    return asd, fcer


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log1p(-pc))


def evaluate_fcer_metrics(
    probs: np.ndarray,
    uncertainty: np.ndarray,
    gt_masks: np.ndarray,
    *,
    threshold: float = 0.5,
    radius_multiplier: float = 1.0,
    num_ece_bins: int = 10,
) -> dict[str, float]:
    """Evaluate Brier, NLL, ECE, and uncertainty error-ranking AUROC/AUPRC inside FCER."""
    p_arr = np.asarray(probs, dtype=np.float64)
    u_arr = np.asarray(uncertainty, dtype=np.float64)
    y_arr = np.asarray(gt_masks, dtype=bool)
    if p_arr.shape != y_arr.shape or u_arr.shape != y_arr.shape or p_arr.ndim != 3:
        raise ValueError("probs, uncertainty, gt_masks must share 3D shape [N, H, W]")

    fcer_masks = []
    asd_vals = []
    for idx in range(p_arr.shape[0]):
        asd, mask = compute_asd_and_fcer_mask(
            p_arr[idx] >= threshold, y_arr[idx], radius_multiplier=radius_multiplier
        )
        fcer_masks.append(mask)
        if math.isfinite(asd):
            asd_vals.append(asd)

    region = np.stack(fcer_masks, axis=0)
    if not region.any():
        region = np.ones_like(y_arr, dtype=bool)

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
            ece += float(in_bin.mean()) * abs(float(correct[in_bin].mean()) - float(conf[in_bin].mean()))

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


def ensemble_predictive_uncertainty(member_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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

    def __init__(self, base_model: nn.Module, *, uncertainty_hidden: int = 32) -> None:
        super().__init__()
        self.base_model = base_model
        # Refines single-pass logits + spatial uncertainty head from (logit, |grad_logit|, local_var)
        self.uq_head = nn.Sequential(
            nn.Conv2d(4, uncertainty_hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, uncertainty_hidden), uncertainty_hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(uncertainty_hidden, uncertainty_hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, uncertainty_hidden), uncertainty_hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(uncertainty_hidden, 2, kernel_size=1),  # [delta_logit, raw_log_uq]
        )

    def forward(self, x: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        raw_out = self.base_model(x, **kwargs)
        logits = raw_out["logits"] if isinstance(raw_out, dict) else raw_out
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError(f"Expected single-channel logits [B, 1, H, W], got {tuple(logits.shape)}")

        prob = torch.sigmoid(logits)
        gx = functional.pad(logits[:, :, :, 1:] - logits[:, :, :, :-1], (0, 1, 0, 0))
        gy = functional.pad(logits[:, :, 1:, :] - logits[:, :, :-1, :], (0, 0, 0, 1))
        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
        local_avg = functional.avg_pool2d(prob, kernel_size=5, stride=1, padding=2)
        local_var = (prob - local_avg).abs()

        uq_in = torch.cat((logits, prob, grad_mag, local_var), dim=1)
        out = self.uq_head(uq_in)
        refined_logits = logits + 0.25 * out[:, 0:1]
        epistemic_uq = functional.softplus(out[:, 1:2])
        return refined_logits, epistemic_uq


class DUDESDistillationLoss(nn.Module):
    """Joint boundary-weighted distillation from deep ensemble mean + epistemic uncertainty."""

    def __init__(self, *, w_prob: float = 1.0, w_uq: float = 1.0, fcer_weight: float = 3.0) -> None:
        super().__init__()
        self.w_prob = w_prob
        self.w_uq = w_uq
        self.fcer_weight = fcer_weight

    def forward(
        self,
        student_logits: torch.Tensor,
        student_uq: torch.Tensor,
        teacher_mean_prob: torch.Tensor,
        teacher_epistemic_uq: torch.Tensor,
        *,
        fcer_region: torch.Tensor | None = None,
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
        return {"total": total, "prob_kl": prob_loss, "uq_l1": uq_loss}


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
) -> dict[str, Any]:
    """Fit temperature balancing events equally in FCER and bind to `wfd_calibration_fit_contract_v1`."""
    logits = np.asarray(val_logits, dtype=np.float64)
    targets = np.asarray(val_targets, dtype=bool)
    if len(event_ids) != logits.shape[0]:
        raise ValueError("event_ids length must match batch count of val_logits")

    unique_events = sorted(set(event_ids))
    logit_cut = math.log(mask_threshold / max(1e-6, 1.0 - mask_threshold))
    event_masks = [
        compute_asd_and_fcer_mask(logits[i] >= logit_cut, targets[i])[1] for i in range(logits.shape[0])
    ]

    def grouped_nll(log_temp: float) -> float:
        temp = math.exp(log_temp)
        per_ev = []
        for ev in unique_events:
            ev_losses = []
            for idx, e_name in enumerate(event_ids):
                if e_name != ev:
                    continue
                reg = event_masks[idx]
                if not reg.any():
                    continue
                z = logits[idx][reg] / temp
                y = targets[idx][reg].astype(np.float64)
                ev_losses.append(float((np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))).mean()))
            if ev_losses:
                per_ev.append(float(np.mean(ev_losses)))
        return float(np.mean(per_ev)) if per_ev else 0.0

    opt = minimize_scalar(grouped_nll, bounds=(math.log(0.2), math.log(8.0)), method="bounded")
    temp_star = float(math.exp(opt.x))
    probs_cal = 1.0 / (1.0 + np.exp(-np.clip(logits / temp_star, -40.0, 40.0)))
    uq_eval = (
        np.asarray(student_uq, dtype=np.float64)
        if student_uq is not None
        else _binary_entropy(probs_cal)
    )
    metrics_cal = evaluate_fcer_metrics(probs_cal, uq_eval, targets, threshold=mask_threshold)
    metrics_cal["min_calibrated_confidence"] = float(np.min(probs_cal))
    metrics_cal["max_calibrated_confidence"] = float(np.max(probs_cal))

    contract = fit_contract(
        binding,
        list(val_paths),
        tau_iou=tau_iou,
        mask_threshold=mask_threshold,
    )
    return {
        "schema": "wfd_fcer_dudes_calibration_v1",
        "temperature": temp_star,
        "fcer_metrics": metrics_cal,
        "fit_contract": contract,
    }


__all__ = [
    "DUDESDistillationLoss",
    "DUDESStudentWrapper",
    "compute_asd_and_fcer_mask",
    "ensemble_predictive_uncertainty",
    "evaluate_fcer_metrics",
    "fit_event_grouped_temperature_and_contract",
]
