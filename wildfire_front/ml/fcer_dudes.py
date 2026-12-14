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

    def __init__(
        self,
        base_model: nn.Module,
        *,
        uncertainty_hidden: int = 32,
        decouple_uq_head: bool = True,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.decouple_uq_head = bool(decouple_uq_head)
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
        # Zero-init channel 0 (delta_logit) so student starts cleanly on base_model logits
        out_conv = self.uq_head[-1]
        assert isinstance(out_conv, nn.Conv2d)
        nn.init.zeros_(out_conv.weight[0])
        if out_conv.bias is not None:
            nn.init.zeros_(out_conv.bias[0])

    def forward(self, x: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        raw_out = self.base_model(x, **kwargs)
        logits = raw_out["logits"] if isinstance(raw_out, dict) else raw_out
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError(f"Expected single-channel logits [B, 1, H, W], got {tuple(logits.shape)}")

        logits_u = logits.detach() if self.decouple_uq_head else logits
        prob = torch.sigmoid(logits_u)
        gx = functional.pad(logits_u[:, :, :, 1:] - logits_u[:, :, :, :-1], (0, 1, 0, 0))
        gy = functional.pad(logits_u[:, :, 1:, :] - logits_u[:, :, :-1, :], (0, 0, 0, 1))
        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
        local_avg = functional.avg_pool2d(prob, kernel_size=5, stride=1, padding=2)
        local_var = (prob - local_avg).abs()

        uq_in = torch.cat((logits_u, prob, grad_mag, local_var), dim=1)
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
                ev_losses.append(float((np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))).mean()))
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
        event_masks = [compute_asd_and_fcer_mask(base_pred[i], targets[i])[1] for i in range(logits.shape[0])]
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
                    probs_oof[idx] = 1.0 / (1.0 + np.exp(-np.clip(logits[idx] / temp_f, -40.0, 40.0)))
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
        asd_and_masks = [compute_asd_and_fcer_mask(base_pred[i], targets[i]) for i in range(logits.shape[0])]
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
                    probs_oof[idx] = 1.0 / (1.0 + np.exp(-np.clip(logits[idx] / temp_f, -40.0, 40.0)))
        probs_eval = probs_oof
    else:
        probs_eval = probs_in_sample

    if fixed_region is not None:
        eval_pre: tuple[np.ndarray, list[float]] | None = pre_region
        in_pre: tuple[np.ndarray, list[float]] | None = pre_region
    else:
        eval_pre = pre_region if np.array_equal(probs_eval >= mask_threshold, base_pred) else None
        in_pre = pre_region if np.array_equal(probs_in_sample >= mask_threshold, base_pred) else None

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
) -> dict[str, Any]:
    """Fit L2-Platt card-level calibrator over Omega_band features [mean_u, q95_u, is_empty_band]."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    p_arr = np.asarray(probs, dtype=np.float64)
    u_arr = np.asarray(uncertainty, dtype=np.float64)
    y_arr = np.asarray(targets, dtype=bool)
    b_arr = np.asarray(band_mask, dtype=bool)
    n = int(p_arr.shape[0])
    if n == 0 or len(event_ids) != n:
        raise ValueError("probs and event_ids must be non-empty with equal length")

    feats = np.zeros((n, 3), dtype=np.float64)
    y_card = np.zeros((n,), dtype=np.int64)
    ev_arr = np.asarray([str(e) for e in event_ids], dtype=object)

    for i in range(n):
        m_i = b_arr[i]
        has_band = bool(m_i.any()) and (bool(y_arr[i].any()) or bool((p_arr[i] >= 0.5).any()))
        vals = u_arr[i][m_i] if has_band else u_arr[i].reshape(-1)
        feats[i, 0] = float(np.mean(vals))
        feats[i, 1] = float(np.percentile(vals, 95.0))
        feats[i, 2] = 0.0 if has_band else 1.0
        pf = np.clip(p_arr[i][m_i] if has_band else p_arr[i].reshape(-1), 1e-6, 1.0 - 1e-6)
        yf = (y_arr[i][m_i] if has_band else y_arr[i].reshape(-1)).astype(np.float64)
        brier_i = float(np.mean((pf - yf) ** 2))
        y_card[i] = 1 if brier_i <= float(brier_good_cutoff) else 0

    unique_ev = sorted({str(e) for e in event_ids})
    k = min(int(n_splits), len(unique_ev))
    oof_conf = np.zeros((n,), dtype=np.float64)
    if k >= 2:
        gkf = GroupKFold(n_splits=k)
        for tr_idx, va_idx in gkf.split(feats, y_card, groups=ev_arr):
            y_tr = y_card[tr_idx]
            if len(np.unique(y_tr)) < 2:
                oof_conf[va_idx] = float(np.clip(np.mean(y_tr), 0.05, 0.95))
            else:
                clf = LogisticRegression(C=1.0, max_iter=500)
                clf.fit(feats[tr_idx], y_tr)
                oof_conf[va_idx] = clf.predict_proba(feats[va_idx])[:, 1]
    else:
        oof_conf[:] = float(np.clip(np.mean(y_card), 0.05, 0.95))

    deploy_coef = [0.0, 0.0, 0.0]
    deploy_intercept = 0.0
    if len(np.unique(y_card)) >= 2:
        full_clf = LogisticRegression(C=1.0, max_iter=500)
        full_clf.fit(feats, y_card)
        deploy_coef = [float(v) for v in full_clf.coef_[0].tolist()]
        deploy_intercept = float(full_clf.intercept_[0])

    # Event-grouped ECE across 5 bins
    bins = np.linspace(0.0, 1.0, 6)
    oof_ece = 0.0
    for b_i in range(5):
        lo, hi = bins[b_i], bins[b_i + 1]
        in_b = (oof_conf >= lo) & (oof_conf <= hi if b_i == 4 else oof_conf < hi)
        if in_b.any():
            oof_ece += float(in_b.mean()) * abs(float(y_card[in_b].mean()) - float(oof_conf[in_b].mean()))

    return {
        "schema": "wfd_omega_band_l2_platt_v1",
        "features": ["mean_u", "q95_u", "is_empty_band"],
        "brier_good_cutoff": float(brier_good_cutoff),
        "n_samples": n,
        "n_events": len(unique_ev),
        "positive_rate": float(np.mean(y_card)),
        "oof_card_brier": float(np.mean((oof_conf - y_card.astype(np.float64)) ** 2)),
        "oof_card_ece": float(oof_ece),
        "oof_min_confidence": float(np.min(oof_conf)),
        "oof_p10_confidence": float(np.percentile(oof_conf, 10.0)),
        "oof_max_confidence": float(np.max(oof_conf)),
        "oof_abstain_fraction_045": float(np.mean(oof_conf < 0.45)),
        "breaks_045_abstain_gate": bool(float(np.min(oof_conf)) < 0.45),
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
