"""Track 2 v2 small-fire & observable size-stratified calibration utilities.

Addresses the two largest Track 2 gaps relative to E1:
1. Small-fire (<500 positive px) AP deficit (~0.08-0.11 vs 0.44-0.56 on large fires) via
   zero-leakage sample weighting computed strictly from pre-step active fire detections (ch 39)
   paired with Focal + asymmetric Tversky + TSDF loss.
2. Size-regime miscalibration via grouped event-OOF temperature & threshold calibration
   stratified strictly by observable pre-step active-fire pixel count.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional

from wildfire_front.ml.wsts_utae_ar_physics import calibrate_temperature_and_area_threshold

SIZE_BUCKET_NAMES: tuple[str, ...] = ("small", "medium", "large")


def observable_size_bucket(obs_fire_pixels: float) -> str:
    """Assign calibration bucket strictly from observable pre-step active-fire pixels."""
    px = float(obs_fire_pixels)
    if px < 500.0:
        return "small"
    if px < 2000.0:
        return "medium"
    return "large"


def observable_fire_size_pixels(
    observations: torch.Tensor,
    *,
    active_fire_channel: int = 39,
    raw_active_fire_channel: int = -1,
) -> torch.Tensor:
    """Count observable pre-step active-fire pixels per sample (strictly causal, zero target use)."""
    if observations.ndim == 5:
        frame = observations[:, -1]
    elif observations.ndim == 4:
        frame = observations
    else:
        raise ValueError(f"Expected 4D or 5D observations, got {tuple(observations.shape)}")

    ch_count = int(frame.shape[1])
    if ch_count == 23:
        af = torch.nan_to_num(frame[:, raw_active_fire_channel], nan=0.0) > 0.0
    elif 0 <= int(active_fire_channel) < ch_count:
        af = torch.nan_to_num(frame[:, int(active_fire_channel)], nan=0.0) > 0.5
    else:
        raise ValueError(
            f"active_fire_channel={active_fire_channel} out of bounds for ch={ch_count}"
        )
    return af.flatten(1).sum(dim=1).to(dtype=torch.float32)


def observable_fire_size_weights(
    observations: torch.Tensor,
    *,
    active_fire_channel: int = 39,
    pivot_pixels: float = 500.0,
    min_weight: float = 0.4,
    max_weight: float = 3.0,
    normalize: bool = True,
) -> torch.Tensor:
    """Compute inverse-sqrt small-fire sample weights from pre-step ch 39 counts only."""
    obs_px = observable_fire_size_pixels(
        observations, active_fire_channel=active_fire_channel
    )
    raw = torch.sqrt(float(pivot_pixels) / torch.clamp(obs_px, min=16.0))
    weights = torch.clamp(raw, min=float(min_weight), max=float(max_weight))
    if normalize and weights.numel() > 0:
        weights = weights / weights.mean().clamp_min(1e-6)
    return weights


class SmallFireAwareLoss(nn.Module):
    """Per-sample observable-weighted Focal + Tversky + TSDF loss for WSTS v2."""

    def __init__(
        self,
        *,
        loss_mode: str = "focal_tversky",
        bce_pos_weight: float = 10.0,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        tversky_weight: float = 0.35,
        tversky_alpha: float = 0.35,
        tversky_beta: float = 0.65,
        tsdf_weight: float = 0.05,
        active_fire_channel: int = 39,
        size_pivot_pixels: float = 500.0,
        min_sample_weight: float = 0.4,
        max_sample_weight: float = 3.0,
    ) -> None:
        super().__init__()
        if loss_mode not in {"focal_tversky", "bce_tsdf"}:
            raise ValueError(f"Unsupported loss_mode={loss_mode!r}; expected 'focal_tversky' or 'bce_tsdf'")
        self.loss_mode = str(loss_mode)
        self.bce_pos_weight = float(bce_pos_weight)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.tversky_weight = float(tversky_weight)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.tsdf_weight = float(tsdf_weight)
        self.active_fire_channel = int(active_fire_channel)
        self.size_pivot_pixels = float(size_pivot_pixels)
        self.min_sample_weight = float(min_sample_weight)
        self.max_sample_weight = float(max_sample_weight)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        sample_weights: torch.Tensor | None = None,
        observations: torch.Tensor | None = None,
        tsdf_pred: torch.Tensor | None = None,
        tsdf_target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if sample_weights is None:
            if observations is not None:
                sample_weights = observable_fire_size_weights(
                    observations,
                    active_fire_channel=self.active_fire_channel,
                    pivot_pixels=self.size_pivot_pixels,
                    min_weight=self.min_sample_weight,
                    max_weight=self.max_sample_weight,
                ).to(device=logits.device)
            else:
                sample_weights = torch.ones((logits.shape[0],), device=logits.device, dtype=torch.float32)
        else:
            sample_weights = sample_weights.to(device=logits.device, dtype=torch.float32).reshape(-1)

        with torch.amp.autocast(logits.device.type, enabled=False):
            lg_f = logits[:, 0].float() if logits.ndim == 4 else logits.float()
            tgt_f = targets[:, 0].float() if targets.ndim == 4 else targets.float()
            w_norm = sample_weights / sample_weights.sum().clamp_min(1e-6)

            if self.loss_mode == "bce_tsdf":
                pw_t = torch.tensor([self.bce_pos_weight], device=lg_f.device, dtype=torch.float32)
                bce_per = functional.binary_cross_entropy_with_logits(
                    lg_f, tgt_f, pos_weight=pw_t, reduction="none"
                ).mean(dim=(-2, -1))
                total = (w_norm * bce_per).sum()
            else:
                bce = functional.binary_cross_entropy_with_logits(lg_f, tgt_f, reduction="none")
                prob = torch.sigmoid(lg_f)
                pt = prob * tgt_f + (1.0 - prob) * (1.0 - tgt_f)
                alpha_t = torch.where(tgt_f > 0.5, self.focal_alpha, 1.0 - self.focal_alpha)
                focal_per = (alpha_t * (1.0 - pt).clamp_min(1e-6).pow(self.focal_gamma) * bce).mean(dim=(-2, -1))
                total = (w_norm * focal_per).sum()

                if self.tversky_weight > 0.0:
                    tp = (prob * tgt_f).sum(dim=(-2, -1))
                    fp = (prob * (1.0 - tgt_f)).sum(dim=(-2, -1))
                    fn = ((1.0 - prob) * tgt_f).sum(dim=(-2, -1))
                    tv = (tp + 1.0) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + 1.0)
                    total = total + self.tversky_weight * (w_norm * (1.0 - tv)).sum()

            if tsdf_pred is not None and tsdf_target is not None and self.tsdf_weight > 0.0:
                p_tsdf = tsdf_pred[:, 0].float() if tsdf_pred.ndim == 4 else tsdf_pred.float()
                t_tsdf = tsdf_target[:, 0].float() if tsdf_target.ndim == 4 else tsdf_target.float()
                sl1_per = functional.smooth_l1_loss(p_tsdf, t_tsdf, reduction="none").mean(dim=(-2, -1))
                total = total + self.tsdf_weight * (w_norm * sl1_per).sum()
        return total


def _binary_ece(probs: np.ndarray, targets: np.ndarray, *, n_bins: int = 10) -> float:
    if probs.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(probs.size)
    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        in_bin = (probs >= lo) & (probs <= hi if b_idx == n_bins - 1 else probs < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(targets[in_bin].mean()) - float(probs[in_bin].mean()))
    return float(ece)


def _assign_balanced_event_folds(
    event_ids: Sequence[str],
    sample_sizes: np.ndarray,
    n_folds: int,
) -> dict[str, int]:
    """Deterministically group unique events into balanced OOF folds."""
    totals: dict[str, int] = {}
    for ev, n_px in zip(event_ids, sample_sizes, strict=True):
        totals[str(ev)] = totals.get(str(ev), 0) + int(n_px)
    ordered = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
    k = max(2, min(int(n_folds), len(ordered)))
    fold_loads = [0] * k
    fold_of_event: dict[str, int] = {}
    for ev, load in ordered:
        f = min(range(k), key=lambda idx: (fold_loads[idx], idx))
        fold_of_event[ev] = f
        fold_loads[f] += load
    return fold_of_event


def fit_observable_size_stratified_oof_calibration(
    sample_logits: Sequence[np.ndarray],
    sample_targets: Sequence[np.ndarray],
    sample_obs_fire_pixels: Sequence[float],
    sample_event_ids: Sequence[str],
    *,
    n_folds: int = 5,
    area_ratio_bounds: tuple[float, float] = (0.85, 1.15),
    min_bucket_pos_pixels: int = 25,
) -> dict[str, Any]:
    """Fit 5-fold event-grouped OOF temperature & threshold stratified strictly by ch 39 size."""
    n = len(sample_logits)
    if not (len(sample_targets) == len(sample_obs_fire_pixels) == len(sample_event_ids) == n):
        raise ValueError("All sample sequences must have equal length")
    if n == 0:
        raise ValueError("Cannot calibrate empty sample sequence")

    buckets = [observable_size_bucket(px) for px in sample_obs_fire_pixels]
    logits_flat = [np.asarray(lg, dtype=np.float64).reshape(-1) for lg in sample_logits]
    targets_flat = [(np.asarray(t, dtype=np.float64).reshape(-1) > 0.5).astype(np.float64) for t in sample_targets]
    sizes = np.array([int(x.size) for x in logits_flat], dtype=np.int64)
    unique_events = sorted({str(e) for e in sample_event_ids})

    oof_probs: list[np.ndarray] = [np.empty(0, dtype=np.float64)] * n
    oof_preds: list[np.ndarray] = [np.empty(0, dtype=bool)] * n
    oof_buckets_used = list(buckets)

    if len(unique_events) >= 2:
        ev_folds = _assign_balanced_event_folds(sample_event_ids, sizes, n_folds)
        k_folds = max(ev_folds.values()) + 1
        for f_id in range(k_folds):
            tr_idx = [i for i, ev in enumerate(sample_event_ids) if ev_folds[str(ev)] != f_id]
            va_idx = [i for i, ev in enumerate(sample_event_ids) if ev_folds[str(ev)] == f_id]
            if not tr_idx or not va_idx:
                continue
            tr_all_l = np.concatenate([logits_flat[i] for i in tr_idx])
            tr_all_t = np.concatenate([targets_flat[i] for i in tr_idx])
            global_cal = calibrate_temperature_and_area_threshold(
                tr_all_l, tr_all_t, area_ratio_bounds=area_ratio_bounds
            )
            bucket_cals: dict[str, dict[str, float]] = {}
            for b_name in SIZE_BUCKET_NAMES:
                b_tr = [i for i in tr_idx if buckets[i] == b_name]
                if not b_tr:
                    bucket_cals[b_name] = global_cal
                    continue
                b_l = np.concatenate([logits_flat[i] for i in b_tr])
                b_t = np.concatenate([targets_flat[i] for i in b_tr])
                if int(b_t.sum()) < int(min_bucket_pos_pixels):
                    bucket_cals[b_name] = global_cal
                else:
                    bucket_cals[b_name] = calibrate_temperature_and_area_threshold(
                        b_l, b_t, area_ratio_bounds=area_ratio_bounds
                    )
            for i in va_idx:
                cal = bucket_cals[buckets[i]]
                t_val = max(1e-3, float(cal["temperature"]))
                tau_val = float(cal["threshold"])
                p = 1.0 / (1.0 + np.exp(-np.clip(logits_flat[i] / t_val, -40.0, 40.0)))
                oof_probs[i] = p
                oof_preds[i] = p >= tau_val
    else:
        global_cal = calibrate_temperature_and_area_threshold(
            np.concatenate(logits_flat), np.concatenate(targets_flat), area_ratio_bounds=area_ratio_bounds
        )
        t_val = max(1e-3, float(global_cal["temperature"]))
        tau_val = float(global_cal["threshold"])
        for i in range(n):
            p = 1.0 / (1.0 + np.exp(-np.clip(logits_flat[i] / t_val, -40.0, 40.0)))
            oof_probs[i] = p
            oof_preds[i] = p >= tau_val

    all_p = np.concatenate(oof_probs)
    all_pred = np.concatenate(oof_preds)
    all_t = np.concatenate(targets_flat)
    pos = float(all_t.sum())
    pred_pos = float(all_pred.sum())
    tp = float(np.logical_and(all_pred, all_t > 0.5).sum())
    oof_f1 = (2.0 * tp) / max(1.0, pred_pos + pos) if pos > 0 else 0.0
    oof_iou = tp / max(1.0, pred_pos + pos - tp) if pos > 0 else 0.0
    oof_brier = float(np.mean((all_p - all_t) ** 2))
    oof_ece = _binary_ece(all_p, all_t)

    per_bucket_oof: dict[str, dict[str, float | int]] = {}
    full_bucket_params: dict[str, dict[str, float]] = {}
    all_l_full = np.concatenate(logits_flat)
    full_global = calibrate_temperature_and_area_threshold(
        all_l_full, all_t, area_ratio_bounds=area_ratio_bounds
    )
    for b_name in SIZE_BUCKET_NAMES:
        b_idx = [i for i, bk in enumerate(oof_buckets_used) if bk == b_name]
        if not b_idx:
            full_bucket_params[b_name] = full_global
            per_bucket_oof[b_name] = {"samples": 0, "positive_pixels": 0, "oof_f1": 0.0, "oof_iou": 0.0, "oof_brier": 0.0}
            continue
        bp = np.concatenate([oof_probs[i] for i in b_idx])
        bpr = np.concatenate([oof_preds[i] for i in b_idx])
        bt = np.concatenate([targets_flat[i] for i in b_idx])
        bl = np.concatenate([logits_flat[i] for i in b_idx])
        bpos = float(bt.sum())
        bpred = float(bpr.sum())
        btp = float(np.logical_and(bpr, bt > 0.5).sum())
        per_bucket_oof[b_name] = {
            "samples": len(b_idx),
            "positive_pixels": int(bpos),
            "oof_f1": (2.0 * btp) / max(1.0, bpred + bpos) if bpos > 0 else 0.0,
            "oof_iou": btp / max(1.0, bpred + bpos - btp) if bpos > 0 else 0.0,
            "oof_brier": float(np.mean((bp - bt) ** 2)),
            "oof_area_ratio": bpred / max(1.0, bpos) if bpos > 0 else 1.0,
        }
        full_bucket_params[b_name] = (
            calibrate_temperature_and_area_threshold(bl, bt, area_ratio_bounds=area_ratio_bounds)
            if int(bpos) >= int(min_bucket_pos_pixels)
            else full_global
        )

    return {
        "schema": "wfd_wsts_obs_size_oof_cal_v1",
        "stratification_source": "observable_prestep_ch39",
        "unique_events": len(unique_events),
        "n_folds_used": max(1, min(int(n_folds), len(unique_events))) if len(unique_events) >= 2 else 1,
        "oof_f1": float(oof_f1),
        "oof_iou": float(oof_iou),
        "oof_brier": float(oof_brier),
        "oof_ece": float(oof_ece),
        "oof_area_ratio": float(pred_pos / max(1.0, pos)) if pos > 0 else 1.0,
        "per_bucket_oof": per_bucket_oof,
        "deployment_global_calibration": full_global,
        "deployment_bucket_calibration": full_bucket_params,
        "uncertainty_interval_computed": False,
    }


__all__ = [
    "SIZE_BUCKET_NAMES",
    "SmallFireAwareLoss",
    "fit_observable_size_stratified_oof_calibration",
    "observable_fire_size_pixels",
    "observable_fire_size_weights",
    "observable_size_bucket",
]
