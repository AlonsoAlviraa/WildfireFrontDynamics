"""Track 2 v2 small-fire & observable size-stratified calibration utilities.

Addresses the two largest Track 2 gaps relative to E1:
1. Small-fire (<500 positive px) AP deficit (~0.08-0.11 vs 0.44-0.56 on large fires) via
   zero-leakage sample weighting computed strictly from pre-step active fire detections (ch 39)
   paired with Focal + asymmetric Tversky + TSDF loss.
2. Size-regime miscalibration via grouped event-OOF temperature & threshold calibration
   stratified strictly by observable pre-step active-fire pixel count.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize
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
    empty_tile_weight: float = 1.0,
    min_weight: float = 0.4,
    max_weight: float = 3.0,
    normalize: bool = True,
) -> torch.Tensor:
    """Compute inverse-sqrt small-fire weights from pre-step ch 39 counts, pinning empty tiles."""
    obs_px = observable_fire_size_pixels(observations, active_fire_channel=active_fire_channel)
    raw = torch.sqrt(float(pivot_pixels) / torch.clamp(obs_px, min=16.0))
    weights = torch.clamp(raw, min=float(min_weight), max=float(max_weight))
    weights = torch.where(
        obs_px <= 0.5, torch.full_like(weights, float(empty_tile_weight)), weights
    )
    if normalize and weights.numel() > 0:
        weights = weights / weights.mean().clamp_min(1e-6)
    return weights


class SmallFireAwareLoss(nn.Module):
    """Per-sample observable-weighted BCE+TSDF or Focal+Tversky+SoftDice loss for WSTS v2.2."""

    def __init__(
        self,
        *,
        loss_mode: str = "bce_tsdf",
        bce_pos_weight: float = 10.0,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        tversky_weight: float = 0.0,
        tversky_alpha: float = 0.35,
        tversky_beta: float = 0.65,
        soft_dice_weight: float = 0.0,
        tsdf_weight: float = 0.02,
        active_fire_channel: int = 39,
        size_pivot_pixels: float = 75.0,
        empty_tile_weight: float = 1.0,
        min_sample_weight: float = 0.75,
        max_sample_weight: float = 2.0,
    ) -> None:
        super().__init__()
        if loss_mode not in {"focal_tversky", "bce_tsdf"}:
            raise ValueError(
                f"Unsupported loss_mode={loss_mode!r}; expected 'focal_tversky' or 'bce_tsdf'"
            )
        self.loss_mode = str(loss_mode)
        self.bce_pos_weight = float(bce_pos_weight)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.tversky_weight = float(tversky_weight)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.soft_dice_weight = float(soft_dice_weight)
        self.tsdf_weight = float(tsdf_weight)
        self.active_fire_channel = int(active_fire_channel)
        self.size_pivot_pixels = float(size_pivot_pixels)
        self.empty_tile_weight = float(empty_tile_weight)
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
                    empty_tile_weight=self.empty_tile_weight,
                    min_weight=self.min_sample_weight,
                    max_weight=self.max_sample_weight,
                ).to(device=logits.device)
            else:
                sample_weights = torch.ones(
                    (logits.shape[0],), device=logits.device, dtype=torch.float32
                )
        else:
            sample_weights = sample_weights.to(device=logits.device, dtype=torch.float32).reshape(
                -1
            )

        with torch.amp.autocast(logits.device.type, enabled=False):
            lg_f = logits[:, 0].float() if logits.ndim == 4 else logits.float()
            tgt_f = targets[:, 0].float() if targets.ndim == 4 else targets.float()
            w_norm = sample_weights / sample_weights.sum().clamp_min(1e-6)
            prob = torch.sigmoid(lg_f)
            has_pos = (tgt_f.sum(dim=(-2, -1)) > 0.5).to(dtype=lg_f.dtype)
            pos_w_sum = (w_norm * has_pos).sum().clamp_min(1e-6)

            if self.loss_mode == "bce_tsdf":
                pw_t = torch.tensor([self.bce_pos_weight], device=lg_f.device, dtype=torch.float32)
                bce_per = functional.binary_cross_entropy_with_logits(
                    lg_f, tgt_f, pos_weight=pw_t, reduction="none"
                ).mean(dim=(-2, -1))
                total = (w_norm * bce_per).sum()
            else:
                bce = functional.binary_cross_entropy_with_logits(lg_f, tgt_f, reduction="none")
                pt = prob * tgt_f + (1.0 - prob) * (1.0 - tgt_f)
                alpha_t = torch.where(tgt_f > 0.5, self.focal_alpha, 1.0 - self.focal_alpha)
                focal_per = (alpha_t * (1.0 - pt).clamp_min(1e-6).pow(self.focal_gamma) * bce).mean(
                    dim=(-2, -1)
                )
                total = (w_norm * focal_per).sum()

                if self.tversky_weight > 0.0:
                    tp = (prob * tgt_f).sum(dim=(-2, -1))
                    fp = (prob * (1.0 - tgt_f)).sum(dim=(-2, -1))
                    fn = ((1.0 - prob) * tgt_f).sum(dim=(-2, -1))
                    tv = (tp + 1.0) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + 1.0)
                    total = total + self.tversky_weight * (
                        (w_norm * has_pos * (1.0 - tv)).sum() / pos_w_sum
                    )

            if self.soft_dice_weight > 0.0:
                tp_d = (prob * tgt_f).sum(dim=(-2, -1))
                den_d = (prob + tgt_f).sum(dim=(-2, -1))
                dice = (2.0 * tp_d + 1.0) / (den_d + 1.0)
                total = total + self.soft_dice_weight * (
                    (w_norm * has_pos * (1.0 - dice)).sum() / pos_w_sum
                )

            if tsdf_pred is not None and tsdf_target is not None and self.tsdf_weight > 0.0:
                p_tsdf = tsdf_pred[:, 0].float() if tsdf_pred.ndim == 4 else tsdf_pred.float()
                t_tsdf = tsdf_target[:, 0].float() if tsdf_target.ndim == 4 else tsdf_target.float()
                sl1_per = functional.smooth_l1_loss(p_tsdf, t_tsdf, reduction="none").mean(
                    dim=(-2, -1)
                )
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
    targets_flat = [
        (np.asarray(t, dtype=np.float64).reshape(-1) > 0.5).astype(np.float64)
        for t in sample_targets
    ]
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
            np.concatenate(logits_flat),
            np.concatenate(targets_flat),
            area_ratio_bounds=area_ratio_bounds,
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
            per_bucket_oof[b_name] = {
                "samples": 0,
                "positive_pixels": 0,
                "oof_f1": 0.0,
                "oof_iou": 0.0,
                "oof_brier": 0.0,
            }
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
        "n_folds_used": max(1, min(int(n_folds), len(unique_events)))
        if len(unique_events) >= 2
        else 1,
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


def make_hann_window_2d(tile_size: int) -> np.ndarray:
    """Create strictly positive 2D cosine-Hann feathering weights [tile_size, tile_size]."""
    n = int(tile_size)
    axis = 0.5 * (1.0 - np.cos(2.0 * np.pi * (np.arange(n, dtype=np.float64) + 0.5) / float(n)))
    w2d = np.outer(axis, axis)
    return np.clip(w2d, 1e-3, 1.0).astype(np.float32)


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def evaluate_model_tiled_hann_overlap(
    scene: torch.Tensor,
    infer_tiles_fn: Callable[[torch.Tensor], np.ndarray],
    *,
    tile_size: int = 128,
    tile_overlap: float = 0.5,
    tile_batch_size: int = 64,
    pad_value: float = 0.0,
) -> np.ndarray:
    """Run overlapping Hann-blended tiled inference on [1, T, C, H, W] -> full scene logits [H, W]."""
    _, _, _, height, width = scene.shape
    ts = int(tile_size)
    pad_h = max(0, ts - height)
    pad_w = max(0, ts - width)
    work = (
        functional.pad(scene[0], (0, pad_w, 0, pad_h), value=float(pad_value))
        if (pad_h or pad_w)
        else scene[0]
    )
    _, _, h_work, w_work = work.shape

    stride = (
        ts if float(tile_overlap) <= 0.0 else max(1, int(round(ts * (1.0 - float(tile_overlap)))))
    )
    y_starts = _tile_starts(h_work, ts, stride)
    x_starts = _tile_starts(w_work, ts, stride)
    coords = [(top, left) for top in y_starts for left in x_starts]
    win_2d = (
        make_hann_window_2d(ts)
        if float(tile_overlap) > 0.0
        else np.ones((ts, ts), dtype=np.float32)
    )

    accum = np.zeros((h_work, w_work), dtype=np.float64)
    wsum = np.zeros((h_work, w_work), dtype=np.float64)
    bs = max(1, int(tile_batch_size))
    for s_idx in range(0, len(coords), bs):
        chunk = coords[s_idx : s_idx + bs]
        batch_t = torch.stack(
            [work[:, :, top : top + ts, left : left + ts] for top, left in chunk], dim=0
        ).contiguous()
        tile_logits = infer_tiles_fn(batch_t)
        for loc_i, (top, left) in enumerate(chunk):
            accum[top : top + ts, left : left + ts] += (
                tile_logits[loc_i].astype(np.float64) * win_2d
            )
            wsum[top : top + ts, left : left + ts] += win_2d
    stitched = accum / np.maximum(wsum, 1e-6)
    return stitched[:height, :width].astype(np.float32)


def fit_affine_platt_and_sm_ef1(
    sample_logits: Sequence[np.ndarray],
    sample_targets: Sequence[np.ndarray],
    sample_event_ids: Sequence[str],
    *,
    l2_reg: float = 1e-4,
) -> dict[str, Any]:
    """Fit VAL-only 2-param affine Platt (a, b) + EMQM & SM-EF1 thresholds (no TEST leakage)."""
    logits = np.concatenate([np.asarray(x, dtype=np.float64).reshape(-1) for x in sample_logits])
    targets = np.concatenate(
        [
            (np.asarray(y, dtype=np.float64).reshape(-1) > 0.5).astype(np.float64)
            for y in sample_targets
        ]
    )
    if logits.size == 0 or targets.sum() == 0:
        return {
            "schema": "wfd_wsts_affine_platt_sm_ef1_v1",
            "scale_a": 1.0,
            "bias_b": 0.0,
            "tau_emqm": 0.5,
            "tau_sm_ef1": 0.5,
            "val_area_ratio_raw_05": 1.0,
            "val_area_ratio_emqm": 1.0,
            "val_area_ratio_sm_ef1": 1.0,
            "val_macro_f1_raw_05": 0.0,
            "val_macro_f1_emqm": 0.0,
            "val_macro_f1_sm_ef1": 0.0,
            "val_micro_f1_sm_ef1": 0.0,
            "val_ece_raw": 0.0,
            "val_ece_platt": 0.0,
        }

    p_raw = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

    def nll_ab(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        z = a * logits + b
        loss = np.maximum(z, 0.0) - z * targets + np.log1p(np.exp(-np.abs(z)))
        return float(loss.mean() + float(l2_reg) * ((a - 1.0) ** 2 + b * b))

    res = minimize(
        nll_ab, np.array([1.0, 0.0]), bounds=[(0.1, 10.0), (-12.0, 12.0)], method="L-BFGS-B"
    )
    a_star, b_star = float(res.x[0]), float(res.x[1])
    p_cal = 1.0 / (1.0 + np.exp(-np.clip(a_star * logits + b_star, -40.0, 40.0)))

    ev_probs: dict[str, list[np.ndarray]] = {}
    ev_raws: dict[str, list[np.ndarray]] = {}
    ev_tgts: dict[str, list[np.ndarray]] = {}
    for lg_i, tg_i, ev in zip(sample_logits, sample_targets, sample_event_ids, strict=True):
        l_f = np.asarray(lg_i, dtype=np.float64).reshape(-1)
        t_f = np.asarray(tg_i, dtype=np.float64).reshape(-1) > 0.5
        p_i = 1.0 / (1.0 + np.exp(-np.clip(a_star * l_f + b_star, -40.0, 40.0)))
        ev_k = str(ev)
        ev_raws.setdefault(ev_k, []).append(l_f)
        ev_probs.setdefault(ev_k, []).append(p_i)
        ev_tgts.setdefault(ev_k, []).append(t_f)
    ev_pairs = [
        (np.concatenate(ev_probs[e]), np.concatenate(ev_tgts[e]))
        for e in sorted(ev_probs)
        if np.concatenate(ev_tgts[e]).any()
    ]

    pos_tot = float(targets.sum())
    target_mass = float(p_cal.sum())
    taus = np.unique(
        np.concatenate(
            (
                np.linspace(0.05, 0.90, 86),
                np.quantile(
                    p_cal,
                    np.clip(
                        1.0 - (pos_tot / logits.size) * np.linspace(0.7, 1.3, 21), 1e-4, 1.0 - 1e-4
                    ),
                ),
            )
        )
    )
    best_emqm = (float("inf"), 0.5, 0.0, 1.0)
    best_sm = (-1.0, 0.5, 0.0, 0.0, 1.0)

    def _eval_tau(prob_vec: np.ndarray, tau: float) -> tuple[float, float, float]:
        pr = prob_vec >= tau
        tp = float(np.logical_and(pr, targets > 0.5).sum())
        pred_a = float(pr.sum())
        micro_f1 = (2.0 * tp) / max(1.0, pred_a + pos_tot)
        ar = pred_a / max(1.0, pos_tot)
        return micro_f1, ar, pred_a

    for tau in taus:
        tau_f = float(tau)
        micro_f1, ar, pred_a = _eval_tau(p_cal, tau_f)
        ev_f1s = []
        for ep, et in ev_pairs:
            pr_e = ep >= tau_f
            tp_e = float(np.logical_and(pr_e, et).sum())
            ev_f1s.append((2.0 * tp_e) / max(1.0, float(pr_e.sum()) + float(et.sum())))
        macro_f1 = float(np.mean(ev_f1s)) if ev_f1s else micro_f1
        mass_err = abs(pred_a - target_mass)
        if mass_err < best_emqm[0]:
            best_emqm = (mass_err, tau_f, macro_f1, ar)
        if 0.85 <= ar <= 1.15 and macro_f1 > best_sm[0]:
            best_sm = (macro_f1, tau_f, macro_f1, micro_f1, ar)

    if best_sm[0] < 0.0:
        _, tau_f1, mac_f1, mic_f1, ar_s = max(
            (
                (
                    -abs(_eval_tau(p_cal, float(t))[1] - 1.0),
                    float(t),
                    _eval_tau(p_cal, float(t))[0],
                    _eval_tau(p_cal, float(t))[0],
                    _eval_tau(p_cal, float(t))[1],
                )
                for t in taus
            ),
            key=lambda row: row[0],
        )
    else:
        _, tau_f1, mac_f1, mic_f1, ar_s = best_sm

    _, raw_ar05, _ = _eval_tau(p_raw, 0.5)
    raw_f1s_ev = []
    for e in sorted(ev_raws):
        t_e = np.concatenate(ev_tgts[e])
        if not t_e.any():
            continue
        pr_r = np.concatenate(ev_raws[e]) >= 0.0
        tp_r = float(np.logical_and(pr_r, t_e).sum())
        raw_f1s_ev.append((2.0 * tp_r) / max(1.0, float(pr_r.sum()) + float(t_e.sum())))

    return {
        "schema": "wfd_wsts_affine_platt_sm_ef1_v1",
        "scale_a": a_star,
        "bias_b": b_star,
        "tau_emqm": best_emqm[1],
        "tau_sm_ef1": tau_f1,
        "val_area_ratio_raw_05": raw_ar05,
        "val_area_ratio_emqm": best_emqm[3],
        "val_area_ratio_sm_ef1": ar_s,
        "val_macro_f1_raw_05": float(np.mean(raw_f1s_ev)) if raw_f1s_ev else 0.0,
        "val_macro_f1_emqm": best_emqm[2],
        "val_macro_f1_sm_ef1": mac_f1,
        "val_micro_f1_sm_ef1": mic_f1,
        "val_ece_raw": _binary_ece(p_raw, targets),
        "val_ece_platt": _binary_ece(p_cal, targets),
    }


def apply_size_stratified_affine_platt(
    sample_logits: Sequence[np.ndarray],
    sample_obs_fire_pixels: Sequence[float],
    cal_params: dict[str, Any],
    *,
    threshold_key: str = "tau_sm_ef1",
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Apply pre-fitted observable pre-step ch39 size-stratified Affine Platt & threshold."""
    if len(sample_logits) != len(sample_obs_fire_pixels):
        raise ValueError("sample_logits and sample_obs_fire_pixels must have equal length")
    global_cal = cal_params["global"]
    buckets_cal = cal_params.get("buckets", {})
    probs_out: list[np.ndarray] = []
    preds_out: list[np.ndarray] = []
    for lg_i, obs_px in zip(sample_logits, sample_obs_fire_pixels, strict=True):
        b_name = observable_size_bucket(float(obs_px))
        cfg = buckets_cal.get(b_name, global_cal)
        a_v = float(cfg["scale_a"])
        b_v = float(cfg["bias_b"])
        tau_v = float(cfg.get(threshold_key, cfg.get("tau_sm_ef1", 0.5)))
        lg_arr = np.asarray(lg_i, dtype=np.float64)
        p_arr = 1.0 / (1.0 + np.exp(-np.clip(a_v * lg_arr + b_v, -40.0, 40.0)))
        probs_out.append(p_arr)
        preds_out.append(p_arr >= tau_v)
    return probs_out, preds_out


def fit_size_stratified_affine_platt_sm_ef1(
    sample_logits: Sequence[np.ndarray],
    sample_targets: Sequence[np.ndarray],
    sample_obs_fire_pixels: Sequence[float],
    sample_event_ids: Sequence[str],
    *,
    min_bucket_pos_pixels: int = 200,
    shrinkage_prior_pos: float = 500.0,
    l2_reg: float = 1e-4,
) -> dict[str, Any]:
    """Fit VAL-only size-stratified Affine Platt (a_b, b_b, tau_b) strictly on observable ch39 buckets."""
    n = len(sample_logits)
    if not (len(sample_targets) == len(sample_obs_fire_pixels) == len(sample_event_ids) == n):
        raise ValueError("All sample sequences must have equal length")
    global_cal = fit_affine_platt_and_sm_ef1(
        sample_logits, sample_targets, sample_event_ids, l2_reg=l2_reg
    )
    if n == 0:
        buckets_empty = {
            b_name: {
                "scale_a": float(global_cal["scale_a"]),
                "bias_b": float(global_cal["bias_b"]),
                "tau_emqm": float(global_cal["tau_emqm"]),
                "tau_sm_ef1": float(global_cal["tau_sm_ef1"]),
                "positive_pixels": 0,
                "samples": 0,
                "shrinkage_weight": 0.0,
                "used_fallback": True,
            }
            for b_name in SIZE_BUCKET_NAMES
        }
        return {
            "schema": "wfd_wsts_size_stratified_affine_platt_v1",
            "stratification_source": "observable_prestep_ch39",
            "global": global_cal,
            "buckets": buckets_empty,
            "val_area_ratio_sm_ef1": 1.0,
            "val_area_ratio_emqm": 1.0,
            "val_macro_f1_sm_ef1": 0.0,
            "val_micro_f1_sm_ef1": 0.0,
            "val_ece_platt": 0.0,
        }

    buckets = [observable_size_bucket(float(px)) for px in sample_obs_fire_pixels]
    targets_flat = [(np.asarray(t, dtype=np.float64).reshape(-1) > 0.5) for t in sample_targets]
    bucket_params: dict[str, dict[str, Any]] = {}
    prior_p = max(0.0, float(shrinkage_prior_pos))
    for b_name in SIZE_BUCKET_NAMES:
        b_idx = [i for i, bk in enumerate(buckets) if bk == b_name]
        pos_b = int(sum(int(targets_flat[i].sum()) for i in b_idx))
        if not b_idx or pos_b < int(min_bucket_pos_pixels):
            bucket_params[b_name] = {
                "scale_a": float(global_cal["scale_a"]),
                "bias_b": float(global_cal["bias_b"]),
                "tau_emqm": float(global_cal["tau_emqm"]),
                "tau_sm_ef1": float(global_cal["tau_sm_ef1"]),
                "positive_pixels": pos_b,
                "samples": len(b_idx),
                "shrinkage_weight": 0.0,
                "used_fallback": True,
            }
            continue
        b_cal = fit_affine_platt_and_sm_ef1(
            [sample_logits[i] for i in b_idx],
            [sample_targets[i] for i in b_idx],
            [sample_event_ids[i] for i in b_idx],
            l2_reg=l2_reg,
        )
        w = float(pos_b / (pos_b + prior_p)) if prior_p > 0.0 else 1.0
        bucket_params[b_name] = {
            "scale_a": float(w * b_cal["scale_a"] + (1.0 - w) * global_cal["scale_a"]),
            "bias_b": float(w * b_cal["bias_b"] + (1.0 - w) * global_cal["bias_b"]),
            "tau_emqm": float(w * b_cal["tau_emqm"] + (1.0 - w) * global_cal["tau_emqm"]),
            "tau_sm_ef1": float(w * b_cal["tau_sm_ef1"] + (1.0 - w) * global_cal["tau_sm_ef1"]),
            "positive_pixels": pos_b,
            "samples": len(b_idx),
            "shrinkage_weight": w,
            "used_fallback": False,
        }

    cal_bundle: dict[str, Any] = {
        "schema": "wfd_wsts_size_stratified_affine_platt_v1",
        "stratification_source": "observable_prestep_ch39",
        "global": global_cal,
        "buckets": bucket_params,
    }
    probs_sm, preds_sm = apply_size_stratified_affine_platt(
        [np.asarray(x, dtype=np.float64).reshape(-1) for x in sample_logits],
        sample_obs_fire_pixels,
        cal_bundle,
        threshold_key="tau_sm_ef1",
    )
    _, preds_emqm = apply_size_stratified_affine_platt(
        [np.asarray(x, dtype=np.float64).reshape(-1) for x in sample_logits],
        sample_obs_fire_pixels,
        cal_bundle,
        threshold_key="tau_emqm",
    )
    all_t = np.concatenate(targets_flat)
    all_p = np.concatenate(probs_sm)
    all_pr_sm = np.concatenate(preds_sm)
    all_pr_emqm = np.concatenate(preds_emqm)
    pos_tot = float(all_t.sum())
    tp_sm = float(np.logical_and(all_pr_sm, all_t).sum())
    pred_sm_area = float(all_pr_sm.sum())
    micro_f1_sm = (2.0 * tp_sm) / max(1.0, pred_sm_area + pos_tot) if pos_tot > 0 else 0.0
    ev_preds: dict[str, list[np.ndarray]] = {}
    ev_tgts: dict[str, list[np.ndarray]] = {}
    for pr_i, tg_i, ev_i in zip(preds_sm, targets_flat, sample_event_ids, strict=True):
        ek = str(ev_i)
        ev_preds.setdefault(ek, []).append(pr_i)
        ev_tgts.setdefault(ek, []).append(tg_i)
    ev_f1s = []
    for ek in sorted(ev_preds):
        ep_t = np.concatenate(ev_tgts[ek])
        if not ep_t.any():
            continue
        ep_p = np.concatenate(ev_preds[ek])
        tp_e = float(np.logical_and(ep_p, ep_t).sum())
        ev_f1s.append((2.0 * tp_e) / max(1.0, float(ep_p.sum()) + float(ep_t.sum())))

    cal_bundle["val_area_ratio_sm_ef1"] = pred_sm_area / max(1.0, pos_tot) if pos_tot > 0 else 1.0
    cal_bundle["val_area_ratio_emqm"] = (
        float(all_pr_emqm.sum()) / max(1.0, pos_tot) if pos_tot > 0 else 1.0
    )
    cal_bundle["val_macro_f1_sm_ef1"] = float(np.mean(ev_f1s)) if ev_f1s else micro_f1_sm
    cal_bundle["val_micro_f1_sm_ef1"] = float(micro_f1_sm)
    cal_bundle["val_ece_platt"] = _binary_ece(all_p, all_t.astype(np.float64))
    return cal_bundle


__all__ = [
    "SIZE_BUCKET_NAMES",
    "SmallFireAwareLoss",
    "apply_size_stratified_affine_platt",
    "evaluate_model_tiled_hann_overlap",
    "fit_affine_platt_and_sm_ef1",
    "fit_observable_size_stratified_oof_calibration",
    "fit_size_stratified_affine_platt_sm_ef1",
    "make_hann_window_2d",
    "observable_fire_size_pixels",
    "observable_fire_size_weights",
    "observable_size_bucket",
]
