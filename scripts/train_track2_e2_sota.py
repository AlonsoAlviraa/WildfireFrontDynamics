"""Train & evaluate Track 2 E2 SOTA multi-backbone UTAE-AR (strictly disjoint from frozen E1).

Key E2 advances over frozen E1 (`train_track2_wsts_utae_ar.py`, untouched):
1. Multi-family pretrained backbones (`convnext_small`, `caformer_s18`, `convnextv2_tiny`, `resnet34d`)
   with Transformer/MetaFormer-safe AMP policy (`_resolve_amp_e2`).
2. Autoregressive multi-step supervision (`rollout_steps=2`, `rollout_weight=0.35`) paired with
   observable ch39 small-fire aware loss (`SmallFireAwareLoss`, mild weighting + active-frame Soft Dice).
3. Overlapping Hann 50% tiled inference (`tile_overlap=0.5`) + 4v/8v O(2) D4 TTA (`tta_views=8`).
4. Dual VAL calibration: Global Affine Platt + SM-EF1 AND strictly observable pre-step ch39
   size-stratified Affine Platt + SM-EF1 with Bayesian shrinkage (`V2-A1`).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_track2_wsts_utae_ar import (  # noqa: E402
    WSTSHDF5Dataset,
    _binary_tsdf,
    _build_synthetic_datasets,
    _make_train_loader,
    compute_fold_stats_and_pos_weight,
    expand_wsts_23_to_43_torch,
    slice_wsts_feature_subset,
    stage_fold_to_fp16_mmap,
    vector_pairs_for_subset,
)
from wildfire_front.ml.d4_vector_aug import (  # noqa: E402
    WSTS_VECTOR_CHANNEL_PAIRS,
    predict_with_d4_tta,
    transform_sincos_channels_d4,
)
from wildfire_front.ml.physics_controls import VALID_CONTROL_MODES  # noqa: E402
from wildfire_front.ml.track2_loss_vagabond import (  # noqa: E402
    VagabondAsymLogitPartLoss,
    VagabondSampleRankLoss,
    VagabondVerbatimLoss,
)
from wildfire_front.ml.wsts_12fold_protocol import official_fold_row  # noqa: E402
from wildfire_front.ml.wsts_event_metrics import EventAPAccumulator, ordered_event_id  # noqa: E402
from wildfire_front.ml.wsts_smallfire_v2 import (  # noqa: E402
    SmallFireAwareLoss,
    apply_size_stratified_affine_platt,
    evaluate_model_tiled_hann_overlap,
    fit_affine_platt_and_sm_ef1,
    fit_observable_size_stratified_oof_calibration,
    fit_size_stratified_affine_platt_sm_ef1,
    observable_fire_size_pixels,
)
from wildfire_front.ml.wsts_utae_ar_physics import (  # noqa: E402
    ModelEMA,
    PhysicsGatedUTAEAR,
    spec_for_wsts_subset,
)

WSTS_SEALED_DEV_FORBIDDEN_YEAR = 2021
DEV_ALLOWED_FOLDS = (0, 2)


def backbone_slug(backbone: str) -> str:
    """Return filesystem-safe canonical identifier for a timm backbone name."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(backbone)).strip("_")
    return cleaned or "backbone"


def resolve_amp_e2(
    device: torch.device, backbone: str = "", rollout_steps: int = 1
) -> tuple[bool, torch.dtype, bool]:
    """Return (amp_enabled, autocast_dtype, use_grad_scaler), keeping ConvNeXt/ViT/MetaFormer and AR rollout>=2 safe on SM<8."""
    if device.type != "cuda":
        return False, torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    if int(rollout_steps) >= 2:
        return False, torch.float32, False
    bb_low = backbone.lower()
    if any(tok in bb_low for tok in ("convnext", "swin", "eva", "vit", "caformer", "metaformer")):
        return False, torch.float32, False
    return True, torch.float16, True


@contextlib.contextmanager
def _eval_file_lock(lock_path: Path | None) -> Iterator[None]:
    """Serialize heavy host-RAM evaluations across sibling processes on POSIX."""
    if lock_path is None:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        yield
        return
    import fcntl

    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _summarize_size_stratified_ap(per_event: dict[str, dict[str, Any]]) -> dict[str, Any]:
    small = [
        float(r["average_precision"])
        for r in per_event.values()
        if r.get("average_precision") is not None and 0 < int(r.get("positive_pixels", 0)) < 500
    ]
    medium = [
        float(r["average_precision"])
        for r in per_event.values()
        if r.get("average_precision") is not None and 500 <= int(r.get("positive_pixels", 0)) < 2000
    ]
    large = [
        float(r["average_precision"])
        for r in per_event.values()
        if r.get("average_precision") is not None and int(r.get("positive_pixels", 0)) >= 2000
    ]
    return {
        "small_ev_lt500_count": len(small),
        "small_ev_lt500_ap": float(np.mean(small)) if small else None,
        "medium_ev_500_2000_count": len(medium),
        "medium_ev_500_2000_ap": float(np.mean(medium)) if medium else None,
        "large_ev_ge2000_count": len(large),
        "large_ev_ge2000_ap": float(np.mean(large)) if large else None,
    }


def _compute_frozen_binary_metrics(
    tp: float, fp: float, fn: float, pred_tot: float, pos_tot: float, extra: dict[str, Any]
) -> dict[str, Any]:
    f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn) if pos_tot > 0 else 0.0
    iou = tp / max(1.0, tp + fp + fn) if pos_tot > 0 else 0.0
    return {
        "micro_f1": float(f1),
        "micro_iou": float(iou),
        "area_ratio": float(pred_tot / max(1.0, pos_tot)),
        "pos_pixels": int(pos_tot),
        "pred_pixels": int(pred_tot),
        **extra,
    }


@torch.no_grad()
def evaluate_e2_tiled128(
    models_and_temps: Sequence[tuple[torch.nn.Module, float]],
    loader: DataLoader[Any],
    device: torch.device,
    *,
    expected_year: int | None,
    member_weights: Sequence[float] | None = None,
    tile_size: int = 128,
    tile_overlap: float = 0.5,
    tta_views: int = 8,
    tile_batch_size: int = 64,
    fit_calibration: bool = True,
    skip_calibration: bool = False,
    compute_oof_calibration: bool = True,
    fixed_global_platt: dict[str, Any] | None = None,
    fixed_size_platt: dict[str, Any] | None = None,
    collect_member_subsamples: bool = False,
    max_cal_pixels: int = 1_500_000,
    means: np.ndarray | None = None,
    stds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate single model or temperature-standardized weighted ensemble with Hann 50% + D4 TTA."""
    if not models_and_temps:
        raise ValueError("models_and_temps must be non-empty")
    was_training = [m.training for m, _ in models_and_temps]
    for m, _ in models_and_temps:
        m.eval()
    try:
        return _evaluate_e2_tiled128_impl(
            models_and_temps,
            loader,
            device,
            expected_year=expected_year,
            member_weights=member_weights,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            tta_views=tta_views,
            tile_batch_size=tile_batch_size,
            fit_calibration=fit_calibration,
            skip_calibration=skip_calibration,
            compute_oof_calibration=compute_oof_calibration,
            fixed_global_platt=fixed_global_platt,
            fixed_size_platt=fixed_size_platt,
            collect_member_subsamples=collect_member_subsamples,
            max_cal_pixels=max_cal_pixels,
            means=means,
            stds=stds,
        )
    finally:
        for (m, _), wt in zip(models_and_temps, was_training, strict=True):
            m.train(wt)


def _evaluate_e2_tiled128_impl(
    models_and_temps: Sequence[tuple[torch.nn.Module, float]],
    loader: DataLoader[Any],
    device: torch.device,
    *,
    expected_year: int | None,
    member_weights: Sequence[float] | None = None,
    tile_size: int = 128,
    tile_overlap: float = 0.5,
    tta_views: int = 8,
    tile_batch_size: int = 64,
    fit_calibration: bool = True,
    skip_calibration: bool = False,
    compute_oof_calibration: bool = True,
    fixed_global_platt: dict[str, Any] | None = None,
    fixed_size_platt: dict[str, Any] | None = None,
    collect_member_subsamples: bool = False,
    max_cal_pixels: int = 1_500_000,
    means: np.ndarray | None = None,
    stds: np.ndarray | None = None,
) -> dict[str, Any]:
    m_count = len(models_and_temps)
    if member_weights is None:
        w_norm = [1.0 / float(m_count)] * m_count
    else:
        if len(member_weights) != m_count:
            raise ValueError("member_weights must match models_and_temps length")
        w_sum = max(1e-8, float(sum(float(x) for x in member_weights)))
        w_norm = [float(x) / w_sum for x in member_weights]

    if (
        not fit_calibration
        and not skip_calibration
        and fixed_global_platt is None
        and fixed_size_platt is None
    ):
        raise ValueError("Fixed Platt calibration params are required when fit_calibration=False")

    acc = EventAPAccumulator()
    sample_logits: list[np.ndarray] = []
    sample_targets: list[np.ndarray] = []
    sample_obs_px: list[float] = []
    sample_event_ids: list[str] = []
    member_sub_logits: list[list[np.ndarray]] = [[] for _ in range(m_count)]

    means_t = torch.from_numpy(means.astype(np.float32)).to(device) if means is not None else None
    stds_t = torch.from_numpy(stds.astype(np.float32)).to(device) if stds is not None else None
    n_total = len(loader)
    per_sample_budget = max(256, max_cal_pixels // max(1, n_total))

    # Full-scene frozen-calibration accumulators (when fit_calibration=False)
    g_tp = g_fp = g_fn = g_pred = g_pos = 0.0
    s_tp = s_fp = s_fn = s_pred = 0.0
    r_tp = r_fp = r_fn = r_pred = 0.0
    g_by_bucket: dict[str, list[float]] = {k: [0.0, 0.0] for k in ("small", "medium", "large")}
    s_by_bucket: dict[str, list[float]] = {k: [0.0, 0.0] for k in ("small", "medium", "large")}

    def _infer_single_member_tiles(
        m: torch.nn.Module, batch_tiles: torch.Tensor, ctrl_seed: int
    ) -> np.ndarray:
        _, _, ch_in, _, _ = batch_tiles.shape
        x_tiles = batch_tiles.to(device, non_blocking=True)
        if ch_in == 23:
            if means_t is None or stds_t is None:
                raise ValueError("means and stds are required for raw 23-channel scenes")
            x_43 = expand_wsts_23_to_43_torch(x_tiles, means_t, stds_t)
        else:
            x_43 = x_tiles
        spec_m = getattr(m, "spec", None)
        bb_name = str(getattr(spec_m, "backbone_name", ""))
        r_steps = int(getattr(spec_m, "rollout_steps", 1))
        subset = str(getattr(spec_m, "feature_subset", "all"))
        vec_pairs = vector_pairs_for_subset(subset)
        use_amp, amp_dtype, _ = resolve_amp_e2(device, bb_name, rollout_steps=r_steps)
        x_sub = slice_wsts_feature_subset(x_43, subset)

        def _pred(z: torch.Tensor, _m: torch.nn.Module = m) -> torch.Tensor:
            out = _m(z, control_seed=ctrl_seed)
            assert isinstance(out, torch.Tensor)
            return out

        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            lg_b = (
                predict_with_d4_tta(_pred, x_sub, vec_pairs, num_views=tta_views)
                if tta_views > 1
                else _pred(x_sub)
            )
        return lg_b[:, 0].float().detach().cpu().numpy()

    t_ev0 = time.perf_counter()
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            inputs, labels = batch[0], batch[1]
            obs_px = float(observable_fire_size_pixels(inputs, active_fire_channel=39)[0].item())
            event_id = (
                ordered_event_id(loader, idx, expected_year=expected_year)
                if expected_year is not None
                else f"synthetic/ev_{idx // 2:02d}"
            )
            _, _, ch, height, width = inputs.shape
            scene_stride = max(1, (int(height) * int(width)) // per_sample_budget)

            pad_val = float("nan") if ch == 23 else 0.0
            member_scenes: list[np.ndarray] = []
            blend_logits = np.zeros((height, width), dtype=np.float64)
            for m_idx, (mod_m, temp_m) in enumerate(models_and_temps):

                def _infer_member(
                    bt: torch.Tensor,
                    _m: torch.nn.Module = mod_m,
                    _s: int = 1337 + idx,
                ) -> np.ndarray:
                    return _infer_single_member_tiles(_m, bt, _s)

                sc_m = evaluate_model_tiled_hann_overlap(
                    inputs,
                    _infer_member,
                    tile_size=tile_size,
                    tile_overlap=tile_overlap,
                    tile_batch_size=tile_batch_size,
                    pad_value=pad_val,
                )
                scaled_m = sc_m.astype(np.float64) / max(1e-3, float(temp_m))
                blend_logits += float(w_norm[m_idx]) * scaled_m
                if collect_member_subsamples:
                    member_scenes.append(scaled_m)

            lg_flat = blend_logits.ravel()
            probs = 1.0 / (1.0 + np.exp(-np.clip(lg_flat, -40.0, 40.0)))
            t_bool = (labels[0, :height, :width].numpy() > 0.5).ravel()
            t_np = t_bool.astype(np.uint8)
            acc.add(event_id, probs.astype(np.float32), t_np)

            if not skip_calibration:
                if fit_calibration:
                    sample_logits.append(lg_flat[::scene_stride].astype(np.float32))
                    sample_targets.append(t_np[::scene_stride].astype(np.float32))
                    sample_obs_px.append(obs_px)
                    sample_event_ids.append(event_id)
                    if collect_member_subsamples:
                        for m_idx, sc_scaled in enumerate(member_scenes):
                            member_sub_logits[m_idx].append(
                                sc_scaled.ravel()[::scene_stride].astype(np.float32)
                            )
                else:
                    pos_scene = float(t_bool.sum())
                    g_pos += pos_scene
                    pred_raw = probs >= 0.5
                    r_tp += float(np.logical_and(pred_raw, t_bool).sum())
                    r_fp += float(np.logical_and(pred_raw, ~t_bool).sum())
                    r_fn += float(np.logical_and(~pred_raw, t_bool).sum())
                    r_pred += float(pred_raw.sum())

                    b_tag = (
                        "small" if obs_px < 500.0 else ("medium" if obs_px < 2000.0 else "large")
                    )
                    if fixed_global_platt is not None:
                        a_g = float(fixed_global_platt["scale_a"])
                        b_g = float(fixed_global_platt["bias_b"])
                        tau_g = float(fixed_global_platt["tau_sm_ef1"])
                        p_g = 1.0 / (1.0 + np.exp(-np.clip(a_g * lg_flat + b_g, -40.0, 40.0)))
                        pr_g = p_g >= tau_g
                        inter_g = float(np.logical_and(pr_g, t_bool).sum())
                        pa_g = float(pr_g.sum())
                        g_tp += inter_g
                        g_pred += pa_g
                        g_fp += pa_g - inter_g
                        g_fn += pos_scene - inter_g
                        g_by_bucket[b_tag][0] += pa_g
                        g_by_bucket[b_tag][1] += pos_scene

                    if fixed_size_platt is not None:
                        _, [pr_s] = apply_size_stratified_affine_platt(
                            [lg_flat], [obs_px], fixed_size_platt, threshold_key="tau_sm_ef1"
                        )
                        inter_s = float(np.logical_and(pr_s, t_bool).sum())
                        pa_s = float(pr_s.sum())
                        s_tp += inter_s
                        s_pred += pa_s
                        s_fp += pa_s - inter_s
                        s_fn += pos_scene - inter_s
                        s_by_bucket[b_tag][0] += pa_s
                        s_by_bucket[b_tag][1] += pos_scene

            if n_total >= 500 and (idx + 1) % 1000 == 0:
                print(
                    f"[Track2 E2 Eval] {idx + 1}/{n_total} elapsed={time.perf_counter() - t_ev0:.1f}s",
                    flush=True,
                )

    rep = acc.finish()
    rep["tile_overlap"] = float(tile_overlap)
    rep["tta_views"] = int(tta_views)
    rep["member_weights"] = [float(x) for x in w_norm]
    rep["size_stratified_event_ap"] = _summarize_size_stratified_ap(rep["per_event"])

    if not skip_calibration:
        if fit_calibration:
            rep["affine_platt_sm_ef1"] = fit_affine_platt_and_sm_ef1(
                sample_logits, sample_targets, sample_event_ids
            )
            rep["size_stratified_affine_platt"] = fit_size_stratified_affine_platt_sm_ef1(
                sample_logits, sample_targets, sample_obs_px, sample_event_ids
            )
            rep["observable_size_oof_calibration"] = (
                fit_observable_size_stratified_oof_calibration(
                    sample_logits, sample_targets, sample_obs_px, sample_event_ids
                )
                if compute_oof_calibration
                else None
            )
            if collect_member_subsamples:
                rep["_subsamples"] = {
                    "member_logits": [np.concatenate(m_l) for m_l in member_sub_logits],
                    "targets": (np.concatenate(sample_targets) > 0.5).astype(np.uint8),
                    "member_scene_logits": member_sub_logits,
                    "scene_targets": sample_targets,
                    "event_ids": sample_event_ids,
                    "obs_px": sample_obs_px,
                }
        else:
            rep["raw_05_metrics"] = _compute_frozen_binary_metrics(
                r_tp, r_fp, r_fn, r_pred, g_pos, {"calibration_fitted_on": "raw_05"}
            )
            if fixed_global_platt is not None:
                rep["global_platt_frozen_metrics"] = _compute_frozen_binary_metrics(
                    g_tp,
                    g_fp,
                    g_fn,
                    g_pred,
                    g_pos,
                    {
                        "calibration_fitted_on": "val_frozen_global_platt",
                        "scale_a": float(fixed_global_platt["scale_a"]),
                        "bias_b": float(fixed_global_platt["bias_b"]),
                        "threshold": float(fixed_global_platt["tau_sm_ef1"]),
                        "bucket_area_ratios": {
                            k: (v[0] / max(1.0, v[1])) if v[1] > 0 else 1.0
                            for k, v in g_by_bucket.items()
                        },
                    },
                )
            if fixed_size_platt is not None:
                rep["size_stratified_platt_frozen_metrics"] = _compute_frozen_binary_metrics(
                    s_tp,
                    s_fp,
                    s_fn,
                    s_pred,
                    g_pos,
                    {
                        "calibration_fitted_on": "val_frozen_size_stratified_platt",
                        "bucket_area_ratios": {
                            k: (v[0] / max(1.0, v[1])) if v[1] > 0 else 1.0
                            for k, v in s_by_bucket.items()
                        },
                    },
                )
    return rep


def assert_dev_fold_guard(
    fold_id: int,
    *,
    dev_only: bool,
    hdf5_root: Path | None = None,
    mmap_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate fold contract and strictly forbid year 2021 when --dev-only is active."""
    fold = official_fold_row(int(fold_id))
    if dev_only:
        if (
            int(fold_id) not in DEV_ALLOWED_FOLDS
            or int(fold["val_year"]) == WSTS_SEALED_DEV_FORBIDDEN_YEAR
            or WSTS_SEALED_DEV_FORBIDDEN_YEAR in fold["train_years"]
        ):
            raise RuntimeError(
                f"SEALED 2021 DEV GUARD: fold_id={fold_id} touches 2021 in train/val; dev-only allows {DEV_ALLOWED_FOLDS}"
            )
        for root in (hdf5_root, mmap_dir):
            if root is not None and root.exists():
                hits = list(root.rglob("*2021*"))
                if hits:
                    raise RuntimeError(
                        f"SEALED 2021 DEV GUARD: 2021 data present under {root}: {hits[:3]}"
                    )
    return fold


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train & evaluate Track 2 E2 SOTA UTAE-AR (VAL only)"
    )
    parser.add_argument("--fold-id", type=int, default=0)
    parser.add_argument("--dev-only", action="store_true")
    parser.add_argument("--hdf5-root", type=Path, default=None)
    parser.add_argument("--mmap-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "track2_e2_sota")
    parser.add_argument("--backbone", default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--feature-subset", choices=("all", "veg", "veg_topo"), default="all")
    parser.add_argument("--control-mode", choices=VALID_CONTROL_MODES, default="none")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--encoder-lr-mult", type=float, default=0.5)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--tta-views", type=int, default=8)
    parser.add_argument("--mid-tta-views", type=int, default=1)
    parser.add_argument("--tile-overlap", type=float, default=0.5)
    parser.add_argument("--mid-tile-overlap", type=float, default=0.0)
    parser.add_argument("--tile-batch-size", type=int, default=64)
    parser.add_argument("--attention-heads", type=int, default=16)
    parser.add_argument("--full-res-env-channels", type=int, default=24)
    parser.add_argument("--drop-path-rate", type=float, default=0.15)
    parser.add_argument("--rollout-steps", type=int, default=2)
    parser.add_argument("--rollout-weight", type=float, default=0.35)
    parser.add_argument("--use-physics-attention", action="store_true")
    parser.add_argument("--use-advection", action="store_true")
    parser.add_argument(
        "--loss-mode",
        choices=(
            "focal_tversky",
            "bce_tsdf",
            "vagabond_asym",
            "vagabond_verbatim",
            "vagabond_sample_rank",
        ),
        default="bce_tsdf",
    )
    parser.add_argument("--bce-pos-weight", type=float, default=10.0)
    parser.add_argument("--soft-dice-weight", type=float, default=0.10)
    parser.add_argument("--tsdf-weight", type=float, default=0.02)
    parser.add_argument("--size-pivot-pixels", type=float, default=150.0)
    parser.add_argument("--empty-tile-weight", type=float, default=1.0)
    parser.add_argument("--min-sample-weight", type=float, default=0.80)
    parser.add_argument("--max-sample-weight", type=float, default=1.50)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--eval-start", type=int, default=14)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--max-cache-bytes", type=int, default=2_000_000_000)
    parser.add_argument("--skip-oof-cal", action="store_true")
    parser.add_argument("--eval-lock-path", type=Path, default=None)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)

    fold = assert_dev_fold_guard(
        args.fold_id,
        dev_only=bool(args.dev_only),
        hdf5_root=args.hdf5_root,
        mmap_dir=args.mmap_dir,
    )
    train_years = [int(y) for y in fold["train_years"]]
    val_year = int(fold["val_year"])
    test_year = int(fold["test_year"])
    slug = backbone_slug(args.backbone)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    use_amp, amp_dtype, use_scaler = resolve_amp_e2(
        device, args.backbone, rollout_steps=int(args.rollout_steps)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    use_mmap = args.mmap_dir is not None and not args.synthetic_smoke
    if use_mmap and args.hdf5_root is not None:
        assert args.mmap_dir is not None
        stage_fold_to_fp16_mmap(
            args.hdf5_root,
            [*train_years, val_year],
            args.mmap_dir,
            max_workers=4,
        )

    num_w = (
        0
        if (os.name == "nt" or args.synthetic_smoke)
        else (2 if args.num_workers < 0 else max(0, int(args.num_workers)))
    )
    include_next = int(args.rollout_steps) >= 2
    means: np.ndarray | None = None
    stds: np.ndarray | None = None
    means_t: torch.Tensor | None = None
    stds_t: torch.Tensor | None = None

    if args.synthetic_smoke:
        train_ds, val_ds = _build_synthetic_datasets(args.seed, include_next_target=include_next)
        expected_val_year: int | None = None
    else:
        if args.hdf5_root is None:
            raise ValueError("--hdf5-root is required unless --synthetic-smoke is set")
        means, stds, _ = compute_fold_stats_and_pos_weight(
            args.hdf5_root, train_years, cache_dir=args.out_dir.parent
        )
        means_t = torch.from_numpy(means.astype(np.float32)).to(device)
        stds_t = torch.from_numpy(stds.astype(np.float32)).to(device)
        train_ds = WSTSHDF5Dataset(
            args.hdf5_root,
            train_years,
            means=means,
            stds=stds,
            is_train=True,
            cache_dir=args.out_dir.parent,
            max_cache_bytes=int(args.max_cache_bytes),
            mmap_dir=args.mmap_dir,
            return_raw_23=use_mmap,
            include_next_target=include_next,
            seed=args.seed,
        )
        val_ds = WSTSHDF5Dataset(
            args.hdf5_root,
            [val_year],
            means=means,
            stds=stds,
            is_train=False,
            cache_dir=args.out_dir.parent,
            max_cache_bytes=800_000_000,
            mmap_dir=args.mmap_dir,
            return_raw_23=use_mmap,
            include_next_target=False,
            seed=args.seed + 1,
        )
        expected_val_year = val_year

    pin_mem = device.type == "cuda"
    train_loader = _make_train_loader(
        train_ds,
        batch_size=args.batch_size,
        pool_fires=8,
        seed=args.seed,
        pin_memory=pin_mem,
        num_workers=num_w,
    )
    val_num_w = 1 if (os.name != "nt" and not args.synthetic_smoke and num_w > 0) else 0
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        sampler=SequentialSampler(cast(Any, val_ds)),
        num_workers=val_num_w,
        persistent_workers=(val_num_w > 0),
        pin_memory=pin_mem,
    )

    model = PhysicsGatedUTAEAR(
        spec_for_wsts_subset(
            args.feature_subset,
            backbone_name=args.backbone,
            pretrained=bool(args.pretrained and not args.synthetic_smoke),
            attention_heads=int(args.attention_heads),
            rollout_steps=int(args.rollout_steps),
            use_physics_attention=bool(args.use_physics_attention),
            use_advection=bool(args.use_advection),
            use_reliability_gate=True,
            full_res_env_channels=int(args.full_res_env_channels),
            drop_path_rate=float(args.drop_path_rate),
            bottleneck_dropout=0.05,
            control_mode=args.control_mode,
        )
    ).to(device)

    criterion_vag: VagabondAsymLogitPartLoss | VagabondVerbatimLoss | VagabondSampleRankLoss | None = (
        VagabondAsymLogitPartLoss(
            pos_weight=float(args.bce_pos_weight),
            tsdf_weight=float(args.tsdf_weight),
        )
        if args.loss_mode == "vagabond_asym"
        else VagabondVerbatimLoss(
            pos_weight=float(args.bce_pos_weight),
            tsdf_weight=float(args.tsdf_weight),
        )
        if args.loss_mode == "vagabond_verbatim"
        else VagabondSampleRankLoss(
            pos_weight=float(args.bce_pos_weight),
            tsdf_weight=float(args.tsdf_weight),
        )
        if args.loss_mode == "vagabond_sample_rank"
        else None
    )
    criterion = SmallFireAwareLoss(
        loss_mode="bce_tsdf"
        if args.loss_mode in ("vagabond_asym", "vagabond_verbatim", "vagabond_sample_rank")
        else args.loss_mode,
        bce_pos_weight=float(args.bce_pos_weight),
        soft_dice_weight=float(args.soft_dice_weight),
        tsdf_weight=float(args.tsdf_weight),
        size_pivot_pixels=float(args.size_pivot_pixels),
        empty_tile_weight=float(args.empty_tile_weight),
        min_sample_weight=float(args.min_sample_weight),
        max_sample_weight=float(args.max_sample_weight),
    )

    ema = ModelEMA(model, decay=float(args.ema_decay))
    enc_mult = float(args.encoder_lr_mult) if model.pretrained_loaded else 1.0
    if abs(enc_mult - 1.0) > 1e-6:
        enc_params = [
            p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")
        ]
        other_params = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and not n.startswith("encoder.")
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": enc_params, "lr": args.lr * enc_mult},
                {"params": other_params, "lr": args.lr},
            ],
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )

    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = min(total_steps - 1, max(0, int(args.warmup_epochs) * len(train_loader)))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    gpu_rng = np.random.default_rng(args.seed + 77)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = args.out_dir / f"best_fold{args.fold_id}_{slug}_{args.control_mode}_weights.pt"

    best_ap = -1.0
    best_source = "raw"
    best_state_dict: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []

    print(
        f"[Track2 E2 Init] fold={args.fold_id} bb={args.backbone}/{args.control_mode} "
        f"rollout={args.rollout_steps} amp={amp_dtype} scaler={use_scaler} pretrained={model.pretrained_loaded}",
        flush=True,
    )

    try:
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            model.train()
            loss_acc = torch.zeros((), device=device)
            n_b = 0
            consecutive_nonfinite = 0

            for b_idx, batch in enumerate(train_loader):
                xb = batch[0].to(device, non_blocking=True)
                yb = batch[1].to(device, non_blocking=True)
                if yb.ndim == 3:
                    yb = yb.unsqueeze(1)
                tsdf_tgt = (
                    batch[2].to(device, non_blocking=True)
                    if len(batch) >= 3
                    else torch.from_numpy(
                        np.stack(
                            [
                                _binary_tsdf(yb[i, 0].detach().cpu().numpy() > 0.5)
                                for i in range(yb.shape[0])
                            ],
                            axis=0,
                        )
                    )
                    .unsqueeze(1)
                    .to(device)
                )
                yb2 = batch[3].to(device, non_blocking=True) if len(batch) >= 5 else None
                has_y2 = batch[4].to(device, non_blocking=True) if len(batch) >= 5 else None
                if yb2 is not None and yb2.ndim == 3:
                    yb2 = yb2.unsqueeze(1)

                if xb.shape[2] == 23:
                    assert means_t is not None and stds_t is not None
                    xb = expand_wsts_23_to_43_torch(xb, means_t, stds_t)
                    if isinstance(train_ds, WSTSHDF5Dataset) and train_ds.augment_d4:
                        ops = gpu_rng.integers(0, 8, size=xb.shape[0])
                        xb = torch.stack(
                            [
                                transform_sincos_channels_d4(
                                    xb[i : i + 1], WSTS_VECTOR_CHANNEL_PAIRS, int(ops[i])
                                )[0]
                                if int(ops[i])
                                else xb[i]
                                for i in range(xb.shape[0])
                            ],
                            dim=0,
                        )
                        yb = torch.stack(
                            [
                                transform_sincos_channels_d4(yb[i : i + 1], (), int(ops[i]))[0]
                                if int(ops[i])
                                else yb[i]
                                for i in range(yb.shape[0])
                            ],
                            dim=0,
                        )
                        tsdf_tgt = torch.stack(
                            [
                                transform_sincos_channels_d4(tsdf_tgt[i : i + 1], (), int(ops[i]))[
                                    0
                                ]
                                if int(ops[i])
                                else tsdf_tgt[i]
                                for i in range(tsdf_tgt.shape[0])
                            ],
                            dim=0,
                        )
                        if yb2 is not None:
                            yb2 = torch.stack(
                                [
                                    transform_sincos_channels_d4(yb2[i : i + 1], (), int(ops[i]))[0]
                                    if int(ops[i])
                                    else yb2[i]
                                    for i in range(yb2.shape[0])
                                ],
                                dim=0,
                            )

                obs_43 = xb
                xb_in = slice_wsts_feature_subset(obs_43, args.feature_subset)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(
                        xb_in,
                        rollout_steps=int(args.rollout_steps),
                        return_aux=True,
                        control_seed=args.seed + epoch * 1000 + b_idx,
                    )
                    assert isinstance(out, dict)
                    if criterion_vag is not None:
                        obs_px = observable_fire_size_pixels(obs_43)
                        if isinstance(criterion_vag, (VagabondVerbatimLoss, VagabondSampleRankLoss)):
                            loss = criterion_vag(
                                out["logits"],
                                yb,
                                obs_ch39_px=obs_px,
                                tsdf_pred=out["tsdf"],
                                tsdf_target=tsdf_tgt,
                            )
                        else:
                            loss = criterion_vag(
                                out["logits"],
                                yb,
                                obs_ch39_px=obs_px,
                                tsdf=tsdf_tgt,
                            )
                    else:
                        loss = criterion(
                            out["logits"],
                            yb,
                            observations=obs_43,
                            tsdf_pred=out["tsdf"],
                            tsdf_target=tsdf_tgt,
                        )
                    if (
                        int(args.rollout_steps) >= 2
                        and yb2 is not None
                        and has_y2 is not None
                        and "rollout_logits" in out
                    ):
                        valid_y2 = has_y2 > 0.5
                        if bool(valid_y2.any()):
                            if criterion_vag is not None:
                                obs_px2 = observable_fire_size_pixels(obs_43[valid_y2])
                                if isinstance(criterion_vag, (VagabondVerbatimLoss, VagabondSampleRankLoss)):
                                    loss2 = criterion_vag(
                                        out["rollout_logits"][valid_y2, 1],
                                        yb2[valid_y2],
                                        obs_ch39_px=obs_px2,
                                        tsdf_pred=out["rollout_tsdf"][valid_y2, 1]
                                        if "rollout_tsdf" in out
                                        else None,
                                        tsdf_target=None,
                                    )
                                else:
                                    loss2 = criterion_vag(
                                        out["rollout_logits"][valid_y2, 1],
                                        yb2[valid_y2],
                                        obs_ch39_px=obs_px2,
                                        tsdf=None,
                                    )
                            else:
                                loss2 = criterion(
                                    out["rollout_logits"][valid_y2, 1],
                                    yb2[valid_y2],
                                    observations=obs_43[valid_y2],
                                    tsdf_pred=out["rollout_tsdf"][valid_y2, 1]
                                    if "rollout_tsdf" in out
                                    else None,
                                    tsdf_target=None,
                                )
                            loss = loss + float(args.rollout_weight) * loss2

                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    consecutive_nonfinite += 1
                    print(
                        f"[Track2 E2 Warn] Non-finite loss ep={epoch} b={b_idx} ({consecutive_nonfinite}/5)",
                        flush=True,
                    )
                    if consecutive_nonfinite >= 5:
                        raise FloatingPointError(f"Non-finite E2 loss at epoch {epoch}")
                    continue
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                if not torch.isfinite(grad_norm):
                    optimizer.zero_grad(set_to_none=True)
                    scaler.update()
                    consecutive_nonfinite += 1
                    print(
                        f"[Track2 E2 Warn] Non-finite grad ep={epoch} b={b_idx} ({consecutive_nonfinite}/5)",
                        flush=True,
                    )
                    if consecutive_nonfinite >= 5:
                        raise FloatingPointError(f"Non-finite E2 grad at epoch {epoch}")
                    continue
                consecutive_nonfinite = 0
                prev_scale = scaler.get_scale() if use_scaler else 1.0
                scaler.step(optimizer)
                scaler.update()
                if not (use_scaler and (scaler.get_scale() < prev_scale)):
                    scheduler.step()
                    ema.update(model)
                loss_acc = loss_acc + loss.detach()
                n_b += 1

            mean_loss = float(loss_acc.item()) / max(1, n_b)
            do_eval = (epoch == args.epochs) or (
                epoch >= int(args.eval_start) and epoch % max(1, int(args.eval_every)) == 0
            )
            row: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": mean_loss,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            if do_eval:
                mid_tta = int(args.mid_tta_views)
                mid_ov = float(args.mid_tile_overlap)
                with _eval_file_lock(args.eval_lock_path):
                    raw_rep = evaluate_e2_tiled128(
                        [(model, 1.0)],
                        val_loader,
                        device,
                        expected_year=expected_val_year,
                        tile_overlap=mid_ov,
                        tta_views=mid_tta,
                        tile_batch_size=int(args.tile_batch_size),
                        fit_calibration=False,
                        skip_calibration=True,
                        means=means,
                        stds=stds,
                    )
                    chosen_rep = raw_rep
                    chosen_src = "raw"
                    if epoch == args.epochs or (
                        args.epochs >= 6 and epoch >= (args.epochs * 2) // 3
                    ):
                        saved_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        try:
                            model.load_state_dict(ema.shadow)
                            ema_rep = evaluate_e2_tiled128(
                                [(model, 1.0)],
                                val_loader,
                                device,
                                expected_year=expected_val_year,
                                tile_overlap=mid_ov,
                                tta_views=mid_tta,
                                tile_batch_size=int(args.tile_batch_size),
                                fit_calibration=False,
                                skip_calibration=True,
                                means=means,
                                stds=stds,
                            )
                        finally:
                            model.load_state_dict(saved_state)
                        if float(ema_rep["micro_average_precision"]) >= float(
                            raw_rep["micro_average_precision"]
                        ):
                            chosen_rep = ema_rep
                            chosen_src = "ema"

                ap = float(chosen_rep["micro_average_precision"])
                row["val_micro_ap"] = ap
                row["val_macro_ap"] = float(chosen_rep["event_macro_average_precision"])
                row["selected_source"] = chosen_src
                if ap > best_ap:
                    best_ap = ap
                    best_source = chosen_src
                    src_state = ema.shadow if chosen_src == "ema" else model.state_dict()
                    best_state_dict = {k: v.detach().cpu().clone() for k, v in src_state.items()}
                    torch.save(best_state_dict, weights_path)

            history.append(row)
            print(
                f"[Track2 E2 fold={args.fold_id} val={val_year} {args.backbone}/{args.control_mode}] "
                f"ep={epoch}/{args.epochs} loss={mean_loss:.4f} val_ap={row.get('val_micro_ap')}",
                flush=True,
            )

        assert best_state_dict is not None and weights_path.is_file()
        model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
        with _eval_file_lock(args.eval_lock_path):
            final_val_rep = evaluate_e2_tiled128(
                [(model, 1.0)],
                val_loader,
                device,
                expected_year=expected_val_year,
                tile_overlap=float(args.tile_overlap),
                tta_views=int(args.tta_views),
                tile_batch_size=int(args.tile_batch_size),
                compute_oof_calibration=not bool(args.skip_oof_cal),
                means=means,
                stds=stds,
            )
        ckpt_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        scale_a = float(final_val_rep["affine_platt_sm_ef1"]["scale_a"])
        best_val_temp = float(1.0 / max(1e-3, scale_a))
    finally:
        if hasattr(train_ds, "close"):
            train_ds.close()
        if hasattr(val_ds, "close"):
            val_ds.close()

    report = {
        "schema": "wfd_track2_e2_member_report_v1",
        "fold_id": int(args.fold_id),
        "train_years": train_years,
        "val_year": val_year,
        "sealed_test_year": test_year,
        "dev_only": bool(args.dev_only),
        "test_evaluated": False,
        "backbone": args.backbone,
        "backbone_slug": slug,
        "feature_subset": args.feature_subset,
        "control_mode": args.control_mode,
        "pretrained_loaded": bool(model.pretrained_loaded),
        "attention_heads": int(args.attention_heads),
        "full_res_env_channels": int(args.full_res_env_channels),
        "drop_path_rate": float(args.drop_path_rate),
        "rollout_steps": int(args.rollout_steps),
        "rollout_weight": float(args.rollout_weight),
        "use_physics_attention": bool(args.use_physics_attention),
        "use_advection": bool(args.use_advection),
        "use_reliability_gate": True,
        "loss_mode": args.loss_mode,
        "bce_pos_weight": float(args.bce_pos_weight),
        "soft_dice_weight": float(args.soft_dice_weight),
        "tsdf_weight": float(args.tsdf_weight),
        "tile_overlap": float(args.tile_overlap),
        "tta_views": int(args.tta_views),
        "selected_source": best_source,
        "weights_path": weights_path.name,
        "checkpoint_sha256": ckpt_sha,
        "best_val_ap_mid": float(best_ap),
        "final_val_micro_ap": float(final_val_rep["micro_average_precision"]),
        "final_val_macro_ap": float(final_val_rep["event_macro_average_precision"]),
        "best_val_temperature": best_val_temp,
        "size_stratified_event_ap": final_val_rep["size_stratified_event_ap"],
        "affine_platt_sm_ef1": final_val_rep["affine_platt_sm_ef1"],
        "size_stratified_affine_platt": final_val_rep["size_stratified_affine_platt"],
        "observable_size_oof_calibration": final_val_rep["observable_size_oof_calibration"],
        "history": history,
    }
    rep_path = args.out_dir / f"REPORT_fold{args.fold_id}_{slug}_{args.control_mode}.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Track2 E2 Done] fold={args.fold_id} bb={slug} final_val_ap={report['final_val_micro_ap']:.6f} sha={ckpt_sha[:12]}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
