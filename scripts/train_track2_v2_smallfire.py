"""Train & evaluate Track 2 v2 Small-Fire & Hard-Year UTAE-AR (strictly disjoint from frozen E1).

Key differences from frozen E1 (`train_track2_wsts_utae_ar.py`, untouched):
1. Observable small-fire weighting from pre-step ch 39 + Focal/Tversky/TSDF loss (`SmallFireAwareLoss`).
2. Event-stratified AP breakdown (`small <500 px`, `medium 500..1999 px`, `large >=2000 px`) plus
   grouped event-OOF temperature/threshold calibration stratified strictly by observable pre-step ch 39.
3. Supports Fold-0 (`val=2020`, `train=[2018, 2019]`) and Fold-2 (`val=2019`, `train=[2018, 2020]`)
   while strictly barring sealed test year 2021 (`test_evaluated=False`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Sequence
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
    _iter_tiled_scene_logits,
    _make_train_loader,
    _resolve_amp,
    compute_fold_stats_and_pos_weight,
    expand_wsts_23_to_43_torch,
    slice_wsts_feature_subset,
    vector_pairs_for_subset,
)
from wildfire_front.ml.d4_vector_aug import (  # noqa: E402
    WSTS_VECTOR_CHANNEL_PAIRS,
    predict_with_d4_tta,
    transform_sincos_channels_d4,
)
from wildfire_front.ml.evaluation_mode import preserve_training_mode  # noqa: E402
from wildfire_front.ml.physics_controls import VALID_CONTROL_MODES  # noqa: E402
from wildfire_front.ml.wsts_event_metrics import EventAPAccumulator, ordered_event_id  # noqa: E402
from wildfire_front.ml.wsts_smallfire_v2 import (  # noqa: E402
    SmallFireAwareLoss,
    evaluate_model_tiled_hann_overlap,
    fit_affine_platt_and_sm_ef1,
    fit_observable_size_stratified_oof_calibration,
    observable_fire_size_pixels,
)
from wildfire_front.ml.wsts_utae_ar_physics import (  # noqa: E402
    ModelEMA,
    PhysicsGatedUTAEAR,
    spec_for_wsts_subset,
)

WSTS_SEALED_TEST_YEAR = 2021
SUPPORTED_VAL_YEARS = (2019, 2020)


def assert_v2_years_disjoint_from_2021(
    val_year: int,
    *,
    hdf5_root: Path | None = None,
    mmap_dir: Path | None = None,
) -> tuple[list[int], int]:
    """Resolve train/val years for non-TEST experiments while barring year 2021 strictly."""
    y_val = int(val_year)
    if y_val == WSTS_SEALED_TEST_YEAR or y_val not in SUPPORTED_VAL_YEARS:
        raise RuntimeError(
            f"SEALED WSTS V2 GUARD: val_year must be in {SUPPORTED_VAL_YEARS} (2021 forbidden), got {val_year}"
        )
    train_years = [2018, 2019] if y_val == 2020 else [2018, 2020]
    for root in (hdf5_root, mmap_dir):
        if root is not None and root.exists():
            hits = list(root.rglob("*2021*"))
            if hits:
                raise RuntimeError(
                    f"SEALED WSTS V2 GUARD: 2021 data present under {root}: {hits[:3]}"
                )
    return train_years, y_val


def summarize_size_stratified_event_ap(per_event: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute E1-compatible micro-size-bucket event AP summary."""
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


@preserve_training_mode
def evaluate_smallfire_tiled128(
    model: torch.nn.Module | Sequence[torch.nn.Module],
    loader: DataLoader[Any],
    device: torch.device,
    *,
    expected_year: int | None,
    tile_size: int = 128,
    tile_overlap: float = 0.5,
    tta_views: int = 4,
    tile_batch_size: int = 64,
    max_cal_pixels: int = 1_500_000,
    means: np.ndarray | None = None,
    stds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate tiled-128 AP (0% or Hann overlap) + Platt/SM-EF1 + ch39 stratified OOF cal."""
    models = list(model) if isinstance(model, (list, tuple, torch.nn.ModuleList)) else [model]
    acc = EventAPAccumulator()
    sample_logits: list[np.ndarray] = []
    sample_targets: list[np.ndarray] = []
    sample_obs_px: list[float] = []
    sample_event_ids: list[str] = []

    means_t = torch.from_numpy(means.astype(np.float32)).to(device) if means is not None else None
    stds_t = torch.from_numpy(stds.astype(np.float32)).to(device) if stds is not None else None
    n_total = len(loader)
    per_sample_budget = max(256, max_cal_pixels // max(1, n_total))

    def _infer_tiles(batch_tiles: torch.Tensor, ctrl_seed: int) -> np.ndarray:
        _, _, ch_in, _, _ = batch_tiles.shape
        x_tiles = batch_tiles.to(device, non_blocking=True)
        if ch_in == 23:
            if means_t is None or stds_t is None:
                raise ValueError(
                    "means and stds are required when evaluating raw 23-channel scenes"
                )
            x_43 = expand_wsts_23_to_43_torch(x_tiles, means_t, stds_t)
        else:
            x_43 = x_tiles
        logits_members: list[np.ndarray] = []
        for m in models:
            spec_m = getattr(m, "spec", None)
            bb_name = str(getattr(spec_m, "backbone_name", ""))
            subset = str(getattr(spec_m, "feature_subset", "all"))
            vec_pairs = vector_pairs_for_subset(subset)
            use_amp, amp_dtype, _ = _resolve_amp(device, bb_name)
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
            logits_members.append(lg_b[:, 0].float().detach().cpu().numpy())
        return np.mean(logits_members, axis=0)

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
            if (
                float(tile_overlap) > 0.0
                or len(models) > 1
                or height < tile_size
                or width < tile_size
            ):
                scene_logits = evaluate_model_tiled_hann_overlap(
                    inputs,
                    lambda bt, _s=1337 + idx: _infer_tiles(bt, _s),
                    tile_size=tile_size,
                    tile_overlap=tile_overlap,
                    tile_batch_size=tile_batch_size,
                    pad_value=float("nan") if ch == 23 else 0.0,
                )
                lg_flat = scene_logits.ravel()
                probs = 1.0 / (1.0 + np.exp(-np.clip(lg_flat, -40.0, 40.0)))
                t_np = (labels[0, :height, :width].numpy() > 0.5).astype(np.uint8).ravel()
                acc.add(event_id, probs, t_np)
                sample_logits.append(lg_flat[::scene_stride].astype(np.float32))
                sample_targets.append(t_np[::scene_stride].astype(np.float32))
            else:
                tile_preds = _iter_tiled_scene_logits(
                    models[0],
                    inputs,
                    device,
                    tile_size=tile_size,
                    tta_views=tta_views,
                    tile_batch_size=tile_batch_size,
                    means_t=means_t,
                    stds_t=stds_t,
                    ctrl_seed=1337 + idx,
                )
                sc_l: list[np.ndarray] = []
                sc_t: list[np.ndarray] = []
                for top, left, vh, vw, tile_logits_2d in tile_preds:
                    tile_logits = tile_logits_2d.ravel()
                    probs = 1.0 / (1.0 + np.exp(-np.clip(tile_logits, -40.0, 40.0)))
                    t_np = (
                        (labels[0, top : top + vh, left : left + vw].numpy() > 0.5)
                        .astype(np.uint8)
                        .ravel()
                    )
                    acc.add(event_id, probs, t_np)
                    sc_l.append(tile_logits[::scene_stride].astype(np.float32))
                    sc_t.append(t_np[::scene_stride].astype(np.float32))
                sample_logits.append(np.concatenate(sc_l))
                sample_targets.append(np.concatenate(sc_t))
            sample_obs_px.append(obs_px)
            sample_event_ids.append(event_id)

    rep = acc.finish()
    rep["tile_overlap"] = float(tile_overlap)
    rep["size_stratified_event_ap"] = summarize_size_stratified_event_ap(rep["per_event"])
    rep["affine_platt_sm_ef1"] = fit_affine_platt_and_sm_ef1(
        sample_logits, sample_targets, sample_event_ids
    )
    rep["observable_size_oof_calibration"] = fit_observable_size_stratified_oof_calibration(
        sample_logits,
        sample_targets,
        sample_obs_px,
        sample_event_ids,
    )
    return rep


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Track 2 v2 Small-Fire UTAE-AR")
    parser.add_argument("--hdf5-root", type=Path, default=None)
    parser.add_argument("--mmap-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "track2_v2_smallfire")
    parser.add_argument("--val-year", type=int, default=2020)
    parser.add_argument("--backbone", default="convnext_tiny")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--feature-subset", choices=("all", "veg", "veg_topo"), default="all")
    parser.add_argument("--control-mode", choices=VALID_CONTROL_MODES, default="none")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--encoder-lr-mult", type=float, default=0.5)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--tta-views", type=int, default=4)
    parser.add_argument("--tile-overlap", type=float, default=0.5)
    parser.add_argument("--attention-heads", type=int, default=16)
    parser.add_argument("--full-res-env-channels", type=int, default=24)
    parser.add_argument("--drop-path-rate", type=float, default=0.1)
    parser.add_argument("--use-physics-attention", action="store_true")
    parser.add_argument("--use-advection", action="store_true")
    parser.add_argument("--loss-mode", choices=("focal_tversky", "bce_tsdf"), default="bce_tsdf")
    parser.add_argument("--bce-pos-weight", type=float, default=10.0)
    parser.add_argument("--tversky-weight", type=float, default=0.0)
    parser.add_argument("--tversky-alpha", type=float, default=0.35)
    parser.add_argument("--tversky-beta", type=float, default=0.65)
    parser.add_argument("--soft-dice-weight", type=float, default=0.0)
    parser.add_argument("--tsdf-weight", type=float, default=0.02)
    parser.add_argument("--size-pivot-pixels", type=float, default=75.0)
    parser.add_argument("--empty-tile-weight", type=float, default=1.0)
    parser.add_argument("--min-sample-weight", type=float, default=0.75)
    parser.add_argument("--max-sample-weight", type=float, default=2.0)
    parser.add_argument("--eval-only-checkpoints", nargs="*", type=str, default=())
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--eval-start", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--max-cache-bytes", type=int, default=2_000_000_000)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)

    train_years, val_year = assert_v2_years_disjoint_from_2021(
        args.val_year, hdf5_root=args.hdf5_root, mmap_dir=args.mmap_dir
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    use_amp, amp_dtype, use_scaler = _resolve_amp(device, args.backbone)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    use_mmap = args.mmap_dir is not None and not args.synthetic_smoke
    num_w = (
        0
        if (os.name == "nt" or args.synthetic_smoke)
        else (
            0
            if (args.num_workers < 0 and use_mmap)
            else (2 if args.num_workers < 0 else max(0, int(args.num_workers)))
        )
    )
    means: np.ndarray | None = None
    stds: np.ndarray | None = None
    means_t: torch.Tensor | None = None
    stds_t: torch.Tensor | None = None

    if args.synthetic_smoke:
        train_ds, val_ds = _build_synthetic_datasets(args.seed, include_next_target=False)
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

    if args.eval_only_checkpoints:
        known_backbones = (
            "convnextv2_tiny",
            "convnext_small",
            "convnext_tiny",
            "resnet34d",
            "resnet18",
        )
        loaded_models: list[torch.nn.Module] = []
        resolved_ckpt_paths: list[str] = []
        for spec_str in args.eval_only_checkpoints:
            bb_explicit: str | None = None
            ckpt_tok = spec_str
            if ":" in spec_str and not Path(spec_str).is_file():
                prefix, rest = spec_str.split(":", 1)
                if len(prefix) > 1 or prefix in known_backbones:
                    bb_explicit = prefix
                    ckpt_tok = rest
            ckpt_p = Path(ckpt_tok)
            resolved_ckpt_paths.append(str(ckpt_p))
            ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
            state_d = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            ckpt_meta = ckpt if isinstance(ckpt, dict) else {}

            if bb_explicit is not None:
                bb_i = bb_explicit
            elif isinstance(ckpt_meta.get("backbone"), str):
                bb_i = str(ckpt_meta["backbone"])
            else:
                low_p = ckpt_p.as_posix().lower()
                bb_i = next(
                    (cand_b for cand_b in known_backbones if cand_b in low_p), args.backbone
                )

            sub_i = str(ckpt_meta.get("feature_subset", args.feature_subset))
            has_phys_attn = bool(
                ckpt_meta.get(
                    "use_physics_attention",
                    any(k.startswith(("wcab.", "scab.", "dual_gate.")) for k in state_d),
                )
            )
            has_adv = bool(
                ckpt_meta.get(
                    "use_advection",
                    "fire_stem.0.weight" in state_d
                    and int(state_d["fire_stem.0.weight"].shape[1]) == 5,
                )
            )
            has_rel = bool(
                ckpt_meta.get(
                    "use_reliability_gate",
                    any(k.startswith("reliability_gate.") for k in state_d),
                )
            )
            env_ch_i = int(
                ckpt_meta.get(
                    "full_res_env_channels",
                    state_d["env_stem.0.weight"].shape[0]
                    if "env_stem.0.weight" in state_d
                    else args.full_res_env_channels,
                )
            )
            attn_heads_i = int(ckpt_meta.get("attention_heads", args.attention_heads))

            m_i = PhysicsGatedUTAEAR(
                spec_for_wsts_subset(
                    sub_i,
                    backbone_name=bb_i,
                    pretrained=False,
                    attention_heads=attn_heads_i,
                    rollout_steps=1,
                    use_physics_attention=has_phys_attn,
                    use_advection=has_adv,
                    use_reliability_gate=has_rel,
                    full_res_env_channels=env_ch_i,
                    drop_path_rate=float(args.drop_path_rate),
                    bottleneck_dropout=0.05,
                    control_mode=args.control_mode,
                )
            ).to(device)
            m_i.load_state_dict(state_d)
            m_i.eval()
            loaded_models.append(m_i)
        rep = evaluate_smallfire_tiled128(
            torch.nn.ModuleList(loaded_models),
            val_loader,
            device,
            expected_year=expected_val_year,
            tile_overlap=float(args.tile_overlap),
            tta_views=args.tta_views,
            means=means,
            stds=stds,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_eval = args.out_dir / "TRACK2_EVAL_HANN_REPORT.json"
        out_eval.write_text(
            json.dumps(
                {
                    "schema": "wfd_track2_eval_hann_report_v1",
                    "checkpoints": resolved_ckpt_paths,
                    "val_year": val_year,
                    "sealed_test_year": WSTS_SEALED_TEST_YEAR,
                    "test_evaluated": False,
                    "tta_views": int(args.tta_views),
                    "tile_overlap": float(args.tile_overlap),
                    "micro_average_precision": float(rep["micro_average_precision"]),
                    "event_macro_average_precision": float(rep["event_macro_average_precision"]),
                    "size_stratified_event_ap": rep["size_stratified_event_ap"],
                    "affine_platt_sm_ef1": rep["affine_platt_sm_ef1"],
                    "observable_size_oof_calibration": rep["observable_size_oof_calibration"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return 0

    model = PhysicsGatedUTAEAR(
        spec_for_wsts_subset(
            args.feature_subset,
            backbone_name=args.backbone,
            pretrained=bool(args.pretrained and not args.synthetic_smoke),
            attention_heads=int(args.attention_heads),
            rollout_steps=1,
            use_physics_attention=bool(args.use_physics_attention),
            use_advection=bool(args.use_advection),
            use_reliability_gate=True,
            full_res_env_channels=int(args.full_res_env_channels),
            drop_path_rate=float(args.drop_path_rate),
            bottleneck_dropout=0.05,
            control_mode=args.control_mode,
        )
    ).to(device)
    criterion = SmallFireAwareLoss(
        loss_mode=args.loss_mode,
        bce_pos_weight=float(args.bce_pos_weight),
        tversky_weight=float(args.tversky_weight),
        tversky_alpha=float(args.tversky_alpha),
        tversky_beta=float(args.tversky_beta),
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

    best_ap = -1.0
    best_rep: dict[str, Any] | None = None
    best_source = "raw"
    history: list[dict[str, Any]] = []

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
                            transform_sincos_channels_d4(tsdf_tgt[i : i + 1], (), int(ops[i]))[0]
                            if int(ops[i])
                            else tsdf_tgt[i]
                            for i in range(tsdf_tgt.shape[0])
                        ],
                        dim=0,
                    )
            obs_43 = xb
            xb_in = slice_wsts_feature_subset(obs_43, args.feature_subset)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(
                    xb_in,
                    rollout_steps=1,
                    return_aux=True,
                    control_seed=args.seed + epoch * 1000 + b_idx,
                )
                assert isinstance(out, dict)
                loss = criterion(
                    out["logits"],
                    yb,
                    observations=obs_43,
                    tsdf_pred=out["tsdf"],
                    tsdf_target=tsdf_tgt,
                )
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                consecutive_nonfinite += 1
                print(
                    f"[Track2 v2 Warn] Non-finite batch loss at ep={epoch} batch={b_idx} "
                    f"({consecutive_nonfinite}/5); skipping step",
                    flush=True,
                )
                if consecutive_nonfinite >= 5:
                    raise FloatingPointError(f"Non-finite Track 2 v2 loss at epoch {epoch}")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                consecutive_nonfinite += 1
                print(
                    f"[Track2 v2 Warn] Non-finite grad_norm={grad_norm} at ep={epoch} batch={b_idx} "
                    f"({consecutive_nonfinite}/5); skipping step",
                    flush=True,
                )
                if consecutive_nonfinite >= 5:
                    raise FloatingPointError(f"Non-finite Track 2 v2 grad_norm at epoch {epoch}")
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
            if epoch == 1 and b_idx in (0, 50, 200):
                print(
                    f"[Track2 v2 val={val_year} {args.backbone}] ep=1 batch={b_idx}/{len(train_loader)} "
                    f"loss={float(loss.detach()):.4f}",
                    flush=True,
                )

        if n_b == 0 or not torch.isfinite(loss_acc):
            raise FloatingPointError(f"Non-finite Track 2 v2 epoch loss at epoch {epoch}")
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
            raw_rep = evaluate_smallfire_tiled128(
                model,
                val_loader,
                device,
                expected_year=expected_val_year,
                tile_overlap=float(args.tile_overlap),
                tta_views=args.tta_views,
                means=means,
                stds=stds,
            )
            chosen_rep = raw_rep
            chosen_src = "raw"
            if epoch == args.epochs or (args.epochs >= 6 and epoch >= (args.epochs * 2) // 3):
                saved_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                try:
                    model.load_state_dict(ema.shadow)
                    ema_rep = evaluate_smallfire_tiled128(
                        model,
                        val_loader,
                        device,
                        expected_year=expected_val_year,
                        tile_overlap=float(args.tile_overlap),
                        tta_views=args.tta_views,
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
            row["small_ev_lt500_ap"] = chosen_rep["size_stratified_event_ap"]["small_ev_lt500_ap"]
            row["selected_source"] = chosen_src
            if ap > best_ap:
                best_ap = ap
                best_rep = chosen_rep
                best_source = chosen_src
                src_state = ema.shadow if chosen_src == "ema" else model.state_dict()
                best_state_dict = {k: v.detach().cpu().clone() for k, v in src_state.items()}
                torch.save(
                    {
                        "model": best_state_dict,
                        "backbone": args.backbone,
                        "feature_subset": args.feature_subset,
                        "use_physics_attention": bool(args.use_physics_attention),
                        "use_advection": bool(args.use_advection),
                        "attention_heads": int(args.attention_heads),
                        "full_res_env_channels": int(args.full_res_env_channels),
                        "val_year": val_year,
                        "val_ap": best_ap,
                        "selected_source": chosen_src,
                    },
                    args.out_dir / f"best_{args.backbone}.pt",
                )
        history.append(row)
        print(
            f"[Track2 v2 val={val_year} {args.backbone}/{args.control_mode}] ep={epoch}/{args.epochs} loss={mean_loss:.4f} val_ap={row.get('val_micro_ap')}",
            flush=True,
        )

    assert best_rep is not None
    report = {
        "schema": "wfd_track2_v2_smallfire_report_v1",
        "backbone": args.backbone,
        "feature_subset": args.feature_subset,
        "control_mode": args.control_mode,
        "loss_mode": args.loss_mode,
        "bce_pos_weight": float(args.bce_pos_weight),
        "min_sample_weight": float(args.min_sample_weight),
        "max_sample_weight": float(args.max_sample_weight),
        "use_physics_attention": bool(args.use_physics_attention),
        "use_advection": bool(args.use_advection),
        "train_years": train_years,
        "val_year": val_year,
        "sealed_test_year": WSTS_SEALED_TEST_YEAR,
        "test_evaluated": False,
        "selected_source": best_source,
        "best_micro_average_precision": best_ap,
        "event_macro_average_precision": best_rep["event_macro_average_precision"],
        "size_stratified_event_ap": best_rep["size_stratified_event_ap"],
        "affine_platt_sm_ef1": best_rep.get("affine_platt_sm_ef1"),
        "observable_size_oof_calibration": best_rep["observable_size_oof_calibration"],
        "history": history,
    }
    out_json = args.out_dir / "TRACK2_V2_SMALLFIRE_REPORT.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
