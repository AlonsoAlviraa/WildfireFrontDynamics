"""Leak-free per-fold E2 ensemble evaluator & 12-fold LOYO aggregator for Track 2.

Strictly disjoint from frozen E1 (`eval_track2_12fold_ensemble.py` and
`config/wsts_frozen_12fold_recipe_v1.json` are NEVER modified or touched).
Fits ensemble simplex weights, Global Affine Platt + SM-EF1, and Observable
ch39 Size-Stratified Affine Platt + SM-EF1 strictly on each fold's VAL year,
then evaluates TEST strictly once only when `--allow-test-eval` is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, SequentialSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_track2_e2_sota import (  # noqa: E402
    assert_dev_fold_guard,
    backbone_slug,
    evaluate_e2_tiled128,
)
from scripts.train_track2_wsts_utae_ar import (  # noqa: E402
    SOTA_12FOLD_TARGET_AP,
    WSTSHDF5Dataset,
    _build_synthetic_datasets,
    compute_fold_stats_and_pos_weight,
    stage_fold_to_fp16_mmap,
)
from wildfire_front.ml.wsts_smallfire_v2 import (  # noqa: E402
    fit_affine_platt_and_sm_ef1,
    fit_size_stratified_affine_platt_sm_ef1,
)
from wildfire_front.ml.wsts_utae_ar_physics import (  # noqa: E402
    PhysicsGatedUTAEAR,
    spec_for_wsts_subset,
)


def resolve_e2_member_artifacts(member_dir: Path, fold_id: int) -> tuple[dict[str, Any], Path]:
    """Load an E2 fold member's ctrl=none report and verify its weights SHA-256."""
    rep_matches = sorted(member_dir.glob(f"REPORT_fold{fold_id}_*_none.json"))
    if len(rep_matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly 1 REPORT_fold{fold_id}_*_none.json under {member_dir}, found {rep_matches}"
        )
    rep = json.loads(rep_matches[0].read_text(encoding="utf-8"))
    if int(rep.get("fold_id", -1)) != int(fold_id):
        raise RuntimeError(f"Fold mismatch in {rep_matches[0]}: {rep.get('fold_id')} != {fold_id}")
    if str(rep.get("control_mode", "")) != "none":
        raise RuntimeError(f"Refusing control member {rep_matches[0]}: {rep.get('control_mode')}")
    slug = str(rep.get("backbone_slug") or backbone_slug(str(rep["backbone"])))
    w_name = str(rep.get("weights_path") or f"best_fold{fold_id}_{slug}_none_weights.pt")
    weights_path = member_dir / w_name
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing weights file: {weights_path}")
    obs_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    exp_sha = str(rep.get("checkpoint_sha256", ""))
    if obs_sha != exp_sha:
        raise RuntimeError(f"Weights SHA-256 mismatch for {weights_path}: {obs_sha} != {exp_sha}")
    return rep, weights_path


def fit_val_simplex_weights(
    member_sub_logits: Sequence[np.ndarray],
    targets: np.ndarray,
    *,
    min_weight: float = 0.15,
) -> list[float]:
    """Optimize simplex ensemble weights strictly on VAL subsamples (NLL + AP selection)."""
    m = len(member_sub_logits)
    if m <= 1:
        return [1.0] * m
    eq = [1.0 / float(m)] * m
    if float(targets.sum()) <= 0 or float((1 - targets).sum()) <= 0:
        return eq

    lo = min(float(min_weight), 0.99 / float(m))
    mat = np.stack([np.asarray(x, dtype=np.float64) for x in member_sub_logits], axis=0)
    y = targets.astype(np.float64)

    def _nll(raw_w: np.ndarray) -> float:
        w = raw_w / max(1e-8, float(raw_w.sum()))
        z = np.clip(w @ mat, -30.0, 30.0)
        loss = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
        return float(loss.mean() + 1e-3 * float(np.sum((w - 1.0 / m) ** 2)))

    res = minimize(
        _nll,
        np.full((m,), 1.0 / float(m), dtype=np.float64),
        bounds=[(lo, 1.0)] * m,
        method="L-BFGS-B",
    )
    w_opt = np.clip(res.x, lo, 1.0)
    w_opt = w_opt / max(1e-8, float(w_opt.sum()))

    ap_eq = float(
        average_precision_score(
            y, 1.0 / (1.0 + np.exp(-np.clip(np.mean(mat, axis=0), -30.0, 30.0)))
        )
    )
    ap_opt = float(
        average_precision_score(y, 1.0 / (1.0 + np.exp(-np.clip(w_opt @ mat, -30.0, 30.0))))
    )
    return [float(v) for v in w_opt] if ap_opt > ap_eq else eq


def evaluate_e2_fold(
    *,
    fold_id: int,
    member_dirs: Sequence[Path],
    out_dir: Path,
    hdf5_root: Path | None = None,
    mmap_dir: Path | None = None,
    recipe_json: Path | None = None,
    tta_views: int = 8,
    tile_overlap: float = 0.5,
    tile_batch_size: int = 64,
    min_member_weight: float = 0.15,
    num_workers: int = -1,
    skip_oof_cal: bool = False,
    single_pass_val: bool = False,
    allow_test_eval: bool = False,
    dev_only: bool = False,
    synthetic_smoke: bool = False,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Path]:
    """Run leak-free VAL blend/Platt fit on Fold-k and optional single TEST evaluation."""
    if len(member_dirs) < 2:
        raise ValueError(f"Ensemble requires >=2 member_dirs, got {len(member_dirs)}")
    if allow_test_eval and (dev_only or synthetic_smoke):
        raise RuntimeError(
            "--allow-test-eval is strictly forbidden with --dev-only or --synthetic-smoke"
        )

    fold = assert_dev_fold_guard(
        fold_id,
        dev_only=bool(dev_only),
        hdf5_root=hdf5_root,
        mmap_dir=mmap_dir,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    val_rep_path = out_dir / f"FOLD_{fold_id:02d}_E2_ENSEMBLE_VAL_REPORT.json"
    test_rep_path = out_dir / f"FOLD_{fold_id:02d}_E2_ENSEMBLE_TEST_REPORT.json"
    if allow_test_eval and test_rep_path.is_file() and not force:
        return {"val_report": val_rep_path, "test_report": test_rep_path}

    recipe_sha: str | None = None
    if recipe_json is not None:
        if not recipe_json.is_file():
            raise FileNotFoundError(f"Missing E2 recipe JSON: {recipe_json}")
        recipe_bytes = recipe_json.read_bytes()
        recipe_sha = hashlib.sha256(recipe_bytes).hexdigest()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    models_and_temps: list[tuple[torch.nn.Module, float]] = []
    member_shas: dict[str, str] = {}
    member_labels: list[str] = []
    for m_dir in member_dirs:
        rep_m, w_path = resolve_e2_member_artifacts(m_dir, fold_id)
        bb_m = str(rep_m["backbone"])
        sub_m = str(rep_m.get("feature_subset", "all"))
        spec_m = spec_for_wsts_subset(
            sub_m,
            backbone_name=bb_m,
            pretrained=False,
            attention_heads=int(rep_m.get("attention_heads", 16)),
            rollout_steps=int(rep_m.get("rollout_steps", 2)),
            use_physics_attention=bool(rep_m.get("use_physics_attention", False)),
            use_advection=bool(rep_m.get("use_advection", False)),
            use_reliability_gate=bool(rep_m.get("use_reliability_gate", True)),
            full_res_env_channels=int(rep_m.get("full_res_env_channels", 24)),
            control_mode="none",
        )
        mod_m = PhysicsGatedUTAEAR(spec_m).to(device)
        mod_m.load_state_dict(torch.load(w_path, map_location=device, weights_only=True))
        mod_m.eval()
        models_and_temps.append((mod_m, float(rep_m.get("best_val_temperature", 1.0))))
        lbl = f"{bb_m}:{sub_m}"
        member_labels.append(lbl)
        member_shas[lbl] = str(rep_m["checkpoint_sha256"])

    means: np.ndarray | None = None
    stds: np.ndarray | None = None
    if synthetic_smoke:
        _, val_ds = _build_synthetic_datasets(seed, include_next_target=False)
        expected_val_year: int | None = None
    else:
        if hdf5_root is None:
            raise ValueError("--hdf5-root is required unless --synthetic-smoke is set")
        if mmap_dir is not None:
            years_needed = [*fold["train_years"], int(fold["val_year"])]
            if allow_test_eval:
                years_needed.append(int(fold["test_year"]))
            stage_fold_to_fp16_mmap(hdf5_root, years_needed, mmap_dir, max_workers=4)
        means, stds, _ = compute_fold_stats_and_pos_weight(
            hdf5_root, fold["train_years"], cache_dir=out_dir
        )
        use_mmap = mmap_dir is not None
        val_ds = WSTSHDF5Dataset(
            hdf5_root,
            [int(fold["val_year"])],
            means=means,
            stds=stds,
            is_train=False,
            cache_dir=out_dir,
            max_cache_bytes=800_000_000,
            mmap_dir=mmap_dir,
            return_raw_23=use_mmap,
            seed=seed + 1,
        )
        expected_val_year = int(fold["val_year"])

    num_w = (
        0
        if (os.name == "nt" or synthetic_smoke)
        else (2 if int(num_workers) < 0 else max(0, int(num_workers)))
    )
    pin_mem = device.type == "cuda"
    try:
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            sampler=SequentialSampler(cast(Any, val_ds)),
            num_workers=num_w,
            pin_memory=pin_mem,
        )
        val_eq_rep = evaluate_e2_tiled128(
            models_and_temps,
            val_loader,
            device,
            expected_year=expected_val_year,
            member_weights=None,
            tile_overlap=tile_overlap,
            tta_views=tta_views,
            tile_batch_size=tile_batch_size,
            fit_calibration=True,
            compute_oof_calibration=not bool(skip_oof_cal),
            collect_member_subsamples=True,
            means=means,
            stds=stds,
        )
        sub = val_eq_rep.pop("_subsamples")
        cand_w = fit_val_simplex_weights(
            sub["member_logits"], sub["targets"], min_weight=min_member_weight
        )
        eq_w = [1.0 / float(len(models_and_temps))] * len(models_and_temps)
        mat_sub = np.stack([np.asarray(x, dtype=np.float64) for x in sub["member_logits"]], axis=0)
        y_sub = np.asarray(sub["targets"], dtype=np.uint8)
        eq_sub_ap = float(
            average_precision_score(
                y_sub,
                1.0
                / (
                    1.0
                    + np.exp(-np.clip(np.asarray(eq_w, dtype=np.float64) @ mat_sub, -30.0, 30.0))
                ),
            )
        )
        wt_sub_ap = float(
            average_precision_score(
                y_sub,
                1.0
                / (
                    1.0
                    + np.exp(-np.clip(np.asarray(cand_w, dtype=np.float64) @ mat_sub, -30.0, 30.0))
                ),
            )
        )
        if any(abs(a - b) > 1e-3 for a, b in zip(cand_w, eq_w, strict=True)):
            if single_pass_val:
                n_sc = len(sub["scene_targets"])
                w_scene_logits = [
                    sum(
                        float(w_m) * sub["member_scene_logits"][m_i][s_i].astype(np.float64)
                        for m_i, w_m in enumerate(cand_w)
                    ).astype(np.float32)
                    for s_i in range(n_sc)
                ]
                global_platt = fit_affine_platt_and_sm_ef1(
                    w_scene_logits, sub["scene_targets"], sub["event_ids"]
                )
                size_platt = fit_size_stratified_affine_platt_sm_ef1(
                    w_scene_logits, sub["scene_targets"], sub["obs_px"], sub["event_ids"]
                )
                val_chosen_rep = val_eq_rep
                chosen_weights = cand_w
            else:
                val_wt_rep = evaluate_e2_tiled128(
                    models_and_temps,
                    val_loader,
                    device,
                    expected_year=expected_val_year,
                    member_weights=cand_w,
                    tile_overlap=tile_overlap,
                    tta_views=tta_views,
                    tile_batch_size=tile_batch_size,
                    fit_calibration=True,
                    compute_oof_calibration=not bool(skip_oof_cal),
                    collect_member_subsamples=False,
                    means=means,
                    stds=stds,
                )
                if float(val_wt_rep["micro_average_precision"]) > float(
                    val_eq_rep["micro_average_precision"]
                ):
                    val_chosen_rep = val_wt_rep
                    chosen_weights = cand_w
                else:
                    val_chosen_rep = val_eq_rep
                    chosen_weights = eq_w
                global_platt = val_chosen_rep["affine_platt_sm_ef1"]
                size_platt = val_chosen_rep["size_stratified_affine_platt"]
        else:
            val_chosen_rep = val_eq_rep
            chosen_weights = eq_w
            global_platt = val_chosen_rep["affine_platt_sm_ef1"]
            size_platt = val_chosen_rep["size_stratified_affine_platt"]
    finally:
        if hasattr(val_ds, "close"):
            val_ds.close()

    val_payload = {
        "schema": "wfd_track2_e2_ensemble_val_v1",
        "fold_id": int(fold_id),
        "train_years": list(fold["train_years"]),
        "val_year": int(fold["val_year"]),
        "sealed_test_year": int(fold["test_year"]),
        "test_evaluated": False,
        "members": member_labels,
        "member_checkpoint_sha256s": member_shas,
        "single_pass_val": bool(single_pass_val),
        "equal_weight_val_ap": float(val_eq_rep["micro_average_precision"]),
        "equal_subsample_val_ap": eq_sub_ap,
        "weighted_subsample_val_ap": wt_sub_ap,
        "selected_weights": chosen_weights,
        "tta_views": int(tta_views),
        "tile_overlap": float(tile_overlap),
        "val_ap": float(val_chosen_rep["micro_average_precision"]),
        "val_macro_ap": float(val_chosen_rep["event_macro_average_precision"]),
        "size_stratified_event_ap": val_chosen_rep["size_stratified_event_ap"],
        "affine_platt_sm_ef1": global_platt,
        "size_stratified_affine_platt": size_platt,
        "observable_size_oof_calibration": val_chosen_rep["observable_size_oof_calibration"],
        "recipe_sha256": recipe_sha,
    }
    val_rep_path.write_text(json.dumps(val_payload, indent=2, default=str) + "\n", encoding="utf-8")

    outputs: dict[str, Path] = {"val_report": val_rep_path}
    if not allow_test_eval:
        return outputs

    assert hdf5_root is not None
    assert means is not None and stds is not None
    test_ds = WSTSHDF5Dataset(
        hdf5_root,
        [int(fold["test_year"])],
        means=means,
        stds=stds,
        is_train=False,
        cache_dir=out_dir,
        max_cache_bytes=800_000_000,
        mmap_dir=mmap_dir,
        return_raw_23=(mmap_dir is not None),
        seed=seed + 99,
    )
    try:
        test_loader = DataLoader(
            test_ds,
            batch_size=1,
            sampler=SequentialSampler(cast(Any, test_ds)),
            num_workers=num_w,
            pin_memory=pin_mem,
        )
        test_rep = evaluate_e2_tiled128(
            models_and_temps,
            test_loader,
            device,
            expected_year=int(fold["test_year"]),
            member_weights=chosen_weights,
            tile_overlap=tile_overlap,
            tta_views=tta_views,
            tile_batch_size=tile_batch_size,
            fit_calibration=False,
            fixed_global_platt=global_platt,
            fixed_size_platt=size_platt,
            means=means,
            stds=stds,
        )
    finally:
        test_ds.close()

    test_payload = {
        "schema": "wfd_track2_e2_ensemble_test_v1",
        "fold_id": int(fold_id),
        "train_years": list(fold["train_years"]),
        "val_year": int(fold["val_year"]),
        "test_year": int(fold["test_year"]),
        "test_evaluated": True,
        "members": member_labels,
        "member_checkpoint_sha256s": member_shas,
        "selected_weights": chosen_weights,
        "tta_views": int(tta_views),
        "tile_overlap": float(tile_overlap),
        "tiled128_test_ap": float(test_rep["micro_average_precision"]),
        "event_macro_average_precision": float(test_rep["event_macro_average_precision"]),
        "size_stratified_event_ap": test_rep["size_stratified_event_ap"],
        "raw_05_metrics": test_rep["raw_05_metrics"],
        "global_platt_frozen_metrics": test_rep["global_platt_frozen_metrics"],
        "size_stratified_platt_frozen_metrics": test_rep["size_stratified_platt_frozen_metrics"],
        "test_event_metrics": test_rep,
        "recipe_sha256": recipe_sha,
    }
    test_rep_path.write_text(
        json.dumps(test_payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    outputs["test_report"] = test_rep_path
    return outputs


def summarize_e2_12fold_campaign(campaign_root: Path) -> dict[str, Any]:
    """Aggregate FOLD_*_E2_ENSEMBLE_TEST_REPORT.json across 12 LOYO folds."""
    by_fold: dict[int, dict[str, Any]] = {}
    for fp in sorted(campaign_root.rglob("FOLD_*_E2_ENSEMBLE_TEST_REPORT.json")):
        payload = json.loads(fp.read_text(encoding="utf-8"))
        if payload.get("test_evaluated") is True:
            by_fold[int(payload["fold_id"])] = payload

    completed = sorted(by_fold.keys())
    missing = [k for k in range(12) if k not in by_fold]
    if not completed:
        return {
            "schema": "wfd_track2_e2_12fold_campaign_summary_v1",
            "completed_folds": [],
            "num_completed": 0,
            "missing_folds": missing,
            "mean_ap": None,
            "beats_e1_04755": False,
            "beats_sota_0478": False,
        }

    aps: list[float] = []
    g_f1s: list[float] = []
    g_ratios: list[float] = []
    s_f1s: list[float] = []
    s_ious: list[float] = []
    s_ratios: list[float] = []
    by_year: dict[str, list[float]] = {}
    rows: list[dict[str, Any]] = []
    for k in completed:
        e = by_fold[k]
        ap = float(e["tiled128_test_ap"])
        gm = e["global_platt_frozen_metrics"]
        sm = e["size_stratified_platt_frozen_metrics"]
        yr = str(int(e["test_year"]))
        aps.append(ap)
        g_f1s.append(float(gm["micro_f1"]))
        g_ratios.append(float(gm["area_ratio"]))
        s_f1s.append(float(sm["micro_f1"]))
        s_ious.append(float(sm["micro_iou"]))
        s_ratios.append(float(sm["area_ratio"]))
        by_year.setdefault(yr, []).append(ap)
        rows.append(
            {
                "fold_id": k,
                "test_year": int(e["test_year"]),
                "tiled128_test_ap": ap,
                "global_platt_f1": float(gm["micro_f1"]),
                "global_platt_area_ratio": float(gm["area_ratio"]),
                "size_platt_f1": float(sm["micro_f1"]),
                "size_platt_iou": float(sm["micro_iou"]),
                "size_platt_area_ratio": float(sm["area_ratio"]),
            }
        )

    mean_ap = float(statistics.fmean(aps))
    g_in_band = sum(1 for r in g_ratios if 0.85 <= r <= 1.15)
    s_in_band = sum(1 for r in s_ratios if 0.85 <= r <= 1.15)
    return {
        "schema": "wfd_track2_e2_12fold_campaign_summary_v1",
        "campaign_root": str(campaign_root),
        "completed_folds": completed,
        "num_completed": len(completed),
        "missing_folds": missing,
        "folds": rows,
        "mean_ap": mean_ap,
        "std_ap": float(statistics.stdev(aps)) if len(aps) >= 2 else 0.0,
        "per_test_year_mean_ap": {
            yr: float(statistics.fmean(v)) for yr, v in sorted(by_year.items())
        },
        "global_platt_mean_f1": float(statistics.fmean(g_f1s)),
        "global_platt_folds_in_area_ratio_085_115": g_in_band,
        "size_platt_mean_f1": float(statistics.fmean(s_f1s)),
        "size_platt_mean_iou": float(statistics.fmean(s_ious)),
        "size_platt_folds_in_area_ratio_085_115": s_in_band,
        "beats_e1_04755": bool(len(completed) == 12 and mean_ap > 0.475542),
        "beats_sota_0478": bool(len(completed) == 12 and mean_ap > SOTA_12FOLD_TARGET_AP),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Leak-free Track 2 E2 ensemble evaluator & summarizer"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval-fold", help="Evaluate E2 multi-backbone ensemble on Fold-k")
    p_eval.add_argument("--fold-id", type=int, required=True)
    p_eval.add_argument("--member-dirs", nargs="+", type=Path, required=True)
    p_eval.add_argument("--out-dir", type=Path, required=True)
    p_eval.add_argument("--hdf5-root", type=Path, default=None)
    p_eval.add_argument("--mmap-dir", type=Path, default=None)
    p_eval.add_argument("--recipe-json", type=Path, default=None)
    p_eval.add_argument("--tta-views", type=int, default=8)
    p_eval.add_argument("--tile-overlap", type=float, default=0.5)
    p_eval.add_argument("--tile-batch-size", type=int, default=64)
    p_eval.add_argument("--min-member-weight", type=float, default=0.15)
    p_eval.add_argument("--num-workers", type=int, default=-1)
    p_eval.add_argument("--skip-oof-cal", action="store_true")
    p_eval.add_argument("--single-pass-val", action="store_true")
    p_eval.add_argument("--allow-test-eval", action="store_true")
    p_eval.add_argument("--dev-only", action="store_true")
    p_eval.add_argument("--synthetic-smoke", action="store_true")
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--force", action="store_true")

    p_sum = sub.add_parser("summarize", help="Summarize completed 12-fold E2 campaign")
    p_sum.add_argument("--campaign-dir", type=Path, required=True)
    p_sum.add_argument("--out-json", type=Path, default=None)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "summarize":
        summary = summarize_e2_12fold_campaign(args.campaign_dir)
        out_p = args.out_json or (args.campaign_dir / "CAMPAIGN_E2_12FOLD_SUMMARY.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, default=str), flush=True)
        return 0

    evaluate_e2_fold(
        fold_id=int(args.fold_id),
        member_dirs=args.member_dirs,
        out_dir=args.out_dir,
        hdf5_root=args.hdf5_root,
        mmap_dir=args.mmap_dir,
        recipe_json=args.recipe_json,
        tta_views=int(args.tta_views),
        tile_overlap=float(args.tile_overlap),
        tile_batch_size=int(args.tile_batch_size),
        min_member_weight=float(args.min_member_weight),
        num_workers=int(args.num_workers),
        skip_oof_cal=bool(args.skip_oof_cal),
        single_pass_val=bool(args.single_pass_val),
        allow_test_eval=bool(args.allow_test_eval),
        dev_only=bool(args.dev_only),
        synthetic_smoke=bool(args.synthetic_smoke),
        seed=int(args.seed),
        force=bool(args.force),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
