"""Leak-free per-fold ensemble evaluation and 12-fold LOYO campaign aggregator for Track 2."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
from torch.utils.data import DataLoader, SequentialSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_track2_wsts_utae_ar import (  # noqa: E402
    SOTA_12FOLD_TARGET_AP,
    WSTSHDF5Dataset,
    compute_fold_stats_and_pos_weight,
    evaluate_ensemble_tiled128,
    stage_fold_to_fp16_mmap,
)
from wildfire_front.ml.wsts_12fold_protocol import official_fold_row  # noqa: E402
from wildfire_front.ml.wsts_recipe_contract import recipe_errors  # noqa: E402
from wildfire_front.ml.wsts_utae_ar_physics import (  # noqa: E402
    PhysicsGatedUTAEAR,
    spec_for_wsts_subset,
)


def _resolve_member_artifacts(member_dir: Path, fold_id: int) -> tuple[dict[str, Any], Path]:
    """Load a fold member's ctrl=none report and verify its weights SHA-256."""
    rep_matches = sorted(member_dir.glob(f"REPORT_fold{fold_id}_*_none.json"))
    if len(rep_matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly 1 REPORT_fold{fold_id}_*_none.json under {member_dir}, found {rep_matches}"
        )
    rep = json.loads(rep_matches[0].read_text(encoding="utf-8"))
    if int(rep.get("fold_id", -1)) != fold_id:
        raise RuntimeError(f"Fold mismatch in {rep_matches[0]}: {rep.get('fold_id')} != {fold_id}")
    if str(rep.get("control_mode", "")) != "none":
        raise RuntimeError(
            f"Refusing control member {rep_matches[0]}: control_mode={rep.get('control_mode')}"
        )
    backbone = str(rep["backbone"])
    weights_path = member_dir / f"best_fold{fold_id}_{backbone}_none_weights.pt"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing weights file: {weights_path}")
    obs_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    exp_sha = str(rep.get("checkpoint_sha256", ""))
    if obs_sha != exp_sha:
        raise RuntimeError(f"Weights SHA-256 mismatch for {weights_path}: {obs_sha} != {exp_sha}")
    return rep, weights_path


def evaluate_fold_ensemble(
    *,
    fold_id: int,
    hdf5_root: Path,
    recipe_json: Path,
    member_dirs: Sequence[Path],
    out_dir: Path,
    mmap_dir: Path | None = None,
    tta_views: int = 4,
    blend_mode: str = "logit_mean",
    tile_batch_size: int = 64,
    seed: int = 42,
    force: bool = False,
) -> Path:
    """Evaluate a frozen multi-backbone ensemble on Fold-k VAL (fit) then Fold-k TEST (once, frozen)."""
    if blend_mode not in {"logit_mean", "prob_mean"}:
        raise ValueError(f"Unsupported blend_mode={blend_mode!r}")
    if len(member_dirs) < 2:
        raise ValueError(f"Ensemble requires >=2 member_dirs, got {len(member_dirs)}")

    fold = official_fold_row(fold_id)
    if not recipe_json.is_file():
        raise FileNotFoundError(f"Missing frozen recipe JSON: {recipe_json}")
    recipe_bytes = recipe_json.read_bytes()
    recipe = json.loads(recipe_bytes.decode("utf-8"))
    recipe_sha = hashlib.sha256(recipe_bytes).hexdigest()
    runner_path = ROOT / "scripts" / "train_track2_wsts_utae_ar.py"
    runner_sha = hashlib.sha256(runner_path.read_bytes()).hexdigest()
    errs = recipe_errors(recipe, fold_id=fold_id, runner_sha256=runner_sha)
    if errs:
        raise RuntimeError(f"Frozen 12-fold recipe verification failed: {errs}")

    out_dir.mkdir(parents=True, exist_ok=True)
    test_rep_path = out_dir / f"FOLD_{fold_id:02d}_ENSEMBLE_TEST_REPORT.json"
    val_rep_path = out_dir / f"FOLD_{fold_id:02d}_ENSEMBLE_VAL_REPORT.json"
    if test_rep_path.is_file() and not force:
        print(f"Skipping completed Fold-{fold_id} ensemble TEST ({test_rep_path})", flush=True)
        return test_rep_path

    if mmap_dir is not None:
        stage_fold_to_fp16_mmap(
            hdf5_root,
            [*fold["train_years"], int(fold["val_year"]), int(fold["test_year"])],
            mmap_dir,
            max_workers=4,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    models_and_temps: list[tuple[torch.nn.Module, float]] = []
    member_shas: dict[str, str] = {}
    member_labels: list[str] = []
    for m_dir in member_dirs:
        rep_m, w_path = _resolve_member_artifacts(m_dir, fold_id)
        subset_m = str(rep_m.get("feature_subset", "all"))
        bb_m = str(rep_m["backbone"])
        spec_m = spec_for_wsts_subset(
            subset_m,
            backbone_name=bb_m,
            pretrained=False,
            attention_heads=int(rep_m.get("attention_heads", 16)),
            rollout_steps=int(rep_m.get("rollout_steps", 1)),
            use_physics_attention=bool(rep_m.get("use_physics_attention", False)),
            use_advection=bool(rep_m.get("use_advection", False)),
            use_reliability_gate=bool(rep_m.get("use_reliability_gate", True)),
            full_res_env_channels=int(rep_m.get("full_res_env_channels", 24)),
            control_mode="none",
        )
        mod_m = PhysicsGatedUTAEAR(spec_m).to(device)
        mod_m.load_state_dict(torch.load(w_path, map_location=device, weights_only=True))
        models_and_temps.append((mod_m, float(rep_m.get("best_val_temperature", 1.0))))
        label = f"{bb_m}:{subset_m}"
        member_labels.append(label)
        member_shas[label] = str(rep_m["checkpoint_sha256"])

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
    try:
        val_loader = DataLoader(
            val_ds, batch_size=1, sampler=SequentialSampler(cast(Any, val_ds)), num_workers=0
        )
        val_rep = evaluate_ensemble_tiled128(
            models_and_temps,
            val_loader,
            device,
            expected_year=int(fold["val_year"]),
            tta_views=tta_views,
            tile_batch_size=tile_batch_size,
            fit_calibration=True,
            fixed_blend_mode=blend_mode,
            means=means,
            stds=stds,
        )
    finally:
        val_ds.close()

    val_cal = val_rep["area_calibrated"]
    val_temp = float(val_cal["temperature"])
    val_thr = float(val_cal["threshold"])
    val_payload = {
        "schema": "wfd_track2_12fold_ensemble_val_v1",
        "fold_id": fold_id,
        "train_years": list(fold["train_years"]),
        "val_year": int(fold["val_year"]),
        "members": member_labels,
        "member_checkpoint_sha256s": member_shas,
        "blend_mode": blend_mode,
        "tta_views": int(tta_views),
        "val_ap": float(val_rep["micro_average_precision"]),
        "prob_mean_ap": float(val_rep["prob_mean_ap"]),
        "logit_mean_ap": float(val_rep["logit_mean_ap"]),
        "area_calibrated": val_cal,
        "recipe_sha256": recipe_sha,
        "test_evaluated": False,
    }
    val_rep_path.write_text(json.dumps(val_payload, indent=2, default=str) + "\n", encoding="utf-8")

    test_ds = WSTSHDF5Dataset(
        hdf5_root,
        [int(fold["test_year"])],
        means=means,
        stds=stds,
        is_train=False,
        cache_dir=out_dir,
        max_cache_bytes=800_000_000,
        mmap_dir=mmap_dir,
        return_raw_23=use_mmap,
        seed=seed + 99,
    )
    try:
        test_loader = DataLoader(
            test_ds, batch_size=1, sampler=SequentialSampler(cast(Any, test_ds)), num_workers=0
        )
        test_rep = evaluate_ensemble_tiled128(
            models_and_temps,
            test_loader,
            device,
            expected_year=int(fold["test_year"]),
            tta_views=tta_views,
            tile_batch_size=tile_batch_size,
            fit_calibration=False,
            fixed_blend_mode=blend_mode,
            fixed_temperature=val_temp,
            fixed_threshold=val_thr,
            means=means,
            stds=stds,
        )
    finally:
        test_ds.close()

    test_payload = {
        "schema": "wfd_track2_12fold_ensemble_test_v1",
        "fold_id": fold_id,
        "train_years": list(fold["train_years"]),
        "val_year": int(fold["val_year"]),
        "test_year": int(fold["test_year"]),
        "test_evaluated": True,
        "members": member_labels,
        "member_checkpoint_sha256s": member_shas,
        "blend_mode": blend_mode,
        "tta_views": int(tta_views),
        "best_val_temperature_applied": val_temp,
        "best_val_threshold_applied": val_thr,
        "tiled128_test_ap": float(test_rep["micro_average_precision"]),
        "test_event_metrics": test_rep,
        "recipe_sha256": recipe_sha,
    }
    test_rep_path.write_text(
        json.dumps(test_payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(
        f"[Track2 12-Fold Ensemble] fold={fold_id:02d} test_year={fold['test_year']} "
        f"val_ap={val_payload['val_ap']:.6f} test_ap={test_payload['tiled128_test_ap']:.6f} "
        f"f1={test_rep['area_calibrated']['val_f1']:.4f} ratio={test_rep['area_calibrated']['area_ratio']:.3f}",
        flush=True,
    )
    return test_rep_path


def _summarize_fold_entries(entries: dict[int, dict[str, Any]]) -> dict[str, Any]:
    completed = sorted(entries.keys())
    missing = [k for k in range(12) if k not in entries]
    if not completed:
        return {
            "completed_folds": [],
            "num_completed": 0,
            "missing_folds": missing,
            "folds": [],
            "mean_ap": None,
            "std_ap": None,
            "std_ap_pop": None,
            "per_test_year_mean_ap": {},
            "mean_f1": None,
            "mean_iou": None,
            "mean_area_ratio": None,
            "beats_industry_0475": False,
            "beats_sota_0478": False,
        }

    aps: list[float] = []
    f1s: list[float] = []
    ious: list[float] = []
    ratios: list[float] = []
    by_year: dict[str, list[float]] = {}
    rows: list[dict[str, Any]] = []
    for k in completed:
        e = entries[k]
        ap = float(e["tiled128_test_ap"])
        cal = e["test_event_metrics"]["area_calibrated"]
        yr = str(int(e["test_year"]))
        aps.append(ap)
        f1s.append(float(cal["val_f1"]))
        ious.append(float(cal["val_iou"]))
        ratios.append(float(cal["area_ratio"]))
        by_year.setdefault(yr, []).append(ap)
        rows.append(
            {
                "fold_id": k,
                "test_year": int(e["test_year"]),
                "tiled128_test_ap": ap,
                "f1": float(cal["val_f1"]),
                "iou": float(cal["val_iou"]),
                "area_ratio": float(cal["area_ratio"]),
            }
        )

    mean_ap = float(statistics.fmean(aps))
    std_ap = float(statistics.stdev(aps)) if len(aps) >= 2 else 0.0
    std_pop = float(statistics.pstdev(aps)) if len(aps) >= 2 else 0.0
    return {
        "completed_folds": completed,
        "num_completed": len(completed),
        "missing_folds": missing,
        "folds": rows,
        "mean_ap": mean_ap,
        "std_ap": std_ap,
        "std_ap_pop": std_pop,
        "per_test_year_mean_ap": {
            yr: float(statistics.fmean(vals)) for yr, vals in sorted(by_year.items())
        },
        "mean_f1": float(statistics.fmean(f1s)),
        "mean_iou": float(statistics.fmean(ious)),
        "mean_area_ratio": float(statistics.fmean(ratios)),
        "beats_industry_0475": bool(len(completed) == 12 and mean_ap > 0.475),
        "beats_sota_0478": bool(len(completed) == 12 and mean_ap > SOTA_12FOLD_TARGET_AP),
    }


def aggregate_12fold_campaign(campaign_root: Path) -> dict[str, Any]:
    """Scan a 12-fold campaign tree and summarize single-backbone and ensemble TEST results."""
    single_by_backbone: dict[str, dict[int, dict[str, Any]]] = {}
    ensemble_by_fold: dict[int, dict[str, Any]] = {}

    for fp in sorted(campaign_root.rglob("FOLD_*_TEST_REPORT.json")):
        payload = json.loads(fp.read_text(encoding="utf-8"))
        schema = str(payload.get("schema", ""))
        fold_id = int(payload["fold_id"])
        if schema == "wfd_track2_12fold_ensemble_test_v1" or fp.name.endswith(
            "_ENSEMBLE_TEST_REPORT.json"
        ):
            ensemble_by_fold[fold_id] = payload
            continue
        if not payload.get("test_evaluated", False):
            continue
        bb_name: str | None = None
        val_reps = sorted(fp.parent.glob(f"REPORT_fold{fold_id}_*_none.json"))
        if val_reps:
            bb_name = str(json.loads(val_reps[0].read_text(encoding="utf-8")).get("backbone", ""))
        if not bb_name:
            bb_name = fp.parent.name
        single_by_backbone.setdefault(bb_name, {})[fold_id] = payload

    return {
        "schema": "wfd_track2_12fold_campaign_summary_v1",
        "campaign_root": str(campaign_root),
        "sota_12fold_target_ap": SOTA_12FOLD_TARGET_AP,
        "industry_12fold_ref_ap": 0.475,
        "ensemble": _summarize_fold_entries(ensemble_by_fold),
        "single_models": {
            bb: _summarize_fold_entries(folds) for bb, folds in sorted(single_by_backbone.items())
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Leak-free Track 2 12-fold ensemble evaluator & aggregator"
    )
    parser.add_argument("--aggregate-root", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--fold-id", type=int, default=None)
    parser.add_argument("--hdf5-root", type=Path, default=None)
    parser.add_argument("--recipe-json", type=Path, default=None)
    parser.add_argument("--member-dirs", nargs="*", type=Path, default=())
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--mmap-dir", type=Path, default=None)
    parser.add_argument("--tta-views", type=int, default=4)
    parser.add_argument("--blend-mode", choices=("logit_mean", "prob_mean"), default="logit_mean")
    parser.add_argument("--tile-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.aggregate_root is not None:
        summary = aggregate_12fold_campaign(args.aggregate_root)
        text = json.dumps(summary, indent=2, default=str) + "\n"
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(text, encoding="utf-8")
        print(text, end="", flush=True)
        return 0

    if (
        args.fold_id is None
        or args.hdf5_root is None
        or args.recipe_json is None
        or not args.member_dirs
        or args.out_dir is None
    ):
        raise ValueError(
            "Per-fold mode requires --fold-id, --hdf5-root, --recipe-json, --member-dirs, and --out-dir"
        )
    evaluate_fold_ensemble(
        fold_id=int(args.fold_id),
        hdf5_root=args.hdf5_root,
        recipe_json=args.recipe_json,
        member_dirs=args.member_dirs,
        out_dir=args.out_dir,
        mmap_dir=args.mmap_dir,
        tta_views=int(args.tta_views),
        blend_mode=str(args.blend_mode),
        tile_batch_size=int(args.tile_batch_size),
        seed=int(args.seed),
        force=bool(args.force),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
