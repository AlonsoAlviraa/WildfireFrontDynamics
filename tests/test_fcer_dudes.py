"""Tests for Track 3 boundary-aware FCER + single-pass DUDES uncertainty distillation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.train_track3_fcer_dudes import run_dudes_calibration
from wildfire_front.ml.calibration_fit_contract import require_cache_contract
from wildfire_front.ml.fcer_dudes import compute_asd_and_fcer_mask, evaluate_fcer_metrics


def test_fcer_band_and_dudes_calibration_contract(tmp_path: Path) -> None:
    gt = np.zeros((64, 64), dtype=bool)
    gt[24:40, 24:40] = True
    pred = np.zeros((64, 64), dtype=bool)
    pred[25:41, 25:41] = True

    asd, fcer = compute_asd_and_fcer_mask(pred, gt, radius_multiplier=1.0)
    assert 0.5 <= asd <= 3.0
    assert 0 < int(fcer.sum()) < gt.size

    metrics = evaluate_fcer_metrics(
        pred[None].astype(np.float64) * 0.9 + 0.05,
        np.ones((1, 64, 64)) * 0.2,
        gt[None],
    )
    assert metrics["fcer_brier"] < 0.25

    rng = np.random.default_rng(11)
    n, h, w = 8, 32, 32
    yy, xx = np.mgrid[:h, :w]
    r = np.sqrt((xx - 16) ** 2 + (yy - 16) ** 2)
    features = rng.normal(0.0, 1.0, size=(n, 12, h, w)).astype(np.float32)
    member_logits = np.broadcast_to((6.0 - r) * 0.5, (3, n, h, w)).copy().astype(np.float32)
    targets = np.broadcast_to(r <= 6.0, (n, h, w)).copy()
    events = [f"ev_{i % 4}" for i in range(n)]

    report = run_dudes_calibration(
        features,
        member_logits,
        targets,
        events,
        tmp_path,
        epochs=3,
        batch_size=2,
    )
    assert report["split_disjoint"] is True
    assert set(report["train_events"]).isdisjoint(set(report["eval_events"]))
    assert report["breaks_legacy_0699_floor"] is True
    fc = report["student_calibrated"]["fit_contract"]
    assert float(report["student_calibrated"]["fcer_metrics"]["min_calibrated_confidence"]) < 0.45
    cache = np.load(tmp_path / "cal_cache_contract.npz", allow_pickle=False)
    require_cache_contract(cache, fc)
