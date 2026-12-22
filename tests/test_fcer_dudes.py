"""Tests for Track 3 boundary-aware FCER + single-pass DUDES uncertainty distillation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from scripts.train_track3_fcer_dudes import _CompactStudentBackbone, run_dudes_calibration
from wildfire_front.ml.calibration_fit_contract import require_cache_contract
from wildfire_front.ml.fcer_dudes import (
    compute_asd_and_fcer_mask,
    evaluate_fcer_metrics,
    fit_event_grouped_temperature_and_contract,
)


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
    assert "teacher_entropy_fcer" in report
    sc = report["student_calibrated"]
    assert sc["oof_evaluated"] is True
    assert len(sc["oof_fold_temperatures"]) >= 2
    fc = sc["fit_contract"]
    assert float(sc["fcer_metrics"]["min_calibrated_confidence"]) < 0.45
    assert "min_calibrated_prob" in sc["fcer_metrics"]
    cache = np.load(tmp_path / "cal_cache_contract.npz", allow_pickle=False)
    require_cache_contract(cache, fc)


def test_oof_confidence_excludes_certain_background_and_residual_identity(tmp_path: Path) -> None:
    import torch

    # Crisp binary boundary (p=0.9999 inside, p=0.0001 outside) must have high certainty (> 0.9)
    n, h, w = 4, 32, 32
    gt = np.zeros((n, h, w), dtype=bool)
    gt[:, 10:22, 10:22] = True
    logits = np.where(gt, 9.2, -9.2).astype(np.float64)
    blob = tmp_path / "val_crisp.npz"
    np.savez_compressed(blob, logits=logits, targets=gt.astype(np.uint8))
    cal = fit_event_grouped_temperature_and_contract(
        logits,
        gt,
        ["ev_0", "ev_1", "ev_2", "ev_3"],
        binding={
            "product_id": "dudes_single_pass_v1",
            "protocol_id": "test_oof_v2",
            "model_sha256": "0" * 64,
        },
        val_paths=[blob],
    )
    assert cal["oof_evaluated"] is True
    assert float(cal["fcer_metrics"]["min_calibrated_confidence"]) > 0.90
    assert float(cal["fcer_metrics"]["fcer_abstain_fraction_045"]) == 0.0

    # Zero-initialized residual backbone must start at exact primary logit x[:, -1:]
    bb = _CompactStudentBackbone(in_ch=12, width=16)
    x = torch.randn(2, 12, 16, 16)
    with torch.no_grad():
        out = bb(x)
    assert torch.allclose(out, x[:, -1:], atol=1e-6)


def test_edt_fcer_mask_matches_binary_dilation_and_total_entropy_target(tmp_path: Path) -> None:
    from scipy.ndimage import binary_dilation, binary_erosion

    rng = np.random.default_rng(77)
    for _ in range(10):
        gt = rng.random((48, 48)) > 0.92
        pred = rng.random((48, 48)) > 0.90
        if not gt.any():
            gt[20:28, 20:28] = True
        asd, mask = compute_asd_and_fcer_mask(pred, gt, radius_multiplier=1.0)
        bt = gt ^ binary_erosion(gt)
        bp = pred ^ binary_erosion(pred) if pred.any() else pred
        rad = int(np.clip(round(asd), 2, 24))
        yy, xx = np.ogrid[-rad : rad + 1, -rad : rad + 1]
        struct = (xx * xx + yy * yy) <= (rad * rad)
        ref = binary_dilation(bt, structure=struct) | binary_dilation(bp, structure=struct)
        assert np.array_equal(mask, ref)

    n, h, w = 8, 32, 32
    yy, xx = np.mgrid[:h, :w]
    r = np.sqrt((xx - 16) ** 2 + (yy - 16) ** 2)
    features = rng.normal(0.0, 1.0, size=(n, 8, h, w)).astype(np.float32)
    member_logits = np.broadcast_to((6.0 - r) * 0.5, (3, n, h, w)).copy().astype(np.float32)
    targets = np.broadcast_to(r <= 6.0, (n, h, w)).copy()
    events = [f"ev_{i % 4}" for i in range(n)]
    rep = run_dudes_calibration(
        features,
        member_logits,
        targets,
        events,
        tmp_path,
        epochs=2,
        batch_size=2,
        uq_target="total_entropy",
    )
    assert rep["uq_target"] == "total_entropy"
    assert np.isfinite(rep["student_calibrated"]["fcer_metrics"]["fcer_brier"])
    assert rep["test_evaluated"] is False
    assert rep["num_train_events"] >= 1
    assert rep["num_eval_events"] >= 1
    mm = rep["matched_masks"]
    assert set(mm.keys()) == {
        "matched_teacher_fcer",
        "matched_gt_fixed_band_r6",
        "matched_union_fcer",
    }
    for m_name, m_val in mm.items():
        # Identical pixel denominator between teacher and student inside each matched mask
        assert (
            m_val["teacher_oof_metrics"]["fcer_pixels"]
            == m_val["student_oof_metrics"]["fcer_pixels"]
        ), m_name
        assert m_val["matched_fcer_pixels"] == m_val["student_oof_metrics"]["fcer_pixels"], m_name
    om = rep["omega_band_card_calibration"]
    assert om["schema"] == "wfd_omega_band_l2_platt_v1"
    assert np.isfinite(om["oof_card_brier"])

    from wildfire_front.ml.fcer_dudes import dudes_card_to_ml_live_metrics

    live_p = dudes_card_to_ml_live_metrics(
        0.38, mean_entropy=0.41, member_disagreement=0.12, mean_margin=0.25, abstain_below=0.45
    )
    assert live_p["schema"] == "ml_live_metrics_v1"
    assert live_p["abstain"] is True


def test_rich_undetached_dual_head_and_stratified_omega_crc(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n, h, w = 12, 32, 32
    yy, xx = np.mgrid[:h, :w]
    r = np.sqrt((xx - 16) ** 2 + (yy - 16) ** 2)
    features = rng.normal(0.0, 1.0, size=(n, 8, h, w)).astype(np.float32)
    member_logits = np.stack(
        [
            (7.0 - r) * 0.45 + rng.normal(0.0, 0.25, size=(n, h, w)),
            (7.2 - r) * 0.45 + rng.normal(0.0, 0.25, size=(n, h, w)),
            (6.8 - r) * 0.45 + rng.normal(0.0, 0.25, size=(n, h, w)),
        ],
        axis=0,
    ).astype(np.float32)
    targets = np.broadcast_to(r <= 7.0, (n, h, w)).copy()
    events = [f"ev_{i % 6}" for i in range(n)]

    rep = run_dudes_calibration(
        features,
        member_logits,
        targets,
        events,
        tmp_path,
        epochs=2,
        batch_size=4,
        uq_target="hybrid",
        backbone_mode="rich",
        backbone_width=16,
        decouple_uq_head=False,
        dual_uq_heads=True,
        stratify_empty_band=True,
        w_rank=0.2,
        w_gt_bce=0.15,
        w_epistemic=0.25,
    )
    assert rep["test_evaluated"] is False
    assert rep["backbone_mode"] == "rich"
    assert rep["decouple_uq_head"] is False
    assert rep["dual_uq_heads"] is True
    assert rep["stratify_empty_band"] is True
    om = rep["omega_band_card_calibration"]
    assert om["stratified_empty_band"] is True
    assert "conformal_risk_control" in om
    assert "alpha_0.10" in om["conformal_risk_control"]
    assert om["conformal_risk_control"]["alpha_0.10"]["crc_granularity"] == (
        "event_grouped_nested_oof"
    )
    assert "omega_band_card_calibration_r012" in rep
    assert np.isfinite(
        rep["matched_masks"]["matched_teacher_fcer"]["student_oof_metrics"]["fcer_brier"]
    )


def test_omega_band_has_no_target_leakage_and_nested_event_crc() -> None:
    from wildfire_front.ml.fcer_dudes import fit_omega_band_card_calibrator

    rng = np.random.default_rng(2026)
    n, h, w = 80, 16, 16
    # Pure noise features/predictions with empty predicted foreground (p < 0.5).
    # Previously, y_arr[i].any() leaked ground truth into has_band and drove Brier -> ~0.0004.
    probs = rng.uniform(0.05, 0.35, size=(n, h, w)).astype(np.float64)
    unc = rng.uniform(0.1, 0.4, size=(n, h, w)).astype(np.float64)
    band = np.ones((n, h, w), dtype=bool)
    events = [f"ev_{i % 20}" for i in range(n)]
    # Half empty GT (brier <= 0.08), half active GT (brier > 0.08)
    targets = np.zeros((n, h, w), dtype=bool)
    for i in range(n):
        if i % 2 == 1:
            targets[i, 2:14, 2:14] = True

    res = fit_omega_band_card_calibrator(
        probs,
        unc,
        targets,
        events,
        band,
        brier_good_cutoff=0.08,
        n_splits=5,
        stratify_empty_band=True,
        conformal_risk_alphas=(0.10,),
    )
    # Without leakage, pure-noise OOF card Brier must remain near chance (~0.25), never ~0.0004.
    assert res["oof_card_brier"] > 0.20, f"target leakage detected: {res['oof_card_brier']}"
    crc = res["conformal_risk_control"]["alpha_0.10"]
    assert crc["crc_granularity"] == "event_grouped_nested_oof"
    assert crc["mean_train_events"] == pytest.approx(16.0)
    assert 0.0 <= crc["oof_event_mean_risk"] <= 1.0
