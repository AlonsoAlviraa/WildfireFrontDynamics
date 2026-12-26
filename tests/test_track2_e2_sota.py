"""Tests for Track 2 E2 SOTA trainer, size-stratified Affine Platt calibration, and 12-fold evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("h5py")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from scripts.eval_track2_e2_12fold import (
    evaluate_e2_fold,
    fit_val_simplex_weights,
    summarize_e2_12fold_campaign,
)
from scripts.train_track2_e2_sota import (
    assert_dev_fold_guard,
    backbone_slug,
    resolve_amp_e2,
)
from scripts.train_track2_e2_sota import (
    main as e2_train_main,
)
from wildfire_front.ml.wsts_smallfire_v2 import (
    apply_size_stratified_affine_platt,
    fit_size_stratified_affine_platt_sm_ef1,
)


def test_size_stratified_affine_platt_shrinkage_fallback_and_apply() -> None:
    rng = np.random.default_rng(2026)
    logits: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    obs_px: list[float] = []
    event_ids: list[str] = []

    # Large bucket has plenty of positives (>5000); small bucket stays sparse -> shrinkage/fallback
    for ev_i in range(4):
        tg_s = (rng.random(400) < 0.05).astype(np.float32)
        lg_s = np.where(tg_s > 0.5, 1.4, -1.8) - 2.302585 + rng.normal(0.0, 0.3, 400)
        logits.append(lg_s.astype(np.float32))
        targets.append(tg_s)
        obs_px.append(120.0)
        event_ids.append(f"ev_s_{ev_i}")

    for ev_i in range(4):
        tg_l = (rng.random(4000) < 0.45).astype(np.float32)
        lg_l = np.where(tg_l > 0.5, 2.0, -2.1) - 1.5 + rng.normal(0.0, 0.3, 4000)
        logits.append(lg_l.astype(np.float32))
        targets.append(tg_l)
        obs_px.append(3500.0)
        event_ids.append(f"ev_l_{ev_i}")

    cal = fit_size_stratified_affine_platt_sm_ef1(
        logits, targets, obs_px, event_ids, min_bucket_pos_pixels=500, shrinkage_prior_pos=2000.0
    )
    assert cal["stratification_source"] == "observable_prestep_ch39"
    assert cal["buckets"]["small"]["used_fallback"] is True
    assert cal["buckets"]["medium"]["used_fallback"] is True
    assert cal["buckets"]["large"]["used_fallback"] is False
    assert 0.0 < cal["buckets"]["large"]["shrinkage_weight"] < 1.0
    assert 0.85 <= cal["val_area_ratio_sm_ef1"] <= 1.15

    probs, preds = apply_size_stratified_affine_platt(logits[:2], obs_px[:2], cal)
    assert len(probs) == 2 and len(preds) == 2
    assert probs[0].shape == logits[0].shape


def test_e2_amp_and_dev_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_amp_e2(torch.device("cpu"), "caformer_s18.sail_in22k_ft_in1k") == (
        False,
        torch.float32,
        False,
    )
    # SM<8 (e.g. T4) must disable FP16 AMP when rollout_steps >= 2 even for ResNet backbones.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (7, 5))
    assert resolve_amp_e2(torch.device("cuda"), "resnet34d", rollout_steps=1) == (
        True,
        torch.float16,
        True,
    )
    assert resolve_amp_e2(torch.device("cuda"), "resnet34d", rollout_steps=2) == (
        False,
        torch.float32,
        False,
    )
    assert backbone_slug("caformer_s18.sail_in22k_ft_in1k") == "caformer_s18_sail_in22k_ft_in1k"

    with pytest.raises(RuntimeError):
        assert_dev_fold_guard(1, dev_only=True)
    bad_dir = tmp_path / "2021"
    bad_dir.mkdir()
    with pytest.raises(RuntimeError):
        assert_dev_fold_guard(0, dev_only=True, hdf5_root=tmp_path)


def test_e2_synthetic_train_ensemble_eval_and_summarize(tmp_path: Path) -> None:
    m1_dir = tmp_path / "m_res18"
    m2_dir = tmp_path / "m_gn"
    for b_name, m_dir in (("resnet18", m1_dir), ("wsts_gn_res18", m2_dir)):
        rc = e2_train_main(
            [
                "--fold-id",
                "0",
                "--dev-only",
                "--backbone",
                b_name,
                "--out-dir",
                str(m_dir),
                "--epochs",
                "1",
                "--batch-size",
                "4",
                "--rollout-steps",
                "2",
                "--rollout-weight",
                "0.35",
                "--tta-views",
                "1",
                "--mid-tta-views",
                "1",
                "--eval-start",
                "1",
                "--eval-every",
                "1",
                "--skip-oof-cal",
                "--synthetic-smoke",
            ]
        )
        assert rc == 0
        rep = json.loads(
            (m_dir / f"REPORT_fold0_{backbone_slug(b_name)}_none.json").read_text(encoding="utf-8")
        )
        assert rep["test_evaluated"] is False
        assert rep["rollout_steps"] == 2
        assert "size_stratified_affine_platt" in rep
        assert rep["observable_size_oof_calibration"] is None

    ens_dir = tmp_path / "ens_dev"
    outs = evaluate_e2_fold(
        fold_id=0,
        member_dirs=[m1_dir, m2_dir],
        out_dir=ens_dir,
        tta_views=1,
        skip_oof_cal=True,
        single_pass_val=True,
        dev_only=True,
        synthetic_smoke=True,
    )
    assert "test_report" not in outs
    val_rep = json.loads(outs["val_report"].read_text(encoding="utf-8"))
    assert val_rep["test_evaluated"] is False
    assert val_rep["single_pass_val"] is True
    assert val_rep["observable_size_oof_calibration"] is None
    assert "affine_platt_sm_ef1" in val_rep and "size_stratified_affine_platt" in val_rep
    assert isinstance(val_rep["weighted_subsample_val_ap"], float)
    assert len(val_rep["selected_weights"]) == 2
    assert abs(sum(val_rep["selected_weights"]) - 1.0) < 1e-5

    # Refusing allow_test_eval with dev_only
    with pytest.raises(RuntimeError):
        evaluate_e2_fold(
            fold_id=0,
            member_dirs=[m1_dir, m2_dir],
            out_dir=ens_dir,
            allow_test_eval=True,
            dev_only=True,
            synthetic_smoke=True,
        )

    # Test simplex weights helper & 12-fold summarizer on mock fold reports
    rng = np.random.default_rng(1)
    y_sub = (rng.random(200) < 0.3).astype(np.uint8)
    w_opt = fit_val_simplex_weights(
        [np.where(y_sub > 0, 1.8, -1.8) + rng.normal(0.0, 0.9, 200), rng.normal(0.0, 1.5, 200)],
        y_sub,
        min_weight=0.15,
    )
    assert w_opt[0] > w_opt[1]

    mock_camp = tmp_path / "campaign"
    mock_camp.mkdir()
    for f_id in range(12):
        yr = 2021 - (f_id // 6)
        (mock_camp / f"FOLD_{f_id:02d}_E2_ENSEMBLE_TEST_REPORT.json").write_text(
            json.dumps(
                {
                    "fold_id": f_id,
                    "test_year": yr,
                    "test_evaluated": True,
                    "tiled128_test_ap": 0.490,
                    "global_platt_frozen_metrics": {
                        "micro_f1": 0.50,
                        "micro_iou": 0.33,
                        "area_ratio": 1.05,
                    },
                    "size_stratified_platt_frozen_metrics": {
                        "micro_f1": 0.51,
                        "micro_iou": 0.34,
                        "area_ratio": 1.02,
                    },
                }
            ),
            encoding="utf-8",
        )
    summary = summarize_e2_12fold_campaign(mock_camp)
    assert summary["num_completed"] == 12
    assert summary["beats_sota_0478"] is True
    assert summary["size_platt_folds_in_area_ratio_085_115"] == 12
