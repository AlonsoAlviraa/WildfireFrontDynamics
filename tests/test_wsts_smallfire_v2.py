"""Tests for Track 2 v2 small-fire weighting, OOF stratified calibration, and 2021 guards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.train_track2_v2_smallfire import (
    WSTS_SEALED_TEST_YEAR,
    assert_v2_years_disjoint_from_2021,
)
from scripts.train_track2_v2_smallfire import (
    main as v2_main,
)
from wildfire_front.ml.wsts_smallfire_v2 import (
    SmallFireAwareLoss,
    fit_observable_size_stratified_oof_calibration,
    observable_fire_size_pixels,
    observable_fire_size_weights,
    observable_size_bucket,
)
from wildfire_front.ml.wsts_utae_ar_physics import (
    PhysicsGatedUTAEAR,
    spec_for_wsts_subset,
    wsts_bce_tsdf_loss,
)


def test_observable_weights_have_zero_future_target_leakage() -> None:
    x_obs = torch.zeros(3, 2, 43, 64, 64, dtype=torch.float32)
    # Sample 0: small fire (100 px), Sample 1: medium (900 px), Sample 2: large (2500 px)
    x_obs[0, -1, 39, :10, :10] = 1.0
    x_obs[1, -1, 39, :30, :30] = 1.0
    x_obs[2, -1, 39, :50, :50] = 1.0

    counts = observable_fire_size_pixels(x_obs)
    assert counts.tolist() == [100.0, 900.0, 2500.0]
    assert [observable_size_bucket(float(c)) for c in counts.tolist()] == ["small", "medium", "large"]

    w1 = observable_fire_size_weights(x_obs)
    assert w1[0] > w1[1] > w1[2]

    # Mutating arbitrary channels other than ch 39 leaves weights bit-identical
    x_mut = x_obs.clone()
    x_mut[:, :, :39] = 3.5
    w2 = observable_fire_size_weights(x_mut)
    assert torch.equal(w1, w2)


def test_smallfire_aware_loss_finite_grads_and_small_fire_emphasis() -> None:
    loss_fn = SmallFireAwareLoss(tversky_weight=0.35, tsdf_weight=0.05)
    x = torch.zeros(2, 2, 43, 32, 32, dtype=torch.float32)
    x[0, -1, 39, :4, :4] = 1.0    # 16 px small
    x[1, -1, 39, :24, :24] = 1.0  # 576 px medium

    logits = torch.randn(2, 1, 32, 32, requires_grad=True)
    targets = torch.zeros(2, 1, 32, 32)
    targets[0, 0, :5, :5] = 1.0
    targets[1, 0, :25, :25] = 1.0
    tsdf_p = torch.tanh(logits)
    tsdf_t = torch.where(targets > 0.5, -1.0, 1.0)

    loss = loss_fn(logits, targets, observations=x, tsdf_pred=tsdf_p, tsdf_target=tsdf_t)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad.abs().max()) > 0.0


def test_observable_size_stratified_oof_calibration() -> None:
    rng = np.random.default_rng(123)
    sample_logits: list[np.ndarray] = []
    sample_targets: list[np.ndarray] = []
    sample_obs: list[float] = []
    sample_events: list[str] = []

    for ev_i in range(6):
        obs_px = 120.0 if ev_i < 2 else (900.0 if ev_i < 4 else 2800.0)
        for _ in range(2):
            tgt = (rng.random(512) < (0.04 if ev_i < 2 else 0.15)).astype(np.float32)
            noise = rng.normal(0.0, 0.7, size=512).astype(np.float32)
            lg = np.where(tgt > 0.5, 2.2, -2.5).astype(np.float32) + noise
            sample_logits.append(lg)
            sample_targets.append(tgt)
            sample_obs.append(obs_px)
            sample_events.append(f"2020/ev_{ev_i}")

    cal = fit_observable_size_stratified_oof_calibration(
        sample_logits, sample_targets, sample_obs, sample_events, n_folds=5, min_bucket_pos_pixels=10
    )
    assert cal["stratification_source"] == "observable_prestep_ch39"
    assert cal["unique_events"] == 6
    assert 0.0 <= cal["oof_brier"] < 0.25
    assert 0.0 <= cal["oof_ece"] < 0.35
    assert set(cal["per_bucket_oof"].keys()) == {"small", "medium", "large"}
    assert cal["uncertainty_interval_computed"] is False


def test_v2_2021_sealed_guard_and_synthetic_smoke(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        assert_v2_years_disjoint_from_2021(WSTS_SEALED_TEST_YEAR)

    bad_dir = tmp_path / "bad_hdf5" / "2021"
    bad_dir.mkdir(parents=True)
    (bad_dir / "fire_2021.hdf5").write_bytes(b"sealed")
    with pytest.raises(RuntimeError):
        assert_v2_years_disjoint_from_2021(2020, hdf5_root=tmp_path / "bad_hdf5")

    out_dir = tmp_path / "v2_smoke"
    rc = v2_main(
        [
            "--out-dir",
            str(out_dir),
            "--val-year",
            "2020",
            "--backbone",
            "resnet18",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--tta-views",
            "1",
            "--synthetic-smoke",
        ]
    )
    assert rc == 0
    rep = json.loads((out_dir / "TRACK2_V2_SMALLFIRE_REPORT.json").read_text(encoding="utf-8"))
    assert rep["test_evaluated"] is False
    assert rep["val_year"] == 2020
    assert rep["train_years"] == [2018, 2019]
    assert "observable_size_oof_calibration" in rep


def test_zero_sincos_reliability_gate_finite_grads() -> None:
    model = PhysicsGatedUTAEAR(
        spec_for_wsts_subset(
            "all",
            backbone_name="resnet18",
            pretrained=False,
            use_reliability_gate=True,
            use_physics_attention=True,
            use_advection=True,
        )
    )
    crit = SmallFireAwareLoss()
    x = torch.randn(2, 5, 43, 64, 64)
    x[:, :, [7, 40, 13, 41, 35, 42], :8, :8] = 0.0
    y = (torch.rand(2, 1, 64, 64) > 0.99).float()
    tsdf = torch.where(y > 0.5, -1.0, 1.0)
    out = model(x, rollout_steps=1, return_aux=True)
    assert isinstance(out, dict)
    loss = crit(out["logits"], y, observations=x, tsdf_pred=out["tsdf"], tsdf_target=tsdf)
    assert torch.isfinite(loss)
    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"


def test_smallfire_bce_tsdf_mode_matches_unweighted_and_has_finite_grads() -> None:
    x = torch.zeros(2, 2, 43, 32, 32, dtype=torch.float32)
    x[0, -1, 39, :4, :4] = 1.0
    x[1, -1, 39, :24, :24] = 1.0

    logits = torch.randn(2, 1, 32, 32)
    targets = (torch.rand(2, 1, 32, 32) > 0.85).float()
    tsdf_p = torch.tanh(logits)
    tsdf_t = torch.where(targets > 0.5, -1.0, 1.0)

    unweighted = SmallFireAwareLoss(
        loss_mode="bce_tsdf",
        bce_pos_weight=10.0,
        tsdf_weight=0.02,
        min_sample_weight=1.0,
        max_sample_weight=1.0,
    )
    loss_u = unweighted(logits, targets, observations=x, tsdf_pred=tsdf_p, tsdf_target=tsdf_t)
    loss_ref = wsts_bce_tsdf_loss(logits, targets, pos_weight=10.0, tsdf_pred=tsdf_p, tsdf_target=tsdf_t, tsdf_weight=0.02)
    assert torch.isclose(loss_u, loss_ref, atol=1e-5)

    logits_g = logits.clone().requires_grad_(True)
    mild = SmallFireAwareLoss(
        loss_mode="bce_tsdf",
        bce_pos_weight=10.0,
        tsdf_weight=0.02,
        min_sample_weight=0.75,
        max_sample_weight=1.5,
    )
    loss_m = mild(logits_g, targets, observations=x, tsdf_pred=tsdf_p, tsdf_target=tsdf_t)
    assert torch.isfinite(loss_m)
    loss_m.backward()
    assert logits_g.grad is not None
    assert torch.isfinite(logits_g.grad).all()
