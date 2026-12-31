"""Deterministic tests for Empirical-Bayes shrinkage calibration (track2_calibration.py)."""

from __future__ import annotations

import math

from wildfire_front.ml.track2_calibration import (
    apply_shrunk_platt_threshold,
    compute_eb_shrink_lambda,
    empirical_bayes_shrink_platt,
)


def test_zero_val_data_returns_exact_identity() -> None:
    res = empirical_bayes_shrink_platt(
        scale_a=1.4,
        bias_b=-0.9,
        threshold=0.22,
        n_val_events=0,
        n_val_pos_px=0,
        raw_val_area_ratio=1.02,
    )
    assert math.isclose(res.scale_a, 1.0, abs_tol=1e-9)
    assert math.isclose(res.bias_b, 0.0, abs_tol=1e-9)
    assert math.isclose(res.threshold, 0.5, abs_tol=1e-9)
    assert res.shrink_lambda == 0.0


def test_large_val_bad_ar_approaches_unshrunk_platt() -> None:
    res = empirical_bayes_shrink_platt(
        scale_a=1.25,
        bias_b=-0.6,
        threshold=0.25,
        n_val_events=10_000,
        n_val_pos_px=5_000_000,
        raw_val_area_ratio=2.10,  # E2-like 2x over-prediction -> full shift allowed
    )
    assert res.shrink_lambda > 0.98
    assert abs(res.scale_a - 1.25) < 0.02
    assert abs(res.bias_b - (-0.6)) < 0.02
    assert abs(res.threshold - 0.25) < 0.02


def test_monotonicity_in_val_events_and_ar_deadzone() -> None:
    lam_small, _, _, att_in = compute_eb_shrink_lambda(
        n_val_events=74, n_val_pos_px=42_520, raw_val_area_ratio=1.03
    )
    lam_big, _, _, att_in2 = compute_eb_shrink_lambda(
        n_val_events=176, n_val_pos_px=300_000, raw_val_area_ratio=1.03
    )
    lam_bad_ar, _, _, att_out = compute_eb_shrink_lambda(
        n_val_events=74, n_val_pos_px=42_520, raw_val_area_ratio=2.05
    )
    assert att_in == att_in2 < att_out == 1.0
    assert lam_small < lam_big
    assert lam_small < lam_bad_ar

    # Small VAL 2019 (74 fires) with already-calibrated AR~1.03 must shrink tau sharply back toward 0.5
    f04_shrunk = empirical_bayes_shrink_platt(
        scale_a=1.0196,
        bias_b=-0.5496,
        threshold=0.22,
        n_val_events=74,
        n_val_pos_px=42_520,
        raw_val_area_ratio=1.03,
    )
    assert 0.43 < f04_shrunk.threshold < 0.50
    assert abs(f04_shrunk.bias_b) < 0.12
    # Calibrated probability helper preserves monotonicity and bounds
    assert 0.0 < apply_shrunk_platt_threshold(-2.0, f04_shrunk) < apply_shrunk_platt_threshold(2.0, f04_shrunk) < 1.0


def test_smooth_ramp_outside_ar_deadzone_is_continuous() -> None:
    l_edge, _, _, a_edge = compute_eb_shrink_lambda(
        n_val_events=200, n_val_pos_px=200_000, raw_val_area_ratio=1.15
    )
    l_mid, _, _, a_mid = compute_eb_shrink_lambda(
        n_val_events=200, n_val_pos_px=200_000, raw_val_area_ratio=1.35
    )
    l_far, _, _, a_far = compute_eb_shrink_lambda(
        n_val_events=200, n_val_pos_px=200_000, raw_val_area_ratio=1.90
    )
    assert a_edge < a_mid < a_far == 1.0
    assert l_edge < l_mid < l_far
