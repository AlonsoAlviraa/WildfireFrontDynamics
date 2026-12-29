"""Unit tests for smooth sample-size-invariant Track 3 UQ recalibration and tie-safe CRC."""

from __future__ import annotations

import numpy as np

from wildfire_front.ml.track3_crc_smooth import (
    apply_smooth_pixel_recalibrator,
    compute_ece,
    extract_event_risk_features,
    fit_smooth_event_risk_scorer,
    fit_smooth_pixel_recalibrator,
    fit_tie_safe_crc_threshold,
    score_event_risk,
)


def test_smooth_recalibrator_improves_overconfident_logits() -> None:
    rng = np.random.default_rng(7)
    n = 4000
    true_z = rng.normal(0.0, 1.2, size=n)
    p_true = 1.0 / (1.0 + np.exp(-true_z))
    y = (rng.uniform(0.0, 1.0, size=n) < p_true).astype(np.float64)
    # Overconfident miscalibrated logits with higher error when uncertainty is high.
    u = rng.uniform(0.0, 1.0, size=n)
    z_bad = (2.2 + 0.6 * u) * true_z + 0.5

    p_raw = 1.0 / (1.0 + np.exp(-np.clip(z_bad, -35.0, 35.0)))
    params = fit_smooth_pixel_recalibrator(z_bad, u, y, seed=7)
    p_cal = apply_smooth_pixel_recalibrator(z_bad, u, params)

    brier_raw = float(np.mean((p_raw - y) ** 2))
    brier_cal = float(np.mean((p_cal - y) ** 2))
    assert brier_cal < brier_raw
    assert compute_ece(p_cal, y) < compute_ece(p_raw, y)


def test_tie_safe_crc_is_smooth_across_n_and_respects_bound() -> None:
    rng = np.random.default_rng(19)
    for n_ev in (20, 44, 45, 46, 120):
        x = rng.normal(0.0, 1.0, size=(n_ev, 5))
        briers = np.clip(0.03 + 0.03 * (x[:, 0] > 0.4) + rng.uniform(0.0, 0.02, size=n_ev), 0.0, 0.25)
        w, mu, sd, yb = fit_smooth_event_risk_scorer(x, briers)
        sc = score_event_risk(x, w, mu, sd, yb)
        thr = fit_tie_safe_crc_threshold(sc, briers, alpha=0.054, b_max=0.25)
        assert thr.cal_upper_bound <= 0.054 + 1e-12
        assert 0.0 <= thr.cal_abstention_rate <= 1.0


def test_extract_event_risk_features_handles_empty_band() -> None:
    p = np.full((4, 4), 0.01, dtype=np.float32)
    u = np.full((4, 4), 0.05, dtype=np.float32)
    f_empty = extract_event_risk_features(p, u, np.zeros((4, 4), dtype=bool))
    assert f_empty.shape == (5,)
    assert np.all(f_empty == 0.0)
