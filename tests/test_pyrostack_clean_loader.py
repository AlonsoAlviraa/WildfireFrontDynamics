"""Unit tests for leak-free sentinel-safe PyroStack 8-year loader."""

from __future__ import annotations

import numpy as np
import pytest

from wildfire_front.ml.pyrostack_clean_loader import (
    NUM_OUT_CHANNELS,
    apply_masked_channel_stats,
    extract_raw_physics_vectors,
    fit_masked_channel_stats,
    sanitize_pyrostack_array,
)


def test_sentinel_masking_and_train_only_stats() -> None:
    x = np.zeros((4, 25, 8, 8), dtype=np.float32)
    x[:, 12] = 20.0  # t2m valid 20 C
    x[0, 12, 0, 0] = -9968.0  # sentinel!
    x[:, 15] = 1.5  # tp valid 1.5 mm
    x[1, 15, :, :] = -10000.0  # massive sentinel!
    x[:, 20] = 12.0  # cbd valid
    x[2, 20, 1, 1] = -10000.0  # LANDFIRE sentinel!
    x[:, 17] = 15.0  # slope 15 deg
    x[:, 18] = 1.0  # asp_sin
    x[:, 19] = 0.0  # asp_cos

    xc22, vm22 = sanitize_pyrostack_array(x, year="2022")
    assert xc22.shape == (4, NUM_OUT_CHANNELS, 8, 8)
    assert np.all(xc22[:, 25] == 1.0)  # fuel causal mask active in 2022
    assert not vm22[0, 12, 0, 0]
    assert not vm22[1, 15].any()
    assert not vm22[2, 20, 1, 1]
    assert float(xc22[1, 15].min()) == 0.0

    # Train stats must ignore -9968/-10000 sentinels!
    mu, sd = fit_masked_channel_stats(xc22, vm22)
    assert abs(mu[12] - 20.0) < 1e-4
    assert abs(mu[15] - 1.5) < 1e-4
    assert abs(mu[20] - 12.0) < 1e-4

    xz = apply_masked_channel_stats(xc22, vm22, mu, sd)
    assert np.all(np.isfinite(xz))
    assert float(xz[1, 15].abs().max() if hasattr(xz, "abs") else np.abs(xz[1, 15]).max()) == 0.0

    # Raw physics slope stays strictly non-negative!
    wxy, sxy = extract_raw_physics_vectors(xc22)
    assert np.all(np.hypot(sxy[:, 0], sxy[:, 1]) >= 0.0)
    assert np.allclose(sxy[:, 0], 15.0 / 45.0)
    assert np.allclose(wxy, 0.0)


def test_2012_2017_zero_fuel_guard_and_firewall() -> None:
    x = np.ones((2, 25, 8, 8), dtype=np.float32) * 10.0
    x[:, 0:3] = 0.0
    xc15, vm15 = sanitize_pyrostack_array(x, year="2015")
    assert float(np.abs(xc15[:, 20:25]).max()) == 0.0
    assert not vm15[:, 20:25].any()
    assert np.all(xc15[:, 25] == 0.0)

    with pytest.raises(ValueError, match="FIREWALL VIOLATION"):
        sanitize_pyrostack_array(x, year="2021")
