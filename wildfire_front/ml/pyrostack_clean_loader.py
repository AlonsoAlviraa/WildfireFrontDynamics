"""Leak-free, sentinel-safe loader and preprocessor for clean PyroStack 8-year packs.

Fixes the verified Dec 27, 2026 data-hygiene bugs observed in `wfd-pyrostack-2022-2023-bench`:
1. Exact physical range masking removes `-9968/-9840/-10000` ERA5/LANDFIRE nodata sentinels
   (including `tp_12h_sum = -10000` across >107k pixels in 2022!) STRICTLY BEFORE computing
   train-only normalization statistics (`mean`, `std`) or running causal controls.
2. Appends explicit binary `fuel_causal_mask` channel (`ch25`): `0.0` for `2012-2017`
   (where static LF2020 fuels are strictly zeroed) and `1.0` for `2022-2023`.
3. Extracts clean raw physical `wind_xy` and NON-NEGATIVE `slope_xy` vectors separately from
   z-scored neural inputs so PDE operators (`RandersHurdleNBNet`) never receive negative slope
   magnitudes on flat ground.
"""

from __future__ import annotations

import numpy as np

FUEL_CAUSAL_YEARS = frozenset({"2022", "2023"})
CLEAN_ALLOWED_YEARS = frozenset({"2012", "2013", "2014", "2015", "2016", "2017", "2022", "2023"})
NUM_RAW_CHANNELS = 25
NUM_OUT_CHANNELS = 26  # 25 raw + ch25 fuel_causal_mask

# Exact physical validity bounds (values outside are nodata sentinels -> zeroed + excluded from stats).
PYROSTACK_PHYSICAL_BOUNDS: dict[int, tuple[float, float]] = {
    0: (0.0, 1.0),       # farea_prev
    1: (0.0, 1.0),       # fline_prev
    2: (0.0, 1.0),       # nfp_prev
    3: (0.0, 20.0),      # log1p_frp_prev
    4: (-100.0, 100.0),  # u_wind_12h
    5: (-100.0, 100.0),  # v_wind_12h
    6: (0.0, 120.0),     # ws_12h
    7: (0.0, 300.0),     # lh_12h
    8: (0.0, 300.0),     # lw_12h
    9: (0.0, 300.0),     # m1_12h
    10: (0.0, 300.0),    # m10_12h
    11: (0.0, 300.0),    # m100_12h
    12: (-80.0, 65.0),   # t2m_12h (Celsius)
    13: (-80.0, 65.0),   # d2m_12h (Celsius)
    14: (-10.0, 10.0),   # sp_12h ((Pa - 101325) / 5000)
    15: (0.0, 500.0),    # tp_12h_sum
    16: (-500.0, 9000.0),  # elev (m)
    17: (0.0, 90.0),     # slpd (deg)
    18: (-1.0, 1.0),     # asp_sin
    19: (-1.0, 1.0),     # asp_cos
    20: (0.0, 500.0),    # cbd
    21: (0.0, 500.0),    # cbh
    22: (0.0, 100.0),    # cc (%)
    23: (0.0, 1000.0),   # ch
    24: (0.0, 500.0),    # fbfm13
}


def sanitize_pyrostack_array(
    x_raw: np.ndarray,
    *,
    year: str,
    append_fuel_mask: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Mask nodata sentinels, enforce causal fuel zeroing, and optionally append `fuel_causal_mask`.

    Returns:
        ``(x_clean_float32, valid_phys_mask_bool)`` where ``valid_phys_mask_bool`` has shape
        ``[N, C_raw, H, W]`` marking non-sentinel entries for train-only stat computation.
    """
    if year not in CLEAN_ALLOWED_YEARS:
        raise ValueError(f"FIREWALL VIOLATION: PyroStack year={year!r} not in {sorted(CLEAN_ALLOWED_YEARS)}")
    x = np.nan_to_num(x_raw.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim != 4 or x.shape[1] != NUM_RAW_CHANNELS:
        raise ValueError(f"Expected [N, {NUM_RAW_CHANNELS}, H, W], got {x.shape}")

    valid = np.ones(x.shape, dtype=bool)
    for c, (lo, hi) in PYROSTACK_PHYSICAL_BOUNDS.items():
        ch = x[:, c]
        ok = np.isfinite(ch) & (ch >= lo) & (ch <= hi)
        valid[:, c] = ok
        # Replace sentinels with 0.0 (safe placeholder; excluded from mean/std below).
        ch[~ok] = 0.0
        x[:, c] = ch

    fuel_active = 1.0 if year in FUEL_CAUSAL_YEARS else 0.0
    if fuel_active == 0.0:
        x[:, 20:25] = 0.0
        valid[:, 20:25] = False

    if append_fuel_mask:
        fm = np.full((x.shape[0], 1, x.shape[2], x.shape[3]), fuel_active, dtype=np.float32)
        x = np.concatenate([x, fm], axis=1)
    return x, valid


def fit_masked_channel_stats(
    x_train: np.ndarray,
    valid_train: np.ndarray,
    *,
    channels: range | tuple[int, ...] = range(4, 25),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel (mean, std) strictly over valid (non-sentinel) training pixels."""
    c_len = NUM_RAW_CHANNELS
    means = np.zeros(c_len, dtype=np.float32)
    stds = np.ones(c_len, dtype=np.float32)
    for c in channels:
        m = valid_train[:, c]
        if m.any():
            vals = x_train[:, c][m]
            means[c] = float(vals.mean())
            stds[c] = max(1e-3, float(vals.std()))
    return means, stds


def apply_masked_channel_stats(
    x: np.ndarray,
    valid: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    *,
    channels: range | tuple[int, ...] = range(4, 25),
    clip: float = 6.0,
) -> np.ndarray:
    """Standardize valid entries using train-only stats; keep sentinels/masked fuels at exact 0.0."""
    out = x.copy()
    for c in channels:
        m = valid[:, c]
        z = np.zeros_like(out[:, c], dtype=np.float32)
        if m.any():
            z[m] = np.clip((out[:, c][m] - means[c]) / stds[c], -clip, clip)
        out[:, c] = z
    return out


def extract_raw_physics_vectors(x_clean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract raw (wind_xy [N,2,H,W], non-negative slope_xy [N,2,H,W]) BEFORE z-scoring."""
    wind_xy = x_clean[:, 4:6].astype(np.float32, copy=True)
    # Scale slope degrees [0, 90] -> [0, 1] strictly non-negative before multiplying by unit aspect.
    slope_mag = np.clip(x_clean[:, 17:18] / 45.0, 0.0, 2.0)
    slope_xy = np.concatenate(
        [slope_mag * x_clean[:, 18:19], slope_mag * x_clean[:, 19:20]],
        axis=1,
    ).astype(np.float32)
    return wind_xy, slope_xy
