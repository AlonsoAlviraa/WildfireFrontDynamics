"""Causal geometric features and metrics for explicit hourly fire-growth forecasts."""

from __future__ import annotations

import numpy as np
from rasterio.transform import from_origin
from scipy.ndimage import binary_erosion, distance_transform_edt, uniform_filter

FEATURES = (
    "distance_current_km",
    "distance_previous_km",
    "distance_two_hours_ago_km",
    "recent_displacement_km",
    "previous_displacement_km",
    "outward_normal_x",
    "outward_normal_y",
    "local_recent_growth",
    "local_previous_growth",
    "solar_hour_sin",
    "solar_hour_cos",
    "forecast_hours",
)


def causal_grid(bounds, *, resolution=500, margin=15000):
    """Construct a metric grid from t0 only, never a target or final perimeter."""
    x0, y0, x1, y1 = bounds
    if resolution <= 0 or margin <= 0 or x1 <= x0 or y1 <= y0:
        raise ValueError("Invalid t0 grid parameters")
    left = np.floor((x0 - margin) / resolution) * resolution
    top = np.ceil((y1 + margin) / resolution) * resolution
    width = int(np.ceil((x1 + margin - left) / resolution))
    height = int(np.ceil((top - y0 + margin) / resolution))
    return (height, width), from_origin(left, top, resolution, resolution)


def signed_distance(mask, resolution):
    if not np.any(mask):
        raise ValueError("An empty history perimeter cannot define front distance")
    return (distance_transform_edt(~mask) - distance_transform_edt(mask)) * resolution / 1000


def features(history, *, resolution, solar_hour):
    """Only masks at t-2, t-1, t. Return features without forecast horizon."""
    history = np.asarray(history, dtype=bool)
    if history.ndim != 3 or history.shape[0] != 3:
        raise ValueError("Three chronological hourly masks required")
    old, prev, current = history
    d2, d1, d0 = [signed_distance(m, resolution) for m in history]
    gy, gx = np.gradient(d0)
    norm = np.maximum(np.hypot(gx, gy), 1e-6)
    angle = solar_hour * 2 * np.pi / 24
    base = np.stack(
        [
            d0,
            d1,
            d2,
            np.maximum(d1 - d0, 0),
            np.maximum(d2 - d1, 0),
            gx / norm,
            gy / norm,
            uniform_filter((current & ~prev).astype(float), size=5),
            uniform_filter((prev & ~old).astype(float), size=5),
            np.full(current.shape, np.sin(angle)),
            np.full(current.shape, np.cos(angle)),
        ],
        axis=-1,
    ).astype(np.float32)
    candidate = (~current) & (d0 <= 15)
    return base, candidate


def with_horizon(base, horizon):
    if horizon not in (1, 2, 3):
        raise ValueError("Only trained horizons 1, 2, 3 hours are supported")
    flat = base.reshape(-1, base.shape[-1])
    return np.column_stack([flat, np.full(len(flat), horizon, dtype=np.float32)])


def extrapolate(history, horizon, resolution, factor=1.0):
    """Local constant signed-distance velocity, estimated only from the past."""
    current = history[-1].astype(bool)
    d0 = signed_distance(current, resolution)
    d1 = signed_distance(history[-2].astype(bool), resolution)
    return current | (d0 <= np.maximum(d1 - d0, 0) * horizon * factor)


def score(prediction, target, current, resolution):
    prediction, target, current = [np.asarray(m, dtype=bool) for m in (prediction, target, current)]
    growth_p, growth_t = prediction & ~current, target & ~current
    intersection = np.count_nonzero(growth_p & growth_t)
    union = np.count_nonzero(growth_p | growth_t)
    full_union = np.count_nonzero(prediction | target)
    bp, bt = prediction ^ binary_erosion(prediction), target ^ binary_erosion(target)
    if not bp.any() or not bt.any():
        boundary = float("nan")
    else:
        dp, dt = distance_transform_edt(~bp), distance_transform_edt(~bt)
        boundary = float((dp[bt].mean() + dt[bp].mean()) / 2 * resolution)
    return {
        "growth_iou": intersection / union if growth_t.any() else None,
        "extent_iou": np.count_nonzero(prediction & target) / full_union if full_union else None,
        "boundary_mae_m": boundary,
        "growth_target_pixels": int(growth_t.sum()),
        "false_positive_pixels": int((growth_p & ~growth_t).sum()),
        "false_negative_pixels": int((growth_t & ~growth_p).sum()),
        "dormant_false_positive_pixels": int(growth_p.sum()) if not growth_t.any() else None,
        "no_growth_correct": bool(not growth_p.any()) if not growth_t.any() else None,
    }
