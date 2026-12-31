"""Empirical-Bayes shrinkage calibration for Track 2 probability outputs (strictly leak-free).

Designed from the verified real-GPU finding on WSTS Track 2 E3-Vagabond-Verbatim:
- Fold-04 (TEST 2020, fitted on VAL 2019 = 74 fires):
    raw@0.5 F1=0.5421 (AR=1.0273) vs global_platt(tau=0.22) F1=0.5331 (AR=1.2742)
- Fold-10 (TEST 2019, fitted on VAL 2018 = 176 fires):
    raw@0.5 F1=0.4236 (AR=0.8805) vs size_platt F1=0.4247 (AR=0.9630)

When a loss already yields near-unit Area Ratio at tau=0.5 (e.g. AR in [0.85, 1.15]),
fitting unconstrained (a, b, tau) on a low-activity validation year (like 2019 with only
74 fires) introduces high-variance threshold drift that hurts high-activity test years.

This module shrinks (a, b, tau) smoothly toward the identity calibration (1.0, 0.0, 0.5)
using only validation-split sample counts and validation-split raw Area Ratio (zero test peeking).
Strictly disjoint from frozen Track 2 E1 files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ShrunkPlattParams:
    """Empirical-Bayes shrunk affine-Platt + threshold parameters."""

    scale_a: float
    bias_b: float
    threshold: float
    shrink_lambda: float
    event_weight: float
    pixel_weight: float
    raw_ar_attenuation: float


def compute_eb_shrink_lambda(
    *,
    n_val_events: int,
    n_val_pos_px: int,
    prior_events: float = 120.0,
    prior_pos_px: float = 50_000.0,
    raw_val_area_ratio: float | None = None,
    ar_deadzone: tuple[float, float] = (0.85, 1.15),
    ar_deadzone_factor: float = 0.35,
) -> tuple[float, float, float, float]:
    """Return ``(lambda, w_ev, w_px, ar_att)`` strictly in ``[0, 1]`` from VAL statistics only.

    - ``w_ev = N_ev / (N_ev + prior_events)``
    - ``w_px = P / (P + prior_pos_px)``
    - ``ar_att`` attenuates shift when raw probabilities on VAL already achieve near-unit AR
      (smoothly ramps from ``ar_deadzone_factor`` inside the deadzone to ``1.0`` outside).
    """
    n_ev = max(0, int(n_val_events))
    n_px = max(0, int(n_val_pos_px))
    w_ev = float(n_ev) / (float(n_ev) + max(1e-6, float(prior_events)))
    w_px = float(n_px) / (float(n_px) + max(1e-6, float(prior_pos_px)))
    base_lam = math.sqrt(max(0.0, w_ev * w_px))

    ar_att = 1.0
    if raw_val_area_ratio is not None and math.isfinite(raw_val_area_ratio) and raw_val_area_ratio > 0.0:
        lo, hi = float(ar_deadzone[0]), float(ar_deadzone[1])
        # Distance outside deadzone in log-AR space for symmetry around 1.0.
        if lo <= raw_val_area_ratio <= hi:
            ar_att = float(ar_deadzone_factor)
        else:
            edge = lo if raw_val_area_ratio < lo else hi
            dist = abs(math.log(raw_val_area_ratio / edge))
            # Smooth saturation over ~0.35 log-ratio (~42% drift from deadzone edge).
            ramp = min(1.0, dist / 0.35)
            ar_att = float(ar_deadzone_factor) + (1.0 - float(ar_deadzone_factor)) * ramp

    lam = max(0.0, min(1.0, base_lam * ar_att))
    return lam, w_ev, w_px, ar_att


def empirical_bayes_shrink_platt(
    *,
    scale_a: float,
    bias_b: float,
    threshold: float,
    n_val_events: int,
    n_val_pos_px: int,
    raw_val_area_ratio: float | None = None,
    prior_events: float = 120.0,
    prior_pos_px: float = 50_000.0,
    ar_deadzone: tuple[float, float] = (0.85, 1.15),
    ar_deadzone_factor: float = 0.35,
    max_logit_shift: float = 1.5,
) -> ShrunkPlattParams:
    """Shrink VAL-fitted ``(a, b, tau)`` toward identity ``(1.0, 0.0, 0.5)`` in log-scale / logit space.

    Operating on ``log(a)``, ``b``, and ``logit(tau)`` guarantees positivity of ``a``,
    strictly keeps ``tau in (0, 1)``, and preserves exact identity invariance as ``lambda -> 0``.
    """
    a_safe = max(1e-3, min(100.0, float(scale_a)))
    b_safe = max(-10.0, min(10.0, float(bias_b)))
    t_safe = max(1e-4, min(1.0 - 1e-4, float(threshold)))

    lam, w_ev, w_px, ar_att = compute_eb_shrink_lambda(
        n_val_events=n_val_events,
        n_val_pos_px=n_val_pos_px,
        prior_events=prior_events,
        prior_pos_px=prior_pos_px,
        raw_val_area_ratio=raw_val_area_ratio,
        ar_deadzone=ar_deadzone,
        ar_deadzone_factor=ar_deadzone_factor,
    )

    shrunk_a = math.exp(lam * math.log(a_safe))
    shrunk_b = max(-max_logit_shift, min(max_logit_shift, lam * b_safe))
    tau_logit = math.log(t_safe / (1.0 - t_safe))
    shrunk_logit = max(-max_logit_shift, min(max_logit_shift, lam * tau_logit))
    shrunk_tau = 1.0 / (1.0 + math.exp(-shrunk_logit))
    return ShrunkPlattParams(
        scale_a=shrunk_a,
        bias_b=shrunk_b,
        threshold=shrunk_tau,
        shrink_lambda=lam,
        event_weight=w_ev,
        pixel_weight=w_px,
        raw_ar_attenuation=ar_att,
    )


def apply_shrunk_platt_threshold(raw_logit: float, params: ShrunkPlattParams) -> float:
    """Return calibrated probability ``sigmoid(a * z + b)``."""
    z_cal = params.scale_a * float(raw_logit) + params.bias_b
    z_cal = max(-30.0, min(30.0, z_cal))
    return 1.0 / (1.0 + math.exp(-z_cal))
