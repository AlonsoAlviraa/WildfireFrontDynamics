"""Strictly causal, smooth sample-size-invariant post-hoc UQ recalibration & CRC for Track 3.

Eliminates the discrete `if n_ev >= 45:` branch flagged in Labs `prog-talented-tanuki #101`:
- Fits uncertainty-aware affine logit recalibration strictly on training-fold FCER pixels.
- Computes smooth event-level risk scores `[mean_u, q95_u, frac_high_u, log1p(band_px)]`
  with L2-regularized Ridge/logistic regression using continuous shrinkage `w(n) = n / (n + n0)`.
- Selects tie-safe finite-sample Conformal Risk Control (CRC) thresholds satisfying
  `(sum_{cal} L_i(lam) + B_max) / (n_cal + 1) <= alpha` across arbitrary sample sizes `n_cal`.

Pure NumPy/SciPy; zero sealed 2021 access.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    y = (np.asarray(targets, dtype=np.float64).ravel() > 0.5).astype(np.float64)
    if p.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(m):
            ece += (float(m.sum()) / float(p.size)) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece)


@dataclass(frozen=True)
class SmoothRecalibratorParams:
    scale_a: float
    bias_b: float
    u_damp_c: float
    n_train_pixels: int


def fit_smooth_pixel_recalibrator(
    logits: np.ndarray,
    uncert: np.ndarray,
    targets: np.ndarray,
    *,
    l2_reg: float = 2e-3,
    max_samples: int = 250_000,
    seed: int = 42,
) -> SmoothRecalibratorParams:
    """Fit smooth uncertainty-modulated affine logit recalibration strictly on train pixels."""
    z = np.asarray(logits, dtype=np.float64).ravel()
    u = np.log1p(np.maximum(np.asarray(uncert, dtype=np.float64).ravel(), 0.0))
    y = (np.asarray(targets, dtype=np.float64).ravel() > 0.5).astype(np.float64)
    n = int(z.size)
    if n == 0:
        return SmoothRecalibratorParams(1.0, 0.0, 0.0, 0)
    if n > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_samples, replace=False)
        z, u, y = z[idx], u[idx], y[idx]

    # Smooth sample-size-invariant L2 shrinkage (never uses discrete n-threshold branching).
    reg_eff = float(l2_reg) * (1.0 + 1000.0 / (float(n) + 1000.0))

    def _obj(theta: np.ndarray) -> float:
        a, b, c = float(theta[0]), float(theta[1]), float(theta[2])
        # Dampen extreme logits proportionally to epistemic/total uncertainty u.
        z_cal = np.clip((a / (1.0 + c * u)) * z + b, -35.0, 35.0)
        p = _sigmoid(z_cal)
        brier = float(np.mean((p - y) ** 2))
        nll = float(np.mean(np.maximum(z_cal, 0.0) - z_cal * y + np.log1p(np.exp(-np.abs(z_cal)))))
        pen = reg_eff * ((a - 1.0) ** 2 + b * b + c * c)
        return 0.65 * brier + 0.35 * nll + pen

    res = minimize(
        _obj,
        np.array([1.0, 0.0, 0.1], dtype=np.float64),
        bounds=[(0.4, 2.5), (-3.0, 3.0), (0.0, 3.0)],
        method="L-BFGS-B",
    )
    return SmoothRecalibratorParams(
        scale_a=float(res.x[0]),
        bias_b=float(res.x[1]),
        u_damp_c=float(res.x[2]),
        n_train_pixels=n,
    )


def apply_smooth_pixel_recalibrator(
    logits: np.ndarray,
    uncert: np.ndarray,
    params: SmoothRecalibratorParams,
) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    u = np.log1p(np.maximum(np.asarray(uncert, dtype=np.float64), 0.0))
    z_cal = np.clip((params.scale_a / (1.0 + params.u_damp_c * u)) * z + params.bias_b, -35.0, 35.0)
    return _sigmoid(z_cal)


@dataclass(frozen=True)
class SmoothCRCThreshold:
    alpha: float
    lam_threshold: float
    cal_abstention_rate: float
    cal_retained_brier: float
    cal_upper_bound: float
    n_cal_events: int


def fit_smooth_event_risk_scorer(
    event_features: np.ndarray,
    event_briers: np.ndarray,
    *,
    prior_ridge: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit smooth shrinkage Ridge scorer predicting per-event Brier risk (no discrete n branches)."""
    x = np.asarray(event_features, dtype=np.float64)
    y = np.asarray(event_briers, dtype=np.float64).ravel()
    n, d = x.shape
    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), 1e-6)
    xn = (x - mu) / sd
    # Continuous finite-sample ridge scaling: stronger shrinkage at small n, smooth asymptote.
    lam_r = float(prior_ridge) * (1.0 + 25.0 / (float(n) + 5.0))
    a_mat = xn.T @ xn + lam_r * np.eye(d, dtype=np.float64)
    b_vec = xn.T @ (y - float(y.mean()))
    w = np.linalg.solve(a_mat, b_vec)
    return w, mu, sd, float(y.mean())


def score_event_risk(
    event_features: np.ndarray,
    w: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    y_bar: float,
) -> np.ndarray:
    xn = (np.asarray(event_features, dtype=np.float64) - mu) / sd
    return xn @ w + float(y_bar)


def fit_tie_safe_crc_threshold(
    cal_scores: np.ndarray,
    cal_briers: np.ndarray,
    *,
    alpha: float,
    b_max: float = 0.25,
) -> SmoothCRCThreshold:
    """Select minimum-abstention tie-safe CRC threshold with finite-sample guarantee.

    Retains events with `score <= lam` (strictly abstaining `score > lam`).
    Loss of an event under threshold `lam` is `L_i(lam) = brier_i * 1[score_i <= lam] <= b_max`.
    Guarantee: `(sum_i L_i(lam) + b_max) / (n + 1) <= alpha`.
    """
    s = np.asarray(cal_scores, dtype=np.float64).ravel()
    b = np.clip(np.asarray(cal_briers, dtype=np.float64).ravel(), 0.0, float(b_max))
    n = int(s.size)
    if n == 0:
        return SmoothCRCThreshold(alpha, -math.inf, 1.0, 0.0, float(b_max), 0)

    # Candidate thresholds: -inf (abstain all), unique sorted scores, +inf (retain all).
    uniq = np.unique(s)
    cands = np.concatenate(([-math.inf], uniq, [math.inf]))

    chosen_lam = -math.inf
    chosen_ub = float(b_max) / float(n + 1)
    chosen_abst = 1.0
    chosen_ret_b = 0.0

    # Walk from retain-all downward to find largest lam (lowest abstention) satisfying CRC bound.
    for lam in reversed(cands):
        retained = s <= lam
        loss_sum = float(b[retained].sum())
        ub = (loss_sum + float(b_max)) / float(n + 1)
        if ub <= float(alpha):
            chosen_lam = float(lam)
            chosen_ub = float(ub)
            chosen_abst = float(1.0 - retained.mean())
            chosen_ret_b = float(b[retained].mean()) if np.any(retained) else 0.0
            break

    return SmoothCRCThreshold(
        alpha=float(alpha),
        lam_threshold=chosen_lam,
        cal_abstention_rate=chosen_abst,
        cal_retained_brier=chosen_ret_b,
        cal_upper_bound=chosen_ub,
        n_cal_events=n,
    )


def extract_event_risk_features(
    probs: np.ndarray,
    uncert: np.ndarray,
    band_mask: np.ndarray,
) -> np.ndarray:
    """Build strictly causal per-event summary features from predictions/uncertainty only."""
    m = np.asarray(band_mask, dtype=bool)
    if not np.any(m):
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    pm = np.asarray(probs, dtype=np.float64)[m]
    um = np.asarray(uncert, dtype=np.float64)[m]
    ent = _binary_entropy(pm)
    return np.array(
        [
            float(um.mean()),
            float(np.quantile(um, 0.95)),
            float(ent.mean()),
            float((pm * (1.0 - pm)).mean()),
            float(math.log1p(float(m.sum()))),
        ],
        dtype=np.float64,
    )
