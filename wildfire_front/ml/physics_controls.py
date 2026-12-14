"""Mandatory anti-fake-physics controls (OpenReview Sep 2026) and prior diagnostics.

Enforces the two controls required before crediting any physics bias or prior:
1. Pre-training prior-vs-class-prior discrimination diagnostic (`pretraining_prior_diagnostic`).
2. Post-training / ablation level-matched `"constant"` and `"shuffled"` controls
   (`apply_physics_control`) so spurious constant-target regularization is never
   mistaken for true directional wind/terrain/Eikonal physical signal.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from sklearn.metrics import average_precision_score

ControlMode = Literal["none", "constant", "shuffled"]
VALID_CONTROL_MODES: tuple[ControlMode, ...] = ("none", "constant", "shuffled")


def apply_physics_control(
    vector_field: torch.Tensor,
    mode: ControlMode,
    *,
    seed: int = 1337,
    neutral_constant: bool = False,
) -> torch.Tensor:
    """Apply matched control transformation to directional/physical tensor inputs.

    Args:
        vector_field: Tensor [B, ...] containing wind, slope, or physics priors.
        mode:
            - "none": pass-through untouched.
            - "constant": replace per-sample variation with the level-matched batch-mean
              constant across all spatial positions (eliminates spatial/event wind signal
              while preserving first-order scale/bias).
            - "shuffled": deterministically permute along batch dimension B (preserves
              marginal distribution and spatial texture while breaking physical alignment).
        seed: Deterministic RNG seed for reproducible shuffled controls.
    """
    if mode not in VALID_CONTROL_MODES:
        raise ValueError(f"Unsupported control_mode={mode!r}; expected one of {VALID_CONTROL_MODES}")
    if mode == "none":
        return vector_field
    if vector_field.shape[0] == 0:
        return vector_field
    if mode == "constant":
        if neutral_constant or vector_field.shape[0] <= 1:
            # Neutral zero baseline prevents fire-level climate leakage through batch-mean collapse
            return torch.zeros_like(vector_field)
        reduce_dims = (0, *range(2, vector_field.ndim)) if vector_field.ndim >= 2 else (0,)
        mean_val = vector_field.mean(dim=reduce_dims, keepdim=True)
        return mean_val.expand_as(vector_field).clone()
    # mode == "shuffled"
    batch = vector_field.shape[0]
    if batch == 1:
        # At B=1, permute spatial coordinates (H*W) while preserving vector channels jointly
        hw = int(vector_field.shape[-2] * vector_field.shape[-1])
        gen = torch.Generator(device="cpu").manual_seed(seed)
        perm_sp = torch.randperm(hw, generator=gen).to(device=vector_field.device)
        flat = vector_field.reshape(*vector_field.shape[:-2], hw)
        return flat.index_select(-1, perm_sp).reshape_as(vector_field).clone()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm_b = torch.randperm(batch, generator=gen)
    if bool((perm_b == torch.arange(batch)).all()):
        perm_b = torch.roll(torch.arange(batch), shifts=1)
    return vector_field[perm_b.to(device=vector_field.device)].clone()


def sincos_pairs_to_xy_vector(
    tensor: torch.Tensor,
    sine_channel: int,
    cosine_channel: int,
) -> torch.Tensor:
    """Convert (sin, cos) angle pair in [B, C, H, W] to unit vector (vx=sin, vy=-cos)."""
    if tensor.ndim != 4:
        raise ValueError(f"Expected 4D [B, C, H, W] tensor, got {tuple(tensor.shape)}")
    sin_v = torch.nan_to_num(tensor[:, sine_channel], nan=0.0, posinf=0.0, neginf=0.0)
    cos_v = torch.nan_to_num(tensor[:, cosine_channel], nan=0.0, posinf=0.0, neginf=0.0)
    sq_norm = sin_v * sin_v + cos_v * cos_v
    valid = sq_norm > 1e-12
    safe_sq = torch.where(valid, sq_norm, torch.ones_like(sq_norm))
    safe_mag = torch.sqrt(safe_sq)
    vx = torch.where(valid, sin_v / safe_mag, torch.zeros_like(sin_v))
    vy = torch.where(valid, -cos_v / safe_mag, torch.zeros_like(cos_v))
    return torch.stack((vx, vy), dim=1)


def pretraining_prior_diagnostic(
    prior_scores: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
) -> dict[str, float]:
    """Measure pre-training physical prior discrimination relative to class prevalence."""
    p = prior_scores.detach().cpu().numpy() if isinstance(prior_scores, torch.Tensor) else np.asarray(prior_scores)
    y = targets.detach().cpu().numpy() if isinstance(targets, torch.Tensor) else np.asarray(targets)
    p = p.reshape(-1).astype(np.float64)
    y_bin = (y.reshape(-1) > 0.5).astype(np.int64)
    finite = np.isfinite(p)
    p, y_bin = p[finite], y_bin[finite]
    prevalence = float(y_bin.mean()) if y_bin.size else 0.0
    if y_bin.size == 0 or y_bin.sum() == 0 or y_bin.sum() == y_bin.size:
        return {
            "prevalence": prevalence,
            "prior_ap": float("nan"),
            "ap_lift_over_chance": float("nan"),
            "point_biserial_corr": float("nan"),
        }
    ap = float(average_precision_score(y_bin, p))
    std_p = float(np.std(p))
    corr = float(np.corrcoef(p, y_bin)[0, 1]) if std_p > 1e-12 else 0.0
    return {
        "prevalence": prevalence,
        "prior_ap": ap,
        "ap_lift_over_chance": ap - prevalence,
        "point_biserial_corr": corr,
    }


__all__ = [
    "ControlMode",
    "VALID_CONTROL_MODES",
    "apply_physics_control",
    "pretraining_prior_diagnostic",
    "sincos_pairs_to_xy_vector",
]
