"""Differentiable Huygens-Richards Level-Set PDE layer for high-anisotropy fire spread.

Implements the Co-Scientist unified blueprint formulation (Huygens-Richards, 1990;
Local Lax-Friedrichs monotone upwind Hamiltonian + 2nd-order minmod ENO + SSPRK2):

    d(phi)/dt + H(x, t, grad phi) = 0,
    H(p) = c_drift * p_parallel + sqrt(a^2 * p_parallel^2 + b^2 * p_perp^2 + eps^2)

where a = 0.5 * (R_head + R_back), c_drift = 0.5 * (R_head - R_back), and
b = R_flank = R_head / (L/B). Because R_back > 0 guarantees a > |c_drift|, H(p)
is strictly positive and convex at head-to-back anisotropy ratios up to 80:1 across
arbitrary wind angles without 8-simplex Eikonal stencil causality breakdown.
"""

from __future__ import annotations

import math

import torch
from torch import nn

# Eight counter-clockwise neighbor offsets (dy, dx) for vectorized Chamfer SDF init
_INIT_OFFSETS: tuple[tuple[int, int, float], ...] = (
    (0, 1, 1.0),
    (-1, 1, math.sqrt(2.0)),
    (-1, 0, 1.0),
    (-1, -1, math.sqrt(2.0)),
    (0, -1, 1.0),
    (1, -1, math.sqrt(2.0)),
    (1, 0, 1.0),
    (1, 1, math.sqrt(2.0)),
)


def _chamfer_distance_from_mask(mask: torch.Tensor, *, dx: float, num_passes: int) -> torch.Tensor:
    """Compute GPU-native Chamfer Euclidean distance from boolean mask [B, 1, H, W]."""
    b, _, h, w = mask.shape
    m = mask[:, 0] > 0.5
    max_d = float(num_passes + 2) * float(dx)
    dist = torch.where(m, torch.zeros((b, h, w), dtype=torch.float32, device=mask.device), max_d)
    for _ in range(num_passes):
        padded = torch.nn.functional.pad(dist, (1, 1, 1, 1), value=max_d)
        cand = dist
        for dy, dx_i, w_step in _INIT_OFFSETS:
            shifted = padded[:, 1 + dy : 1 + dy + h, 1 + dx_i : 1 + dx_i + w] + w_step * dx
            cand = torch.minimum(cand, shifted)
        dist = cand
    return dist.unsqueeze(1)


def seed_mask_to_sdf(
    seed_mask: torch.Tensor,
    *,
    dx: float = 1.0,
    band_iters: int = 32,
    inner_band_iters: int = 8,
) -> torch.Tensor:
    """Convert binary seed mask [B, 1, H, W] to signed distance phi_0 (>0 outside, <0 inside)."""
    if seed_mask.ndim != 4 or seed_mask.shape[1] != 1:
        raise ValueError(f"Expected seed_mask shape [B, 1, H, W], got {tuple(seed_mask.shape)}")
    with torch.no_grad():
        active = seed_mask > 0.5
        d_out = _chamfer_distance_from_mask(active, dx=dx, num_passes=band_iters)
        d_in = _chamfer_distance_from_mask(~active, dx=dx, num_passes=inner_band_iters)
        # Subcell zero-crossing between burned/unburned pixels; empty seeds remain uniformly +max_d
        any_seed = active.flatten(1).any(dim=1).view(-1, 1, 1, 1)
        phi = torch.where(active, -torch.clamp(d_in - 0.5 * dx, min=0.0), torch.clamp(d_out - 0.5 * dx, min=0.0))
        empty_phi = torch.full_like(phi, float(band_iters + 2) * float(dx))
        return torch.where(any_seed, phi, empty_phi)


def _minmod(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    same_sign = (a * b) > 0.0
    smaller = torch.where(a.abs() <= b.abs(), a, b)
    return torch.where(same_sign, smaller, torch.zeros_like(a))


def _eno2_derivatives(phi: torch.Tensor, *, dx: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 2nd-order minmod-limited one-sided finite differences (dxm, dxp, dym, dyp)."""
    inv_dx = 1.0 / float(dx)
    inv_2dx = 0.5 * inv_dx
    px = torch.nn.functional.pad(phi, (2, 2, 0, 0), mode="replicate")
    py = torch.nn.functional.pad(phi, (0, 0, 2, 2), mode="replicate")
    w = phi.shape[-1]
    h = phi.shape[-2]

    c_x = px[..., 2 : 2 + w]
    l1_x = px[..., 1 : 1 + w]
    l2_x = px[..., 0:w]
    r1_x = px[..., 3 : 3 + w]
    r2_x = px[..., 4 : 4 + w]

    d2_c_x = c_x - 2.0 * l1_x + l2_x
    d2_0_x = r1_x - 2.0 * c_x + l1_x
    d2_r_x = r2_x - 2.0 * r1_x + c_x
    dx_m = (c_x - l1_x) * inv_dx + _minmod(d2_c_x, d2_0_x) * inv_2dx
    dx_p = (r1_x - c_x) * inv_dx - _minmod(d2_r_x, d2_0_x) * inv_2dx

    c_y = py[..., 2 : 2 + h, :]
    l1_y = py[..., 1 : 1 + h, :]
    l2_y = py[..., 0:h, :]
    r1_y = py[..., 3 : 3 + h, :]
    r2_y = py[..., 4 : 4 + h, :]

    d2_c_y = c_y - 2.0 * l1_y + l2_y
    d2_0_y = r1_y - 2.0 * c_y + l1_y
    d2_r_y = r2_y - 2.0 * r1_y + c_y
    dy_m = (c_y - l1_y) * inv_dx + _minmod(d2_c_y, d2_0_y) * inv_2dx
    dy_p = (r1_y - c_y) * inv_dx - _minmod(d2_r_y, d2_0_y) * inv_2dx
    return dx_m, dx_p, dy_m, dy_p


class HuygensRichardsMetricProjection(nn.Module):
    """Map raw spatial features [B, 5, H, W] to feasible Huygens-Richards parameters.

    Channels:
    - 0: head-fire spread rate R_head in [min_speed, max_speed]
    - 1: backing-to-head ratio in [min_back_ratio, max_back_ratio] (supports up to 80:1)
    - 2: length-to-breadth ratio L/B in [1.0, max_lb_ratio]
    - 3, 4: spread direction vector (ux, uy) normalized smoothly to unit (ex, ey)
    """

    def __init__(
        self,
        *,
        min_speed: float = 0.05,
        max_speed: float = 6.0,
        init_speed: float = 2.0,
        min_back_ratio: float = 0.0125,
        max_back_ratio: float = 0.95,
        max_lb_ratio: float = 5.0,
    ) -> None:
        super().__init__()
        if not 0.0 < min_speed < max_speed:
            raise ValueError("Require 0 < min_speed < max_speed")
        if not 0.0 < min_back_ratio < max_back_ratio <= 1.0:
            raise ValueError("Require 0 < min_back_ratio < max_back_ratio <= 1.0")
        if max_lb_ratio < 1.0:
            raise ValueError("Require max_lb_ratio >= 1.0")
        self.min_speed = float(min_speed)
        self.max_speed = float(max_speed)
        self.min_back_ratio = float(min_back_ratio)
        self.max_back_ratio = float(max_back_ratio)
        self.max_lb_ratio = float(max_lb_ratio)

        log_s_min = math.log(min_speed)
        log_s_max = math.log(max_speed)
        p_init = min(max((math.log(max(min_speed + 1e-4, min(max_speed - 1e-4, init_speed))) - log_s_min) / (log_s_max - log_s_min), 1e-3), 1.0 - 1e-3)
        self.log_s_min = log_s_min
        self.log_s_span = log_s_max - log_s_min
        self.init_speed_bias = float(math.log(p_init / (1.0 - p_init)))

    def forward(
        self,
        raw_params: torch.Tensor,
        *,
        burnable_fraction: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if raw_params.ndim != 4 or raw_params.shape[1] != 5:
            raise ValueError(f"Expected raw_params [B, 5, H, W], got {tuple(raw_params.shape)}")
        work_dtype = torch.float64 if raw_params.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(raw_params.device.type, enabled=False):
            p = raw_params.to(dtype=work_dtype)
            r_head = torch.exp(
                self.log_s_min + self.log_s_span * torch.sigmoid(p[:, 0:1] + self.init_speed_bias)
            )
            if burnable_fraction is not None:
                f_b = burnable_fraction.to(dtype=work_dtype, device=p.device)
                porosity = torch.sqrt(torch.clamp((f_b - 0.15) / 0.85, min=0.0, max=1.0))
                r_head = r_head * porosity

            ux = p[:, 3:4]
            uy = p[:, 4:5]
            norm_sq = ux * ux + uy * uy
            drift_mag = torch.sqrt(norm_sq + 1e-8)
            r_head = torch.clamp(
                r_head * (0.75 + 0.75 * torch.sigmoid(drift_mag - 0.5)),
                min=self.min_speed,
                max=self.max_speed,
            )

            back_frac = self.min_back_ratio + (self.max_back_ratio - self.min_back_ratio) * torch.sigmoid(p[:, 1:2])
            r_back = r_head * back_frac
            lb_ratio = 1.0 + (self.max_lb_ratio - 1.0) * torch.sigmoid(p[:, 2:3])
            r_flank = 0.5 * (r_head + r_back) / lb_ratio

            safe_ux = torch.where(norm_sq < 1e-10, torch.ones_like(ux), ux)
            safe_uy = torch.where(norm_sq < 1e-10, torch.zeros_like(uy), uy)
            inv_n = torch.rsqrt(safe_ux * safe_ux + safe_uy * safe_uy + 1e-12)
            ex = safe_ux * inv_n
            ey = safe_uy * inv_n
            return r_head, r_back, r_flank, ex, ey


def _huygens_llf_rhs(
    phi: torch.Tensor,
    a: torch.Tensor,
    c_drift: torch.Tensor,
    b: torch.Tensor,
    ex: torch.Tensor,
    ey: torch.Tensor,
    alpha_x: torch.Tensor,
    alpha_y: torch.Tensor,
    *,
    dx: float,
) -> torch.Tensor:
    dx_m, dx_p, dy_m, dy_p = _eno2_derivatives(phi, dx=dx)
    px = 0.5 * (dx_m + dx_p)
    py = 0.5 * (dy_m + dy_p)
    p_par = px * ex + py * ey
    p_perp = -px * ey + py * ex
    ham = c_drift * p_par + torch.sqrt(a * a * p_par * p_par + b * b * p_perp * p_perp + 1e-10)
    visc = 0.5 * (alpha_x * (dx_p - dx_m) + alpha_y * (dy_p - dy_m))
    return -(ham - visc)


def _integrate_interval_ssprk2(
    phi_in: torch.Tensor,
    a_step: torch.Tensor,
    b_step: torch.Tensor,
    c_step: torch.Tensor,
    ex: torch.Tensor,
    ey: torch.Tensor,
    alpha_x: torch.Tensor,
    alpha_y: torch.Tensor,
    *,
    dt: float,
    n_steps: int,
    dx: float,
) -> torch.Tensor:
    phi = phi_in
    for _ in range(n_steps):
        k1 = _huygens_llf_rhs(phi, a_step, c_step, b_step, ex, ey, alpha_x, alpha_y, dx=dx)
        phi_1 = phi + dt * k1
        k2 = _huygens_llf_rhs(phi_1, a_step, c_step, b_step, ex, ey, alpha_x, alpha_y, dx=dx)
        phi_2 = 0.5 * (phi + phi_1 + dt * k2)
        # Monotone zero-retraction guarantee: forward spread never un-burns pixels
        phi = torch.minimum(phi_2, phi)
    return phi


def propagate_huygens_levelset(
    phi_0: torch.Tensor,
    r_head: torch.Tensor,
    r_back: torch.Tensor,
    r_flank: torch.Tensor,
    ex: torch.Tensor,
    ey: torch.Tensor,
    horizons: tuple[float, ...] = (1.0, 2.0, 3.0),
    *,
    dx: float = 1.0,
    cfl: float = 0.48,
    max_substeps_per_interval: int = 16,
    tau: float = 3.0,
) -> torch.Tensor:
    """Propagate signed-distance field via monotone SSPRK2 + directional LLF Huygens-Richards PDE.

    Returns multi-horizon smooth truncated SDF `tau * tanh(phi_h / tau)` of shape
    `[B, len(horizons), H, W]`, preserving negative values inside burned region.
    """
    if phi_0.ndim != 4 or phi_0.shape[1] != 1:
        raise ValueError(f"Expected phi_0 [B, 1, H, W], got {tuple(phi_0.shape)}")
    sorted_h = tuple(float(h) for h in horizons)
    if any(b < a for a, b in zip(sorted_h, sorted_h[1:], strict=False)):
        raise ValueError(f"Expected non-decreasing horizons, got {sorted_h}")

    a = 0.5 * (r_head + r_back)
    c_drift = 0.5 * (r_head - r_back)
    b = r_flank
    alpha_x_0 = torch.clamp(
        c_drift.abs() * ex.abs() + torch.sqrt(a * a * ex * ex + b * b * ey * ey + 1e-8),
        min=1e-4,
    )
    alpha_y_0 = torch.clamp(
        c_drift.abs() * ey.abs() + torch.sqrt(a * a * ey * ey + b * b * ex * ex + 1e-8),
        min=1e-4,
    )
    max_rate = float((alpha_x_0 + alpha_y_0).amax().detach().item())

    phi = phi_0.to(dtype=r_head.dtype)
    t_curr = 0.0
    out_slices: list[torch.Tensor] = []
    need_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (phi, a, b, c_drift, ex, ey)
    )

    for target_t in sorted_h:
        interval = max(0.0, target_t - t_curr)
        if interval > 0.0:
            needed_steps = int(math.ceil((interval * max_rate) / max(1e-6, cfl * dx)))
            n_steps = max(4, min(int(max_substeps_per_interval), needed_steps))
            dt = interval / float(n_steps)
            # Uniformly scale (a, b, c_drift, alpha_x, alpha_y) when substeps are capped to preserve exact anisotropy
            scale = torch.clamp((cfl * dx) / (dt * (alpha_x_0 + alpha_y_0) + 1e-8), max=1.0)
            a_step = a * scale
            b_step = b * scale
            c_step = c_drift * scale
            alpha_x = torch.clamp(alpha_x_0 * scale, min=1e-4)
            alpha_y = torch.clamp(alpha_y_0 * scale, min=1e-4)

            if need_grad:
                def _step_fn(
                    p_in: torch.Tensor,
                    a_s: torch.Tensor,
                    b_s: torch.Tensor,
                    c_s: torch.Tensor,
                    ex_s: torch.Tensor,
                    ey_s: torch.Tensor,
                    ax_s: torch.Tensor,
                    ay_s: torch.Tensor,
                    _dt: float = dt,
                    _n: int = n_steps,
                    _dx: float = dx,
                ) -> torch.Tensor:
                    return _integrate_interval_ssprk2(
                        p_in, a_s, b_s, c_s, ex_s, ey_s, ax_s, ay_s,
                        dt=_dt, n_steps=_n, dx=_dx,
                    )

                phi = torch.utils.checkpoint.checkpoint(
                    _step_fn, phi, a_step, b_step, c_step, ex, ey, alpha_x, alpha_y,
                    use_reentrant=False,
                )
            else:
                phi = _integrate_interval_ssprk2(
                    phi, a_step, b_step, c_step, ex, ey, alpha_x, alpha_y,
                    dt=dt, n_steps=n_steps, dx=dx,
                )
        t_curr = target_t
        out_slices.append((float(tau) * torch.tanh(phi / float(tau)))[:, 0])

    return torch.stack(out_slices, dim=1)


class DifferentiableHuygensLevelSet(nn.Module):
    """End-to-end differentiable Huygens-Richards level-set propagation layer."""

    def __init__(
        self,
        *,
        dx: float = 1.0,
        min_speed: float = 0.05,
        max_speed: float = 6.0,
        init_speed: float = 2.0,
        min_back_ratio: float = 0.0125,
        max_lb_ratio: float = 5.0,
        cfl: float = 0.48,
        max_substeps_per_interval: int = 16,
        tsdf_tau: float = 3.0,
    ) -> None:
        super().__init__()
        self.dx = float(dx)
        self.cfl = float(cfl)
        self.max_substeps_per_interval = int(max_substeps_per_interval)
        self.tsdf_tau = float(tsdf_tau)
        self.projection = HuygensRichardsMetricProjection(
            min_speed=min_speed,
            max_speed=max_speed,
            init_speed=init_speed,
            min_back_ratio=min_back_ratio,
            max_lb_ratio=max_lb_ratio,
        )

    def forward(
        self,
        raw_params: torch.Tensor,
        seed_mask: torch.Tensor,
        *,
        horizons: tuple[float, ...] = (1.0, 2.0, 3.0),
        burnable_fraction: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        r_head, r_back, r_flank, ex, ey = self.projection(
            raw_params, burnable_fraction=burnable_fraction
        )
        phi_0 = seed_mask_to_sdf(seed_mask, dx=self.dx, band_iters=32, inner_band_iters=8).to(dtype=r_head.dtype)
        tsdf = propagate_huygens_levelset(
            phi_0,
            r_head,
            r_back,
            r_flank,
            ex,
            ey,
            horizons=horizons,
            dx=self.dx,
            cfl=self.cfl,
            max_substeps_per_interval=self.max_substeps_per_interval,
            tau=self.tsdf_tau,
        )
        return {
            "tsdf": tsdf,
            "r_head": r_head,
            "r_back": r_back,
            "r_flank": r_flank,
            "ex": ex,
            "ey": ey,
        }


__all__ = [
    "DifferentiableHuygensLevelSet",
    "HuygensRichardsMetricProjection",
    "propagate_huygens_levelset",
    "seed_mask_to_sdf",
]
