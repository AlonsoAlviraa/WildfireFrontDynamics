"""Differentiable Randers-Finsler Eikonal PDE layer for anisotropic fire arrival times.

Solves the stationary asymmetric Randers-Finsler Eikonal equation (Gahtan,
Shpund & Bronstein, 2026, arXiv:2603.00035):

    (grad T - b)^T G^{-1} (grad T - b) = 1

via its exact Legendre dual causal semi-Lagrangian Hopf-Lax formulation on an
8-simplex compass stencil around each pixel:

    T(x_0) = min_{triangle (a,b)} min_{theta in [0,1]} [
        (1 - theta) T_a + theta T_b
        + sqrt(y(theta)^T G(x_0) y(theta)) + b(x_0)^T y(theta)
    ]

where G(x) is a symmetric positive-definite slowness-squared metric tensor and
||G(x)^{-1/2} b(x)||_2 <= rho_max < 1 guarantees strict causality (positive
propagation speed in every ray direction).  Both forward Hopf-Lax sweeps and
backward implicit adjoint steps are vectorized across all 8 simplices with zero
host-device sync stalls, O(B*H*W) memory, and internal float32/float64 precision.
"""

from __future__ import annotations

import torch
from torch import nn

# Eight counter-clockwise compass neighbor offsets (dy, dx) around a center pixel:
# E, NE, N, NW, W, SW, S, SE.  Each consecutive pair forms one 45-deg simplex.
_NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
)
_TRI_A: tuple[int, ...] = tuple(range(8))
_TRI_B: tuple[int, ...] = tuple((k + 1) % 8 for k in range(8))

# Vector y pointing from neighbor (y + dy, x + dx) toward center (y, x): (-dx, -dy)
_Y_AX: tuple[float, ...] = tuple(-float(_NEIGHBOR_OFFSETS[a][1]) for a in _TRI_A)
_Y_AY: tuple[float, ...] = tuple(-float(_NEIGHBOR_OFFSETS[a][0]) for a in _TRI_A)
_DVX: tuple[float, ...] = tuple(
    -float(_NEIGHBOR_OFFSETS[b][1]) - (-float(_NEIGHBOR_OFFSETS[a][1]))
    for a, b in zip(_TRI_A, _TRI_B, strict=True)
)
_DVY: tuple[float, ...] = tuple(
    -float(_NEIGHBOR_OFFSETS[b][0]) - (-float(_NEIGHBOR_OFFSETS[a][0]))
    for a, b in zip(_TRI_A, _TRI_B, strict=True)
)


class RandersFinslerMetricProjection(nn.Module):
    """Map raw network predictions [B, 5, H, W] to feasible Randers parameters (G, b).

    Channels [0, 1, 2] parameterize the Cholesky factor L of the slowness metric
    tensor G = L L^T, bounded so ray speeds stay within physical limits.
    Channels [3, 4] parameterize the normalized drift vector u, projected smoothly
    into the open unit disk of G via b = L u with ||u||_2 <= rho_max < 1, ensuring
    strict positivity of the Randers travel-time norm in every direction.
    """

    def __init__(
        self,
        *,
        min_speed: float = 0.05,
        max_speed: float = 12.0,
        init_slowness: float = 0.75,
        max_drift_ratio: float = 0.85,
    ) -> None:
        super().__init__()
        if not 0.0 < min_speed < max_speed:
            raise ValueError("Require 0 < min_speed < max_speed")
        if not 0.0 <= max_drift_ratio < 0.99:
            raise ValueError("max_drift_ratio must satisfy 0 <= rho_max < 0.99")
        log_s_min = float(torch.log(torch.tensor(1.0 / max_speed)).item())
        log_s_max = float(torch.log(torch.tensor(1.0 / min_speed)).item())
        clamped_init = min(max(init_slowness, 1.0 / max_speed + 1e-4), 1.0 / min_speed - 1e-4)
        p0 = (float(torch.log(torch.tensor(clamped_init)).item()) - log_s_min) / (log_s_max - log_s_min)
        p0 = min(max(p0, 1e-3), 1.0 - 1e-3)
        self.log_s_min = log_s_min
        self.log_s_span = log_s_max - log_s_min
        self.init_logit_bias = float(torch.logit(torch.tensor(p0)).item())
        self.max_drift_ratio = float(max_drift_ratio)

    def forward(self, raw_params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if raw_params.ndim != 4 or raw_params.shape[1] != 5:
            raise ValueError(
                f"Expected raw_params shape [B, 5, H, W], got {tuple(raw_params.shape)}"
            )

        work_dtype = torch.float64 if raw_params.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(raw_params.device.type, enabled=False):
            p = raw_params.to(dtype=work_dtype)
            # Log-slowness parameterization keeps init_slowness (~0.75 h/px) inside live TSDF gradient band
            l00 = torch.exp(self.log_s_min + self.log_s_span * torch.sigmoid(p[:, 0] + self.init_logit_bias))
            l11 = torch.exp(self.log_s_min + self.log_s_span * torch.sigmoid(p[:, 2] + self.init_logit_bias))
            max_off = 0.75 * torch.sqrt(l00 * l11)
            l10 = max_off * torch.tanh(p[:, 1])

            g00 = l00 * l00
            g01 = l00 * l10
            g11 = l10 * l10 + l11 * l11
            row0 = torch.stack((g00, g01), dim=1)
            row1 = torch.stack((g01, g11), dim=1)
            g_tensor = torch.stack((row0, row1), dim=1)

            u_raw = p[:, 3:5]
            u_norm = torch.sqrt((u_raw * u_raw).sum(dim=1, keepdim=True) + 1e-12)
            scale = self.max_drift_ratio * torch.tanh(u_norm) / u_norm
            u = u_raw * scale
            bx = l00 * u[:, 0]
            by = l10 * u[:, 0] + l11 * u[:, 1]
            b_vec = torch.stack((bx, by), dim=1)
            return g_tensor, b_vec


def _gather_8_neighbors(tensor: torch.Tensor, *, fill_value: float) -> torch.Tensor:
    """Return [B, 8, H, W] neighbor views around each center pixel."""
    batch, height, width = tensor.shape
    padded = torch.full(
        (batch, height + 2, width + 2),
        fill_value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    padded[:, 1 : height + 1, 1 : width + 1] = tensor
    slices = [
        padded[:, 1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
        for dy, dx in _NEIGHBOR_OFFSETS
    ]
    return torch.stack(slices, dim=1)


def _solve_hopf_lax_step(
    arrival_t: torch.Tensor,
    g_tensor: torch.Tensor,
    b_vec: torch.Tensor,
    seed_mask: torch.Tensor,
    *,
    dx: float,
    t_max: float,
    stencil_consts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized evaluation of all 8 causal simplices simultaneously [B, 8, H, W]."""
    dtype = arrival_t.dtype
    device = arrival_t.device
    neigh_t = _gather_8_neighbors(arrival_t, fill_value=t_max)

    ta = neigh_t[:, _TRI_A]  # [B, 8, H, W]
    tb = neigh_t[:, _TRI_B]  # [B, 8, H, W]

    if stencil_consts is None:
        yax = torch.tensor(_Y_AX, dtype=dtype, device=device).view(1, 8, 1, 1) * dx
        yay = torch.tensor(_Y_AY, dtype=dtype, device=device).view(1, 8, 1, 1) * dx
        dvx = torch.tensor(_DVX, dtype=dtype, device=device).view(1, 8, 1, 1) * dx
        dvy = torch.tensor(_DVY, dtype=dtype, device=device).view(1, 8, 1, 1) * dx
        zero = torch.zeros((), dtype=dtype, device=device)
    else:
        yax, yay, dvx, dvy, zero = stencil_consts

    # Symmetrize off-diagonal metric entry so forward and implicit backward agree identically
    g00 = g_tensor[:, 0, 0].unsqueeze(1)
    g01 = 0.5 * (g_tensor[:, 0, 1] + g_tensor[:, 1, 0]).unsqueeze(1)
    g11 = g_tensor[:, 1, 1].unsqueeze(1)
    bx = b_vec[:, 0].unsqueeze(1)
    by = b_vec[:, 1].unsqueeze(1)

    c0 = g00 * (yax * yax) + 2.0 * g01 * (yax * yay) + g11 * (yay * yay)
    c1 = g00 * (yax * dvx) + g01 * (yax * dvy + yay * dvx) + g11 * (yay * dvy)
    c2 = g00 * (dvx * dvx) + 2.0 * g01 * (dvx * dvy) + g11 * (dvy * dvy)

    disc = torch.clamp(c0 * c2 - c1 * c1, min=1e-18)
    sqrt_c2 = torch.sqrt(torch.clamp(c2, min=1e-18))

    alpha = (tb - ta) + (bx * dvx + by * dvy)
    interior = alpha.abs() < sqrt_c2
    denom = torch.where(
        interior,
        torch.clamp(c2 - alpha * alpha, min=1e-18),
        torch.ones_like(c2),
    )
    s_star = -alpha * torch.sqrt(disc / denom)
    theta_unc = (s_star - c1) / torch.clamp(c2, min=1e-18)
    endpoint_theta = torch.where(alpha >= 0.0, torch.zeros_like(alpha), torch.ones_like(alpha))
    theta = torch.where(interior, torch.clamp(theta_unc, 0.0, 1.0), endpoint_theta)

    yx = yax + theta * dvx
    yy = yay + theta * dvy
    quad = torch.clamp(g00 * (yx * yx) + 2.0 * g01 * (yx * yy) + g11 * (yy * yy), min=1e-18)
    cost = torch.sqrt(quad) + (bx * yx + by * yy)
    cand_t = (1.0 - theta) * ta + theta * tb + cost

    min_vals, best_tri = torch.min(cand_t, dim=1)
    gather_idx = best_tri.unsqueeze(1)
    best_theta = torch.gather(theta, 1, gather_idx).squeeze(1)
    best_yx = torch.gather(yx, 1, gather_idx).squeeze(1)
    best_yy = torch.gather(yy, 1, gather_idx).squeeze(1)
    best_y = torch.stack((best_yx, best_yy), dim=1)

    updated = torch.minimum(arrival_t, torch.clamp(min_vals, min=0.0, max=t_max))
    updated = torch.where(seed_mask, zero, updated)
    return updated, best_tri, best_theta, best_y


def _solve_adjoint_step(
    grad_out: torch.Tensor,
    adj: torch.Tensor,
    best_tri: torch.Tensor,
    best_theta: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    k_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized transpose adjoint propagation step adj <- grad_out + W^T adj."""
    batch, height, width = grad_out.shape
    adj_active = torch.where(active_mask, adj, torch.zeros_like(adj))

    # Build [B, 8, H, W] edge weights contributed to vertex a and vertex b of each simplex k
    k_ref = (
        k_ids
        if k_ids is not None
        else torch.arange(8, device=adj.device, dtype=best_tri.dtype).view(1, 8, 1, 1)
    )
    win = best_tri.unsqueeze(1) == k_ref  # [B, 8, H, W]
    w_a_all = win * (adj_active * (1.0 - best_theta)).unsqueeze(1)
    w_b_all = win * (adj_active * best_theta).unsqueeze(1)

    # Accumulate total adjoint contribution heading toward each compass neighbor index 0..7:
    # Neighbor idx receives w_a from triangle idx and w_b from triangle (idx - 1) % 8.
    to_neigh = w_a_all + torch.roll(w_b_all, shifts=1, dims=1)  # [B, 8, H, W]

    padded = torch.zeros(
        (batch, height + 2, width + 2),
        dtype=adj.dtype,
        device=adj.device,
    )
    padded[:, 1 : height + 1, 1 : width + 1] = grad_out
    for neigh_idx, (dy, dx) in enumerate(_NEIGHBOR_OFFSETS):
        padded[:, 1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width] += to_neigh[:, neigh_idx]
    return padded[:, 1 : height + 1, 1 : width + 1]


class RandersEikonalFunction(torch.autograd.Function):
    """Exact implicit differentiation through the converged Randers-Finsler Eikonal PDE."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        g_tensor: torch.Tensor,
        b_vec: torch.Tensor,
        seed_mask: torch.Tensor,
        dx: float,
        t_max: float,
        num_iters: int,
    ) -> torch.Tensor:
        work_dtype = torch.float64 if g_tensor.dtype == torch.float64 else torch.float32
        g_w = g_tensor.to(dtype=work_dtype)
        b_w = b_vec.to(dtype=work_dtype)
        seed_bool = seed_mask > 0.5
        batch, _, height, width = seed_bool.shape
        seed_2d = seed_bool.squeeze(1)

        arrival = torch.full(
            (batch, height, width), float(t_max), dtype=work_dtype, device=g_w.device
        )
        arrival = torch.where(seed_2d, torch.zeros_like(arrival), arrival)

        stencil_consts = (
            torch.tensor(_Y_AX, dtype=work_dtype, device=g_w.device).view(1, 8, 1, 1) * float(dx),
            torch.tensor(_Y_AY, dtype=work_dtype, device=g_w.device).view(1, 8, 1, 1) * float(dx),
            torch.tensor(_DVX, dtype=work_dtype, device=g_w.device).view(1, 8, 1, 1) * float(dx),
            torch.tensor(_DVY, dtype=work_dtype, device=g_w.device).view(1, 8, 1, 1) * float(dx),
            torch.zeros((), dtype=work_dtype, device=g_w.device),
        )
        with torch.no_grad():
            for _ in range(int(num_iters)):
                arrival, _, _, _ = _solve_hopf_lax_step(
                    arrival,
                    g_w,
                    b_w,
                    seed_2d,
                    dx=float(dx),
                    t_max=float(t_max),
                    stencil_consts=stencil_consts,
                )
            arrival, best_tri, best_theta, best_y = _solve_hopf_lax_step(
                arrival,
                g_w,
                b_w,
                seed_2d,
                dx=float(dx),
                t_max=float(t_max),
                stencil_consts=stencil_consts,
            )

        ctx.save_for_backward(g_w, b_w, arrival, seed_2d, best_tri, best_theta, best_y)
        ctx.t_max = float(t_max)  # type: ignore[attr-defined]
        ctx.num_iters = int(num_iters)  # type: ignore[attr-defined]
        ctx.in_dtype = g_tensor.dtype  # type: ignore[attr-defined]
        return arrival.unsqueeze(1).to(dtype=g_tensor.dtype)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_arrival: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None]:
        g_w, b_w, arrival, seed_2d, best_tri, best_theta, best_y = ctx.saved_tensors  # type: ignore[attr-defined]
        t_max: float = ctx.t_max  # type: ignore[attr-defined]
        num_iters: int = ctx.num_iters  # type: ignore[attr-defined]
        in_dtype: torch.dtype = ctx.in_dtype  # type: ignore[attr-defined]

        grad_out = grad_arrival.squeeze(1).to(dtype=g_w.dtype)
        active_mask = (~seed_2d) & (arrival < (t_max - 1e-5))
        grad_out = torch.where(active_mask, grad_out, torch.zeros_like(grad_out))

        adj = grad_out.clone()
        k_ids = torch.arange(8, device=g_w.device, dtype=best_tri.dtype).view(1, 8, 1, 1)
        for _ in range(num_iters):
            next_adj = _solve_adjoint_step(
                grad_out, adj, best_tri, best_theta, active_mask, k_ids=k_ids
            )
            adj = torch.where(active_mask, next_adj, torch.zeros_like(next_adj))

        yx = best_y[:, 0]
        yy = best_y[:, 1]
        g00 = g_w[:, 0, 0]
        g01 = 0.5 * (g_w[:, 0, 1] + g_w[:, 1, 0])
        g11 = g_w[:, 1, 1]
        quad = torch.clamp(g00 * (yx * yx) + 2.0 * g01 * (yx * yy) + g11 * (yy * yy), min=1e-18)
        scale = torch.where(active_mask, adj / (2.0 * torch.sqrt(quad)), torch.zeros_like(adj))

        grad_g = torch.zeros_like(g_w)
        grad_g[:, 0, 0] = scale * (yx * yx)
        grad_g[:, 0, 1] = scale * (yx * yy)
        grad_g[:, 1, 0] = scale * (yy * yx)
        grad_g[:, 1, 1] = scale * (yy * yy)

        adj_active = torch.where(active_mask, adj, torch.zeros_like(adj))
        grad_b = torch.stack((adj_active * yx, adj_active * yy), dim=1)
        return grad_g.to(dtype=in_dtype), grad_b.to(dtype=in_dtype), None, None, None, None


class DifferentiableRandersEikonal(nn.Module):
    """Differentiable GPU/CPU Randers-Finsler Eikonal solver with TSDF level-set head."""

    def __init__(
        self,
        *,
        dx: float = 1.0,
        t_max: float = 16.0,
        num_iters: int = 32,
        min_speed: float = 0.05,
        max_speed: float = 12.0,
        max_drift_ratio: float = 0.85,
    ) -> None:
        super().__init__()
        if dx <= 0.0 or t_max <= 0.0 or num_iters < 1:
            raise ValueError("dx, t_max, and num_iters must be positive")
        self.dx = float(dx)
        self.t_max = float(t_max)
        self.num_iters = int(num_iters)
        self.projection = RandersFinslerMetricProjection(
            min_speed=min_speed,
            max_speed=max_speed,
            max_drift_ratio=max_drift_ratio,
        )

    def forward(
        self,
        raw_params: torch.Tensor,
        seed_mask: torch.Tensor,
        *,
        num_iters: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solve arrival time field from 5-ch metric/drift params and initial fire mask."""
        if seed_mask.ndim != 4 or seed_mask.shape[1] != 1:
            raise ValueError(f"seed_mask must have shape [B, 1, H, W], got {tuple(seed_mask.shape)}")
        iters = int(self.num_iters if num_iters is None else num_iters)
        g_tensor, b_vec = self.projection(raw_params)
        if raw_params.dtype == torch.float64:
            g_tensor = g_tensor.double()
            b_vec = b_vec.double()
        arrival = RandersEikonalFunction.apply(g_tensor, b_vec, seed_mask, self.dx, self.t_max, iters)
        assert isinstance(arrival, torch.Tensor)
        return arrival, g_tensor, b_vec


def arrival_time_to_tsdf(
    arrival_time: torch.Tensor,
    horizons: torch.Tensor | tuple[float, ...] | list[float],
    *,
    tau: float = 3.0,
) -> torch.Tensor:
    """Convert monotone arrival time T(x) to truncated level sets clip(T(x) - dt, -tau, tau).

    Negative values lie inside the predicted burned area at horizon dt, zero marks
    the front perimeter, and positive values lie outside.
    """
    if arrival_time.ndim != 4 or arrival_time.shape[1] != 1:
        raise ValueError(
            f"arrival_time must have shape [B, 1, H, W], got {tuple(arrival_time.shape)}"
        )
    if tau <= 0.0:
        raise ValueError("TSDF truncation tau must be positive")
    if isinstance(horizons, torch.Tensor):
        h_tensor = horizons.to(device=arrival_time.device, dtype=arrival_time.dtype)
        if h_tensor.ndim == 1:
            h_view = h_tensor.view(1, -1, 1, 1)
        elif h_tensor.ndim == 2:
            h_view = h_tensor.view(h_tensor.shape[0], h_tensor.shape[1], 1, 1)
        else:
            raise ValueError("horizons tensor must be 1D or 2D")
    else:
        if min(horizons) <= 0.0:
            raise ValueError("All forecast horizons must be strictly positive")
        h_view = torch.tensor(horizons, device=arrival_time.device, dtype=arrival_time.dtype).view(
            1, -1, 1, 1
        )
    return torch.clamp(arrival_time - h_view, min=-float(tau), max=float(tau))


def analytical_elliptical_arrival_time(
    height: int,
    width: int,
    seed_y: int,
    seed_x: int,
    *,
    g_tensor: tuple[float, float, float],
    b_vec: tuple[float, float],
    dx: float = 1.0,
) -> torch.Tensor:
    """Exact closed-form Hopf/Randers arrival time from a point source in a uniform medium.

    Matches F(y) = sqrt(y^T G y) + b^T y for y = (x - seed_x, y - seed_y) * dx.
    """
    g00, g01, g11 = g_tensor
    bx, by = b_vec
    ys = (torch.arange(height, dtype=torch.float64) - float(seed_y)) * float(dx)
    xs = (torch.arange(width, dtype=torch.float64) - float(seed_x)) * float(dx)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    quad = g00 * grid_x * grid_x + 2.0 * g01 * grid_x * grid_y + g11 * grid_y * grid_y
    return torch.sqrt(torch.clamp(quad, min=0.0)) + bx * grid_x + by * grid_y


def solve_eikonal_from_speed_and_drift(
    base_speed: torch.Tensor,
    drift_vec: torch.Tensor,
    seed_mask: torch.Tensor,
    *,
    dx: float = 1.0,
    t_max: float = 16.0,
    num_iters: int = 32,
) -> torch.Tensor:
    """Construct isotropic-plus-drift Randers metric directly from physical speed and wind drift."""
    speed_in = base_speed.squeeze(1) if (base_speed.ndim == 4 and base_speed.shape[1] == 1) else base_speed
    speed = torch.clamp(speed_in, min=1e-3)
    slowness_sq = 1.0 / (speed * speed)
    zeros = torch.zeros_like(slowness_sq)
    row0 = torch.stack((slowness_sq, zeros), dim=1)
    row1 = torch.stack((zeros, slowness_sq), dim=1)
    g_tensor = torch.stack((row0, row1), dim=1)

    raw_b = -drift_vec * slowness_sq.unsqueeze(1)
    b_norm_g = torch.sqrt(torch.clamp((raw_b * raw_b).sum(dim=1, keepdim=True), min=1e-18)) * speed.unsqueeze(1)
    scale = torch.clamp(0.85 / torch.clamp(b_norm_g, min=1e-12), max=1.0)
    b_vec = raw_b * scale
    res = RandersEikonalFunction.apply(
        g_tensor,
        b_vec,
        seed_mask,
        float(dx),
        float(t_max),
        int(num_iters),
    )
    assert isinstance(res, torch.Tensor)
    return res


__all__ = [
    "DifferentiableRandersEikonal",
    "RandersEikonalFunction",
    "RandersFinslerMetricProjection",
    "analytical_elliptical_arrival_time",
    "arrival_time_to_tsdf",
    "solve_eikonal_from_speed_and_drift",
]
