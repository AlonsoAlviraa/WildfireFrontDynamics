"""Verification tests for the differentiable Randers-Finsler Eikonal PDE layer."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from wildfire_front.ml.physics_eikonal import (
    DifferentiableRandersEikonal,
    RandersEikonalFunction,
    RandersEikonalSellingFunction,
    RandersFinslerMetricProjection,
    analytical_elliptical_arrival_time,
    arrival_time_to_tsdf,
    solve_eikonal_from_speed_and_drift,
)


def test_randers_metric_projection_feasibility() -> None:
    proj = RandersFinslerMetricProjection(min_speed=0.05, max_speed=12.0, max_drift_ratio=0.85)
    raw = torch.randn(2, 5, 8, 8) * 3.0
    g_tensor, b_vec = proj(raw)
    assert g_tensor.shape == (2, 2, 2, 8, 8)
    assert b_vec.shape == (2, 2, 8, 8)

    g00, g01, g11 = g_tensor[:, 0, 0], g_tensor[:, 0, 1], g_tensor[:, 1, 1]
    det = g00 * g11 - g01 * g01
    assert torch.all(g00 > 0.0)
    assert torch.all(det > 0.0)

    # Exact dual Randers condition: b^T G^{-1} b <= rho_max^2 < 1
    inv00, inv01, inv11 = g11 / det, -g01 / det, g00 / det
    bx, by = b_vec[:, 0], b_vec[:, 1]
    drift_norm_sq = inv00 * bx * bx + 2.0 * inv01 * bx * by + inv11 * by * by
    assert torch.all(drift_norm_sq < 0.85**2 + 1e-5)


def test_analytical_elliptical_wavefront_accuracy_and_monotonicity() -> None:
    height, width = 33, 33
    seed = torch.zeros(1, 1, height, width, dtype=torch.float64)
    seed[:, :, 16, 16] = 1.0
    raw = torch.zeros(1, 5, height, width, dtype=torch.float64)
    raw[:, 0] = -1.5
    raw[:, 1] = 0.25
    raw[:, 2] = -1.2
    raw[:, 3] = 0.35
    raw[:, 4] = -0.25

    solver = DifferentiableRandersEikonal(dx=1.0, t_max=500.0, num_iters=40).double()
    arrival, g_tensor, b_vec = solver(raw, seed)
    exact = analytical_elliptical_arrival_time(
        height,
        width,
        16,
        16,
        g_tensor=(
            float(g_tensor[0, 0, 0, 0, 0]),
            float(g_tensor[0, 0, 1, 0, 0]),
            float(g_tensor[0, 1, 1, 0, 0]),
        ),
        b_vec=(float(b_vec[0, 0, 0, 0]), float(b_vec[0, 1, 0, 0])),
        dx=1.0,
    )
    mask = (
        (torch.arange(height)[:, None] - 16)
        .abs()
        .maximum((torch.arange(width)[None, :] - 16).abs())
        <= 10
    )
    rel_err = ((arrival[0, 0][mask] - exact[mask]).abs() / exact[mask].clamp_min(1.0)).mean()
    assert float(rel_err) < 0.05

    tsdf = arrival_time_to_tsdf(arrival, (1.0, 2.0, 3.0), tau=3.0)
    assert torch.all((tsdf[:, 0] <= 0.0) <= (tsdf[:, 1] <= 0.0))
    assert torch.all((tsdf[:, 1] <= 0.0) <= (tsdf[:, 2] <= 0.0))


def test_randers_eikonal_implicit_adjoint_float64_gradcheck() -> None:
    torch.manual_seed(42)
    h, w = 7, 7
    seed = torch.zeros(1, 1, h, w, dtype=torch.float64)
    seed[:, :, 3, 3] = 1.0
    g_tensor = torch.zeros(1, 2, 2, h, w, dtype=torch.float64)
    g_tensor[:, 0, 0] = 1.43
    g_tensor[:, 0, 1] = 0.21
    g_tensor[:, 1, 0] = 0.21
    g_tensor[:, 1, 1] = 0.89
    g_tensor = g_tensor + 0.03 * torch.randn_like(g_tensor)
    g_tensor = 0.5 * (g_tensor + g_tensor.transpose(1, 2))
    g_tensor = g_tensor.detach().requires_grad_(True)
    b_vec = (0.13 * torch.randn(1, 2, h, w, dtype=torch.float64)).detach().requires_grad_(True)

    assert torch.autograd.gradcheck(
        lambda g_in, b_in: RandersEikonalFunction.apply(g_in, b_in, seed, 1.0, 40.0, 16),
        (g_tensor, b_vec),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_zero_init_eikonal_has_live_tsdf_gradients_and_4d_speed_helper() -> None:
    seed = torch.zeros(1, 1, 16, 16)
    seed[:, :, 6:10, 6:10] = 1.0
    raw = torch.zeros(1, 5, 16, 16, requires_grad=True)
    solver = DifferentiableRandersEikonal(dx=1.0, t_max=20.0, num_iters=24)
    arrival, _, _ = solver(raw, seed)
    tsdf = arrival_time_to_tsdf(arrival, (1.0, 2.0, 3.0), tau=3.0)
    # Non-saturated ring outside seed must yield strictly non-zero gradients wrt zero-init raw params
    loss = tsdf.mean()
    loss.backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert float(raw.grad[:, [0, 2]].abs().max()) > 1e-4

    speed_4d = torch.full((1, 1, 12, 12), 2.0)
    drift = torch.zeros(1, 2, 12, 12)
    s_mask = torch.zeros(1, 1, 12, 12)
    s_mask[:, :, 5:7, 5:7] = 1.0
    arr2 = solve_eikonal_from_speed_and_drift(speed_4d, drift, s_mask, num_iters=16)
    assert arr2.shape == (1, 1, 12, 12) and torch.isfinite(arr2).all()


def test_selling20_analytical_accuracy_gradcheck_and_eigen_proj() -> None:
    height, width = 33, 33
    seed = torch.zeros(1, 1, height, width, dtype=torch.float64)
    seed[:, :, 16, 16] = 1.0
    raw = torch.zeros(1, 5, height, width, dtype=torch.float64)
    raw[:, 0] = -1.6
    raw[:, 1] = 0.7
    raw[:, 2] = -0.7
    raw[:, 3] = 0.45
    raw[:, 4] = -0.35

    solver = DifferentiableRandersEikonal(
        dx=1.0, t_max=500.0, num_iters=40, solver_mode="selling20"
    ).double()
    arrival, g_tensor, b_vec = solver(raw, seed)
    exact = analytical_elliptical_arrival_time(
        height,
        width,
        16,
        16,
        g_tensor=(
            float(g_tensor[0, 0, 0, 0, 0]),
            float(g_tensor[0, 0, 1, 0, 0]),
            float(g_tensor[0, 1, 1, 0, 0]),
        ),
        b_vec=(float(b_vec[0, 0, 0, 0]), float(b_vec[0, 1, 0, 0])),
        dx=1.0,
    )
    mask = (
        (torch.arange(height)[:, None] - 16)
        .abs()
        .maximum((torch.arange(width)[None, :] - 16).abs())
        <= 10
    )
    rel_err = ((arrival[0, 0][mask] - exact[mask]).abs() / exact[mask].clamp_min(1.0)).mean()
    assert float(rel_err) < 0.03

    torch.manual_seed(17)
    h_s, w_s = 7, 7
    seed_s = torch.zeros(1, 1, h_s, w_s, dtype=torch.float64)
    seed_s[:, :, 3, 3] = 1.0
    g_s = torch.zeros(1, 2, 2, h_s, w_s, dtype=torch.float64)
    g_s[:, 0, 0] = 1.35
    g_s[:, 0, 1] = 0.18
    g_s[:, 1, 0] = 0.18
    g_s[:, 1, 1] = 0.92
    g_s = (0.5 * (g_s + g_s.transpose(1, 2))).detach().requires_grad_(True)
    b_s = (0.11 * torch.randn(1, 2, h_s, w_s, dtype=torch.float64)).detach().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda g_in, b_in: RandersEikonalSellingFunction.apply(g_in, b_in, seed_s, 1.0, 40.0, 16),
        (g_s, b_s),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )
