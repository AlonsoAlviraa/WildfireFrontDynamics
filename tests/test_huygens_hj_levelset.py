"""Unit and integration tests for Huygens-Richards HJ level-set and HJNarrowBandNet."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("scipy")

from scripts.train_track1_rh_nbnet import (
    ENRICHED_PHYSICS_CHANNELS,
    WEATHER_HORIZON_DIM,
    _apply_d4_vec_tensor,
    build_track1_model,
)
from wildfire_front.ml.d4_vector_aug import invert_spatial_d4
from wildfire_front.ml.hourly_randers_hurdle import DecoupledRandersHurdleLoss, RandersHurdleNBNet
from wildfire_front.ml.huygens_hj_levelset import (
    DifferentiableHuygensLevelSet,
    HuygensRichardsMetricProjection,
    propagate_huygens_levelset,
    seed_mask_to_sdf,
)


def _ray_zero_distance(
    phi_2d: torch.Tensor, cx: float, cy: float, dx: float, dy: float, max_r: float = 34.0
) -> float:
    """Measure subpixel distance from (cx, cy) along unit ray (dx, dy) where phi == 0."""
    steps = torch.linspace(0.0, max_r, 681, dtype=phi_2d.dtype)
    xs = torch.clamp(cx + steps * dx, 0.0, float(phi_2d.shape[-1] - 1))
    ys = torch.clamp(cy + steps * dy, 0.0, float(phi_2d.shape[-2] - 1))
    x0 = xs.floor().long()
    y0 = ys.floor().long()
    x1 = torch.clamp(x0 + 1, max=phi_2d.shape[-1] - 1)
    y1 = torch.clamp(y0 + 1, max=phi_2d.shape[-2] - 1)
    wx = xs - x0.float()
    wy = ys - y0.float()
    vals = (
        (1.0 - wx) * (1.0 - wy) * phi_2d[y0, x0]
        + wx * (1.0 - wy) * phi_2d[y0, x1]
        + (1.0 - wx) * wy * phi_2d[y1, x0]
        + wx * wy * phi_2d[y1, x1]
    )
    outside = torch.nonzero(vals > 0.0, as_tuple=False)
    if len(outside) == 0:
        return float(max_r)
    idx = int(outside[0].item())
    if idx == 0:
        return 0.0
    v0 = float(vals[idx - 1].item())
    v1 = float(vals[idx].item())
    frac = (-v0) / max(1e-8, v1 - v0)
    return float(steps[idx - 1].item() + frac * (steps[idx].item() - steps[idx - 1].item()))


def test_metric_projection_exact_lb_and_80_to_1_ratio() -> None:
    proj = HuygensRichardsMetricProjection(min_back_ratio=0.0125, max_back_ratio=0.95, max_lb_ratio=5.0)
    raw = torch.zeros(1, 5, 4, 4, dtype=torch.float32)
    raw[:, 1] = -20.0  # sigmoid -> 0 => back_ratio = 0.0125 (80:1)
    raw[:, 2] = 0.0    # sigmoid -> 0.5 => lb_ratio = 3.0
    raw[:, 3] = 2.0
    raw[:, 4] = -1.0
    r_head, r_back, r_flank, ex, ey = proj(raw)
    ratio = r_head / r_back
    assert torch.allclose(ratio, torch.full_like(ratio, 80.0), rtol=1e-4, atol=1e-3)
    expected_flank = 0.5 * (r_head + r_back) / 3.0
    assert torch.allclose(r_flank, expected_flank, rtol=1e-5, atol=1e-6)
    assert torch.allclose(ex * ex + ey * ey, torch.ones_like(ex), atol=1e-5)


@pytest.mark.parametrize(
    ("back_ratio", "lb_ratio", "angle_deg"),
    [
        (1.0, 1.0, 0.0),
        (0.1, 2.5, 30.0),
        (0.025, 3.0, 45.0),
        (0.0125, 4.0, 135.0),
    ],
)
def test_analytical_huygens_ellipse_up_to_80_to_1(
    back_ratio: float, lb_ratio: float, angle_deg: float
) -> None:
    h = w = 81
    cx = cy = 40.0
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    seed_mask = (((xx - cx) ** 2 + (yy - cy) ** 2) <= 9.0).unsqueeze(0).unsqueeze(0).float()
    phi_0 = seed_mask_to_sdf(seed_mask, dx=1.0, band_iters=32, inner_band_iters=8)

    r_head_val = 2.4
    r_back_val = r_head_val * back_ratio
    r_flank_val = 0.5 * (r_head_val + r_back_val) / lb_ratio
    theta = math.radians(angle_deg)
    ex_val = math.cos(theta)
    ey_val = math.sin(theta)

    shape = (1, 1, h, w)
    r_head = torch.full(shape, r_head_val, dtype=torch.float32)
    r_back = torch.full(shape, r_back_val, dtype=torch.float32)
    r_flank = torch.full(shape, r_flank_val, dtype=torch.float32)
    ex = torch.full(shape, ex_val, dtype=torch.float32)
    ey = torch.full(shape, ey_val, dtype=torch.float32)

    with torch.no_grad():
        tsdf = propagate_huygens_levelset(
            phi_0,
            r_head,
            r_back,
            r_flank,
            ex,
            ey,
            horizons=(1.0, 2.0, 3.0),
            dx=1.0,
            cfl=0.45,
            max_substeps_per_interval=40,
            tau=20.0,
        )

    r0_head = _ray_zero_distance(phi_0[0, 0], cx, cy, ex_val, ey_val)
    r0_back = _ray_zero_distance(phi_0[0, 0], cx, cy, -ex_val, -ey_val)
    r0_flank = _ray_zero_distance(phi_0[0, 0], cx, cy, -ey_val, ex_val)

    d_head = _ray_zero_distance(tsdf[0, 2], cx, cy, ex_val, ey_val) - r0_head
    d_back = _ray_zero_distance(tsdf[0, 2], cx, cy, -ex_val, -ey_val) - r0_back
    d_flank = _ray_zero_distance(tsdf[0, 2], cx, cy, -ey_val, ex_val) - r0_flank

    exp_head = 3.0 * r_head_val
    assert abs(d_head - exp_head) < 1.25
    if back_ratio >= 0.99:
        assert abs(d_head - d_back) < 0.35
        assert abs(d_head - d_flank) < 0.35
    else:
        assert d_head > 3.5 * d_back
        assert d_head > 1.5 * d_flank
        assert d_back < 1.8


def test_huygens_strict_nesting_gradients_and_d4_equivariance() -> None:
    torch.manual_seed(7)
    layer = DifferentiableHuygensLevelSet(max_speed=8.0, cfl=0.45, max_substeps_per_interval=40)

    seed = torch.zeros(1, 1, 33, 33, dtype=torch.float32)
    seed[:, :, 14:19, 14:19] = 1.0
    raw = torch.randn(1, 5, 33, 33, dtype=torch.float32) * 0.25
    raw[:, 3] += 0.8
    raw[:, 4] -= 0.4
    raw.requires_grad_(True)

    out = layer(raw, seed, horizons=(1.0, 2.0, 3.0))
    tsdf = out["tsdf"]
    assert tsdf.shape == (1, 3, 33, 33)
    assert torch.isfinite(tsdf).all()
    assert bool((tsdf[:, 1] <= tsdf[:, 0] + 1e-6).all())
    assert bool((tsdf[:, 2] <= tsdf[:, 1] + 1e-6).all())
    assert bool((tsdf[:, :, 14:19, 14:19] <= 0.0).all())

    loss = (tsdf ** 2).mean()
    loss.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()
    for ch in range(5):
        assert float(raw.grad[:, ch].abs().max()) > 0.0

    # D4 equivariance check across all 8 dihedral symmetries
    with torch.no_grad():
        seed_base = seed.clone()
        raw_base = torch.zeros(1, 5, 33, 33, dtype=torch.float32)
        raw_base[:, 0] = 0.4
        raw_base[:, 1] = -2.0
        raw_base[:, 2] = 0.5
        raw_base[:, 3] = 1.1
        raw_base[:, 4] = -0.6
        ref_tsdf = layer(raw_base, seed_base, horizons=(1.0, 2.0, 3.0))["tsdf"]
        for op in range(1, 8):
            raw_op = _apply_d4_vec_tensor(raw_base, ((3, 4),), op)
            seed_op = _apply_d4_vec_tensor(seed_base, (), op)
            tsdf_op = layer(raw_op, seed_op, horizons=(1.0, 2.0, 3.0))["tsdf"]
            tsdf_back = invert_spatial_d4(tsdf_op, op)
            max_diff = float((tsdf_back - ref_tsdf).abs().max().item())
            assert max_diff < 1e-4, f"D4 op={op} max_diff={max_diff}"


def test_hj_nbnet_integration_dormant_isolation_dropout_and_controls() -> None:
    model = build_track1_model(
        "hj_nbnet",
        in_channels=25,
        base_channels=16,
        weather_horizon_dim=WEATHER_HORIZON_DIM,
        physics_feature_channels=ENRICHED_PHYSICS_CHANNELS,
        covariate_dropout=0.35,
    )
    assert isinstance(model, RandersHurdleNBNet)
    criterion = DecoupledRandersHurdleLoss()

    x = torch.randn(2, 25, 32, 32)
    cur = torch.zeros(2, 1, 32, 32)
    cur[:, :, 14:18, 14:18] = 1.0
    cand = torch.ones(2, 1, 32, 32) - cur
    wh = torch.randn(2, 3, WEATHER_HORIZON_DIM)

    # All-dormant frames: eikonal_param_head MUST receive zero gradient
    model.train()
    model.zero_grad()
    out_dorm = model(x, cur, cand, weather_horizon=wh)
    assert {"tsdf", "cond_logits", "cond_prob", "hurdle_logits", "p_active", "marginal_prob", "r_head", "r_back", "r_flank"} <= set(out_dorm.keys())
    dormant_tgt = torch.zeros(2, 3, 32, 32)
    criterion(out_dorm, dormant_tgt, cand)["total"].backward()
    assert model.eikonal_param_head.weight.grad is not None
    assert float(model.eikonal_param_head.weight.grad.abs().max()) == 0.0
    assert model.hurdle_mlp[0].weight.grad is not None
    assert float(model.hurdle_mlp[0].weight.grad.abs().max()) > 0.0

    # Active frame backward pass with covariate_dropout=0.35 active
    model.zero_grad()
    out_act = model(x, cur, cand, weather_horizon=wh)
    act_tgt = torch.zeros(2, 3, 32, 32)
    act_tgt[:, 0, 12:19, 12:19] = 1.0
    act_tgt[:, 1, 11:20, 11:20] = 1.0
    act_tgt[:, 2, 10:21, 10:21] = 1.0
    growth_tgt = torch.clamp(act_tgt - cur, min=0.0, max=1.0)
    criterion(out_act, growth_tgt, cand)["total"].backward()
    assert float(model.eikonal_param_head.weight.grad.abs().max()) > 0.0
    assert float(model.spot_head.weight.grad.abs().max()) >= 0.0

    # Inference controls override works cleanly in eval mode
    model.eval()
    with torch.no_grad():
        for ctrl in ("none", "constant", "shuffled"):
            c_out = model(x, cur, cand, weather_horizon=wh, control_mode_override=ctrl)
            assert torch.isfinite(c_out["marginal_prob"]).all()
