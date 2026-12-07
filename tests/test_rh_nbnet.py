"""Integration tests for Track 1 RH-NBNet, FireGraphNet, and dormant zero-gradient isolation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.train_track1_rh_nbnet import (
    GOFER_SEALED_TEST_FIRES,
    _pad_or_crop_case,
    assert_hourly_split_sealed,
    build_track1_model,
    evaluate_gofer_val,
)
from wildfire_front.ml.hourly_randers_hurdle import (
    DecoupledRandersHurdleLoss,
    RandersHurdleNBNet,
    RHNBNetSpec,
)


def test_rh_nbnet_forward_backward_and_dormant_zero_eikonal_gradient() -> None:
    model = build_track1_model("rh_nbnet", in_channels=11, base_channels=16, eikonal_iters=12)
    criterion = DecoupledRandersHurdleLoss()

    x = torch.randn(2, 11, 32, 32)
    cur = torch.zeros(2, 1, 32, 32)
    cur[:, :, 14:18, 14:18] = 1.0
    cand = torch.ones(2, 1, 32, 32) - cur

    # All-dormant targets (delta_A == 0) MUST send ZERO gradient into eikonal_param_head
    model.zero_grad()
    out = model(x, cur, cand)
    dormant_tgt = torch.zeros(2, 3, 32, 32)
    losses_dormant = criterion(out, dormant_tgt, cand)
    losses_dormant["total"].backward()

    eik_w_grad = model.eikonal_param_head.weight.grad
    assert eik_w_grad is not None
    assert float(eik_w_grad.abs().max()) == 0.0
    assert model.hurdle_mlp[0].weight.grad is not None
    assert float(model.hurdle_mlp[0].weight.grad.abs().max()) > 0.0

    # Active frame targets MUST train Eikonal parameters end-to-end
    model.zero_grad()
    out2 = model(x, cur, cand)
    active_tgt = torch.zeros(2, 3, 32, 32)
    active_tgt[:, 0, 12:19, 12:19] = 1.0
    active_tgt[:, 1, 11:20, 11:20] = 1.0
    active_tgt[:, 2, 10:21, 10:21] = 1.0
    growth_tgt = torch.clamp(active_tgt - cur, min=0.0, max=1.0)
    losses_act = criterion(out2, growth_tgt, cand)
    losses_act["total"].backward()
    assert model.eikonal_param_head.weight.grad is not None
    assert float(model.eikonal_param_head.weight.grad.abs().max()) > 0.0


def test_firegraph_and_physics_controls_and_sealed_guard() -> None:
    fg = build_track1_model("firegraph", in_channels=11, base_channels=16)
    x = torch.randn(1, 11, 24, 24)
    cur = torch.zeros(1, 1, 24, 24)
    cur[:, :, 10:14, 10:14] = 1.0
    cand = torch.ones(1, 1, 24, 24) - cur
    out = fg(x, cur, cand)
    assert out["marginal_prob"].shape == (1, 3, 24, 24)

    for ctrl in ("constant", "shuffled"):
        ctrl_model = build_track1_model(
            "rh_nbnet", in_channels=11, base_channels=16, eikonal_iters=8, control_mode=ctrl
        )
        ctrl_out = ctrl_model(x, cur, cand)
        assert torch.isfinite(ctrl_out["marginal_prob"]).all()

    assert set(GOFER_SEALED_TEST_FIRES) == {
        "KNP Complex",
        "McCash",
        "McFarland",
        "Monument",
        "River Complex",
        "Windy",
    }
    for sealed in GOFER_SEALED_TEST_FIRES:
        with pytest.raises(RuntimeError):
            assert_hourly_split_sealed([f"2021_{sealed}"], [])

    # Verify _pad_or_crop_case pads distances at +3.0 and aligns extra fields identically
    feat = np.zeros((11, 20, 20), dtype=np.float32)
    cur = np.zeros((20, 20), dtype=np.float32)
    cur[8:12, 8:12] = 1.0
    cand = np.ones((20, 20), dtype=np.float32) - cur
    tgt = np.zeros((3, 20, 20), dtype=np.float32)
    tsdf = np.zeros((3, 20, 20), dtype=np.float32)
    wind = np.arange(800, dtype=np.float32).reshape(2, 20, 20)
    f_p, _, _, _, _, _, (w_p,) = _pad_or_crop_case(
        feat, cur, cand, tgt, tsdf, crop_size=32, rng=None, extra_fields=(wind,)
    )
    assert float(f_p[0, 28, 28]) == 3.0
    assert float(w_p[0, 10, 10]) == float(wind[0, 10, 10])


def test_rh_nbnet_wind_advection_control_sensitivity_and_tta() -> None:
    torch.manual_seed(0)
    criterion = DecoupledRandersHurdleLoss()
    m_none = RandersHurdleNBNet(RHNBNetSpec(in_channels=11, base_channels=16, eikonal_iters=8, control_mode="none"))
    m_const = RandersHurdleNBNet(RHNBNetSpec(in_channels=11, base_channels=16, eikonal_iters=8, control_mode="constant"))
    m_const.load_state_dict(m_none.state_dict())

    x = torch.randn(2, 11, 24, 32)
    cur = torch.zeros(2, 1, 24, 32)
    cur[:, :, 10:14, 12:16] = 1.0
    cand = torch.ones(2, 1, 24, 32) - cur
    w = torch.zeros(2, 2, 24, 32)
    w[0, 0] = 1.2
    w[1, 1] = -1.2

    m_none.train()
    m_none.zero_grad()
    out_none_tr = m_none(x, cur, cand, wind_xy=w)
    tgt = torch.zeros(2, 3, 24, 32)
    tgt[:, :, 9:15, 11:17] = 1.0
    criterion(out_none_tr, torch.clamp(tgt - cur, min=0.0, max=1.0), cand)["total"].backward()
    assert m_none.vel_prior_scale.grad is not None
    assert float(m_none.vel_prior_scale.grad.abs()) > 0.0

    m_none.eval()
    m_const.eval()
    with torch.no_grad():
        p_none = m_none(x, cur, cand, wind_xy=w)["marginal_prob"]
        p_const = m_const(x, cur, cand, wind_xy=w)["marginal_prob"]
    assert not torch.allclose(p_none, p_const, atol=1e-5)

    syn_val = [
        {
            "features": x[0],
            "current": cur[0],
            "candidate": cand[0],
            "target_full": tgt[0],
            "wind_xy": w[0],
            "orig_h": 24,
            "orig_w": 32,
        }
    ]
    tta_rep = evaluate_gofer_val(m_none, syn_val, torch.device("cpu"), val_batch_size=1, tta_views=4)
    assert all(np.isfinite(float(v)) for v in tta_rep["pooled_growth_iou"].values())
