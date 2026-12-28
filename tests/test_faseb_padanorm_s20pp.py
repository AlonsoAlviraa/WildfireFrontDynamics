"""CPU verification tests for Fase B Dual-Head CAFormer-S18 + PAdaNorm + Selling20++ contracts."""

from __future__ import annotations

import torch

from wildfire_front.ml.faseb_padanorm_s20pp import (
    MAX_SUPPRESSION_ATTENUATION,
    FaseBDualHeadPAdaNormNet,
    compute_completed_barrier_attenuation,
    gate_planet_valid_frac,
)


def test_planet_valid_frac_gate_contract() -> None:
    vf = torch.tensor([0.0, 0.24, 0.25, 0.525, 0.80, 1.0])
    out = gate_planet_valid_frac(vf)
    assert out[0] == 0.0 and out[1] == 0.0 and out[2] == 0.0
    assert abs(float(out[3]) - 0.5) < 1e-4
    assert out[4] == 1.0 and out[5] == 1.0


def test_suppression_barrier_completed_vs_planned_contract() -> None:
    comp = torch.tensor([[[[0.0, 1.0], [0.5, 1.0]]]])
    plan_a = torch.zeros_like(comp)
    plan_b = torch.ones_like(comp)
    alpha = torch.tensor(1.5)  # intentionally above cap -> must clamp at 0.85!

    f_a = compute_completed_barrier_attenuation(comp, alpha, planned_mask=plan_a)
    f_b = compute_completed_barrier_attenuation(comp, alpha, planned_mask=plan_b)
    assert torch.allclose(f_a, f_b)  # planned_mask has EXACT 0.0 effect!
    assert abs(float(f_a.min()) - (1.0 - MAX_SUPPRESSION_ATTENUATION)) < 1e-6
    assert abs(float(f_a.max()) - 1.0) < 1e-6


def test_one_way_exog_macro_barrier_and_detached_hurdle() -> None:
    net = FaseBDualHeadPAdaNormNet(fire_in_ch=4, exog_in_ch=22, meta_dim=4, use_timm=False, detach_hurdle_to_eikonal=True)
    fire_x = torch.randn(2, 4, 32, 32, requires_grad=True)
    exog_x = torch.randn(2, 22, 32, 32, requires_grad=True)
    meta = torch.tensor([[0.0, 0.0, 1.0, 0.0], [1.0, 2.0, 0.0, 1.0]])
    burn = torch.ones(2, 1, 32, 32)
    burn[:, :, :4, :4] = 0.0  # macro-barrier
    comp = torch.zeros(2, 1, 32, 32)
    comp[:, :, 10:12, 10:12] = 1.0
    plan = torch.ones(2, 1, 32, 32)
    has_ndre = torch.tensor([1.0, 0.0])
    vf = torch.tensor([0.9, 0.1])

    out = net(
        fire_x,
        exog_x,
        meta,
        burnable_mask=burn,
        completed_barrier=comp,
        planned_mask=plan,
        ndre_channel=5,
        has_ndre_mask=has_ndre,
        planet_valid_frac=vf,
    )
    # Macro-barrier exact zero speed
    assert float(out["eikonal_speed"][burn == 0.0].abs().max()) == 0.0

    # Zero fire-state feedback into exogenous encoder
    exog_loss = out["exog_feat"].pow(2).sum()
    g_fire = torch.autograd.grad(exog_loss, fire_x, retain_graph=True, allow_unused=True)[0]
    assert g_fire is None

    # Exact zero hurdle-to-eikonal gradient leakage when detached
    eik_loss = out["gated_speed"].sum()
    g_hurdle = torch.autograd.grad(eik_loss, net.head_a_hurdle.weight, retain_graph=True, allow_unused=True)[0]
    assert g_hurdle is None

    # Full backward pass finite
    total = out["logits_b"].pow(2).mean() + out["gated_speed"].mean() + out["hurdle_logit"].pow(2).mean()
    total.backward()
    assert fire_x.grad is not None and torch.all(torch.isfinite(fire_x.grad))
    assert exog_x.grad is not None and torch.all(torch.isfinite(exog_x.grad))
