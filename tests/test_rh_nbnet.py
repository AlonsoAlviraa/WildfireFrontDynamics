"""Integration tests for Track 1 RH-NBNet, FireGraphNet, and dormant zero-gradient isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("scipy")

from scripts.train_track1_rh_nbnet import (
    ENRICHED_IN_CHANNELS,
    ENRICHED_PHYSICS_CHANNELS,
    GOFER_SEALED_TEST_FIRES,
    WEATHER_HORIZON_DIM,
    GOFERHourlyDataset,
    _apply_d4_vec_tensor,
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
    m_none = RandersHurdleNBNet(
        RHNBNetSpec(in_channels=11, base_channels=16, eikonal_iters=8, control_mode="none")
    )
    m_const = RandersHurdleNBNet(
        RHNBNetSpec(in_channels=11, base_channels=16, eikonal_iters=8, control_mode="constant")
    )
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
    tta_rep = evaluate_gofer_val(
        m_none, syn_val, torch.device("cpu"), val_batch_size=1, tta_views=4
    )
    assert all(np.isfinite(float(v)) for v in tta_rep["pooled_growth_iou"].values())


def test_rh_nbnet_masked_hurdle_padding_invariance_and_dormant_vel_isolation() -> None:
    torch.manual_seed(7)
    model = RandersHurdleNBNet(RHNBNetSpec(in_channels=11, base_channels=16, eikonal_iters=8))
    model.eval()
    criterion = DecoupledRandersHurdleLoss()

    x_small = torch.randn(1, 11, 32, 32)
    cur_small = torch.zeros(1, 1, 32, 32)
    cur_small[:, :, 14:18, 14:18] = 1.0
    cand_small = torch.zeros(1, 1, 32, 32)
    cand_small[:, :, 12:20, 12:20] = 1.0 - cur_small[:, :, 12:20, 12:20]

    x_pad = torch.zeros(1, 11, 64, 64)
    x_pad[:, :5] = 3.0
    x_pad[:, :, :32, :32] = x_small
    cur_pad = torch.zeros(1, 1, 64, 64)
    cur_pad[:, :, :32, :32] = cur_small
    cand_pad = torch.zeros(1, 1, 64, 64)
    cand_pad[:, :, :32, :32] = cand_small

    with torch.no_grad():
        p_small = model(x_small, cur_small, cand_small)["p_active"]
        p_pad = model(x_pad, cur_pad, cand_pad)["p_active"]
    assert torch.isfinite(p_pad).all()
    assert torch.allclose(p_small, p_pad, atol=2e-2)

    model.train()
    model.zero_grad()
    w = torch.ones(1, 2, 32, 32) * 0.5
    out_dorm = model(x_small, cur_small, cand_small, wind_xy=w)
    losses_dorm = criterion(out_dorm, torch.zeros(1, 3, 32, 32), cand_small)
    losses_dorm["total"].backward()

    assert model.eikonal_param_head.weight.grad is not None
    assert float(model.eikonal_param_head.weight.grad.abs().max()) == 0.0
    assert (
        model.vel_prior_scale.grad is None or float(model.vel_prior_scale.grad.abs().max()) == 0.0
    )
    assert all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in model.stem.parameters())
    assert all(
        p.grad is None or float(p.grad.abs().max()) == 0.0 for p in model.bottleneck.parameters()
    )

    # Mixed tiny + huge scenes in evaluate_gofer_val must isolate budgets cleanly
    syn_mixed = [
        {
            "features": x_pad[0],
            "current": cur_pad[0],
            "candidate": cand_pad[0],
            "target_full": torch.zeros(3, 64, 64),
            "wind_xy": torch.zeros(2, 64, 64),
            "orig_h": 64,
            "orig_w": 64,
        },
        {
            "features": x_small[0],
            "current": cur_small[0],
            "candidate": cand_small[0],
            "target_full": torch.zeros(3, 32, 32),
            "wind_xy": torch.zeros(2, 32, 32),
            "orig_h": 32,
            "orig_w": 32,
        },
    ]
    rep_mixed = evaluate_gofer_val(
        model, syn_mixed, torch.device("cpu"), val_batch_size=4, tta_views=1
    )
    assert all(np.isfinite(float(v)) for v in rep_mixed["pooled_growth_iou"].values())


def test_rh_nbnet_enriched_25ch_dormant_and_real_physics_controls() -> None:
    torch.manual_seed(11)
    spec_kw = {
        "arch": "rh_nbnet",
        "in_channels": ENRICHED_IN_CHANNELS,
        "base_channels": 16,
        "eikonal_iters": 8,
        "weather_horizon_dim": WEATHER_HORIZON_DIM,
        "physics_feature_channels": ENRICHED_PHYSICS_CHANNELS,
    }
    m_none = build_track1_model(control_mode="none", **spec_kw)
    m_const = build_track1_model(control_mode="constant", **spec_kw)
    m_shuf = build_track1_model(control_mode="shuffled", **spec_kw)
    m_const.load_state_dict(m_none.state_dict())
    m_shuf.load_state_dict(m_none.state_dict())

    criterion = DecoupledRandersHurdleLoss()
    x = torch.randn(1, ENRICHED_IN_CHANNELS, 24, 24)
    cur = torch.zeros(1, 1, 24, 24)
    cur[:, :, 10:14, 10:14] = 1.0
    cand = torch.ones(1, 1, 24, 24) - cur
    # Spatially constant HRRR wind at B=1 + SRTM slope + per-horizon weather
    w = torch.zeros(1, 2, 24, 24)
    w[:, 0] = 1.5
    w[:, 1] = -0.75
    s = torch.randn(1, 2, 24, 24) * 0.4
    wh = torch.randn(1, 3, WEATHER_HORIZON_DIM)

    # 1. Dormant frame MUST zero-isolate Eikonal, wind scale, and slope scale gradients
    m_none.train()
    m_none.zero_grad()
    out_dorm = m_none(x, cur, cand, wind_xy=w, slope_xy=s, weather_horizon=wh)
    criterion(out_dorm, torch.zeros(1, 3, 24, 24), cand)["total"].backward()
    assert m_none.eikonal_param_head.weight.grad is not None
    assert float(m_none.eikonal_param_head.weight.grad.abs().max()) == 0.0
    assert m_none.vel_prior_scale.grad is None or float(m_none.vel_prior_scale.grad.abs()) == 0.0
    assert (
        m_none.slope_prior_scale.grad is None or float(m_none.slope_prior_scale.grad.abs()) == 0.0
    )
    assert m_none.hurdle_mlp[0].weight.grad is not None
    assert float(m_none.hurdle_mlp[0].weight.grad.abs().max()) > 0.0

    # 2. Active frame trains Eikonal, wind prior scale, and slope prior scale
    m_none.zero_grad()
    out_act = m_none(x, cur, cand, wind_xy=w, slope_xy=s, weather_horizon=wh)
    tgt_act = torch.zeros(1, 3, 24, 24)
    tgt_act[:, 0, 8:16, 8:16] = 1.0
    tgt_act[:, 1, 7:17, 7:17] = 1.0
    tgt_act[:, 2, 6:18, 6:18] = 1.0
    criterion(out_act, torch.clamp(tgt_act - cur, min=0.0, max=1.0), cand)["total"].backward()
    assert float(m_none.eikonal_param_head.weight.grad.abs().max()) > 0.0
    assert (
        m_none.vel_prior_scale.grad is not None and float(m_none.vel_prior_scale.grad.abs()) > 0.0
    )
    assert (
        m_none.slope_prior_scale.grad is not None
        and float(m_none.slope_prior_scale.grad.abs()) > 0.0
    )

    # 3. At B=1 with spatially constant HRRR wind, none differs from BOTH constant and shuffled
    m_none.eval()
    m_const.eval()
    m_shuf.eval()
    with torch.no_grad():
        p_n = m_none(x, cur, cand, wind_xy=w, slope_xy=s, weather_horizon=wh)["marginal_prob"]
        p_c = m_const(x, cur, cand, wind_xy=w, slope_xy=s, weather_horizon=wh)["marginal_prob"]
        p_s = m_shuf(x, cur, cand, wind_xy=w, slope_xy=s, weather_horizon=wh)["marginal_prob"]
    assert not torch.allclose(p_n, p_c, atol=1e-5)
    assert not torch.allclose(p_n, p_s, atol=1e-5)

    # 4. Geometry-only channels [0:11] are NOT ablated when environmental channels/vectors are zeroed
    x_geom = torch.zeros_like(x)
    x_geom[:, :11] = x[:, :11]
    z_vec = torch.zeros_like(w)
    z_wh = torch.zeros_like(wh)
    with torch.no_grad():
        pg_n = m_none(x_geom, cur, cand, wind_xy=z_vec, slope_xy=z_vec, weather_horizon=z_wh)[
            "marginal_prob"
        ]
        pg_c = m_const(x_geom, cur, cand, wind_xy=z_vec, slope_xy=z_vec, weather_horizon=z_wh)[
            "marginal_prob"
        ]
        pg_s = m_shuf(x_geom, cur, cand, wind_xy=z_vec, slope_xy=z_vec, weather_horizon=z_wh)[
            "marginal_prob"
        ]
    assert torch.allclose(pg_n, pg_c, atol=1e-6)
    assert torch.allclose(pg_n, pg_s, atol=1e-6)


def test_d4_three_vector_pairs_equivariance() -> None:
    torch.manual_seed(5)
    feats = torch.randn(25, 16, 16)
    wind = feats[11:13].clone()
    slope = feats[19:21].clone()
    for op_idx in range(8):
        f_op = _apply_d4_vec_tensor(feats, ((5, 6), (11, 12), (19, 20)), op_idx)
        w_op = _apply_d4_vec_tensor(wind, ((0, 1),), op_idx)
        s_op = _apply_d4_vec_tensor(slope, ((0, 1),), op_idx)
        assert torch.allclose(f_op[11:13], w_op, atol=1e-6)
        assert torch.allclose(f_op[19:21], s_op, atol=1e-6)
        mag_before = torch.hypot(wind[0], wind[1]).sum()
        mag_after = torch.hypot(w_op[0], w_op[1]).sum()
        assert torch.allclose(mag_before, mag_after, atol=1e-4)


def test_gofer_enriched_dataset_and_eval_tta_train_only_stats(tmp_path: Path) -> None:
    import json

    (tmp_path / "cases" / "train").mkdir(parents=True)
    (tmp_path / "cases" / "val").mkdir(parents=True)
    cov_root = tmp_path / "covariates_v1"
    (cov_root / "train").mkdir(parents=True)
    (cov_root / "val").mkdir(parents=True)

    rows = []
    specs = [
        ("train", "2019_Kincade", "c0", 1),
        ("train", "2020_Glass", "c1", 2),
        ("val", "2021_Dixie", "v0", 3),
    ]
    for split, event, cid, seed_i in specs:
        hist = np.zeros((3, 24, 24), dtype=np.uint8)
        hist[0, 10:12, 10:12] = 1
        hist[1, 9:13, 9:13] = 1
        hist[2, 8:14, 8:14] = 1
        tgts = np.repeat(hist[2:3], 3, axis=0)
        if seed_i % 2 == 1:
            tgts[:, 7:15, 7:15] = 1
        rel_case = f"cases/{split}/{cid}.npz"
        np.savez_compressed(tmp_path / rel_case, history=hist, targets=tgts, solar_hour=13.5)
        np.savez_compressed(
            cov_root / split / f"{cid}.npz",
            terrain=np.full((2, 24, 24), 0.5 * seed_i, dtype=np.float16),
            upslope_xy=np.full((2, 24, 24), 0.1 * seed_i, dtype=np.float16),
            fuel=np.full((5, 24, 24), 0.8, dtype=np.float16),
            weather_3x5=np.array(
                [[3.0 * seed_i, -1.5, 25.0 + seed_i, 30.0, 2.2]] * 3, dtype=np.float32
            ),
            hrrr_valid=np.uint8(1),
        )
        rows.append(
            {"id": cid, "event": event, "split": split, "path": rel_case, "shape": [24, 24]}
        )

    (tmp_path / "DATASET.json").write_text(json.dumps({"cases": rows}), encoding="utf-8")

    with pytest.raises(ValueError):
        GOFERHourlyDataset(tmp_path, split="val", covariates_dir=cov_root, cov_stats=None)

    train_ds = GOFERHourlyDataset(
        tmp_path, split="train", crop_size=16, augment_d4=True, seed=0, covariates_dir=cov_root
    )
    val_ds = GOFERHourlyDataset(
        tmp_path,
        split="val",
        crop_size=None,
        augment_d4=False,
        seed=1,
        covariates_dir=cov_root,
        cov_stats=train_ds.cov_stats,
    )
    assert train_ds.cov_stats is not None
    assert val_ds.cov_stats == train_ds.cov_stats
    assert train_ds[0]["features"].shape == (ENRICHED_IN_CHANNELS, 16, 16)
    assert val_ds[0]["features"].shape == (ENRICHED_IN_CHANNELS, 24, 24)
    assert val_ds[0]["weather_horizon"].shape == (3, WEATHER_HORIZON_DIM)

    model = build_track1_model(
        "rh_nbnet",
        in_channels=ENRICHED_IN_CHANNELS,
        base_channels=16,
        eikonal_iters=8,
        weather_horizon_dim=WEATHER_HORIZON_DIM,
        physics_feature_channels=ENRICHED_PHYSICS_CHANNELS,
    )
    rep = evaluate_gofer_val(model, val_ds, torch.device("cpu"), val_batch_size=2, tta_views=4)
    assert all(np.isfinite(float(v)) for v in rep["pooled_growth_iou"].values())


def test_covariate_dropout_and_inference_control_override() -> None:
    torch.manual_seed(17)
    criterion = DecoupledRandersHurdleLoss()

    # 1. 11ch model skips covariate_dropout safely even when > 0
    m_11 = build_track1_model(
        "rh_nbnet", in_channels=11, base_channels=16, eikonal_iters=8, covariate_dropout=0.5
    )
    assert isinstance(m_11, RandersHurdleNBNet)
    x11 = torch.randn(2, 11, 24, 24)
    cur = torch.zeros(2, 1, 24, 24)
    cur[:, :, 10:14, 10:14] = 1.0
    cand = torch.ones(2, 1, 24, 24) - cur
    m_11.train()
    torch.manual_seed(99)
    p11_a = m_11(x11, cur, cand)["marginal_prob"]
    torch.manual_seed(100)
    m_11_copy = build_track1_model(
        "rh_nbnet", in_channels=11, base_channels=16, eikonal_iters=8, covariate_dropout=0.0
    )
    m_11_copy.load_state_dict(m_11.state_dict())
    m_11_copy.eval()
    m_11.eval()
    assert torch.allclose(
        m_11(x11, cur, cand)["marginal_prob"], m_11_copy(x11, cur, cand)["marginal_prob"]
    )
    assert torch.isfinite(p11_a).all()

    # 2. 25ch covariate_dropout applies stochastic masking only in train() and keeps dormant zero-grad isolation
    m_25 = build_track1_model(
        "rh_nbnet",
        in_channels=ENRICHED_IN_CHANNELS,
        base_channels=16,
        eikonal_iters=8,
        weather_horizon_dim=WEATHER_HORIZON_DIM,
        physics_feature_channels=ENRICHED_PHYSICS_CHANNELS,
        covariate_dropout=0.5,
    )
    assert isinstance(m_25, RandersHurdleNBNet)
    x25 = torch.randn(4, ENRICHED_IN_CHANNELS, 24, 24)
    w = torch.randn(4, 2, 24, 24)
    s = torch.randn(4, 2, 24, 24)
    wh = torch.randn(4, 3, WEATHER_HORIZON_DIM)
    cur4 = cur.repeat(2, 1, 1, 1)
    cand4 = cand.repeat(2, 1, 1, 1)

    m_25.train()
    m_25.zero_grad()
    out_dorm = m_25(x25, cur4, cand4, wind_xy=w, slope_xy=s, weather_horizon=wh)
    criterion(out_dorm, torch.zeros(4, 3, 24, 24), cand4)["total"].backward()
    assert m_25.eikonal_param_head.weight.grad is not None
    assert float(m_25.eikonal_param_head.weight.grad.abs().max()) == 0.0
    assert m_25.vel_prior_scale.grad is None or float(m_25.vel_prior_scale.grad.abs()) == 0.0
    assert m_25.slope_prior_scale.grad is None or float(m_25.slope_prior_scale.grad.abs()) == 0.0

    # In eval(), covariate_dropout is inactive (deterministic) and control_mode_override switches cleanly
    m_25.eval()
    with torch.no_grad():
        p_eval1 = m_25(x25, cur4, cand4, wind_xy=w, slope_xy=s, weather_horizon=wh)["marginal_prob"]
        p_eval2 = m_25(
            x25,
            cur4,
            cand4,
            wind_xy=w,
            slope_xy=s,
            weather_horizon=wh,
            control_mode_override="none",
        )["marginal_prob"]
        p_const = m_25(
            x25,
            cur4,
            cand4,
            wind_xy=w,
            slope_xy=s,
            weather_horizon=wh,
            control_mode_override="constant",
        )["marginal_prob"]
        p_shuf = m_25(
            x25,
            cur4,
            cand4,
            wind_xy=w,
            slope_xy=s,
            weather_horizon=wh,
            control_mode_override="shuffled",
        )["marginal_prob"]
    assert torch.allclose(p_eval1, p_eval2, atol=1e-6)
    assert not torch.allclose(p_eval1, p_const, atol=1e-5)
    assert not torch.allclose(p_eval1, p_shuf, atol=1e-5)
    assert m_25.spec.control_mode == "none"


def test_wind_sign_downwind_and_neutral_constant_tta_seed() -> None:
    # Verify Randers drift prior pushes downwind (-b_vec -> +wind direction), opposite old bug
    from wildfire_front.ml.physics_controls import apply_physics_control

    m_rh = build_track1_model(
        "rh_nbnet",
        in_channels=11,
        base_channels=16,
        eikonal_iters=20,
        eikonal_solver_mode="selling20",
    )
    m_hj = build_track1_model("hj_nbnet", in_channels=11, base_channels=16, eikonal_iters=8)
    assert m_rh._drift_prior_sign == -1.0
    assert m_hj._drift_prior_sign == 1.0
    m_rh.eval()

    with torch.no_grad():
        for p in m_rh.parameters():
            p.zero_()
        m_rh.vel_prior_scale.fill_(0.8)

    x = torch.zeros(1, 11, 21, 21)
    cur = torch.zeros(1, 1, 21, 21)
    cur[:, :, 9:12, 9:12] = 1.0
    cand = torch.ones(1, 1, 21, 21) - cur
    w = torch.zeros(1, 2, 21, 21)
    w[:, 0] = 2.0  # Wind blowing East (+x)

    with torch.no_grad():
        arr = m_rh(x, cur, cand, wind_xy=w)["arrival_time"][0, 0]
    # Downwind east pixel must arrive strictly earlier than equidistant upwind west pixel
    assert float(arr[10, 14]) < float(arr[10, 6])

    # Batched neutral constant control zeroes identical-mean leakage completely
    vec = torch.ones(4, 2, 8, 8) * 3.0
    z_vec = apply_physics_control(vec, "constant", neutral_constant=True)
    assert torch.all(z_vec == 0.0)

    syn_val = [
        {
            "features": x[0],
            "current": cur[0],
            "candidate": cand[0],
            "target_full": cur.repeat(1, 3, 1, 1)[0],
            "wind_xy": w[0],
            "orig_h": 21,
            "orig_w": 21,
        }
    ]
    rep = evaluate_gofer_val(m_rh, syn_val, torch.device("cpu"), val_batch_size=1, tta_views=4)
    assert "dormant_guarded_iou" in rep
    assert all(0.0 <= float(v) <= 1.0 for v in rep["dormant_guarded_iou"].values())


def test_hurdle_weather_gate_upwind_dormant_isolation_and_gofer_ensemble(tmp_path: Path) -> None:
    import json

    from scripts.train_track1_rh_nbnet import main as gofer_main

    torch.manual_seed(31)
    m = build_track1_model(
        "rh_nbnet",
        in_channels=ENRICHED_IN_CHANNELS,
        base_channels=16,
        eikonal_iters=8,
        weather_horizon_dim=WEATHER_HORIZON_DIM,
        physics_feature_channels=ENRICHED_PHYSICS_CHANNELS,
        covariate_dropout=0.25,
        eikonal_solver_mode="selling20",
        hurdle_weather_residual_gate=True,
    )
    crit = DecoupledRandersHurdleLoss(hurdle_pos_weight=1.8, w_upwind=0.08)
    x = torch.randn(2, ENRICHED_IN_CHANNELS, 24, 24)
    cur = torch.zeros(2, 1, 24, 24)
    cur[:, :, 10:14, 10:14] = 1.0
    cand = torch.ones(2, 1, 24, 24) - cur
    w = torch.randn(2, 2, 24, 24)
    s = torch.randn(2, 2, 24, 24)
    wh = torch.randn(2, 3, WEATHER_HORIZON_DIM)

    # All-dormant frame MUST STILL yield zero Eikonal velocity gradient even with w_upwind > 0
    m.train()
    m.zero_grad()
    out_d = m(x, cur, cand, wind_xy=w, slope_xy=s, weather_horizon=wh)
    loss_d = crit(out_d, torch.zeros(2, 3, 24, 24), cand, wind_xy=w, slope_xy=s)
    loss_d["total"].backward()
    assert m.eikonal_param_head.weight.grad is not None
    assert float(m.eikonal_param_head.weight.grad.abs().max()) == 0.0
    assert m.wh_gate is not None and m.wh_gate.grad is not None
    assert m.cov_gate_logits is not None and m.cov_gate_logits.grad is not None

    # Save two small checkpoints and verify --eval-ensemble-ckpts on synthetic GOFER VAL data
    ck1 = tmp_path / "ck1.pt"
    ck2 = tmp_path / "ck2.pt"
    ck_payload = {
        "model": m.state_dict(),
        "args": {
            "arch": "rh_nbnet",
            "base_channels": 16,
            "eikonal_iters": 8,
            "eikonal_solver": "selling20",
            "hurdle_weather_gate": "True",
        },
    }
    torch.save(ck_payload, ck1)
    torch.save(ck_payload, ck2)

    ds_root = tmp_path / "gofer_syn"
    (ds_root / "train").mkdir(parents=True)
    (ds_root / "val").mkdir(parents=True)
    hist = np.zeros((3, 24, 24), dtype=np.uint8)
    hist[:, 10:14, 10:14] = 1
    tgts = np.repeat(hist[-1:], 3, axis=0)
    tgts[1, 9:15, 9:15] = 1
    tgts[2, 8:16, 8:16] = 1
    np.savez_compressed(ds_root / "train" / "c1.npz", history=hist, targets=tgts, solar_hour=14.0)
    np.savez_compressed(ds_root / "val" / "v1.npz", history=hist, targets=tgts, solar_hour=15.0)
    (ds_root / "DATASET.json").write_text(
        json.dumps(
            {
                "cases": [
                    {"id": "c1", "event": "2019_Train", "split": "train", "path": "train/c1.npz"},
                    {"id": "v1", "event": "2020_Val", "split": "val", "path": "val/v1.npz"},
                ]
            }
        ),
        encoding="utf-8",
    )
    # Minimal 11ch ensemble eval test cleanly uses stored 11ch ckpt
    m11 = build_track1_model(
        "rh_nbnet",
        in_channels=11,
        base_channels=16,
        eikonal_iters=8,
        eikonal_solver_mode="selling20",
    )
    torch.save(
        {
            "model": m11.state_dict(),
            "args": {
                "arch": "rh_nbnet",
                "base_channels": 16,
                "eikonal_iters": 8,
                "eikonal_solver": "selling20",
            },
        },
        ck1,
    )
    torch.save(
        {
            "model": m11.state_dict(),
            "args": {
                "arch": "rh_nbnet",
                "base_channels": 16,
                "eikonal_iters": 8,
                "eikonal_solver": "selling20",
            },
        },
        ck2,
    )
    ens_out = tmp_path / "gofer_ens"
    rc = gofer_main(
        [
            "--data-root",
            str(ds_root),
            "--out-dir",
            str(ens_out),
            "--eval-tta",
            "2",
            "--run-inference-controls",
            "--eval-ensemble-ckpts",
            str(ck1),
            str(ck2),
        ]
    )
    assert rc == 0
    rep_ens = json.loads((ens_out / "REPORT_gofer_ensemble.json").read_text(encoding="utf-8"))
    assert rep_ens["test_evaluated"] is False
    assert set(rep_ens["inference_only_controls"]["single_view"]["modes"].keys()) == {
        "none",
        "constant",
        "shuffled",
    }
