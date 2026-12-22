"""Tests for Track 1 DecoupledSellingHurdleNBNet (PT-FireSprd 200 m & GOFER 2 km)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from scripts.train_track1_pt_iberia import main as pt_main
from scripts.train_track1_rh_nbnet import build_track1_model
from wildfire_front.ml.decoupled_selling_hurdle import (
    DecoupledSellingHurdleLoss,
    DecoupledSellingHurdleNBNet,
    DecoupledSellingHurdleSpec,
)


def _write_synthetic_pt_case(
    root: Path,
    cid: str,
    event: str,
    split: str,
    ts_in: list[str],
    ts_tgt: list[str],
    horizons: list[float],
) -> dict[str, object]:
    h, w = 64, 64
    hist = np.zeros((2, h, w), dtype=bool)
    hist[0, 28:35, 28:35] = True
    hist[1, 26:37, 26:37] = True
    tgts = np.zeros((len(horizons), h, w), dtype=bool)
    for k in range(len(horizons)):
        tgts[k, max(0, 24 - k) : min(h, 39 + k), max(0, 24 - k) : min(w, 40 + k)] = True
    valid = np.ones((h, w), dtype=bool)
    npz_path = root / f"{cid}.npz"
    np.savez_compressed(
        npz_path,
        history=hist,
        targets=tgts,
        valid=valid,
        history_gaps_hours=np.array([1.0, np.nan], dtype=np.float64),
        horizons_hours=np.array(horizons, dtype=np.float64),
        affine=np.array([100.0, 0.0, 95700.0, 0.0, -100.0, 189600.0], dtype=np.float64),
        padding=np.zeros((2, 2), dtype=np.int64),
        evaluation_targets=tgts,
        evaluation_valid=valid,
    )
    gfs_dir = root / ("gfs_cache_v6_val" if split == "val" else "gfs_cache_v6")
    gfs_dir.mkdir(parents=True, exist_ok=True)
    weather = np.zeros((len(horizons), 8, 10), dtype=np.float32)
    weather[:, :, 0] = 4.0
    weather[:, :, 1] = -2.0
    weather[:, :, 2] = 4.47
    weather[:, :, 4] = 295.0
    weather[:, :, 5] = 45.0
    np.savez_compressed(
        gfs_dir / f"{cid}.npz",
        weather=weather,
        horizons_hours=np.array(horizons, dtype=np.float64),
        anchor_flat_index=np.arange(8, dtype=np.int64),
    )
    return {
        "id": cid,
        "event": event,
        "incident_group": event,
        "split": split,
        "path": str(npz_path),
        "input_times_naive": ts_in,
        "target_times_naive": ts_tgt,
    }


def test_decoupled_selling_gofer_2km_monotonicity_and_dormant_zero_grad() -> None:
    model = build_track1_model(
        "decoupled_selling",
        in_channels=25,
        base_channels=24,
        eikonal_iters=16,
        weather_horizon_dim=6,
        physics_feature_channels=tuple(range(11, 25)),
        covariate_dropout=0.25,
    )
    assert isinstance(model, DecoupledSellingHurdleNBNet)
    criterion = DecoupledSellingHurdleLoss()

    torch.manual_seed(7)
    x = torch.randn(2, 25, 32, 32)
    cur = torch.zeros(2, 1, 32, 32)
    cur[:, :, 14:18, 14:18] = 1.0
    cand = torch.ones(2, 1, 32, 32) - cur
    w_xy = torch.ones(2, 2, 32, 32) * 1.5
    s_xy = torch.ones(2, 2, 32, 32) * -0.4
    wh = torch.randn(2, 3, 6)

    out = model(x, cur, cand, wind_xy=w_xy, slope_xy=s_xy, weather_horizon=wh)
    expected_keys = {
        "arrival_time",
        "tsdf",
        "cond_logits",
        "cond_prob",
        "hurdle_logits",
        "p_active",
        "marginal_prob",
        "burned_prob",
        "g_tensor",
        "b_vec",
        "aux_reg",
    }
    assert expected_keys.issubset(out.keys())
    assert out["cond_prob"].shape == (2, 3, 32, 32)
    assert out["marginal_prob"].shape == (2, 3, 32, 32)
    assert torch.isfinite(out["cond_prob"]).all()
    assert torch.isfinite(out["marginal_prob"]).all()

    # Conditional probabilities must be non-decreasing across +1/+2/+3h
    assert torch.all(out["cond_prob"][:, 1] >= out["cond_prob"][:, 0] - 1e-5)
    assert torch.all(out["cond_prob"][:, 2] >= out["cond_prob"][:, 1] - 1e-5)

    # Zero-gradient isolation: pure dormant frames must send zero gradient into adv_enc / Eikonal head
    dormant_tgt = torch.zeros(2, 3, 32, 32)
    losses_dorm = criterion(out, dormant_tgt, cand, wind_xy=w_xy, slope_xy=s_xy)
    model.zero_grad(set_to_none=True)
    losses_dorm["total"].backward()

    adv_grads = [
        p.grad.abs().max().item() for p in model.adv_enc.parameters() if p.grad is not None
    ]
    assert adv_grads == [] or max(adv_grads) == 0.0
    if model.eikonal_param_head.weight.grad is not None:
        assert float(model.eikonal_param_head.weight.grad.abs().max()) == 0.0
    assert model.hurdle_net[1].weight.grad is not None
    assert float(model.hurdle_net[1].weight.grad.abs().max()) > 0.0


def test_decoupled_selling_pt_200m_controls_and_smoke_train(tmp_path: Path) -> None:
    torch.manual_seed(13)
    model = DecoupledSellingHurdleNBNet(
        DecoupledSellingHurdleSpec(
            in_channels=19,
            base_channels=24,
            dx_m=200.0,
            horizons=(1.0,),
            weather_horizon_dim=4,
            physics_feature_channels=tuple(range(11, 19)),
            covariate_dropout=0.0,
            control_mode="none",
        )
    )
    model.eval()
    x = torch.randn(3, 19, 24, 24)
    cur = torch.zeros(3, 1, 24, 24)
    cur[:, :, 10:14, 10:14] = 1.0
    cand = torch.ones(3, 1, 24, 24) - cur
    w_xy = torch.randn(3, 2, 24, 24) * 2.0
    s_xy = torch.randn(3, 2, 24, 24) * 0.5
    wh = torch.randn(3, 1, 4)
    dt_vec = torch.tensor([[0.5], [1.5], [4.0]], dtype=torch.float32)

    with torch.no_grad():
        out_none = model(
            x,
            cur,
            cand,
            wind_xy=w_xy,
            slope_xy=s_xy,
            weather_horizon=wh,
            horizons=dt_vec,
            control_mode_override="none",
        )
        out_const = model(
            x,
            cur,
            cand,
            wind_xy=w_xy,
            slope_xy=s_xy,
            weather_horizon=wh,
            horizons=dt_vec,
            control_mode_override="constant",
            neutral_constant_ctrl=True,
        )
        out_shuf = model(
            x,
            cur,
            cand,
            wind_xy=w_xy,
            slope_xy=s_xy,
            weather_horizon=wh,
            horizons=dt_vec,
            control_mode_override="shuffled",
            control_seed=99,
        )
    assert out_none["marginal_prob"].shape == (3, 1, 24, 24)
    assert not torch.allclose(out_none["marginal_prob"], out_const["marginal_prob"])
    assert not torch.allclose(out_none["marginal_prob"], out_shuf["marginal_prob"])

    data_root = tmp_path / "pt_ds"
    data_root.mkdir()
    cases = [
        _write_synthetic_pt_case(
            data_root,
            "TrA_1",
            "TrA",
            "train",
            ["2020-08-01T14:00:00", "2020-08-01T15:00:00"],
            ["2020-08-01T16:00:00", "2020-08-01T17:30:00"],
            [1.0, 2.5],
        ),
        _write_synthetic_pt_case(
            data_root,
            "VaB_1",
            "VaB",
            "val",
            ["2022-08-05T15:00:00", "2022-08-05T16:00:00"],
            ["2022-08-05T17:30:00"],
            [1.5],
        ),
    ]
    manifest = {
        "test_contents_opened": False,
        "events": [{"event": "TrA", "split": "train"}, {"event": "VaB", "split": "val"}],
        "cases": cases,
    }
    (data_root / "DATASET.json").write_text(json.dumps(manifest), encoding="utf-8")

    out_dir = tmp_path / "out_decoupled_selling"
    rc = pt_main(
        [
            "--data-root",
            str(data_root),
            "--terrain-dir",
            str(tmp_path / "no_terr"),
            "--out-dir",
            str(out_dir),
            "--arch",
            "decoupled_selling",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--crop-size",
            "32",
            "--base-channels",
            "12",
            "--run-inference-controls",
        ]
    )
    assert rc == 0
    rep = json.loads(
        (out_dir / "REPORT_pt_decoupled_selling_none.json").read_text(encoding="utf-8")
    )
    assert rep["test_evaluated"] is False
    assert rep["sealed_test_year"] == 2024
    assert np.isfinite(rep["best_val"]["incident_mean_growth_iou"])
    assert set(rep["inference_controls"].keys()) == {"none", "constant", "shuffled"}
