"""Integration tests for Track 2 Physics-Gated UTAE-AR, 23->43 expansion, and calibration."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("scipy")
from torch.utils.data import DataLoader, Dataset, SequentialSampler

from scripts.train_track2_wsts_utae_ar import (
    FirePoolSampler,
    WSTSHDF5Dataset,
    _resolve_amp,
    _resolve_year_dir,
    compute_fold_stats,
    compute_fold_stats_and_pos_weight,
    evaluate_ensemble_tiled128,
    evaluate_tiled128,
    expand_wsts_23_to_43,
    expand_wsts_23_to_43_torch,
    export_val_logits_npz,
    slice_wsts_feature_subset,
    stage_fold_to_fp16_mmap,
)
from wildfire_front.ml.d4_vector_aug import (
    WSTS_VECTOR_CHANNEL_PAIRS,
    _d4_vector_matrix_xy,
    transform_sincos_channels_d4,
)
from wildfire_front.ml.evaluation_mode import preserve_training_mode
from wildfire_front.ml.physics_attention import DirectionalAttentionBias
from wildfire_front.ml.physics_controls import sincos_pairs_to_xy_vector
from wildfire_front.ml.wsts_utae_ar_physics import (
    PhysicsGatedUTAEAR,
    WSTSUTAEARSpec,
    calibrate_temperature_and_area_threshold,
    spec_for_wsts_subset,
    wsts_bce_tsdf_loss,
    wsts_clean_focal_loss,
    wsts_focal_dice_tsdf_loss,
)


def test_wsts_23_to_43_expansion_and_forward_backward() -> None:
    raw = np.random.randn(5, 23, 64, 64).astype(np.float32)
    raw[:, 16] = 5.0  # valid MODIS landcover class 1..17
    raw[:, 22] = 0.0
    raw[:, 22, 20:26, 20:26] = 1.0
    raw[:, [7, 13, 19]] = 90.0
    means = np.zeros(23, dtype=np.float32)
    stds = np.ones(23, dtype=np.float32)

    expanded = expand_wsts_23_to_43(raw, means, stds)
    assert expanded.shape == (5, 43, 64, 64)
    assert float(expanded[:, 39, 22, 22].mean()) == 1.0
    assert np.allclose(expanded[:, 7], 1.0, atol=1e-5)
    assert np.allclose(expanded[:, 40], 0.0, atol=1e-5)

    for backbone in ("resnet18", "convnext_tiny", "resnet34"):
        model = PhysicsGatedUTAEAR(
            WSTSUTAEARSpec(backbone_name=backbone, pretrained=False, control_mode="none")
        )
        assert model.physics_stage == (1 if backbone.startswith("resnet") else 0)
        assert len(model.stage_indices) == (5 if backbone.startswith("resnet") else 4)
        assert (model.dec4 is not None) == backbone.startswith("resnet")
        xb = torch.from_numpy(expanded).unsqueeze(0)
        yb = torch.zeros(1, 1, 64, 64)
        yb[:, :, 20:28, 20:28] = 1.0

        model.train()
        out = model(xb, return_aux=True)
        assert isinstance(out, dict)
        loss = wsts_focal_dice_tsdf_loss(
            out["logits"], yb, positive_class_weight=25.0, tsdf_pred=out["tsdf"]
        )
        loss.backward()
        assert torch.isfinite(loss)

        @preserve_training_mode
        def _eval_fn(m: torch.nn.Module, inp: torch.Tensor) -> torch.Tensor:
            assert m.training is False
            res = m(inp)
            assert isinstance(res, torch.Tensor)
            return res

        logits_eval = _eval_fn(model, xb)
        assert logits_eval.shape == (1, 1, 64, 64)
        assert model.training is True


def test_area_calibrated_temperature_and_threshold() -> None:
    rng = np.random.default_rng(7)
    targets = np.zeros((1000,), dtype=np.float32)
    targets[:120] = 1.0
    logits = np.where(targets > 0.5, 2.0 + rng.normal(0.0, 0.5, 1000), -2.5 + rng.normal(0.0, 0.5, 1000))
    cal = calibrate_temperature_and_area_threshold(logits, targets, area_ratio_bounds=(0.85, 1.15))
    assert 0.85 <= cal["area_ratio"] <= 1.15
    assert cal["val_f1"] > 0.80


def test_resolve_year_dir_empty_stats_error_and_frozen_test_eval(tmp_path: Path) -> None:
    y2018 = tmp_path / "hdf5" / "2018"
    y2018.mkdir(parents=True)
    with h5py.File(y2018 / "fire_001.hdf5", "w") as f:
        f.create_dataset("data", data=np.zeros((6, 23, 32, 32), dtype=np.float32))
    assert _resolve_year_dir(tmp_path, 2018) == y2018

    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    with pytest.raises(FileNotFoundError):
        compute_fold_stats(empty_root, [2018])

    class _DummyDS(Dataset[tuple[torch.Tensor, torch.Tensor]]):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            x = torch.zeros(5, 43, 64, 64)
            y = torch.zeros(64, 64)
            y[16:32, 16:32] = 1.0
            x[:, 39, 16:32, 16:32] = 1.0
            return x, y

    class _FixedLogitNet(torch.nn.Module):
        def forward(self, z: torch.Tensor, **kwargs: object) -> torch.Tensor:
            return z[:, -1, 39:40] * 4.0 - 2.0

    ds = _DummyDS()
    loader = DataLoader(ds, batch_size=1, sampler=SequentialSampler(ds))
    rep = evaluate_tiled128(
        _FixedLogitNet(),
        loader,
        torch.device("cpu"),
        expected_year=None,
        fit_calibration=False,
        fixed_temperature=1.75,
        fixed_threshold=0.42,
    )
    cal = rep["area_calibrated"]
    assert cal["calibration_fitted_on"] == "val_frozen"
    assert cal["temperature"] == 1.75
    assert cal["threshold"] == 0.42
    assert json.dumps(rep)  # JSON serializable


def test_batched_tiled_eval_export_odd_shape_and_cache_dir(tmp_path: Path) -> None:
    y2018 = tmp_path / "ro_input" / "2018"
    y2018.mkdir(parents=True)
    with h5py.File(y2018 / "fire_002.hdf5", "w") as f:
        arr = np.zeros((6, 23, 73, 91), dtype=np.float32)
        arr[:, -1, 10:20, 15:25] = 1.0
        f.create_dataset("data", data=arr)
    with h5py.File(y2018 / "fire_003.hdf5", "w") as f:
        arr2 = np.zeros((7, 23, 48, 52), dtype=np.float32)
        arr2[:, -1, 5:15, 5:15] = 1.0
        f.create_dataset("data", data=arr2)

    cache_root = tmp_path / "writable_cache"
    means, stds, pos_w = compute_fold_stats_and_pos_weight(
        tmp_path / "ro_input", [2018], cache_dir=cache_root
    )
    assert (cache_root / ".wsts_fold_stats_v2_2018.json").is_file()
    assert not (tmp_path / "ro_input" / ".wsts_fold_stats_v2_2018.json").exists()
    assert means.shape == (23,) and stds.shape == (23,) and pos_w >= 1.0

    ds_h5 = WSTSHDF5Dataset(
        tmp_path / "ro_input",
        [2018],
        means=means,
        stds=stds,
        is_train=True,
        cache_dir=cache_root,
        max_cache_bytes=1_000_000,
        seed=1,
    )
    assert (cache_root / ".wsts_index_2018.json").is_file()
    assert len(ds_h5) == 3

    sampler = FirePoolSampler(ds_h5.index_map, pool_fires=1, seed=7)
    ep1 = list(sampler)
    ep2 = list(sampler)
    assert sorted(ep1) == list(range(len(ds_h5)))
    assert sorted(ep2) == list(range(len(ds_h5)))

    for idx_s in ep1:
        _ = ds_h5[idx_s]
    assert len(ds_h5._fire_cache) == 1  # tiny budget forces LRU eviction between fires
    ds_reloaded = pickle.loads(pickle.dumps(ds_h5))
    assert len(ds_reloaded) == 3
    _ = ds_reloaded[0]
    ds_h5.close()
    assert len(ds_h5._fire_cache) == 0 and ds_h5._cache_bytes == 0
    ds_reloaded.close()

    class _OddDS(Dataset[tuple[torch.Tensor, torch.Tensor]]):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            x = torch.zeros(5, 43, 73, 91)
            y = torch.zeros(73, 91)
            x[:, 39, 10:25, 15:30] = 1.0
            y[10:26, 15:31] = 1.0
            return x, y

    model = PhysicsGatedUTAEAR(
        WSTSUTAEARSpec(backbone_name="resnet18", pretrained=False, control_mode="none")
    )
    loader = DataLoader(_OddDS(), batch_size=1, sampler=SequentialSampler(_OddDS()))
    rep = evaluate_tiled128(
        model,
        loader,
        torch.device("cpu"),
        expected_year=None,
        tile_size=64,
        tta_views=1,
        tile_batch_size=2,
    )
    assert np.isfinite(float(rep["micro_average_precision"]))
    out_npz2 = tmp_path / "combined_export.npz"
    rep2 = evaluate_tiled128(
        model,
        loader,
        torch.device("cpu"),
        expected_year=None,
        tile_size=64,
        tta_views=2,
        tile_batch_size=2,
        export_npz_path=out_npz2,
    )
    assert np.isfinite(float(rep2["micro_average_precision"]))
    with np.load(out_npz2, allow_pickle=False) as loaded2:
        assert loaded2["features"].shape == (2, 12, 64, 64)
        assert loaded2["logits"].shape == (2, 64, 64)
        assert loaded2["targets"].shape == (2, 64, 64)
        assert np.all(np.isfinite(loaded2["logits"]))

    out_npz = tmp_path / "odd_export.npz"
    export_val_logits_npz(
        model,
        loader,
        torch.device("cpu"),
        expected_year=None,
        out_npz=out_npz,
        export_size=64,
        tile_size=64,
        tta_views=2,
        tile_batch_size=2,
    )
    with np.load(out_npz, allow_pickle=False) as loaded:
        assert loaded["features"].shape == (2, 12, 64, 64)
        assert loaded["logits"].shape == (2, 64, 64)
        assert loaded["targets"].shape == (2, 64, 64)
        assert np.all(np.isfinite(loaded["logits"]))


def test_encoder_level_meteorological_control_ablation() -> None:
    torch.manual_seed(3)
    m_none = PhysicsGatedUTAEAR(
        WSTSUTAEARSpec(
            backbone_name="resnet18",
            pretrained=False,
            use_physics_attention=False,
            control_mode="none",
        )
    )
    m_const = PhysicsGatedUTAEAR(
        WSTSUTAEARSpec(
            backbone_name="resnet18",
            pretrained=False,
            use_physics_attention=False,
            control_mode="constant",
        )
    )
    m_const.load_state_dict(m_none.state_dict())
    m_none.eval()
    m_const.eval()

    x = torch.randn(2, 5, 43, 64, 64)
    x[0, :, 7] = 1.0
    x[0, :, 40] = 0.0
    x[1, :, 7] = -1.0
    x[1, :, 40] = 0.5
    with torch.no_grad():
        y_none = m_none(x)
        y_const = m_const(x)
    assert isinstance(y_none, torch.Tensor) and isinstance(y_const, torch.Tensor)
    assert not torch.allclose(y_none, y_const, atol=1e-5)


def test_torch_expansion_parity_fp16_mmap_and_ensemble(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    raw = rng.normal(2.0, 4.0, size=(5, 23, 32, 32)).astype(np.float32)
    raw[0, 3, :5, :5] = np.nan
    raw[:, 16] = rng.integers(0, 20, size=(5, 32, 32)).astype(np.float32)
    raw[2, 16, :4, :4] = np.nan
    raw[:, [7, 13, 19]] = rng.uniform(0.0, 360.0, size=(5, 3, 32, 32)).astype(np.float32)
    raw[:, 22] = rng.choice([0.0, 1230.0], size=(5, 32, 32), p=[0.9, 0.1]).astype(np.float32)
    means = rng.normal(0.0, 1.0, size=(23,)).astype(np.float32)
    stds = rng.uniform(0.5, 2.5, size=(23,)).astype(np.float32)

    cpu_exp = expand_wsts_23_to_43(raw, means, stds)
    torch_exp = expand_wsts_23_to_43_torch(
        torch.from_numpy(raw).unsqueeze(0),
        torch.from_numpy(means),
        torch.from_numpy(stds),
    )[0].numpy()
    assert cpu_exp.shape == torch_exp.shape == (5, 43, 32, 32)
    assert np.allclose(cpu_exp, torch_exp, atol=1e-5, rtol=1e-5)
    assert np.all(cpu_exp[:, 38][raw[:, 22] <= 0.0] == 0.0)

    y2020 = tmp_path / "h5" / "2020"
    y2020.mkdir(parents=True)
    with h5py.File(y2020 / "ev_01.hdf5", "w") as f:
        arr = rng.normal(0.0, 1.0, size=(7, 23, 140, 150)).astype(np.float32)
        arr[:, 16] = 4.0
        arr[:, [7, 13, 19]] = 45.0
        arr[:, -1] = 0.0
        arr[:, -1, 40:60, 50:70] = 100.0
        f.create_dataset("data", data=arr)

    mmap_dir = stage_fold_to_fp16_mmap(tmp_path / "h5", [2020], tmp_path / "mmap", max_workers=2)
    assert (mmap_dir / "2020" / ".DONE").is_file()
    assert (mmap_dir / "2020" / "ev_01.npy").is_file()

    ds_mm_train = WSTSHDF5Dataset(
        tmp_path / "h5",
        [2020],
        means=means,
        stds=stds,
        is_train=True,
        crop_size=128,
        mmap_dir=mmap_dir,
        return_raw_23=True,
        cache_dir=tmp_path / "cache",
        seed=5,
    )
    xt_raw, yt_crop, ts_raw = ds_mm_train[0]
    assert xt_raw.dtype == torch.float16 and xt_raw.shape == (5, 23, 128, 128)
    assert yt_crop.shape == (128, 128) and ts_raw.shape == (1, 128, 128)
    ds_mm_train.close()

    ds_mm = WSTSHDF5Dataset(
        tmp_path / "h5",
        [2020],
        means=means,
        stds=stds,
        is_train=False,
        mmap_dir=mmap_dir,
        return_raw_23=True,
        cache_dir=tmp_path / "cache",
    )
    x0, y0 = ds_mm[0]
    assert x0.dtype == torch.float16 and x0.shape == (5, 23, 140, 150) and y0.shape == (140, 150)

    loader = DataLoader(ds_mm, batch_size=1, sampler=SequentialSampler(ds_mm))
    m1 = PhysicsGatedUTAEAR(WSTSUTAEARSpec(backbone_name="resnet18", pretrained=False))
    m2 = PhysicsGatedUTAEAR(WSTSUTAEARSpec(backbone_name="resnet18", pretrained=False))
    from scripts.train_track2_wsts_utae_ar import _iter_tiled_scene_logits

    tile_preds = _iter_tiled_scene_logits(
        m1.eval(),
        x0.unsqueeze(0),
        torch.device("cpu"),
        tile_size=128,
        tta_views=1,
        tile_batch_size=2,
        means_t=torch.from_numpy(means),
        stds_t=torch.from_numpy(stds),
    )
    assert [(top, left, vh, vw) for top, left, vh, vw, _ in tile_preds] == [
        (0, 0, 128, 128),
        (0, 128, 128, 22),
        (128, 0, 12, 128),
        (128, 128, 12, 22),
    ]
    assert all(np.all(np.isfinite(lg)) for _, _, _, _, lg in tile_preds)

    out_npz = tmp_path / "raw23_export.npz"
    rep = evaluate_tiled128(
        m1,
        loader,
        torch.device("cpu"),
        expected_year=2020,
        tile_size=128,
        tta_views=1,
        tile_batch_size=4,
        export_npz_path=out_npz,
        means=means,
        stds=stds,
    )
    assert np.isfinite(float(rep["micro_average_precision"]))
    ens_rep = evaluate_ensemble_tiled128(
        [(m1, 1.0), (m2, 1.2)],
        loader,
        torch.device("cpu"),
        expected_year=2020,
        tile_size=128,
        tta_views=1,
        tile_batch_size=4,
        means=means,
        stds=stds,
    )
    assert np.isfinite(float(ens_rep["micro_average_precision"]))
    assert ens_rep["ensemble_blend_mode"] in {"prob_mean", "logit_mean"}
    assert np.isfinite(float(ens_rep["prob_mean_ap"])) and np.isfinite(float(ens_rep["logit_mean_ap"]))
    ds_mm.close()


def test_ch22_positive_only_stats_bce_tsdf_loss_and_clamp(tmp_path: Path) -> None:
    y2018 = tmp_path / "sparse_af" / "2018"
    y2018.mkdir(parents=True)
    raw = np.zeros((4, 23, 32, 32), dtype=np.float32)
    raw[:, 0] = 50.0  # normal outlier trigger check via clamp
    raw[:, 16] = 3.0
    raw[:, 22] = 0.0
    # 99% background zero, 1% active hours around 15.0 (std ~1.0)
    raw[:, 22, :3, :3] = np.array([[14.0, 15.0, 16.0]] * 3, dtype=np.float32)
    with h5py.File(y2018 / "fire_sparse.hdf5", "w") as f:
        f.create_dataset("data", data=raw)

    means, stds, _ = compute_fold_stats_and_pos_weight(
        tmp_path / "sparse_af", [2018], cache_dir=tmp_path / "cache"
    )
    assert 14.5 <= float(means[22]) <= 15.5
    assert 0.5 <= float(stds[22]) <= 1.5

    raw_spike = raw.copy()
    raw_spike[:, 0, 10, 10] = 1e6  # outlier on continuous channel -> clamped to [-10, 10]
    exp_cpu = expand_wsts_23_to_43(raw_spike, means, stds)
    exp_gpu = expand_wsts_23_to_43_torch(
        torch.from_numpy(raw_spike).unsqueeze(0),
        torch.from_numpy(means),
        torch.from_numpy(stds),
    )[0].numpy()
    assert np.allclose(exp_cpu, exp_gpu, atol=1e-5, rtol=1e-5)
    assert float(np.max(np.abs(exp_cpu[:, :16]))) <= 10.0 + 1e-6
    assert np.all(exp_cpu[:, 38][raw_spike[:, 22] <= 0.0] == 0.0)
    assert float(np.max(np.abs(exp_cpu[:, 38]))) <= 10.0 + 1e-6

    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    tsdf_p = torch.randn(2, 1, 16, 16, requires_grad=True)
    tgt = (torch.rand(2, 1, 16, 16) > 0.9).float()
    tsdf_t = torch.zeros(2, 1, 16, 16)
    loss = wsts_bce_tsdf_loss(logits, tgt, pos_weight=10.0, tsdf_pred=tsdf_p, tsdf_target=tsdf_t)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert tsdf_p.grad is not None and torch.isfinite(tsdf_p.grad).all()


def test_advect_fire_d4_equivariance_and_dir_bias_grad() -> None:
    fire = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
    fire[0, 0, 11:17, 10:15] = 1.0
    fire[0, 0, 13:16, 15:19] = 1.0

    # Build WSTS [1, 1, 43, 32, 32] frame carrying directional (sin, cos) pairs
    obs = torch.zeros(1, 1, 43, 32, 32, dtype=torch.float32)
    obs[:, 0, 39:40] = fire
    theta = torch.full((32, 32), 0.7)
    obs[0, 0, 7] = torch.sin(theta)
    obs[0, 0, 40] = torch.cos(theta)
    obs[0, 0, 13] = torch.sin(theta * 0.5)
    obs[0, 0, 41] = torch.cos(theta * 0.5)
    obs[0, 0, 35] = torch.sin(theta)
    obs[0, 0, 42] = torch.cos(theta)

    w0 = -sincos_pairs_to_xy_vector(obs[:, 0], 7, 40) * 2.2
    adv1_0, adv2_0 = PhysicsGatedUTAEAR._advect_fire(fire, w0)
    for op_idx in range(8):
        obs_t = transform_sincos_channels_d4(obs, WSTS_VECTOR_CHANNEL_PAIRS, op_idx)
        fire_t = obs_t[:, 0, 39:40]
        w_t = -sincos_pairs_to_xy_vector(obs_t[:, 0], 7, 40) * 2.2
        r_mat = _d4_vector_matrix_xy(op_idx, dtype=w0.dtype, device=w0.device)
        w_rot = torch.einsum("cd,bdhw->bchw", r_mat, transform_sincos_channels_d4(w0, (), op_idx))
        assert torch.allclose(w_t, w_rot, atol=1e-5)
        adv1_t, adv2_t = PhysicsGatedUTAEAR._advect_fire(fire_t, w_t)
        assert torch.allclose(adv1_t, transform_sincos_channels_d4(adv1_0, (), op_idx), atol=1e-5)
        assert torch.allclose(adv2_t, transform_sincos_channels_d4(adv2_0, (), op_idx), atol=1e-5)

    attn = DirectionalAttentionBias(channels=16, radius=2, num_heads=4)
    assert torch.allclose(attn.dir_scale.detach(), torch.full((1, 4, 1, 1), 0.5))
    x_feat = torch.randn(2, 16, 8, 8, requires_grad=True)
    d_vec = torch.randn(2, 2, 8, 8)
    out = attn(x_feat, d_vec)
    assert torch.allclose(out, x_feat, atol=1e-6)  # exact identity at step 0 via zero-init out_proj
    (out * torch.randn_like(out)).sum().backward()
    assert attn.out_proj.weight.grad is not None and float(attn.out_proj.weight.grad.abs().sum()) > 0.0


def test_resolve_amp_convnext_fp32_on_turing_and_bf16_on_ampere(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda_dev = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert _resolve_amp(cuda_dev, "convnext_tiny") == (False, torch.float32, False)
    assert _resolve_amp(cuda_dev, "eva02_tiny_patch14_224") == (False, torch.float32, False)
    assert _resolve_amp(cuda_dev, "resnet18") == (True, torch.float16, True)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 9))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert _resolve_amp(cuda_dev, "convnext_tiny") == (True, torch.bfloat16, False)
    assert _resolve_amp(cuda_dev, "resnet18") == (True, torch.bfloat16, False)
    assert _resolve_amp(torch.device("cpu"), "convnext_tiny") == (False, torch.float32, False)


def test_nan_padding_zero_43ch_and_reliability_gate_const_channel(tmp_path: Path) -> None:
    means = np.full(23, 5.0, dtype=np.float32)
    stds = np.full(23, 2.0, dtype=np.float32)
    raw = np.full((5, 23, 20, 24), 7.0, dtype=np.float32)
    raw[:, 16] = 3.0
    raw[:, [7, 13, 19]] = 45.0
    raw[:, 22] = 0.0
    raw[:, 22, 5:10, 5:10] = 1200.0
    # Simulate padded region using NaNs (as done for small raw-23 scenes)
    raw[:, :, 16:, :] = np.nan
    raw[:, :, :, 20:] = np.nan

    exp_cpu = expand_wsts_23_to_43(raw, means, stds)
    exp_gpu = expand_wsts_23_to_43_torch(
        torch.from_numpy(raw).unsqueeze(0),
        torch.from_numpy(means),
        torch.from_numpy(stds),
    )[0].numpy()
    assert np.allclose(exp_cpu, exp_gpu, atol=1e-5)
    assert np.all(exp_cpu[:, :, 16:, :] == 0.0)
    assert np.all(exp_cpu[:, :, :, 20:] == 0.0)
    # Valid region must retain one-hot landcover class index (class 3 -> 0-based index 2 -> ch 18)
    assert np.all(exp_cpu[:, 18, :16, :20] == 1.0)


def test_feature_subsets_clean_focal_rollout2_and_cross_subset_ensemble(tmp_path: Path) -> None:
    xb_full = torch.zeros(2, 5, 43, 64, 64)
    xb_full[:, :, 39, 16:28, 16:28] = 1.0  # constant/sparse binary active fire + constant zero bg channels
    xb_full[:, :, 0:5] = 0.25
    xb_full[:, :, 13] = 0.5
    xb_full[:, :, 41] = 0.5
    yb1 = torch.zeros(2, 1, 64, 64)
    yb1[:, :, 16:30, 16:30] = 1.0
    yb2 = torch.zeros(2, 1, 64, 64)
    yb2[:, :, 15:32, 15:32] = 1.0

    for subset, exp_ch in (("all", 43), ("veg", 7), ("veg_topo", 12)):
        xb_sub = slice_wsts_feature_subset(xb_full, subset)
        assert xb_sub.shape == (2, 5, exp_ch, 64, 64)
        for bb in ("resnet18", "convnext_tiny"):
            m = PhysicsGatedUTAEAR(
                spec_for_wsts_subset(subset, backbone_name=bb, pretrained=False, rollout_steps=2)
            )
            if m.reliability_gate is not None:
                gated = m.reliability_gate(xb_sub)
                assert torch.allclose(gated, xb_sub, atol=1e-6)
            m.train()
            out = m(xb_sub, rollout_steps=2, return_aux=True)
            assert isinstance(out, dict)
            assert out["logits"].shape == (2, 1, 64, 64)
            assert out["rollout_logits"].shape == (2, 2, 1, 64, 64)
            with torch.no_grad():
                logits_only = m(xb_sub)
                assert isinstance(logits_only, torch.Tensor) and logits_only.shape == (2, 1, 64, 64)
            l1 = wsts_clean_focal_loss(out["logits"], yb1, alpha=0.75, gamma=2.0, tsdf_pred=out["tsdf"])
            l2 = wsts_clean_focal_loss(out["rollout_logits"][:, 1], yb2, alpha=0.75, gamma=2.0)
            loss = l1 + 0.35 * l2
            loss.backward()
            assert torch.isfinite(loss)
            for p in m.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()

    class _OddRaw23DS(Dataset[tuple[torch.Tensor, torch.Tensor]]):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            rng = np.random.default_rng(idx + 3)
            raw = rng.normal(0.0, 1.0, size=(5, 23, 73, 91)).astype(np.float16)
            raw[:, 16] = np.float16(3.0)
            raw[:, [7, 13, 19]] = np.float16(30.0)
            raw[:, -1] = np.float16(0.0)
            raw[:, -1, 10:25, 15:30] = np.float16(100.0)
            y = np.zeros((73, 91), dtype=np.float32)
            y[10:26, 15:31] = 1.0
            return torch.from_numpy(raw), torch.from_numpy(y)

    means = np.zeros(23, dtype=np.float32)
    stds = np.ones(23, dtype=np.float32)
    m_all = PhysicsGatedUTAEAR(spec_for_wsts_subset("all", backbone_name="resnet18", pretrained=False))
    m_veg = PhysicsGatedUTAEAR(spec_for_wsts_subset("veg", backbone_name="resnet18", pretrained=False))
    loader = DataLoader(_OddRaw23DS(), batch_size=1, sampler=SequentialSampler(_OddRaw23DS()))
    ens_rep = evaluate_ensemble_tiled128(
        [(m_all, 1.0), (m_veg, 1.1)],
        loader,
        torch.device("cpu"),
        expected_year=None,
        tile_size=64,
        tta_views=2,
        tile_batch_size=2,
        means=means,
        stds=stds,
    )
    assert np.isfinite(float(ens_rep["micro_average_precision"]))
    assert np.isfinite(float(ens_rep["prob_mean_ap"])) and np.isfinite(float(ens_rep["logit_mean_ap"]))


def test_gn_res18_sparse_calibration_and_rollout_bn_guard() -> None:
    torch.manual_seed(11)
    xb = torch.zeros(2, 5, 43, 64, 64)
    xb[:, :, 39, 12:24, 12:24] = 1.0
    yb = torch.zeros(2, 1, 64, 64)
    yb[:, :, 12:26, 12:26] = 1.0

    # (a) wsts_gn_res18 uses GroupNorm (zero BatchNorm2d), pretrained_loaded=False, and ensembles across families
    gn_model = PhysicsGatedUTAEAR(
        spec_for_wsts_subset("all", backbone_name="wsts_gn_res18", pretrained=True, rollout_steps=1)
    )
    assert gn_model.pretrained_loaded is False
    assert len(gn_model.stage_indices) == 4
    assert gn_model.dec4 is None
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in gn_model.modules())

    gn_model.train()
    out_gn = gn_model(xb, return_aux=True)
    assert isinstance(out_gn, dict)
    loss_gn = wsts_bce_tsdf_loss(
        out_gn["logits"], yb, pos_weight=10.0, tsdf_pred=out_gn["tsdf"], tsdf_weight=0.02
    )
    loss_gn.backward()
    assert torch.isfinite(loss_gn)

    class _Simple43DS(Dataset[tuple[torch.Tensor, torch.Tensor]]):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            return xb[idx], yb[idx, 0]

    loader = DataLoader(_Simple43DS(), batch_size=1, sampler=SequentialSampler(_Simple43DS()))
    rep_gn = evaluate_tiled128(gn_model, loader, torch.device("cpu"), expected_year=None, tile_size=64)
    assert np.isfinite(float(rep_gn["micro_average_precision"]))
    assert 0.25 <= float(rep_gn["area_calibrated"]["temperature"]) <= 10.0

    res18 = PhysicsGatedUTAEAR(spec_for_wsts_subset("all", backbone_name="resnet18", pretrained=False))
    convnext = PhysicsGatedUTAEAR(spec_for_wsts_subset("all", backbone_name="convnext_tiny", pretrained=False))
    ens_rep = evaluate_ensemble_tiled128(
        [(gn_model, 1.0), (res18, 1.0), (convnext, 1.0)],
        loader,
        torch.device("cpu"),
        expected_year=None,
        tile_size=64,
        tta_views=1,
    )
    assert np.isfinite(float(ens_rep["micro_average_precision"]))

    # (b) Sparse 0.3% prevalence calibration hits [0.85, 1.15] area_ratio and T* >= 0.25
    rng = np.random.default_rng(23)
    targets = np.zeros(100_000, dtype=np.float32)
    targets[:300] = 1.0
    logits = np.where(
        targets > 0.5,
        -1.2 + rng.normal(0.0, 0.4, size=targets.size),
        -5.8 + rng.normal(0.0, 0.4, size=targets.size),
    )
    cal = calibrate_temperature_and_area_threshold(logits, targets, area_ratio_bounds=(0.85, 1.15))
    assert cal["temperature"] >= 0.25 - 1e-6
    assert 0.85 <= cal["area_ratio"] <= 1.15
    assert cal["val_f1"] > 0.80

    # (c) rollout_steps=2 freezes BatchNorm running stats on step >= 2 and restores .training
    r2_model = PhysicsGatedUTAEAR(
        spec_for_wsts_subset("veg", backbone_name="resnet18", pretrained=False, rollout_steps=2)
    )
    r2_model.train()
    bns = [m for m in r2_model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert len(bns) > 0
    xb_veg = slice_wsts_feature_subset(xb, "veg")
    _ = r2_model(xb_veg, rollout_steps=2, return_aux=True)
    assert all(int(bn.num_batches_tracked.item()) == 1 for bn in bns)
    assert all(bn.training is True for bn in bns)


def test_ensemble_frozen_calibration_aggregator_and_recipe_contract(tmp_path: Path) -> None:
    import hashlib

    from scripts.eval_track2_12fold_ensemble import aggregate_12fold_campaign
    from wildfire_front.ml.wsts_12fold_protocol import official_fold_row
    from wildfire_front.ml.wsts_recipe_contract import SCHEMA as RECIPE_SCHEMA
    from wildfire_front.ml.wsts_recipe_contract import recipe_errors

    class _EnsDummyDS(Dataset[tuple[torch.Tensor, torch.Tensor]]):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            x = torch.zeros(5, 43, 64, 64)
            y = torch.zeros(64, 64)
            y[16:32, 16:32] = 1.0
            x[:, 39, 16:32, 16:32] = 1.0
            return x, y

    class _FixedModelA(torch.nn.Module):
        def forward(self, z: torch.Tensor, **kwargs: object) -> torch.Tensor:
            return z[:, -1, 39:40] * 3.0 - 1.5

    class _FixedModelB(torch.nn.Module):
        def forward(self, z: torch.Tensor, **kwargs: object) -> torch.Tensor:
            return z[:, -1, 39:40] * 2.5 - 1.0

    loader = DataLoader(_EnsDummyDS(), batch_size=1, sampler=SequentialSampler(_EnsDummyDS()))
    models = [(_FixedModelA(), 1.0), (_FixedModelB(), 1.2)]

    with pytest.raises(ValueError, match="fixed_blend_mode is required"):
        evaluate_ensemble_tiled128(
            models, loader, torch.device("cpu"), expected_year=None, tile_size=64, tta_views=1, fit_calibration=False
        )

    rep_frozen = evaluate_ensemble_tiled128(
        models,
        loader,
        torch.device("cpu"),
        expected_year=None,
        tile_size=64,
        tta_views=1,
        fit_calibration=False,
        fixed_blend_mode="logit_mean",
        fixed_temperature=1.25,
        fixed_threshold=0.6,
    )
    cal = rep_frozen["area_calibrated"]
    assert cal["calibration_fitted_on"] == "val_frozen"
    assert cal["temperature"] == 1.25
    assert cal["threshold"] == 0.6
    assert rep_frozen["ensemble_blend_mode"] == "logit_mean"
    assert cal["val_f1"] > 0.90

    # Campaign aggregator across synthetic 12 folds
    camp_root = tmp_path / "campaign_12fold"
    for k in range(12):
        row = official_fold_row(k)
        ens_dir = camp_root / f"fold_{k:02d}" / "ensemble"
        ens_dir.mkdir(parents=True)
        (ens_dir / f"FOLD_{k:02d}_ENSEMBLE_TEST_REPORT.json").write_text(
            json.dumps(
                {
                    "schema": "wfd_track2_12fold_ensemble_test_v1",
                    "fold_id": k,
                    "test_year": row["test_year"],
                    "test_evaluated": True,
                    "tiled128_test_ap": 0.49 + 0.001 * k,
                    "test_event_metrics": {
                        "area_calibrated": {"val_f1": 0.53, "val_iou": 0.36, "area_ratio": 1.0}
                    },
                }
            ),
            encoding="utf-8",
        )
        bb_dir = camp_root / f"fold_{k:02d}" / "convnext_tiny"
        bb_dir.mkdir(parents=True)
        (bb_dir / f"REPORT_fold{k}_convnext_tiny_none.json").write_text(
            json.dumps({"backbone": "convnext_tiny", "fold_id": k, "control_mode": "none"}),
            encoding="utf-8",
        )
        (bb_dir / f"FOLD_{k:02d}_TEST_REPORT.json").write_text(
            json.dumps(
                {
                    "schema": "wfd_track2_12fold_single_test_v1",
                    "fold_id": k,
                    "test_year": row["test_year"],
                    "test_evaluated": True,
                    "tiled128_test_ap": 0.48 + 0.001 * k,
                    "test_event_metrics": {
                        "area_calibrated": {"val_f1": 0.52, "val_iou": 0.35, "area_ratio": 0.99}
                    },
                }
            ),
            encoding="utf-8",
        )

    summary = aggregate_12fold_campaign(camp_root)
    assert summary["ensemble"]["num_completed"] == 12
    assert summary["ensemble"]["beats_sota_0478"] is True
    assert summary["ensemble"]["beats_industry_0475"] is True
    assert set(summary["ensemble"]["per_test_year_mean_ap"]) == {"2018", "2019", "2020", "2021"}
    assert summary["single_models"]["convnext_tiny"]["num_completed"] == 12

    runner_sha = hashlib.sha256(Path("scripts/train_track2_wsts_utae_ar.py").read_bytes()).hexdigest()
    recipe = {
        "schema": RECIPE_SCHEMA,
        "status": "frozen_before_new_campaign_test",
        "dataset": "WildfireSpreadTS_2018_2021",
        "metric": "pooled_valid_pixel_ap_tiled128",
        "checkpoint_selection": "best_validation_ap",
        "test_used_for_selection": False,
        "historical_test_exposure_disclosed": True,
        "historical_test_exposure": "Pre-freeze exploratory diagnostics prior to Dec 2026.",
        "training_protocol": {
            "architecture": "PhysicsGatedUTAEAR(convnext_tiny + resnet18, logit_mean)",
            "features": "all_43ch_sincos_modis17",
            "initialization": "timm_imagenet_pretrained",
            "optimizer": "AdamW(lr_convnext=2e-4, lr_res18=3e-4, wd=2e-2/1e-2, ema=0.996)",
            "budget": "24 epochs, batch_size=16, eval_start=12, eval_every=4, tta=4",
            "seed_policy": "seed=42_deterministic_per_fold",
            "normalization": "per_fold_train_years_only",
        },
        "fold_runners": [
            {
                "fold_id": k,
                "train_years": official_fold_row(k)["train_years"],
                "val_year": official_fold_row(k)["val_year"],
                "test_year": official_fold_row(k)["test_year"],
                "runner_sha256": runner_sha,
            }
            for k in range(12)
        ],
    }
    for k in range(12):
        assert recipe_errors(recipe, fold_id=k, runner_sha256=runner_sha) == []
