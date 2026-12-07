"""Integration tests for Track 2 Physics-Gated UTAE-AR, 23->43 expansion, and calibration."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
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
    stage_fold_to_fp16_mmap,
)
from wildfire_front.ml.evaluation_mode import preserve_training_mode
from wildfire_front.ml.wsts_utae_ar_physics import (
    PhysicsGatedUTAEAR,
    WSTSUTAEARSpec,
    calibrate_temperature_and_area_threshold,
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

    for backbone in ("resnet18", "convnext_tiny"):
        model = PhysicsGatedUTAEAR(
            WSTSUTAEARSpec(backbone_name=backbone, pretrained=False, control_mode="none")
        )
        assert model.physics_stage == (1 if backbone == "resnet18" else 0)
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
    assert (cache_root / ".wsts_fold_stats_2018.json").is_file()
    assert not (tmp_path / "ro_input" / ".wsts_fold_stats_2018.json").exists()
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
    ds_mm.close()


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
