"""Integration tests for Track 2 Physics-Gated UTAE-AR, 23->43 expansion, and calibration."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset, SequentialSampler

from scripts.train_track2_wsts_utae_ar import (
    _resolve_year_dir,
    compute_fold_stats,
    evaluate_tiled128,
    expand_wsts_23_to_43,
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
