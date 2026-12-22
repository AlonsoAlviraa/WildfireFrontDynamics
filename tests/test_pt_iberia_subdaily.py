"""Tests for PT-FireSprd v2.0 irregular sub-daily Iberian guards, Skadi terrain, and trainer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("scipy")

from scripts.train_track1_pt_iberia import (
    PT_SEALED_TEST_YEAR,
    PTIrregularDataset,
    SkadiTerrainSampler,
    assert_pt_split_sealed,
)
from scripts.train_track1_pt_iberia import main as pt_main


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


def test_pt_sealed_2024_and_test_opened_guards(tmp_path: Path) -> None:
    ds_dir = tmp_path / "pt_bad"
    ds_dir.mkdir()
    bad_payload = {
        "test_contents_opened": True,
        "events": [],
        "cases": [],
    }
    (ds_dir / "DATASET.json").write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(RuntimeError):
        assert_pt_split_sealed(ds_dir)

    sealed_payload = {
        "test_contents_opened": False,
        "events": [{"event": f"Ev_{PT_SEALED_TEST_YEAR}", "split": "train"}],
        "cases": [],
    }
    (ds_dir / "DATASET.json").write_text(json.dumps(sealed_payload), encoding="utf-8")
    with pytest.raises(RuntimeError):
        assert_pt_split_sealed(ds_dir)

    leak_payload = {
        "test_contents_opened": False,
        "events": [],
        "cases": [
            {
                "id": "c1",
                "event": "FireA",
                "split": "train",
                "input_times_naive": ["2022-08-01T14:00:00"],
            },
            {
                "id": "c2",
                "event": "FireA",
                "split": "val",
                "input_times_naive": ["2022-08-01T16:00:00"],
            },
        ],
    }
    (ds_dir / "DATASET.json").write_text(json.dumps(leak_payload), encoding="utf-8")
    with pytest.raises(RuntimeError):
        assert_pt_split_sealed(ds_dir)


def test_skadi_sampler_real_portugal_tile_and_pt_train_smoke(tmp_path: Path) -> None:
    skadi_dir = Path("data/external/hourly_pt_terrain_skadi")
    if skadi_dir.is_dir():
        sampler = SkadiTerrainSampler(skadi_dir)
        elev, upslope = sampler.sample_grid(
            np.array([100.0, 0.0, 95700.0, 0.0, -100.0, 189600.0], dtype=np.float64),
            32,
            32,
        )
        assert elev.shape == (32, 32)
        assert upslope.shape == (2, 32, 32)
        assert float(elev.max()) > 50.0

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

    for arch in ("rh_nbnet", "hj_nbnet"):
        out_dir = tmp_path / f"out_{arch}"
        rc = pt_main(
            [
                "--data-root",
                str(data_root),
                "--terrain-dir",
                str(tmp_path / "no_terr"),
                "--out-dir",
                str(out_dir),
                "--arch",
                arch,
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
        rep = json.loads((out_dir / f"REPORT_pt_{arch}_none.json").read_text(encoding="utf-8"))
        assert rep["test_evaluated"] is False
        assert rep["sealed_test_year"] == 2024
        assert set(rep["inference_controls"].keys()) == {"none", "constant", "shuffled"}


def test_pt_resolves_windows_backslash_manifest_paths_in_dataset_root(tmp_path: Path) -> None:
    data_root = tmp_path / "pt_win_paths"
    data_root.mkdir()
    c_tr = _write_synthetic_pt_case(
        data_root,
        "TrWin_1",
        "TrWin",
        "train",
        ["2020-08-01T14:00:00", "2020-08-01T15:00:00"],
        ["2020-08-01T16:00:00"],
        [1.0],
    )
    c_va = _write_synthetic_pt_case(
        data_root,
        "VaWin_1",
        "VaWin",
        "val",
        ["2022-08-05T15:00:00", "2022-08-05T16:00:00"],
        ["2022-08-05T17:00:00"],
        [1.0],
    )
    c_tr["path"] = r"outputs\hourly_pt_irregular_v1\TrWin_1.npz"
    c_va["path"] = r"C:\nonexistent\outputs\hourly_pt_irregular_v1\VaWin_1.npz"
    manifest = {
        "test_contents_opened": False,
        "events": [{"event": "TrWin", "split": "train"}, {"event": "VaWin", "split": "val"}],
        "cases": [c_tr, c_va],
    }
    (data_root / "DATASET.json").write_text(json.dumps(manifest), encoding="utf-8")

    tr_ds = PTIrregularDataset(data_root, split="train", terrain_dir=None, crop_size=32)
    va_ds = PTIrregularDataset(
        data_root, split="val", terrain_dir=None, cov_stats=tr_ds.cov_stats, crop_size=None
    )
    assert len(tr_ds) == 1
    assert len(va_ds) == 1


def test_pt_area_preserving_downsample_and_per_sample_dth_and_d4_wh() -> None:
    import torch

    from scripts.train_track1_pt_iberia import (
        _apply_d4_vec_tensor,
        _downsample_bool_2x,
        _rebuild_single_horizon_track1,
    )

    # Sparse 1px diagonal must NOT balloon 4x under majority/count>=2 downsampling
    diag = np.zeros((8, 8), dtype=bool)
    diag[2, 2] = True
    diag[4, 4:6] = True
    down = _downsample_bool_2x(diag)
    assert (
        int(down.sum()) == 1
    )  # (4,4:6) survives as 2/4; isolated (2,2) pruned when not only active pixel

    tiny = np.zeros((8, 8), dtype=bool)
    tiny[1, 1] = True
    assert int(_downsample_bool_2x(tiny).sum()) == 1  # empty-fallback preserves tiny ignition

    # D4 transform consistency between w_xy and weather_horizon[0:2]
    w_xy = torch.tensor([[[1.5]], [[-0.5]]], dtype=torch.float32)
    wh = torch.tensor([[1.5, -0.5, 0.2, -0.3]], dtype=torch.float32)
    for op in range(8):
        w_rot = _apply_d4_vec_tensor(w_xy, ((0, 1),), op)
        wh_rot = _apply_d4_vec_tensor(wh[:, 0:2].reshape(2, 1, 1), ((0, 1),), op)
        assert torch.allclose(w_rot[:, 0, 0], wh_rot[:, 0, 0], atol=1e-6)

    # Both RH-NBNet and HJ-NBNet accept per-sample [B, 1] dt_h tensors directly
    x = torch.randn(2, 19, 24, 24)
    cur = torch.zeros(2, 1, 24, 24)
    cur[:, :, 10:14, 10:14] = 1.0
    cand = torch.ones(2, 1, 24, 24) - cur
    dt_vec = torch.tensor([[1.0], [2.5]], dtype=torch.float32)
    for arch in ("rh_nbnet", "hj_nbnet"):
        m = _rebuild_single_horizon_track1(
            arch, base_channels=12, control_mode="none", covariate_dropout=0.0
        )
        out = m(x, cur, cand, horizons=dt_vec)
        assert out["marginal_prob"].shape == (2, 1, 24, 24)
        assert torch.isfinite(out["marginal_prob"]).all()


def test_pt_zafm_causal_mask_tta_selling_hj_and_ensemble(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    from scripts.train_track1_pt_iberia import PT_DEFAULT_THRESHOLDS, ZAFMFuelSampler

    assert PT_DEFAULT_THRESHOLDS[0] == pytest.approx(0.05)

    # Synthetic ZAFM raster in EPSG:3035 covering synthetic PT area (projected from EPSG:3763)
    import pyproj

    tx = pyproj.Transformer.from_crs("EPSG:3763", "EPSG:3035", always_xy=True)
    zx, zy = tx.transform(95700.0 + 3200.0, 189600.0 - 3200.0)
    zafm_path = tmp_path / "syn_zafm.tif"
    arr = np.full((300, 300), 102, dtype=np.uint8)  # grass
    arr[142:158, 142:158] = 93  # simulated post-ignition bare scar matching cur[12:20, 12:20]
    tf = from_origin(zx - 15000.0, zy + 15000.0, 100.0, 100.0)
    with rasterio.open(
        zafm_path,
        "w",
        driver="GTiff",
        height=300,
        width=300,
        count=1,
        dtype=np.uint8,
        crs="EPSG:3035",
        transform=tf,
        nodata=0,
    ) as dst:
        dst.write(arr, 1)

    sampler = ZAFMFuelSampler(zafm_path)
    try:
        cur = np.zeros((32, 32), dtype=np.uint8)
        cur[12:20, 12:20] = 1
        valid = np.ones((32, 32), dtype=np.uint8)
        fuel = sampler.sample_grid(
            np.array([100.0, 0.0, 95700.0, 0.0, -100.0, 189600.0], dtype=np.float64),
            cur,
            valid,
        )
        assert fuel.shape == (4, 32, 32)
        # Burned pixels (cur > 0) must NOT carry high nonburnable post-ignition scar artifact
        assert float(fuel[3, cur > 0].max()) <= 0.1
    finally:
        sampler.close()

    data_root = tmp_path / "pt_zafm_ds"
    data_root.mkdir()
    cases = [
        _write_synthetic_pt_case(
            data_root,
            "TrZ_1",
            "TrZ",
            "train",
            ["2020-08-01T14:00:00", "2020-08-01T15:00:00"],
            ["2020-08-01T16:00:00"],
            [1.0],
        ),
        _write_synthetic_pt_case(
            data_root,
            "VaZ_1",
            "VaZ",
            "val",
            ["2022-08-05T15:00:00", "2022-08-05T16:00:00"],
            ["2022-08-05T17:00:00"],
            [1.0],
        ),
    ]
    (data_root / "DATASET.json").write_text(
        json.dumps(
            {
                "test_contents_opened": False,
                "events": [{"event": "TrZ", "split": "train"}, {"event": "VaZ", "split": "val"}],
                "cases": cases,
            }
        ),
        encoding="utf-8",
    )

    ckpts: list[Path] = []
    for arch, extra in (
        ("decoupled_selling", []),
        ("hj_nbnet", ["--use-selling-loss-on-hj"]),
    ):
        o_dir = tmp_path / f"run_{arch}"
        rc = pt_main(
            [
                "--data-root",
                str(data_root),
                "--terrain-dir",
                str(tmp_path / "no_terr"),
                "--zafm-tif",
                str(zafm_path),
                "--out-dir",
                str(o_dir),
                "--arch",
                arch,
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--crop-size",
                "32",
                "--base-channels",
                "12",
                "--tta-views",
                "4",
                *extra,
            ]
        )
        assert rc == 0
        ckpt_p = o_dir / f"best_pt_{arch}_none.pt"
        assert ckpt_p.is_file()
        ckpts.append(ckpt_p)

    ens_dir = tmp_path / "pt_ens"
    rc_e = pt_main(
        [
            "--data-root",
            str(data_root),
            "--terrain-dir",
            str(tmp_path / "no_terr"),
            "--zafm-tif",
            str(zafm_path),
            "--out-dir",
            str(ens_dir),
            "--base-channels",
            "12",
            "--tta-views",
            "4",
            "--run-inference-controls",
            "--eval-ensemble-ckpts",
            str(ckpts[0]),
            str(ckpts[1]),
        ]
    )
    assert rc_e == 0
    ens_rep = json.loads((ens_dir / "REPORT_pt_ensemble.json").read_text(encoding="utf-8"))
    assert ens_rep["test_evaluated"] is False
    assert ens_rep["in_channels"] == 23
    assert set(ens_rep["inference_controls"].keys()) == {"none", "constant", "shuffled"}


def test_calibrate_pt_threshold_restores_crop_and_augment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from scripts.train_track1_pt_iberia import (
        _rebuild_single_horizon_track1,
        calibrate_pt_threshold_on_train,
    )

    data_root = tmp_path / "pt_cal_test"
    data_root.mkdir()
    c_tr = _write_synthetic_pt_case(
        data_root,
        "TrCal_1",
        "TrCal",
        "train",
        ["2020-08-01T14:00:00", "2020-08-01T15:00:00"],
        ["2020-08-01T16:00:00"],
        [1.0],
    )
    c_tr_pad = _write_synthetic_pt_case(
        data_root,
        "TrCal_pad",
        "TrCal",
        "train",
        ["2020-08-01T15:00:00", "2020-08-01T16:00:00"],
        ["2020-08-01T17:00:00"],
        [1.0],
    )
    pad_npz = data_root / "TrCal_pad.npz"
    with np.load(pad_npz, allow_pickle=False) as arr:
        payload_npz = {k: arr[k] for k in arr.files}
    payload_npz["evaluation_targets"] = np.pad(payload_npz["targets"], ((0, 0), (8, 0), (0, 0)))
    payload_npz["evaluation_valid"] = np.pad(payload_npz["valid"], ((8, 0), (0, 0)))
    np.savez_compressed(pad_npz, **payload_npz)
    c_va = _write_synthetic_pt_case(
        data_root,
        "VaCal_1",
        "VaCal",
        "val",
        ["2022-08-05T15:00:00", "2022-08-05T16:00:00"],
        ["2022-08-05T17:00:00"],
        [1.0],
    )
    manifest = {
        "test_contents_opened": False,
        "events": [{"event": "TrCal", "split": "train"}, {"event": "VaCal", "split": "val"}],
        "cases": [c_tr, c_tr_pad, c_va],
    }
    (data_root / "DATASET.json").write_text(json.dumps(manifest), encoding="utf-8")

    tr_ds = PTIrregularDataset(
        data_root, split="train", terrain_dir=None, crop_size=16, augment_d4=True
    )
    observed_shapes: list[tuple[int, int]] = []
    orig_getitem = PTIrregularDataset.__getitem__

    def _spy_getitem(self_ds: PTIrregularDataset, idx: int) -> dict[str, object]:
        assert self_ds.crop_size is None
        assert self_ds.augment_d4 is False
        item = orig_getitem(self_ds, idx)
        observed_shapes.append((int(item["orig_h"]), int(item["orig_w"])))
        return item

    monkeypatch.setattr(PTIrregularDataset, "__getitem__", _spy_getitem)
    model = _rebuild_single_horizon_track1(
        "decoupled_selling", base_channels=12, control_mode="none", covariate_dropout=0.0
    )
    thr = calibrate_pt_threshold_on_train(model, tr_ds, torch.device("cpu"), thresholds=(0.2, 0.5))
    assert thr in (0.2, 0.5)
    assert observed_shapes == [(32, 32), (32, 32)]
    assert tr_ds.crop_size == 16
    assert tr_ds.augment_d4 is True
