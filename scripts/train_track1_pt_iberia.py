"""Train & evaluate Track 1 RH-NBNet & HJ-NBNet on PT-FireSprd v2.0 irregular sub-daily Iberian spread.

Enforces PT_SEALED_TEST_YEAR = 2024 and DATASET.json['test_contents_opened'] == False.
Unifies SRTM Skadi DEM elevation/upslope (EPSG:3763 -> EPSG:4326) and GFS weather caches
consistently across all 366 TRAIN and 17 VAL cases (years 2015-2023), passing each sample's
exact continuous irregular lead time dt_h into the physical PDE horizon.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as functional
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_track1_rh_nbnet import _apply_d4_vec_tensor, _mask_to_tsdf  # noqa: E402
from wildfire_front.ml.d4_vector_aug import invert_spatial_d4  # noqa: E402
from wildfire_front.ml.decoupled_selling_hurdle import (  # noqa: E402
    DecoupledSellingHurdleLoss,
    DecoupledSellingHurdleNBNet,
    DecoupledSellingHurdleSpec,
)
from wildfire_front.ml.hourly_front import features as causal_hourly_features  # noqa: E402
from wildfire_front.ml.hourly_randers_hurdle import (  # noqa: E402
    DecoupledRandersHurdleLoss,
    HJNarrowBandNet,
    RandersHurdleNBNet,
    RHNBNetSpec,
)
from wildfire_front.ml.physics_controls import VALID_CONTROL_MODES, ControlMode  # noqa: E402
from wildfire_front.ml.wsts_utae_ar_physics import ModelEMA  # noqa: E402

PT_SEALED_TEST_YEAR = 2024
PT_IN_CHANNELS = 19
PT_ZAFM_CHANNELS = 4
PT_LFMC_CHANNELS = 2
PT_PHYSICS_CHANNELS: tuple[int, ...] = tuple(range(11, 25))
PT_WEATHER_HORIZON_DIM = 4
PT_GFS_LEARNED_SWEEP_VAL_IOU = 0.296541
PT_DEFAULT_THRESHOLDS: tuple[float, ...] = (
    0.05,
    0.08,
    0.10,
    0.12,
    0.15,
    0.18,
    0.20,
    0.22,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
)


def assert_pt_split_sealed(dataset_root: Path) -> dict[str, Any]:
    """Abort immediately if 2024 TEST year or unopened test leak appears under PT dataset."""
    manifest_path = dataset_root / "DATASET.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing PT dataset manifest {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("test_contents_opened") is not False:
        raise RuntimeError(
            f"SEALED PT 2024 VIOLATION: expected test_contents_opened=False, got {payload.get('test_contents_opened')!r}"
        )

    sealed_year_tok = str(PT_SEALED_TEST_YEAR)
    train_groups: set[str] = set()
    val_groups: set[str] = set()
    for ev in payload.get("events", []):
        if (
            ev.get("split") == "test"
            or sealed_year_tok in str(ev.get("event", ""))
            or sealed_year_tok in str(ev.get("source_member", ""))
        ):
            raise RuntimeError(f"SEALED PT 2024 VIOLATION in event row: {ev}")

    for row in payload.get("cases", []):
        split = str(row.get("split", ""))
        if split not in {"train", "val"}:
            raise RuntimeError(
                f"SEALED PT 2024 VIOLATION: forbidden split={split!r} in {row.get('id')}"
            )
        stamp_blob = (
            f"{row.get('event', '')} {row.get('id', '')} "
            f"{' '.join(str(x) for x in row.get('input_times_naive', []))} "
            f"{' '.join(str(x) for x in row.get('target_times_naive', []))}"
        )
        if sealed_year_tok in stamp_blob:
            raise RuntimeError(
                f"SEALED PT 2024 VIOLATION: year 2024 detected in case {row.get('id')}"
            )
        grp = str(row.get("incident_group") or row.get("event") or "")
        if split == "train":
            train_groups.add(grp)
        else:
            val_groups.add(grp)

    if train_groups & val_groups:
        raise RuntimeError(
            f"PT TRAIN/VAL incident_group leakage: {sorted(train_groups & val_groups)}"
        )
    return payload


class SkadiTerrainSampler:
    """Sample SRTM1 1-arcsec (.hgt) elevation & finite-difference upslope in EPSG:3763 grids."""

    def __init__(self, terrain_dir: Path | None) -> None:
        self.terrain_dir = (
            terrain_dir if (terrain_dir is not None and terrain_dir.is_dir()) else None
        )
        self._tiles: dict[str, np.ndarray] = {}
        self._transformer: Any = None
        if self.terrain_dir is not None:
            for p in sorted(self.terrain_dir.glob("*.hgt")):
                if p.stat().st_size == 3601 * 3601 * 2:
                    self._tiles[p.stem.upper()] = np.fromfile(p, dtype=">i2").reshape(3601, 3601)
            if self._tiles:
                import pyproj

                self._transformer = pyproj.Transformer.from_crs(
                    "EPSG:3763", "EPSG:4326", always_xy=True
                )

    def sample_grid(
        self,
        affine_6: np.ndarray,
        height_2x: int,
        width_2x: int,
        *,
        cell_size_m: float = 200.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (elev [H, W], upslope_xy [2, H, W]) on the 2x-downsampled metric grid."""
        if not self._tiles or self._transformer is None:
            return (
                np.zeros((height_2x, width_2x), dtype=np.float32),
                np.zeros((2, height_2x, width_2x), dtype=np.float32),
            )
        ax, _, x0, _, ay, y0 = [float(v) for v in affine_6[:6]]
        xs = x0 + (np.arange(width_2x, dtype=np.float64) * 2.0 + 1.0) * ax
        ys = y0 + (np.arange(height_2x, dtype=np.float64) * 2.0 + 1.0) * ay
        gx, gy = np.meshgrid(xs, ys)
        lon, lat = self._transformer.transform(gx, gy)

        elev = np.zeros((height_2x, width_2x), dtype=np.float32)
        lat_fl = np.floor(lat).astype(np.int32)
        lon_fl = np.floor(lon).astype(np.int32)
        pairs = set(zip(lat_fl.ravel().tolist(), lon_fl.ravel().tolist(), strict=True))
        for la_i, lo_i in pairs:
            ns = "N" if la_i >= 0 else "S"
            ew = "E" if lo_i >= 0 else "W"
            stem = f"{ns}{abs(la_i):02d}{ew}{abs(lo_i):03d}"
            tile = self._tiles.get(stem)
            if tile is None:
                continue
            mask = (lat_fl == la_i) & (lon_fl == lo_i)
            fx = np.clip((lon[mask] - lo_i) * 3600.0, 0.0, 3599.999)
            fy = np.clip(((la_i + 1) - lat[mask]) * 3600.0, 0.0, 3599.999)
            x0_i = np.floor(fx).astype(np.int32)
            y0_i = np.floor(fy).astype(np.int32)
            wx = fx - x0_i
            wy = fy - y0_i
            z00 = tile[y0_i, x0_i].astype(np.float32)
            z01 = tile[y0_i, x0_i + 1].astype(np.float32)
            z10 = tile[y0_i + 1, x0_i].astype(np.float32)
            z11 = tile[y0_i + 1, x0_i + 1].astype(np.float32)
            interp = (
                (1.0 - wx) * (1.0 - wy) * z00
                + wx * (1.0 - wy) * z01
                + (1.0 - wx) * wy * z10
                + wx * wy * z11
            )
            elev[mask] = np.where(interp < -500.0, 0.0, interp)

        # Positive gradient of elevation: upslope_x (+col east), upslope_y (+row south)
        dz_dy, dz_dx = np.gradient(elev, float(cell_size_m))
        upslope = np.stack((dz_dx, dz_dy), axis=0).astype(np.float32)
        return elev, upslope


class CausalLFMCSampler:
    """Strictly causal Portuguese Live Fuel Moisture Content sampler ([lfmc_norm, lfmc_valid]).

    Primary: Benali et al. 500 m weekly GeoTIFFs (LFMC_YYYYMMDD.tif, <=2023 only).
    Fallback: Santos et al. 2.5 km NetCDF3 (LFMC_value.nc, <=2023 only).
    Hard guards:
      1. Raises RuntimeError if any Benali GeoTIFF with year >= 2024 is present.
      2. Strictly uses sample_date < origin_date (no same-day or post-ignition readings).
    """

    def __init__(
        self,
        benali_dir: Path | None = None,
        santos_nc: Path | None = None,
        *,
        max_year: int = 2023,
    ) -> None:
        self.max_year = int(max_year)
        self._benali: list[tuple[int, Path]] = []
        self._santos_dates: list[int] = []
        self._santos_data: np.ndarray | None = None
        self._santos_lon: np.ndarray | None = None
        self._santos_lat: np.ndarray | None = None
        self._transformer: Any = None
        self.active = False

        if benali_dir is not None and Path(benali_dir).is_dir():
            import re as _re

            for p in sorted(Path(benali_dir).glob("*.tif")):
                m = _re.search(r"LFMC_(\d{4})(\d{2})(\d{2})", p.name)
                if not m:
                    continue
                yr = int(m.group(1))
                if yr > self.max_year:
                    raise RuntimeError(
                        f"SEALED YEAR GUARD: Benali LFMC file {p.name} exceeds max_year={self.max_year}"
                    )
                self._benali.append((int(m.group(1) + m.group(2) + m.group(3)), p))
            self._benali.sort(key=lambda x: x[0])

        if santos_nc is not None and Path(santos_nc).is_file():
            from datetime import datetime as _dt
            from datetime import timedelta as _td

            from scipy.io import netcdf_file

            base_d = _dt(1900, 1, 1)
            with netcdf_file(str(santos_nc), "r", mmap=False) as f:
                t_raw = f.variables["time"][:].copy()
                lats = f.variables["lat"][:].copy().astype(np.float64)
                lons = f.variables["lon"][:].copy().astype(np.float64)
                vals = f.variables["LFMC"][:].copy().astype(np.float32)
            keep_idx: list[int] = []
            for idx, d_off in enumerate(t_raw):
                d_obj = base_d + _td(days=int(d_off))
                if d_obj.year <= self.max_year:
                    keep_idx.append(idx)
                    self._santos_dates.append(d_obj.year * 10000 + d_obj.month * 100 + d_obj.day)
            if keep_idx:
                self._santos_data = vals[keep_idx]
                self._santos_lat = lats
                self._santos_lon = lons

        if self._benali or self._santos_data is not None:
            import pyproj

            self._transformer = pyproj.Transformer.from_crs("EPSG:3763", "EPSG:4326", always_xy=True)
            self.active = True

    @staticmethod
    def _origin_date_int(row: dict[str, Any]) -> int:
        import re as _re

        times = row.get("input_times_naive") or []
        if times:
            m = _re.search(r"(\d{4})-(\d{2})-(\d{2})", str(times[-1]))
            if m:
                return int(m.group(1) + m.group(2) + m.group(3))
        m2 = _re.search(r"(\d{2})(\d{2})(\d{4})", str(row.get("event", "")))
        if m2:
            return int(m2.group(3) + m2.group(2) + m2.group(1))
        return 0

    def sample_grid(
        self,
        affine_6: np.ndarray,
        height_2x: int,
        width_2x: int,
        row: dict[str, Any],
    ) -> np.ndarray:
        out = np.zeros((PT_LFMC_CHANNELS, height_2x, width_2x), dtype=np.float32)
        if not self.active or self._transformer is None:
            return out
        orig_d = self._origin_date_int(row)
        if orig_d <= 0:
            return out

        ax, _, x0, _, ay, y0 = [float(v) for v in affine_6[:6]]
        xs = x0 + (np.arange(width_2x, dtype=np.float64) * 2.0 + 1.0) * ax
        ys = y0 + (np.arange(height_2x, dtype=np.float64) * 2.0 + 1.0) * ay
        gx, gy = np.meshgrid(xs, ys)
        lons, lats = self._transformer.transform(gx, gy)

        # Primary: Benali 500 m weekly strictly before origin date
        ben_hit: tuple[int, Path] | None = None
        for dt_i, p in self._benali:
            if dt_i < orig_d:
                ben_hit = (dt_i, p)
            else:
                break
        if ben_hit is not None:
            import rasterio

            with rasterio.open(ben_hit[1]) as src:
                arr = src.read(1).astype(np.float32)
                inv_tf = ~src.transform
                cols_f, rows_f = inv_tf * (lons, lats)
                rr = np.clip(np.rint(rows_f).astype(np.int32), 0, arr.shape[0] - 1)
                cc = np.clip(np.rint(cols_f).astype(np.int32), 0, arr.shape[1] - 1)
                vals = arr[rr, cc]
            ok = np.isfinite(vals) & (vals > 1.0) & (vals < 350.0)
            out[0, ok] = np.clip((vals[ok] - 95.0) / 30.0, -3.0, 3.0)
            out[1, ok] = 1.0
            if ok.any():
                return out

        # Fallback: Santos 2.5 km strictly before origin date
        if self._santos_data is not None and self._santos_lat is not None and self._santos_lon is not None:
            s_idx = -1
            for i, dt_i in enumerate(self._santos_dates):
                if dt_i < orig_d:
                    s_idx = i
                else:
                    break
            if s_idx >= 0:
                grid = self._santos_data[s_idx]
                ri = np.clip(
                    np.argmin(np.abs(self._santos_lat[:, None] - lats.ravel()[None, :]), axis=0),
                    0,
                    grid.shape[0] - 1,
                )
                ci = np.clip(
                    np.argmin(np.abs(self._santos_lon[:, None] - lons.ravel()[None, :]), axis=0),
                    0,
                    grid.shape[1] - 1,
                )
                vals = grid[ri, ci].reshape(height_2x, width_2x)
                ok = np.isfinite(vals) & (vals > 1.0) & (vals < 350.0)
                out[0, ok] = np.clip((vals[ok] - 95.0) / 30.0, -3.0, 3.0)
                out[1, ok] = 1.0
        return out


class ZAFMFuelSampler:
    """Sample 10m ZAFM-DW 2026 into causal [4, H, W] fuel fractions ([forest, shrub, grass, nonburnable]).

    Strictly masks pixels already burned at t0 (`cur_2x > 0`) with the unburned perimeter
    median fuel composition (`Gate 2A` anti-leakage contract) so post-ignition scars cannot leak.
    """

    def __init__(self, zafm_tif_path: Path | None) -> None:
        self.zafm_tif_path = (
            zafm_tif_path if (zafm_tif_path is not None and zafm_tif_path.is_file()) else None
        )
        self._src: Any = None
        self._transformer: Any = None
        if self.zafm_tif_path is not None:
            import pyproj
            import rasterio

            self._src = rasterio.open(self.zafm_tif_path)
            self._transformer = pyproj.Transformer.from_crs(
                "EPSG:3763", self._src.crs, always_xy=True
            )

    def close(self) -> None:
        if self._src is not None:
            self._src.close()
            self._src = None

    def sample_grid(
        self,
        affine_6: np.ndarray,
        cur_2x: np.ndarray,
        valid_2x: np.ndarray,
    ) -> np.ndarray:
        """Return causal pre-ignition fuel fractions [4, H, W] aligned to the 200m grid."""
        height_2x, width_2x = cur_2x.shape
        if self._src is None or self._transformer is None:
            return np.zeros((PT_ZAFM_CHANNELS, height_2x, width_2x), dtype=np.float32)

        from rasterio.windows import Window, from_bounds

        ax, _, x0, _, ay, y0 = [float(v) for v in affine_6[:6]]
        xs = x0 + (np.arange(width_2x, dtype=np.float64) * 2.0 + 1.0) * ax
        ys = y0 + (np.arange(height_2x, dtype=np.float64) * 2.0 + 1.0) * ay
        gx, gy = np.meshgrid(xs, ys)
        zx, zy = self._transformer.transform(gx, gy)

        full_win = Window(0, 0, self._src.width, self._src.height)
        raw_win = from_bounds(
            float(zx.min()) - 150.0,
            float(zy.min()) - 150.0,
            float(zx.max()) + 150.0,
            float(zy.max()) + 150.0,
            transform=self._src.transform,
        )
        win = raw_win.round_offsets().round_lengths().intersection(full_win)
        if win.width <= 0 or win.height <= 0:
            return np.zeros((PT_ZAFM_CHANNELS, height_2x, width_2x), dtype=np.float32)

        arr = self._src.read(1, window=win)
        win_tf = self._src.window_transform(win)
        inv_tf = ~win_tf
        cols_f, rows_f = inv_tf * (zx, zy)
        px_m = max(1.0, float(abs(self._src.res[0])))
        step_px = 40.0 / px_m
        offsets = (-1.5 * step_px, -0.5 * step_px, 0.5 * step_px, 1.5 * step_px)
        sub_vals = np.empty((16, height_2x, width_2x), dtype=arr.dtype)
        k_sub = 0
        max_r = max(0, arr.shape[0] - 1)
        max_c = max(0, arr.shape[1] - 1)
        for dr in offsets:
            rr = np.clip(np.rint(rows_f + dr).astype(np.int32), 0, max_r)
            for dc in offsets:
                cc = np.clip(np.rint(cols_f + dc).astype(np.int32), 0, max_c)
                sub_vals[k_sub] = arr[rr, cc]
                k_sub += 1

        valid_sub = sub_vals > 0
        denom = np.maximum(valid_sub.sum(axis=0).astype(np.float32), 1.0)
        has_obs = valid_sub.any(axis=0)
        forest = ((sub_vals >= 160) & (sub_vals <= 199)).sum(axis=0).astype(np.float32) / denom
        shrub = ((sub_vals >= 140) & (sub_vals <= 159)).sum(axis=0).astype(np.float32) / denom
        grass = ((sub_vals >= 100) & (sub_vals <= 119)).sum(axis=0).astype(np.float32) / denom
        nonburn = ((sub_vals >= 91) & (sub_vals <= 99)).sum(axis=0).astype(np.float32) / denom
        fuel = np.stack((forest, shrub, grass, nonburn), axis=0).astype(np.float32)

        # Strict Gate 2A causal pre-ignition mask: overwrite burned t0 pixels with unburned context median
        unburned = (cur_2x == 0) & (valid_2x > 0) & has_obs
        if bool(unburned.any()):
            bg = np.median(fuel[:, unburned], axis=1).astype(np.float32)
        else:
            bg = np.array([0.25, 0.35, 0.25, 0.15], dtype=np.float32)
        replace_mask = (cur_2x > 0) | (~has_obs)
        fuel[:, replace_mask] = bg[:, None]
        return np.clip(fuel, 0.0, 1.0)


def _downsample_bool_2x(mask: np.ndarray, *, preserve_empty_fallback: bool = True) -> np.ndarray:
    """Area-preserving 2x2 downsample (burned if >=2/4 pixels active; single-pixel fallback)."""
    h, w = mask.shape
    h2, w2 = h // 2, w // 2
    sub = mask[: h2 * 2, : w2 * 2].astype(np.uint8).reshape(h2, 2, w2, 2)
    counts = sub.sum(axis=(1, 3))
    pooled = counts >= 2
    if preserve_empty_fallback and bool(mask.any()) and not bool(pooled.any()):
        return counts > 0
    return pooled


def _pad_pt_feat(feat: np.ndarray, pad_h: int, pad_w: int) -> np.ndarray:
    if pad_h == 0 and pad_w == 0:
        return feat
    top = np.pad(feat[:3], ((0, 0), (0, pad_h), (0, pad_w)), constant_values=3.0)
    rest = np.pad(feat[3:], ((0, 0), (0, pad_h), (0, pad_w)), constant_values=0.0)
    return np.concatenate((top, rest), axis=0)


def _compute_pt_cov_stats(
    raw_covs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, float]:
    """Compute strictly TRAIN-only stats across (elev, upslope, weather_10)."""
    winds, tmps, rhs, spds, elevs, ups_sq = [], [], [], [], [], []
    for elev, upslope, w_vec in raw_covs:
        elevs.append(elev.reshape(-1))
        ups_sq.append((upslope[0] ** 2 + upslope[1] ** 2).reshape(-1))
        if np.isfinite(w_vec[:6]).all():
            winds.append(float(math.hypot(float(w_vec[0]), float(w_vec[1]))))
            spds.append(float(w_vec[2]))
            tmps.append(float(w_vec[4]))
            rhs.append(float(w_vec[5]))
    e_all = np.concatenate(elevs) if elevs else np.zeros((1,), dtype=np.float32)
    u_all = np.concatenate(ups_sq) if ups_sq else np.zeros((1,), dtype=np.float32)
    t_arr = np.asarray(tmps or [290.0], dtype=np.float32)
    r_arr = np.asarray(rhs or [50.0], dtype=np.float32)
    s_arr = np.asarray(spds or [4.0], dtype=np.float32)
    return {
        "wind_scale": max(1.0, float(np.sqrt(np.mean(np.square(winds))))) if winds else 5.0,
        "slope_scale": max(0.05, float(np.sqrt(np.mean(u_all)))),
        "spd_mean": float(np.mean(s_arr)),
        "spd_std": max(1.0, float(np.std(s_arr))),
        "tmp_mean": float(np.mean(t_arr)),
        "tmp_std": max(1.0, float(np.std(t_arr))),
        "rh_mean": float(np.mean(r_arr)),
        "rh_std": max(5.0, float(np.std(r_arr))),
        "elev_mean": float(np.mean(e_all)),
        "elev_std": max(20.0, float(np.std(e_all))),
    }


def _parse_solar_hour(case_row: dict[str, Any]) -> float:
    ts_list = case_row.get("input_times_naive") or []
    if ts_list:
        ts = str(ts_list[-1])
        if "T" in ts:
            hh_mm = ts.split("T", 1)[1].split(":")
            return float(int(hh_mm[0])) + (float(int(hh_mm[1])) / 60.0 if len(hh_mm) > 1 else 0.0)
    return 14.0


class PTIrregularDataset(Dataset[dict[str, Any]]):
    """Cached sub-daily PT-FireSprd v2.0 dataset (TRAIN or VAL only; 2024 sealed)."""

    def __init__(
        self,
        dataset_root: Path,
        *,
        split: str,
        terrain_dir: Path | None = None,
        zafm_tif: Path | None = None,
        lfmc_benali_dir: Path | None = None,
        lfmc_santos_nc: Path | None = None,
        cov_stats: dict[str, float] | None = None,
        crop_size: int | None = 96,
        augment_d4: bool = False,
        max_cases: int | None = None,
        seed: int = 42,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        payload = assert_pt_split_sealed(dataset_root)
        rows = [r for r in payload.get("cases", []) if r.get("split") == split]
        if max_cases is not None and max_cases > 0:
            step = max(1, len(rows) // max_cases)
            rows = rows[::step][:max_cases]
        if not rows:
            raise ValueError(f"No {split!r} cases found under {dataset_root}")
        if split == "val" and cov_stats is None:
            raise ValueError("VAL split MUST receive TRAIN-only cov_stats")

        self.split = split
        self.crop_size = crop_size
        self.augment_d4 = bool(augment_d4 and split == "train")
        self.rng = np.random.default_rng(seed)
        self.use_zafm = bool(zafm_tif is not None and Path(zafm_tif).is_file())
        lfmc_sampler = CausalLFMCSampler(lfmc_benali_dir, lfmc_santos_nc)
        self.use_lfmc = bool(lfmc_sampler.active)
        self.in_channels = (
            PT_IN_CHANNELS
            + (PT_ZAFM_CHANNELS if self.use_zafm else 0)
            + (PT_LFMC_CHANNELS if self.use_lfmc else 0)
        )
        sampler = SkadiTerrainSampler(terrain_dir)
        zafm_sampler = ZAFMFuelSampler(
            Path(zafm_tif) if self.use_zafm and zafm_tif is not None else None
        )
        gfs_dir = dataset_root / ("gfs_cache_v6_val" if split == "val" else "gfs_cache_v6")

        staged_pairs: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float]] = []
        temp_targets: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        raw_covs: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]
        ] = []
        try:
            for row in rows:
                cid = str(row["id"])
                raw_path = str(row.get("path", "")).replace("\\", "/")
                npz_name = raw_path.rsplit("/", 1)[-1] if raw_path else f"{cid}.npz"
                npz_path = dataset_root / npz_name
                if not npz_path.is_file():
                    npz_path = dataset_root / f"{cid}.npz"
                if not npz_path.is_file() and raw_path:
                    npz_path = ROOT / Path(raw_path)
                with np.load(npz_path, allow_pickle=False) as arr:
                    history = arr["history"].astype(bool)
                    targets = arr["targets"].astype(bool)
                    valid = arr["valid"].astype(bool)
                    eval_targets = arr["evaluation_targets"].astype(bool)
                    eval_valid = arr["evaluation_valid"].astype(bool)
                    gaps = arr["history_gaps_hours"].astype(np.float64)
                    horizons = arr["horizons_hours"].astype(np.float64)
                    affine_6 = arr["affine"].astype(np.float64)

                if history.shape[0] >= 3:
                    hist_3 = history[-3:]
                elif history.shape[0] == 2:
                    hist_3 = np.stack((history[0], history[0], history[1]), axis=0)
                else:
                    hist_3 = np.repeat(history[-1:], 3, axis=0)

                hist_2x = np.stack([_downsample_bool_2x(hist_3[i]) for i in range(3)], axis=0)
                if not np.all(np.any(hist_2x, axis=(1, 2))):
                    # Keep empty fallback pixel safe on extremely tiny fires
                    cy, cx = hist_2x.shape[1] // 2, hist_2x.shape[2] // 2
                    hist_2x[:, cy, cx] = True

                valid_2x = _downsample_bool_2x(valid)
                solar_h = _parse_solar_hour(row)
                base_hwc, cand_2x = causal_hourly_features(
                    hist_2x, resolution=200, solar_hour=solar_h
                )
                dt_prev_h = (
                    float([g for g in gaps if np.isfinite(g) and g > 0.1][-1])
                    if any(np.isfinite(g) and g > 0.1 for g in gaps)
                    else 1.0
                )
                feat11 = np.transpose(base_hwc, (2, 0, 1)).astype(np.float32)
                feat11[3] = feat11[3] / max(0.25, dt_prev_h)
                feat11[4] = feat11[4] / max(0.25, dt_prev_h)
                feat11[:5] = np.clip(feat11[:5] / 10.0, -3.0, 3.0)

                cur_2x = hist_2x[-1].astype(np.uint8)
                cand_valid_2x = (cand_2x & valid_2x).astype(np.uint8)
                elev_2x, upslope_2x = sampler.sample_grid(
                    affine_6, hist_2x.shape[1], hist_2x.shape[2], cell_size_m=200.0
                )
                zafm_2x = (
                    zafm_sampler.sample_grid(affine_6, cur_2x, valid_2x.astype(np.uint8))
                    if self.use_zafm
                    else None
                )
                lfmc_2x = (
                    lfmc_sampler.sample_grid(affine_6, hist_2x.shape[1], hist_2x.shape[2], row)
                    if self.use_lfmc
                    else None
                )

                gfs_path = gfs_dir / f"{cid}.npz"
                if gfs_path.is_file():
                    with np.load(gfs_path, allow_pickle=False) as garr:
                        w_all = garr["weather"].astype(np.float32)  # [K, N_anc, 10]
                    w_means = np.nanmean(w_all, axis=1)
                else:
                    w_means = np.zeros((len(horizons), 10), dtype=np.float32)

                for k_idx, dt_val in enumerate(horizons):
                    dt_h = float(max(0.25, dt_val))
                    tgt_2x = _downsample_bool_2x(targets[k_idx]).astype(np.uint8)
                    tsdf_2x = _mask_to_tsdf(tgt_2x > 0.5, resolution_m=200.0, tau=3.0)
                    w_k = w_means[min(k_idx, len(w_means) - 1)]
                    same_shape = (
                        eval_targets[k_idx].shape == history[-1].shape
                        and eval_valid.shape == history[-1].shape
                    )
                    meta = {
                        "id": cid,
                        "incident_group": str(row.get("incident_group") or row.get("event") or cid),
                        "k_idx": k_idx,
                        "dt_h": dt_h,
                        "dt_bucket": round(dt_h * 2.0) / 2.0,
                        "orig_cur": history[-1].astype(np.uint8),
                        "orig_eval_tgt": eval_targets[k_idx].astype(np.uint8),
                        "orig_eval_valid": eval_valid.astype(np.uint8),
                        "cal_tgt": (eval_targets[k_idx] if same_shape else targets[k_idx]).astype(
                            np.uint8
                        ),
                        "cal_valid": (eval_valid if same_shape else valid).astype(np.uint8),
                    }
                    staged_pairs.append((meta, feat11, cur_2x, cand_valid_2x, dt_h))
                    temp_targets.append((tgt_2x, tsdf_2x, valid_2x.astype(np.uint8)))
                    raw_covs.append((elev_2x, upslope_2x, w_k, zafm_2x, lfmc_2x))
        finally:
            zafm_sampler.close()

        stats = (
            _compute_pt_cov_stats([(e, u, w) for e, u, w, _, _ in raw_covs])
            if cov_stats is None
            else dict(cov_stats)
        )
        self.cov_stats = stats
        self.items: list[dict[str, Any]] = []
        self.dt_buckets: list[float] = []
        for (meta, feat11, cur_2x, cand_2x, _), (tgt_2x, tsdf_2x, valid_2x), (
            elev_2x,
            upslope_2x,
            w_k,
            zafm_2x,
            lfmc_2x,
        ) in zip(staged_pairs, temp_targets, raw_covs, strict=True):
            _, h2, w2 = feat11.shape
            u_norm = float(np.clip(w_k[0] / stats["wind_scale"], -3.0, 3.0))
            v_img_norm = float(
                np.clip(-w_k[1] / stats["wind_scale"], -3.0, 3.0)
            )  # +y south = -v_north
            spd_norm = float(np.clip((w_k[2] - stats["spd_mean"]) / stats["spd_std"], -4.0, 4.0))
            tmp_norm = float(np.clip((w_k[4] - stats["tmp_mean"]) / stats["tmp_std"], -4.0, 4.0))
            rh_norm = float(np.clip((w_k[5] - stats["rh_mean"]) / stats["rh_std"], -4.0, 4.0))
            elev_norm = np.clip(
                (elev_2x - stats["elev_mean"]) / stats["elev_std"], -4.0, 4.0
            ).astype(np.float32)
            up_x = np.clip(upslope_2x[0] / stats["slope_scale"], -3.0, 3.0).astype(np.float32)
            up_y = np.clip(upslope_2x[1] / stats["slope_scale"], -3.0, 3.0).astype(np.float32)

            phys = np.empty((8, h2, w2), dtype=np.float32)
            phys[0].fill(u_norm)
            phys[1].fill(v_img_norm)
            phys[2].fill(tmp_norm)
            phys[3].fill(rh_norm)
            phys[4].fill(spd_norm)
            phys[5] = up_x
            phys[6] = up_y
            phys[7] = elev_norm
            parts = [feat11, phys]
            if zafm_2x is not None:
                parts.append(zafm_2x)
            if lfmc_2x is not None:
                parts.append(lfmc_2x)
            feat_all = np.concatenate(parts, axis=0).astype(np.float16)
            wind_vec = np.broadcast_to(
                np.array([u_norm, v_img_norm], dtype=np.float16)[:, None, None], (2, h2, w2)
            ).copy()
            slope_vec = np.stack((up_x, up_y), axis=0).astype(np.float16)
            wh = np.array([[u_norm, v_img_norm, tmp_norm, rh_norm]], dtype=np.float32)
            growth_2x = ((tgt_2x > 0) & (cur_2x == 0)).astype(np.uint8)

            self.items.append(
                {
                    "meta": meta,
                    "feat": feat_all,
                    "cur": cur_2x,
                    "cand": cand_2x,
                    "tgt": growth_2x[None, ...],
                    "tsdf": tsdf_2x[None, ...].astype(np.float16),
                    "wind_xy": wind_vec,
                    "slope_xy": slope_vec,
                    "wh": wh,
                    "valid": valid_2x,
                }
            )
            self.dt_buckets.append(float(meta["dt_bucket"]))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        it = self.items[index]
        feat = it["feat"].astype(np.float32)
        cur = it["cur"].astype(np.float32)
        cand = it["cand"].astype(np.float32)
        tgt = it["tgt"].astype(np.float32)
        tsdf = it["tsdf"].astype(np.float32)
        wind_xy = it["wind_xy"].astype(np.float32)
        slope_xy = it["slope_xy"].astype(np.float32)
        _, h, w = feat.shape

        if self.crop_size is None:
            mult = 4
            ph = (mult - h % mult) % mult
            pw = (mult - w % mult) % mult
            if ph or pw:
                feat = _pad_pt_feat(feat, ph, pw)
                cur = np.pad(cur, ((0, ph), (0, pw)))
                cand = np.pad(cand, ((0, ph), (0, pw)))
                tgt = np.pad(tgt, ((0, 0), (0, ph), (0, pw)))
                tsdf = np.pad(tsdf, ((0, 0), (0, ph), (0, pw)), constant_values=3.0)
                wind_xy = np.pad(wind_xy, ((0, 0), (0, ph), (0, pw)))
                slope_xy = np.pad(slope_xy, ((0, 0), (0, ph), (0, pw)))
            out_hw = (h, w)
        else:
            cs = int(self.crop_size)
            th, tw = max(h, cs), max(w, cs)
            if th > h or tw > w:
                ph, pw = th - h, tw - w
                feat = _pad_pt_feat(feat, ph, pw)
                cur = np.pad(cur, ((0, ph), (0, pw)))
                cand = np.pad(cand, ((0, ph), (0, pw)))
                tgt = np.pad(tgt, ((0, 0), (0, ph), (0, pw)))
                tsdf = np.pad(tsdf, ((0, 0), (0, ph), (0, pw)), constant_values=3.0)
                wind_xy = np.pad(wind_xy, ((0, 0), (0, ph), (0, pw)))
                slope_xy = np.pad(slope_xy, ((0, 0), (0, ph), (0, pw)))
                h, w = th, tw
            if h == cs and w == cs:
                top, left = 0, 0
            else:
                grow = tgt[0] > 0.5
                anchor = grow if (grow.any() and self.rng.random() < 0.75) else cur > 0.5
                ys, xs = np.nonzero(anchor)
                if len(ys) > 0:
                    ri = int(self.rng.integers(0, len(ys)))
                    top = int(
                        np.clip(
                            int(ys[ri]) - cs // 2 + int(self.rng.integers(-cs // 4, cs // 4 + 1)),
                            0,
                            h - cs,
                        )
                    )
                    left = int(
                        np.clip(
                            int(xs[ri]) - cs // 2 + int(self.rng.integers(-cs // 4, cs // 4 + 1)),
                            0,
                            w - cs,
                        )
                    )
                else:
                    top = int(self.rng.integers(0, h - cs + 1))
                    left = int(self.rng.integers(0, w - cs + 1))
            feat = feat[:, top : top + cs, left : left + cs]
            cur = cur[top : top + cs, left : left + cs]
            cand = cand[top : top + cs, left : left + cs]
            tgt = tgt[:, top : top + cs, left : left + cs]
            tsdf = tsdf[:, top : top + cs, left : left + cs]
            wind_xy = wind_xy[:, top : top + cs, left : left + cs]
            slope_xy = slope_xy[:, top : top + cs, left : left + cs]
            out_hw = (cs, cs)

        feat_t = torch.from_numpy(feat.copy())
        cur_t = torch.from_numpy(cur.copy()).unsqueeze(0)
        cand_t = torch.from_numpy(cand.copy()).unsqueeze(0)
        tgt_t = torch.from_numpy(tgt.copy())
        tsdf_t = torch.from_numpy(tsdf.copy())
        w_t = torch.from_numpy(wind_xy.copy())
        s_t = torch.from_numpy(slope_xy.copy())

        wh_arr = it["wh"].copy()
        if self.augment_d4:
            op = int(self.rng.integers(0, 8))
            if op != 0:
                feat_t = _apply_d4_vec_tensor(feat_t, ((5, 6), (11, 12), (16, 17)), op)
                cur_t = _apply_d4_vec_tensor(cur_t, (), op)
                cand_t = _apply_d4_vec_tensor(cand_t, (), op)
                tgt_t = _apply_d4_vec_tensor(tgt_t, (), op)
                tsdf_t = _apply_d4_vec_tensor(tsdf_t, (), op)
                w_t = _apply_d4_vec_tensor(w_t, ((0, 1),), op)
                s_t = _apply_d4_vec_tensor(s_t, ((0, 1),), op)
                wh_uv = _apply_d4_vec_tensor(
                    torch.from_numpy(wh_arr[:, 0:2]).reshape(2, 1, 1), ((0, 1),), op
                )
                wh_arr[:, 0:2] = wh_uv.reshape(1, 2).numpy()

        # Build compact 1-horizon weather tensor without any target leakage
        return {
            "features": feat_t,
            "current": cur_t,
            "candidate": cand_t,
            "target_growth": tgt_t,
            "target_tsdf": tsdf_t,
            "wind_xy": w_t,
            "slope_xy": s_t,
            "weather_horizon": torch.from_numpy(wh_arr),
            "dt_h": float(it["meta"]["dt_h"]),
            "orig_h": int(out_hw[0]),
            "orig_w": int(out_hw[1]),
        }


class LeadBucketBatchSampler(Sampler[list[int]]):
    """Yield batches sharing the same quantized forecast lead dt_h."""

    def __init__(self, dt_buckets: Sequence[float], batch_size: int, seed: int = 42) -> None:
        self.batch_size = max(1, int(batch_size))
        self.rng = np.random.default_rng(seed)
        self.groups: dict[float, list[int]] = defaultdict(list)
        for i, dt in enumerate(dt_buckets):
            self.groups[float(dt)].append(i)

    def __iter__(self):
        batches: list[list[int]] = []
        for idxs in self.groups.values():
            perm = self.rng.permutation(idxs).tolist()
            for start in range(0, len(perm), self.batch_size):
                batches.append(perm[start : start + self.batch_size])
        order = self.rng.permutation(len(batches))
        for b_i in order:
            yield batches[int(b_i)]

    def __len__(self) -> int:
        return sum((len(v) + self.batch_size - 1) // self.batch_size for v in self.groups.values())


def _predict_pt_models_tta(
    models: Sequence[torch.nn.Module],
    feats: torch.Tensor,
    cur: torch.Tensor,
    cand: torch.Tensor,
    w_xy: torch.Tensor,
    s_xy: torch.Tensor,
    wh: torch.Tensor,
    *,
    dt_h: float,
    control_seed: int,
    control_mode_override: ControlMode | None,
    extra_kw: dict[str, Any],
    tta_views: int = 1,
) -> torch.Tensor:
    """Predict marginal probabilities averaged across D4 views and ensemble members."""
    n_views = max(1, min(8, int(tta_views)))
    prob_sum: torch.Tensor | None = None
    count = 0
    for op in range(n_views):
        if op == 0:
            f_v, c_v, cd_v, w_v, s_v, wh_v = feats, cur, cand, w_xy, s_xy, wh
        else:
            f_v = _apply_d4_vec_tensor(feats, ((5, 6), (11, 12), (16, 17)), op)
            c_v = _apply_d4_vec_tensor(cur, (), op)
            cd_v = _apply_d4_vec_tensor(cand, (), op)
            w_v = _apply_d4_vec_tensor(w_xy, ((0, 1),), op)
            s_v = _apply_d4_vec_tensor(s_xy, ((0, 1),), op)
            wh_v = wh.clone()
            wh_uv = _apply_d4_vec_tensor(
                wh_v[..., 0:2].reshape(wh_v.shape[0], 2, 1, 1), ((0, 1),), op
            )
            wh_v[..., 0:2] = wh_uv.reshape(*wh_v.shape[:-1], 2)

        for mod in models:
            out = mod(
                f_v,
                c_v,
                cd_v,
                wind_xy=w_v,
                slope_xy=s_v,
                weather_horizon=wh_v,
                horizons=(dt_h,),
                control_seed=control_seed,
                control_mode_override=control_mode_override,
                **extra_kw,
            )
            p_v = out["marginal_prob"].float()
            if op != 0:
                p_v = invert_spatial_d4(p_v, op)
            prob_sum = p_v if prob_sum is None else (prob_sum + p_v)
            count += 1
    assert prob_sum is not None and count > 0
    return prob_sum / float(count)


@torch.no_grad()
def calibrate_pt_threshold_on_train(
    model: torch.nn.Module | Sequence[torch.nn.Module],
    train_ds: PTIrregularDataset,
    device: torch.device,
    *,
    thresholds: Sequence[float] = PT_DEFAULT_THRESHOLDS,
    max_eval_items: int = 160,
    tta_views: int = 1,
) -> float:
    """Select threshold maximizing full-scene regularized incident IoU strictly on TRAIN split."""
    models = list(model) if isinstance(model, (list, tuple, torch.nn.ModuleList)) else [model]
    was_training = [m.training for m in models]
    was_aug = train_ds.augment_d4
    was_crop = train_ds.crop_size
    for m in models:
        m.eval()
    train_ds.augment_d4 = False
    train_ds.crop_size = None
    group_stats: dict[float, dict[str, list[int]]] = {
        float(t): defaultdict(lambda: [0, 0, 0, 0]) for t in thresholds
    }
    try:
        step = max(1, len(train_ds) // max(1, int(max_eval_items)))
        for idx in range(0, len(train_ds), step):
            b = train_ds[idx]
            meta = train_ds.items[idx]["meta"]
            feats = b["features"].unsqueeze(0).to(device)
            cur = b["current"].unsqueeze(0).to(device)
            cand = b["candidate"].unsqueeze(0).to(device)
            w_xy = b["wind_xy"].unsqueeze(0).to(device)
            s_xy = b["slope_xy"].unsqueeze(0).to(device)
            wh = b["weather_horizon"].unsqueeze(0).to(device)
            dt_h = float(meta["dt_h"])
            h2, w2 = int(b["orig_h"]), int(b["orig_w"])
            p_2x = _predict_pt_models_tta(
                models,
                feats,
                cur,
                cand,
                w_xy,
                s_xy,
                wh,
                dt_h=dt_h,
                control_seed=1337 + idx,
                control_mode_override=None,
                extra_kw={},
                tta_views=tta_views,
            )[:, :, :h2, :w2]
            orig_cur = meta["orig_cur"] > 0
            cal_tgt = meta.get("cal_tgt", meta["orig_eval_tgt"]) > 0
            cal_val = meta.get("cal_valid", meta["orig_eval_valid"]) > 0
            valid_growth = (~orig_cur) & cal_val
            tgt_growth = cal_tgt & valid_growth
            prob_orig = (
                functional.interpolate(
                    p_2x.float(), size=orig_cur.shape, mode="bilinear", align_corners=False
                )[0, 0]
                .cpu()
                .numpy()
            )
            grp = str(meta["incident_group"])
            tgt_pos = int(np.count_nonzero(tgt_growth))
            for thr_f, grp_map in group_stats.items():
                pr = (prob_orig >= thr_f) & valid_growth
                inter = int(np.count_nonzero(pr & tgt_growth))
                union = int(np.count_nonzero(pr | tgt_growth))
                pred_pos = int(np.count_nonzero(pr))
                row = grp_map[grp]
                row[0] += inter
                row[1] += union
                row[2] += tgt_pos
                row[3] += pred_pos
    finally:
        train_ds.augment_d4 = was_aug
        train_ds.crop_size = was_crop
        for m, wt in zip(models, was_training, strict=True):
            m.train(wt)

    best_thr, best_score = 0.5, -1e9
    for thr_f, grp_map in group_stats.items():
        group_ious = [row[0] / max(1, row[1]) for row in grp_map.values() if row[1] > 0]
        train_inc_iou = float(np.mean(group_ious)) if group_ious else 0.0
        true_tot = sum(row[2] for row in grp_map.values())
        pred_tot = sum(row[3] for row in grp_map.values())
        train_area_ratio = float(pred_tot / max(1, true_tot))
        score = train_inc_iou - 0.04 * abs(math.log(max(0.25, train_area_ratio)))
        if score > best_score:
            best_score = score
            best_thr = thr_f
    return float(best_thr)


@torch.no_grad()
def evaluate_pt_val(
    model: torch.nn.Module | Sequence[torch.nn.Module],
    val_ds: PTIrregularDataset,
    device: torch.device,
    *,
    control_mode_override: ControlMode | None = None,
    threshold: float = 0.5,
    tta_views: int = 1,
) -> dict[str, Any]:
    """Evaluate VAL at native 100m resolution across incident groups on evaluation_valid."""
    models = list(model) if isinstance(model, (list, tuple, torch.nn.ModuleList)) else [model]
    was_training = [m.training for m in models]
    for m in models:
        m.eval()
    inter_tot, union_tot, rec_tp, rec_fn, pred_tot = 0, 0, 0, 0, 0
    by_group: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)

    n_val = len(val_ds)
    shuf_rng = np.random.default_rng(1337)
    perm_idx = shuf_rng.permutation(n_val).tolist() if n_val > 1 else [0]
    if n_val > 1:
        for idx in range(n_val):
            if perm_idx[idx] == idx:
                swap_j = (idx + 1) % n_val
                perm_idx[idx], perm_idx[swap_j] = perm_idx[swap_j], perm_idx[idx]

    try:
        for i in range(n_val):
            batch = val_ds[i]
            it = val_ds.items[i]
            meta = it["meta"]
            feats = batch["features"].unsqueeze(0).to(device)
            cur = batch["current"].unsqueeze(0).to(device)
            cand = batch["candidate"].unsqueeze(0).to(device)
            w_xy = batch["wind_xy"].unsqueeze(0).to(device)
            s_xy = batch["slope_xy"].unsqueeze(0).to(device)
            wh = batch["weather_horizon"].unsqueeze(0).to(device)
            dt_h = float(meta["dt_h"])
            h2, w2 = int(batch["orig_h"]), int(batch["orig_w"])

            eff_ctrl = control_mode_override
            extra_kw: dict[str, Any] = {}
            if eff_ctrl == "constant":
                extra_kw["neutral_constant_ctrl"] = True
            elif eff_ctrl == "shuffled" and n_val > 1:
                donor = val_ds[int(perm_idx[i])]
                dw = (
                    donor["wind_xy"]
                    .mean(dim=(-2, -1), keepdim=True)
                    .expand(2, feats.shape[2], feats.shape[3])
                    .to(device)
                )
                w_xy = dw.unsqueeze(0)
                wh = donor["weather_horizon"].unsqueeze(0).to(device)
                feats = feats.clone()
                d_met = (
                    donor["features"][11:16]
                    .mean(dim=(-2, -1), keepdim=True)
                    .expand(5, feats.shape[2], feats.shape[3])
                    .to(device)
                )
                feats[0, 11:16] = d_met
                # Avoid double-rotating unaligned B=1 vector after donor meteorology replacement
                eff_ctrl = "none"

            p_2x = _predict_pt_models_tta(
                models,
                feats,
                cur,
                cand,
                w_xy,
                s_xy,
                wh,
                dt_h=dt_h,
                control_seed=1337 + i,
                control_mode_override=eff_ctrl,
                extra_kw=extra_kw,
                tta_views=tta_views,
            )[:, :, :h2, :w2]
            orig_cur = meta["orig_cur"] > 0
            orig_tgt = meta["orig_eval_tgt"] > 0
            orig_val = meta["orig_eval_valid"] > 0
            prob_orig = (
                functional.interpolate(
                    p_2x.float(), size=orig_tgt.shape, mode="bilinear", align_corners=False
                )[0, 0]
                .cpu()
                .numpy()
            )
            pred_growth = (prob_orig >= float(threshold)) & (~orig_cur) & orig_val
            tgt_growth = orig_tgt & (~orig_cur) & orig_val
            inter = int(np.count_nonzero(pred_growth & tgt_growth))
            union = int(np.count_nonzero(pred_growth | tgt_growth))
            tgt_pos = int(np.count_nonzero(tgt_growth))
            pred_pos = int(np.count_nonzero(pred_growth))

            inter_tot += inter
            union_tot += union
            rec_tp += inter
            rec_fn += tgt_pos - inter
            pred_tot += pred_pos
            by_group[str(meta["incident_group"])].append((inter, union, tgt_pos, pred_pos))
    finally:
        for m, wt in zip(models, was_training, strict=True):
            m.train(wt)

    group_ious = [
        sum(r[0] for r in rows) / max(1, sum(r[1] for r in rows))
        for rows in by_group.values()
        if sum(r[1] for r in rows) > 0
    ]
    pair_ious = [
        float(np.mean([r[0] / r[1] for r in rows if r[1] > 0]))
        for rows in by_group.values()
        if any(r[1] > 0 for r in rows)
    ]
    return {
        "incident_groups": len(by_group),
        "pairs": len(val_ds),
        "threshold": float(threshold),
        "pooled_growth_iou": float(inter_tot / max(1, union_tot)),
        "incident_mean_growth_iou": float(np.mean(group_ious)) if group_ious else 0.0,
        "incident_mean_pair_iou": float(np.mean(pair_ious)) if pair_ious else 0.0,
        "pooled_growth_recall": float(rec_tp / max(1, rec_tp + rec_fn)),
        "area_ratio": float(pred_tot / max(1, rec_tp + rec_fn)),
        "vs_gfs_learned_sweep_delta": (
            float(np.mean(group_ious)) - PT_GFS_LEARNED_SWEEP_VAL_IOU
            if group_ious
            else -PT_GFS_LEARNED_SWEEP_VAL_IOU
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Track 1 RH-NBNet / HJ-NBNet on PT-FireSprd")
    parser.add_argument(
        "--data-root", type=Path, default=ROOT / "outputs" / "hourly_pt_irregular_v1"
    )
    parser.add_argument(
        "--terrain-dir", type=Path, default=ROOT / "data" / "external" / "hourly_pt_terrain_skadi"
    )
    parser.add_argument("--zafm-tif", type=Path, default=None)
    parser.add_argument("--lfmc-benali-dir", type=Path, default=None)
    parser.add_argument("--lfmc-santos-nc", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "track1_pt_iberia")
    parser.add_argument(
        "--arch", choices=("rh_nbnet", "hj_nbnet", "decoupled_selling"), default="hj_nbnet"
    )
    parser.add_argument("--control-mode", choices=VALID_CONTROL_MODES, default="none")
    parser.add_argument("--covariate-dropout", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--crop-size", type=int, default=96)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-2)
    parser.add_argument("--w-area-ratio", type=float, default=0.55)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--ema-start-epoch", type=int, default=0)
    parser.add_argument("--tversky-alpha", type=float, default=0.55)
    parser.add_argument("--tversky-beta", type=float, default=0.45)
    parser.add_argument("--ema-decay", type=float, default=0.992)
    parser.add_argument("--tta-views", type=int, default=1)
    parser.add_argument("--use-selling-loss-on-hj", action="store_true")
    parser.add_argument("--eval-ensemble-ckpts", nargs="*", type=Path, default=())
    parser.add_argument("--run-inference-controls", action="store_true")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = PTIrregularDataset(
        args.data_root,
        split="train",
        terrain_dir=args.terrain_dir,
        zafm_tif=args.zafm_tif,
        lfmc_benali_dir=args.lfmc_benali_dir,
        lfmc_santos_nc=args.lfmc_santos_nc,
        crop_size=args.crop_size,
        augment_d4=True,
        max_cases=args.max_cases,
        seed=args.seed,
    )
    val_ds = PTIrregularDataset(
        args.data_root,
        split="val",
        terrain_dir=args.terrain_dir,
        zafm_tif=args.zafm_tif,
        lfmc_benali_dir=args.lfmc_benali_dir,
        lfmc_santos_nc=args.lfmc_santos_nc,
        cov_stats=train_ds.cov_stats,
        crop_size=None,
        augment_d4=False,
        max_cases=args.max_cases,
        seed=args.seed + 1,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_ensemble_ckpts:
        ens_models: list[torch.nn.Module] = []
        ckpt_names: list[str] = []
        for c_path in args.eval_ensemble_ckpts:
            ckpt = torch.load(c_path, map_location=device, weights_only=False)
            arch_c = str(ckpt.get("arch", args.arch))
            bc_c = int(ckpt.get("base_channels", args.base_channels))
            in_c = int(ckpt.get("in_channels", train_ds.in_channels))
            if in_c != train_ds.in_channels:
                raise ValueError(
                    f"Checkpoint {c_path} expects in_channels={in_c}, dataset has {train_ds.in_channels}"
                )
            mod_c = _rebuild_single_horizon_track1(
                arch_c,
                base_channels=bc_c,
                control_mode=args.control_mode,
                covariate_dropout=0.0,
                in_channels=in_c,
            ).to(device)
            mod_c.load_state_dict(ckpt["model"])
            mod_c.eval()
            ens_models.append(mod_c)
            ckpt_names.append(str(c_path))

        ens_thr = calibrate_pt_threshold_on_train(
            ens_models, train_ds, device, tta_views=int(args.tta_views)
        )
        best_rep = evaluate_pt_val(
            ens_models, val_ds, device, threshold=ens_thr, tta_views=int(args.tta_views)
        )
        inf_controls = (
            {
                ctrl: evaluate_pt_val(
                    ens_models,
                    val_ds,
                    device,
                    control_mode_override=ctrl,
                    threshold=ens_thr,
                    tta_views=int(args.tta_views),
                )
                for ctrl in VALID_CONTROL_MODES
            }
            if args.run_inference_controls
            else None
        )
        ens_report = {
            "schema": "wfd_pt_iberia_subdaily_ensemble_v1",
            "checkpoints": ckpt_names,
            "use_zafm": train_ds.use_zafm,
            "use_lfmc": train_ds.use_lfmc,
            "in_channels": train_ds.in_channels,
            "tta_views": int(args.tta_views),
            "calibrated_train_threshold": float(ens_thr),
            "sealed_test_year": PT_SEALED_TEST_YEAR,
            "test_evaluated": False,
            "train_pairs": len(train_ds),
            "val_pairs": len(val_ds),
            "best_val": best_rep,
            "inference_controls": inf_controls,
        }
        (args.out_dir / "REPORT_pt_ensemble.json").write_text(
            json.dumps(ens_report, indent=2) + "\n", encoding="utf-8"
        )
        return 0

    train_loader = DataLoader(
        train_ds,
        batch_sampler=LeadBucketBatchSampler(train_ds.dt_buckets, args.batch_size, seed=args.seed),
    )

    model = _rebuild_single_horizon_track1(
        args.arch,
        base_channels=args.base_channels,
        control_mode=args.control_mode,
        covariate_dropout=float(args.covariate_dropout),
        in_channels=train_ds.in_channels,
    ).to(device)
    ema = ModelEMA(model, decay=float(args.ema_decay))
    criterion: torch.nn.Module
    if args.arch == "decoupled_selling" or args.use_selling_loss_on_hj:
        criterion = DecoupledSellingHurdleLoss(w_area_ratio=float(args.w_area_ratio))
    else:
        criterion = DecoupledRandersHurdleLoss(
            tversky_alpha=float(args.tversky_alpha),
            tversky_beta=float(args.tversky_beta),
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=float(args.weight_decay)
    )
    if int(args.warmup_epochs) > 0:
        warmup_ep = int(args.warmup_epochs)
        total_ep = max(warmup_ep + 1, int(args.epochs))

        def _pt_lr_lambda(ep0: int) -> float:
            ep1 = ep0 + 1
            if ep1 <= warmup_ep:
                return float(ep1) / float(warmup_ep)
            prog = float(ep1 - warmup_ep) / float(max(1, total_ep - warmup_ep))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=_pt_lr_lambda
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_iou = -1.0
    best_thr = 0.5
    best_rep: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tot_l = 0.0
        n_b = 0
        for b_idx, batch in enumerate(train_loader):
            feats = batch["features"].to(device)
            cur = batch["current"].to(device)
            cand = batch["candidate"].to(device)
            tgt = batch["target_growth"].to(device)
            tsdf = batch["target_tsdf"].to(device)
            w_xy = batch["wind_xy"].to(device)
            s_xy = batch["slope_xy"].to(device)
            wh = batch["weather_horizon"].to(device)
            dt_h_vec = batch["dt_h"].to(device=device, dtype=torch.float32).view(-1, 1)

            optimizer.zero_grad(set_to_none=True)
            out = model(
                feats,
                cur,
                cand,
                wind_xy=w_xy,
                slope_xy=s_xy,
                weather_horizon=wh,
                horizons=dt_h_vec,
                control_seed=args.seed + epoch * 1000 + b_idx,
            )
            if isinstance(criterion, DecoupledSellingHurdleLoss):
                losses = criterion(out, tgt, cand, target_tsdf=tsdf, wind_xy=w_xy, slope_xy=s_xy)
            else:
                losses = criterion(out, tgt, cand, target_tsdf=tsdf)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ema.update(model)
            tot_l += float(losses["total"].item())
            n_b += 1
        scheduler.step()

        train_thr = calibrate_pt_threshold_on_train(model, train_ds, device)
        rep = evaluate_pt_val(model, val_ds, device, threshold=train_thr)
        cand_src = "raw"
        cand_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ema_start = (
            int(args.ema_start_epoch) if int(args.ema_start_epoch) > 0 else max(2, args.epochs // 2)
        )
        if epoch >= ema_start:
            saved_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            try:
                model.load_state_dict(ema.shadow)
                ema_thr = calibrate_pt_threshold_on_train(model, train_ds, device)
                ema_rep = evaluate_pt_val(model, val_ds, device, threshold=ema_thr)
                if ema_rep["incident_mean_growth_iou"] >= rep["incident_mean_growth_iou"]:
                    rep = ema_rep
                    train_thr = ema_thr
                    cand_src = "ema"
                    cand_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
            finally:
                model.load_state_dict(saved_state)

        row = {
            "epoch": epoch,
            "train_loss": tot_l / max(1, n_b),
            "selected_source": cand_src,
            "calibrated_train_threshold": train_thr,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "val_incident_mean_growth_iou": rep["incident_mean_growth_iou"],
            "val_pooled_growth_iou": rep["pooled_growth_iou"],
        }
        history.append(row)
        if rep["incident_mean_growth_iou"] > best_iou:
            best_iou = rep["incident_mean_growth_iou"]
            best_thr = train_thr
            best_rep = rep
            best_state = cand_state
        print(
            f"[PT Iberia {args.arch}/{args.control_mode}] ep={epoch}/{args.epochs} src={cand_src} "
            f"thr={train_thr:.2f} loss={row['train_loss']:.4f} inc_iou={best_iou:.6f} pooled={rep['pooled_growth_iou']:.6f}",
            flush=True,
        )

    assert best_rep is not None and best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    ckpt_path = args.out_dir / f"best_pt_{args.arch}_{args.control_mode}.pt"
    torch.save(
        {
            "model": best_state,
            "arch": args.arch,
            "base_channels": int(args.base_channels),
            "in_channels": int(train_ds.in_channels),
            "threshold": float(best_thr),
            "cov_stats": train_ds.cov_stats,
            "use_zafm": train_ds.use_zafm,
        },
        ckpt_path,
    )
    if int(args.tta_views) > 1:
        best_thr = calibrate_pt_threshold_on_train(
            model, train_ds, device, tta_views=int(args.tta_views)
        )
        best_rep = evaluate_pt_val(
            model, val_ds, device, threshold=best_thr, tta_views=int(args.tta_views)
        )
    inf_controls: dict[str, Any] | None = None
    if args.run_inference_controls:
        inf_controls = {
            ctrl: evaluate_pt_val(
                model,
                val_ds,
                device,
                control_mode_override=ctrl,
                threshold=best_thr,
                tta_views=int(args.tta_views),
            )
            for ctrl in VALID_CONTROL_MODES
        }

    report = {
        "schema": "wfd_pt_iberia_subdaily_v1",
        "arch": args.arch,
        "control_mode": args.control_mode,
        "covariate_dropout": float(args.covariate_dropout),
        "use_zafm": train_ds.use_zafm,
        "use_lfmc": train_ds.use_lfmc,
        "in_channels": int(train_ds.in_channels),
        "tta_views": int(args.tta_views),
        "use_selling_loss": bool(args.arch == "decoupled_selling" or args.use_selling_loss_on_hj),
        "checkpoint_path": ckpt_path.name,
        "sealed_test_year": PT_SEALED_TEST_YEAR,
        "test_evaluated": False,
        "train_pairs": len(train_ds),
        "val_pairs": len(val_ds),
        "best_val": best_rep,
        "inference_controls": inf_controls,
        "history": history,
    }
    (args.out_dir / f"REPORT_pt_{args.arch}_{args.control_mode}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return 0


def _rebuild_single_horizon_track1(
    arch: str,
    *,
    base_channels: int,
    control_mode: ControlMode,
    covariate_dropout: float,
    in_channels: int = PT_IN_CHANNELS,
) -> torch.nn.Module:
    eff_phys = tuple(i for i in PT_PHYSICS_CHANNELS if 0 <= i < int(in_channels))
    if arch == "decoupled_selling":
        return DecoupledSellingHurdleNBNet(
            DecoupledSellingHurdleSpec(
                in_channels=int(in_channels),
                base_channels=base_channels,
                dx_m=200.0,
                horizons=(1.0,),
                weather_horizon_dim=PT_WEATHER_HORIZON_DIM,
                physics_feature_channels=eff_phys,
                covariate_dropout=covariate_dropout,
                control_mode=control_mode,
            )
        )
    spec = RHNBNetSpec(
        in_channels=int(in_channels),
        base_channels=base_channels,
        horizons=(1.0,),
        control_mode=control_mode,
        weather_horizon_dim=PT_WEATHER_HORIZON_DIM,
        physics_feature_channels=eff_phys,
        covariate_dropout=covariate_dropout,
    )
    if arch == "hj_nbnet":
        return HJNarrowBandNet(spec)
    return RandersHurdleNBNet(spec)


if __name__ == "__main__":
    raise SystemExit(main())
