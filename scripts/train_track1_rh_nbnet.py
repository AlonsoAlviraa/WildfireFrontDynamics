"""Train & evaluate Track 1 RH-NBNet / FireGraphNet (+1/+2/+3h) with sealed TEST guards.

Supports:
- Pretraining on staged PyroStack (12h FEDS + 1h RTMA/HRRR + 30m LANDFIRE,
  strictly filtered through `dataset_leakage_firewall_v1.json`).
- Fine-tuning & validation on real GOFER (`outputs/hourly_v1/`, 17 TRAIN / 5 VAL,
  comparing directly against `dormant6_1h_val_v1`: 0.096221 / 0.103221 / 0.114498)
  plus optional PT-FireSprd v2.0 + ZAFM 10m + LFMC (year 2024 sealed!).
- Mandatory `control_mode` ablation (`none`, `constant`, `shuffled`) per OpenReview Sep 2026.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, uniform_filter
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wildfire_front.ml.d4_vector_aug import (  # noqa: E402
    invert_spatial_d4,
    transform_sincos_channels_d4,
)
from wildfire_front.ml.decoupled_selling_hurdle import (  # noqa: E402
    DecoupledSellingHurdleLoss,
    DecoupledSellingHurdleNBNet,
    DecoupledSellingHurdleSpec,
)
from wildfire_front.ml.hourly_firegraph import FireGraphNet, FireGraphNetSpec  # noqa: E402
from wildfire_front.ml.hourly_front import features as causal_hourly_features  # noqa: E402
from wildfire_front.ml.hourly_randers_hurdle import (  # noqa: E402
    DecoupledRandersHurdleLoss,
    HJNarrowBandNet,
    RandersHurdleNBNet,
    RHNBNetSpec,
)
from wildfire_front.ml.physics_controls import VALID_CONTROL_MODES, ControlMode  # noqa: E402
from wildfire_front.ml.wsts_utae_ar_physics import ModelEMA  # noqa: E402

GOFER_TRAIN_FIRES: tuple[str, ...] = (
    "August Complex",
    "Bobcat",
    "CZU Lightning Complex",
    "Creek",
    "Dolan",
    "Glass",
    "July Complex",
    "Kincade",
    "LNU Lightning Complex",
    "North Complex",
    "Red Salmon Complex",
    "SCU Lightning Complex",
    "SQF Complex",
    "Slater and Devil",
    "W-5 Cold Springs",
    "Walker",
    "Zogg",
)
GOFER_VAL_FIRES: tuple[str, ...] = ("Antelope", "Beckwourth Complex", "Caldor", "Dixie", "Tamarack")
GOFER_SEALED_TEST_FIRES: tuple[str, ...] = (
    "KNP Complex",
    "McCash",
    "McFarland",
    "Monument",
    "River Complex",
    "Windy",
)
PT_SEALED_TEST_YEAR = 2024
VAL_LEADER_GROWTH_IOU: dict[int, float] = {1: 0.096221, 2: 0.103221, 3: 0.114498}


def _strip_year_prefix(event_name: str) -> str:
    parts = event_name.split("_", 1)
    if len(parts) == 2 and parts[0].isdigit():
        return parts[1]
    return event_name


def _norm_fire_name(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").split())


def assert_hourly_split_sealed(
    train_events: Sequence[str],
    val_events: Sequence[str],
    *,
    pt_years_used: Sequence[int] = (),
) -> None:
    """Abort immediately if any sealed GOFER TEST fire or PT 2024 year leaks into TRAIN/VAL."""
    sealed_norm = {_norm_fire_name(f) for f in GOFER_SEALED_TEST_FIRES}
    train_base = {_norm_fire_name(_strip_year_prefix(e)) for e in train_events if str(e).strip()}
    val_base = {_norm_fire_name(_strip_year_prefix(e)) for e in val_events if str(e).strip()}
    train_hits = {n for n in train_base if n in sealed_norm or any(s in n for s in sealed_norm)}
    val_hits = {n for n in val_base if n in sealed_norm or any(s in n for s in sealed_norm)}
    if train_hits or val_hits:
        raise RuntimeError(
            f"SEALED GOFER TEST VIOLATION: train={sorted(train_hits)}, val={sorted(val_hits)}"
        )
    if PT_SEALED_TEST_YEAR in set(pt_years_used):
        raise RuntimeError("SEALED PT-FireSprd 2024 TEST VIOLATION: 2024 cannot enter TRAIN/VAL")
    if train_base & val_base:
        raise RuntimeError(f"Data leakage between TRAIN and VAL fires: {train_base & val_base}")


def _mask_to_tsdf(
    target_mask: np.ndarray, *, resolution_m: float = 500.0, tau: float = 3.0
) -> np.ndarray:
    """Signed distance normalized in grid-pixel units, truncated to [-tau, tau]."""
    m = np.asarray(target_mask, dtype=bool)
    if not m.any():
        return np.full(m.shape, float(tau), dtype=np.float32)
    if m.all():
        return np.full(m.shape, -float(tau), dtype=np.float32)
    dist_out = distance_transform_edt(~m)
    dist_in = distance_transform_edt(m)
    # Use metric pixels normalized by 500m scale (1 pixel = 1.0 unit at 500m resolution)
    scale = float(resolution_m) / 500.0
    tsdf = np.clip((dist_out - dist_in) * scale, -float(tau), float(tau))
    return tsdf.astype(np.float32)


def _pad_feat_spatial(feat: np.ndarray, pad_h: int, pad_w: int) -> np.ndarray:
    """Pad [C, H, W] features with +3.0 on distance channels [:3] and 0.0 elsewhere (no fake 0km fronts)."""
    if pad_h == 0 and pad_w == 0:
        return feat
    top_d = np.pad(feat[:3], ((0, 0), (0, pad_h), (0, pad_w)), constant_values=3.0)
    if feat.shape[0] <= 3:
        return top_d
    rest = np.pad(feat[3:], ((0, 0), (0, pad_h), (0, pad_w)), constant_values=0.0)
    return np.concatenate((top_d, rest), axis=0)


def _pad_or_crop_case(
    feat: np.ndarray,
    current: np.ndarray,
    candidate: np.ndarray,
    targets: np.ndarray,
    target_tsdf: np.ndarray,
    *,
    crop_size: int | None,
    rng: np.random.Generator | None,
    mult: int = 4,
    extra_fields: tuple[np.ndarray, ...] = (),
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[int, int],
    tuple[np.ndarray, ...],
]:
    _, height, width = feat.shape
    extras = list(extra_fields)
    if crop_size is None:
        pad_h = (mult - height % mult) % mult
        pad_w = (mult - width % mult) % mult
        if pad_h or pad_w:
            feat = _pad_feat_spatial(feat, pad_h, pad_w)
            current = np.pad(current, ((0, pad_h), (0, pad_w)))
            candidate = np.pad(candidate, ((0, pad_h), (0, pad_w)))
            targets = np.pad(targets, ((0, 0), (0, pad_h), (0, pad_w)))
            target_tsdf = np.pad(target_tsdf, ((0, 0), (0, pad_h), (0, pad_w)), constant_values=3.0)
            extras = [np.pad(e, ((0, 0), (0, pad_h), (0, pad_w))) for e in extras]
        return feat, current, candidate, targets, target_tsdf, (height, width), tuple(extras)

    target_h = max(height, crop_size)
    target_w = max(width, crop_size)
    if target_h > height or target_w > width:
        ph, pw = target_h - height, target_w - width
        feat = _pad_feat_spatial(feat, ph, pw)
        current = np.pad(current, ((0, ph), (0, pw)))
        candidate = np.pad(candidate, ((0, ph), (0, pw)))
        targets = np.pad(targets, ((0, 0), (0, ph), (0, pw)))
        target_tsdf = np.pad(target_tsdf, ((0, 0), (0, ph), (0, pw)), constant_values=3.0)
        extras = [np.pad(e, ((0, 0), (0, ph), (0, pw))) for e in extras]
        height, width = target_h, target_w

    if height == crop_size and width == crop_size:
        return feat, current, candidate, targets, target_tsdf, (crop_size, crop_size), tuple(extras)

    # Bias crop center toward active perimeter + candidate ring
    growth = np.any((targets > 0.5) & (current[None] < 0.5), axis=0)
    anchor_mask = (
        growth if (rng is not None and growth.any() and rng.random() < 0.75) else current > 0.5
    )
    ys, xs = np.nonzero(anchor_mask)
    if len(ys) > 0 and rng is not None:
        idx = int(rng.integers(0, len(ys)))
        cy = int(ys[idx]) + int(rng.integers(-crop_size // 4, crop_size // 4 + 1))
        cx = int(xs[idx]) + int(rng.integers(-crop_size // 4, crop_size // 4 + 1))
        top = int(np.clip(cy - crop_size // 2, 0, height - crop_size))
        left = int(np.clip(cx - crop_size // 2, 0, width - crop_size))
    elif rng is not None:
        top = int(rng.integers(0, height - crop_size + 1))
        left = int(rng.integers(0, width - crop_size + 1))
    else:
        top = (height - crop_size) // 2
        left = (width - crop_size) // 2

    cropped_extras = tuple(e[:, top : top + crop_size, left : left + crop_size] for e in extras)
    return (
        feat[:, top : top + crop_size, left : left + crop_size],
        current[top : top + crop_size, left : left + crop_size],
        candidate[top : top + crop_size, left : left + crop_size],
        targets[:, top : top + crop_size, left : left + crop_size],
        target_tsdf[:, top : top + crop_size, left : left + crop_size],
        (crop_size, crop_size),
        cropped_extras,
    )


ENRICHED_IN_CHANNELS = 25
ENRICHED_PHYSICS_CHANNELS: tuple[int, ...] = tuple(range(11, 25))
WEATHER_HORIZON_DIM = 4


def _apply_d4_vec_tensor(
    x: torch.Tensor,
    vec_pairs: tuple[tuple[int, int], ...],
    op_idx: int,
) -> torch.Tensor:
    """Apply D4 dihedral symmetry to [C, H, W] or [B, C, H, W] with (vx, vy) image-space pairs."""
    if op_idx == 0:
        return x
    is_3d = x.ndim == 3
    work = x.unsqueeze(0).clone() if is_3d else x.clone()
    active_pairs = tuple((ix, iy) for ix, iy in vec_pairs if max(ix, iy) < work.shape[1])
    for _, iy in active_pairs:
        work[:, iy] = -work[:, iy]
    work = transform_sincos_channels_d4(work, active_pairs, op_idx)
    for _, iy in active_pairs:
        work[:, iy] = -work[:, iy]
    return work.squeeze(0) if is_3d else work


def _compute_gofer_cov_stats(
    cov_items: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, bool]],
) -> dict[str, float]:
    """Compute strictly TRAIN-split normalization stats for HRRR + SRTM covariates."""
    winds: list[float] = []
    tmps: list[float] = []
    rhs: list[float] = []
    vpds: list[float] = []
    elevs: list[np.ndarray] = []
    slopes: list[np.ndarray] = []
    ups_sq: list[np.ndarray] = []
    for terrain, upslope, w_3x5, w_valid in cov_items:
        elevs.append(terrain[0].reshape(-1))
        slopes.append(terrain[1].reshape(-1))
        ups_sq.append((upslope[0] * upslope[0] + upslope[1] * upslope[1]).reshape(-1))
        if w_valid:
            ws = np.hypot(w_3x5[:, 0], w_3x5[:, 1])
            winds.extend(float(v) for v in ws)
            tmps.extend(float(v) for v in w_3x5[:, 2])
            rhs.extend(float(v) for v in w_3x5[:, 3])
            vpds.extend(float(v) for v in w_3x5[:, 4])

    elev_all = np.concatenate(elevs) if elevs else np.zeros((1,), dtype=np.float32)
    slope_all = np.concatenate(slopes) if slopes else np.zeros((1,), dtype=np.float32)
    ups_all = np.concatenate(ups_sq) if ups_sq else np.zeros((1,), dtype=np.float32)
    wind_arr = np.asarray(winds, dtype=np.float32) if winds else np.zeros((1,), dtype=np.float32)
    tmp_arr = np.asarray(tmps, dtype=np.float32) if tmps else np.zeros((1,), dtype=np.float32)
    rh_arr = np.asarray(rhs, dtype=np.float32) if rhs else np.full((1,), 50.0, dtype=np.float32)
    vpd_arr = np.asarray(vpds, dtype=np.float32) if vpds else np.zeros((1,), dtype=np.float32)

    return {
        "wind_scale": max(1.0, float(np.sqrt(np.mean(wind_arr * wind_arr)))) if winds else 5.0,
        "slope_scale": max(0.05, float(np.sqrt(np.mean(ups_all)))),
        "tmp_mean": float(np.mean(tmp_arr)),
        "tmp_std": max(1.0, float(np.std(tmp_arr))),
        "rh_mean": float(np.mean(rh_arr)),
        "rh_std": max(5.0, float(np.std(rh_arr))),
        "vpd_mean": float(np.mean(vpd_arr)),
        "vpd_std": max(0.1, float(np.std(vpd_arr))),
        "elev_mean": float(np.mean(elev_all)),
        "elev_std": max(0.05, float(np.std(elev_all))),
        "slope_mean": float(np.mean(slope_all)),
        "slope_std": max(0.01, float(np.std(slope_all))),
    }


class GOFERHourlyDataset(Dataset[dict[str, Any]]):
    """Cached causal loader for GOFER `outputs/hourly_v1/` cases (TRAIN or VAL only)."""

    def __init__(
        self,
        dataset_root: Path,
        *,
        split: str,
        max_cases: int | None = None,
        crop_size: int | None = 96,
        augment_d4: bool = False,
        seed: int = 42,
        covariates_dir: Path | None = None,
        cov_stats: dict[str, float] | None = None,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError(f"GOFERHourlyDataset permits ONLY 'train' or 'val', got {split!r}")
        if covariates_dir is not None and split != "train" and cov_stats is None:
            raise ValueError(
                "VAL split MUST receive TRAIN-only cov_stats when covariates_dir is set"
            )
        manifest_path = dataset_root / "DATASET.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = [r for r in payload.get("cases", []) if r.get("split") == split]
        if max_cases is not None and max_cases > 0:
            # Deterministic evenly spaced slice covering diverse events & dormancy levels
            step = max(1, len(rows) // max_cases)
            rows = rows[::step][:max_cases]
        if not rows:
            raise ValueError(f"No {split!r} cases found under {manifest_path}")

        events = sorted({str(r.get("event", "")) for r in rows})
        if split == "train":
            assert_hourly_split_sealed(events, [])
        else:
            assert_hourly_split_sealed([], events)

        self.dataset_root = dataset_root
        self.rows = rows
        self.crop_size = crop_size
        self.augment_d4 = augment_d4
        self.rng = np.random.default_rng(seed)
        self.covariates_dir = covariates_dir

        base_items: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        raw_covs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]] = []
        for row in self.rows:
            cid = str(row["id"])
            with np.load(self.dataset_root / str(row["path"]), allow_pickle=False) as arr:
                history = arr["history"]
                targets = arr["targets"].astype(np.uint8)
                solar_hour = float(arr["solar_hour"])
            base, candidate = causal_hourly_features(history, resolution=500, solar_hour=solar_hour)
            feat = np.transpose(base, (2, 0, 1)).astype(np.float32)  # [11, H, W]
            # Robust normalization on distance channels (first 5 km channels)
            feat[:5] = np.clip(feat[:5] / 10.0, -3.0, 3.0)
            # 100% causal observed hourly spread-velocity proxy from t-1 -> t perimeter growth
            recent_disp = np.clip(base[:, :, 3], 0.0, 5.0)
            vx = uniform_filter(recent_disp * base[:, :, 5], size=7)
            vy = uniform_filter(recent_disp * base[:, :, 6], size=7)
            wind_proxy = np.clip(np.stack((vx, vy), axis=0), -2.0, 2.0).astype(np.float16)
            current = (history[-1] > 0).astype(np.uint8)
            cand_u8 = candidate.astype(np.uint8)
            tsdfs = np.stack(
                [_mask_to_tsdf(targets[h] > 0.5) for h in range(targets.shape[0])], axis=0
            )
            base_items.append(
                (
                    feat.astype(np.float16),
                    current,
                    cand_u8,
                    targets,
                    tsdfs.astype(np.float16),
                    wind_proxy,
                )
            )
            if self.covariates_dir is not None:
                cov_path = self.covariates_dir / split / f"{cid}.npz"
                if not cov_path.is_file():
                    raise FileNotFoundError(f"Missing enriched covariate file {cov_path}")
                with np.load(cov_path, allow_pickle=False) as carr:
                    terrain = carr["terrain"].astype(np.float32)
                    upslope = carr["upslope_xy"].astype(np.float32)
                    fuel4 = carr["fuel"][:4].astype(np.float32)
                    w_3x5 = carr["weather_3x5"].astype(np.float32)
                    w_valid = bool(int(np.asarray(carr["hrrr_valid"]).item()) > 0)
                if terrain.shape[-2:] != feat.shape[-2:]:
                    raise ValueError(
                        f"Covariate shape mismatch for {cid}: terrain={terrain.shape} vs feat={feat.shape}"
                    )
                raw_covs.append((terrain, upslope, fuel4, w_3x5, w_valid))

        self.cov_stats: dict[str, float] | None = None
        self._cache: list[tuple[Any, ...]] = []
        if self.covariates_dir is None:
            for item in base_items:
                self._cache.append(item)
        else:
            stats = (
                _compute_gofer_cov_stats([(t, u, w, v) for t, u, _, w, v in raw_covs])
                if cov_stats is None
                else dict(cov_stats)
            )
            self.cov_stats = stats
            for (feat11, current, cand_u8, targets, tsdfs, _), (
                terrain,
                upslope,
                fuel4,
                w_3x5,
                w_valid,
            ) in zip(base_items, raw_covs, strict=True):
                h_dim, w_dim = feat11.shape[-2:]
                w1_vec = np.zeros((2, h_dim, w_dim), dtype=np.float32)
                w1_scal = np.zeros((3, h_dim, w_dim), dtype=np.float32)
                wh_mat = np.zeros((3, WEATHER_HORIZON_DIM), dtype=np.float32)
                if w_valid:
                    w1_vec[0] = np.clip(w_3x5[0, 0] / stats["wind_scale"], -3.0, 3.0)
                    w1_vec[1] = np.clip(w_3x5[0, 1] / stats["wind_scale"], -3.0, 3.0)
                    w1_scal[0] = np.clip(
                        (w_3x5[0, 2] - stats["tmp_mean"]) / stats["tmp_std"], -4.0, 4.0
                    )
                    w1_scal[1] = np.clip(
                        (w_3x5[0, 3] - stats["rh_mean"]) / stats["rh_std"], -4.0, 4.0
                    )
                    w1_scal[2] = np.clip(
                        (w_3x5[0, 4] - stats["vpd_mean"]) / stats["vpd_std"], -4.0, 4.0
                    )
                    for h_i in range(3):
                        wh_mat[h_i, 0] = float(
                            np.clip(
                                np.hypot(w_3x5[h_i, 0], w_3x5[h_i, 1]) / stats["wind_scale"],
                                0.0,
                                4.0,
                            )
                        )
                        wh_mat[h_i, 1] = float(
                            np.clip(
                                (w_3x5[h_i, 2] - stats["tmp_mean"]) / stats["tmp_std"], -4.0, 4.0
                            )
                        )
                        wh_mat[h_i, 2] = float(
                            np.clip((w_3x5[h_i, 3] - stats["rh_mean"]) / stats["rh_std"], -4.0, 4.0)
                        )
                        wh_mat[h_i, 3] = float(
                            np.clip(
                                (w_3x5[h_i, 4] - stats["vpd_mean"]) / stats["vpd_std"], -4.0, 4.0
                            )
                        )
                valid_map = np.full((1, h_dim, w_dim), 1.0 if w_valid else 0.0, dtype=np.float32)
                elev_z = np.clip((terrain[0] - stats["elev_mean"]) / stats["elev_std"], -4.0, 4.0)
                slope_z = np.clip(
                    (terrain[1] - stats["slope_mean"]) / stats["slope_std"], -4.0, 4.0
                )
                ups_norm = np.clip(upslope / stats["slope_scale"], -3.0, 3.0)
                fuel_c = np.clip(fuel4, 0.0, 1.0)
                feat25 = np.concatenate(
                    (
                        feat11.astype(np.float32),
                        w1_vec,
                        w1_scal,
                        valid_map,
                        np.stack((elev_z, slope_z), axis=0),
                        ups_norm,
                        fuel_c,
                    ),
                    axis=0,
                )
                self._cache.append(
                    (
                        feat25.astype(np.float16),
                        current,
                        cand_u8,
                        targets,
                        tsdfs,
                        w1_vec.astype(np.float16),
                        ups_norm.astype(np.float16),
                        wh_mat.astype(np.float32),
                    )
                )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self._cache[index]
        has_cov = len(entry) == 8
        if has_cov:
            feat_h, cur_u, cand_u, tgt_u, tsdf_h, wind_h, slope_h, wh_mat = entry
            extras_in: tuple[np.ndarray, ...] = (
                wind_h.astype(np.float32),
                slope_h.astype(np.float32),
            )
        else:
            feat_h, cur_u, cand_u, tgt_u, tsdf_h, wind_h = entry
            wh_mat = None
            extras_in = (wind_h.astype(np.float32),)
        feat, current, cand, targets, tsdfs, orig_hw, extras_out = _pad_or_crop_case(
            feat_h.astype(np.float32),
            cur_u.astype(np.float32),
            cand_u.astype(np.float32),
            tgt_u.astype(np.float32),
            tsdf_h.astype(np.float32),
            crop_size=self.crop_size,
            rng=self.rng if self.crop_size is not None else None,
            extra_fields=extras_in,
        )
        feat_t = torch.from_numpy(feat.copy())
        cur_t = torch.from_numpy(current.copy()).unsqueeze(0)
        cand_t = torch.from_numpy(cand.copy()).unsqueeze(0)
        tgt_t = torch.from_numpy(targets.copy())
        tsdf_t = torch.from_numpy(tsdfs.copy())
        wind_t = torch.from_numpy(extras_out[0].copy())
        slope_t = torch.from_numpy(extras_out[1].copy()) if has_cov else None

        if self.augment_d4:
            op_idx = int(self.rng.integers(0, 8))
            feat_pairs: tuple[tuple[int, int], ...] = (
                ((5, 6), (11, 12), (19, 20)) if feat_t.shape[0] >= 21 else ((5, 6),)
            )
            feat_t = _apply_d4_vec_tensor(feat_t, feat_pairs, op_idx)
            wind_t = _apply_d4_vec_tensor(wind_t, ((0, 1),), op_idx)
            if slope_t is not None:
                slope_t = _apply_d4_vec_tensor(slope_t, ((0, 1),), op_idx)
            cur_t = transform_sincos_channels_d4(cur_t.unsqueeze(0), (), op_idx).squeeze(0)
            cand_t = transform_sincos_channels_d4(cand_t.unsqueeze(0), (), op_idx).squeeze(0)
            tgt_t = transform_sincos_channels_d4(tgt_t.unsqueeze(0), (), op_idx).squeeze(0)
            tsdf_t = transform_sincos_channels_d4(tsdf_t.unsqueeze(0), (), op_idx).squeeze(0)

        growth = torch.clamp(tgt_t - cur_t, min=0.0, max=1.0)
        out_item: dict[str, Any] = {
            "features": feat_t,
            "current": cur_t,
            "candidate": cand_t,
            "target_full": tgt_t,
            "target_growth": growth,
            "target_tsdf": tsdf_t,
            "wind_xy": wind_t,
            "orig_h": orig_hw[0],
            "orig_w": orig_hw[1],
            "case_id": str(self.rows[index]["id"]),
        }
        if slope_t is not None and wh_mat is not None:
            out_item["slope_xy"] = slope_t
            out_item["weather_horizon"] = torch.from_numpy(wh_mat.copy())
        return out_item


def _align_raster_stack(
    path: Path,
    *,
    dst_shape: tuple[int, int],
    dst_tf: Any,
    dst_crs: Any,
    static_single_band: bool = False,
) -> np.ndarray:
    """Reproject all causal bands [T_bands, H, W] (or band 1 if static) cleanly."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    if not path.is_file():
        return np.zeros((1, dst_shape[0], dst_shape[1]), dtype=np.float32)
    with rasterio.open(path) as src:
        count = 1 if static_single_band else max(1, int(src.count))
        out = np.zeros((count, dst_shape[0], dst_shape[1]), dtype=np.float32)
        for b_idx in range(1, count + 1):
            reproject(
                source=rasterio.band(src, b_idx),
                destination=out[b_idx - 1],
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_tf,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
            )
    return np.nan_to_num(out, nan=0.0)


def _causal_band_index(n_bands: int, t_idx: int, n_farea: int) -> int:
    """Select causal band index at step t_idx without reading future bands."""
    if n_bands <= 1:
        return 0
    if n_bands == n_farea:
        return min(n_bands - 1, max(0, t_idx))
    if n_bands >= n_farea * 10:
        return min(n_bands - 1, max(0, t_idx * 12))
    return min(n_bands - 1, max(0, (t_idx * n_bands) // max(1, n_farea)))


class PyroStackSubDailyDataset(Dataset[dict[str, Any]]):
    """Sub-daily 12h FEDS + causal RTMA wind/slope + 30m LANDFIRE loader filtered by firewall."""

    def __init__(
        self,
        pyrostack_root: Path,
        *,
        firewall_json: Path | None = None,
        max_samples: int | None = None,
        crop_size: int = 96,
        seed: int = 42,
    ) -> None:
        import rasterio

        self.crop_size = crop_size
        self.rng = np.random.default_rng(seed)
        allowed_ids: set[str] | None = None
        if firewall_json is not None and firewall_json.is_file():
            fw = json.loads(firewall_json.read_text(encoding="utf-8"))
            allowed_ids = set(fw.get("allowed_pyrostack_event_ids", []))

        self._samples: list[
            tuple[
                np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
            ]
        ] = []
        fire_dirs = sorted(
            p for p in pyrostack_root.rglob("*") if p.is_dir() and (p / "fire_times.csv").is_file()
        )
        for fdir in fire_dirs:
            if max_samples is not None and len(self._samples) >= max_samples:
                break
            if allowed_ids is not None and fdir.name not in allowed_ids:
                continue
            farea_path = fdir / "fire_spread" / "farea.tif"
            if not farea_path.is_file():
                continue
            with rasterio.open(farea_path) as dst_src:
                farea = dst_src.read().astype(np.float32)  # [T_feds, H, W]
                dst_shape = (dst_src.height, dst_src.width)
                dst_tf = dst_src.transform
                dst_crs = dst_src.crs
            n_farea = int(farea.shape[0])
            if n_farea < 4 or dst_shape[0] < 8 or dst_shape[1] < 8:
                continue

            ws_all = _align_raster_stack(
                fdir / "high_res_climate" / "ws.tif",
                dst_shape=dst_shape,
                dst_tf=dst_tf,
                dst_crs=dst_crs,
            )
            wd_all = _align_raster_stack(
                fdir / "high_res_climate" / "wd.tif",
                dst_shape=dst_shape,
                dst_tf=dst_tf,
                dst_crs=dst_crs,
            )
            aspect = _align_raster_stack(
                fdir / "veg_fm_topo" / "aspect.tif",
                dst_shape=dst_shape,
                dst_tf=dst_tf,
                dst_crs=dst_crs,
                static_single_band=True,
            )[0]
            slope = _align_raster_stack(
                fdir / "veg_fm_topo" / "slope.tif",
                dst_shape=dst_shape,
                dst_tf=dst_tf,
                dst_crs=dst_crs,
                static_single_band=True,
            )[0]
            a_rad = np.deg2rad(aspect)
            s_scale = np.clip(slope / 45.0, 0.0, 2.0)
            # aspect is downslope azimuth (0=N/up); upslope is (-sin, +cos) in image coords (+x=E, +y=S)
            slope_xy = np.stack((-np.sin(a_rad) * s_scale, np.cos(a_rad) * s_scale), axis=0).astype(
                np.float16
            )

            for t_idx in range(2, n_farea - 1):
                if max_samples is not None and len(self._samples) >= max_samples:
                    break
                hist = farea[t_idx - 2 : t_idx + 1] > 0.5
                if not all(bool(hist[k].any()) for k in range(3)):
                    continue
                ws_t = ws_all[_causal_band_index(ws_all.shape[0], t_idx, n_farea)]
                wd_t = wd_all[_causal_band_index(wd_all.shape[0], t_idx, n_farea)]
                w_rad = np.deg2rad(wd_t)
                w_scale = np.clip(ws_t / 25.0, 0.0, 2.0)
                # wd is meteorological FROM azimuth; blowing TO is (-sin, +cos) in image coords
                wind_xy_t = np.stack(
                    (-np.sin(w_rad) * w_scale, np.cos(w_rad) * w_scale), axis=0
                ).astype(np.float16)

                base, cand = causal_hourly_features(hist, resolution=300, solar_hour=12.0)
                feat = np.transpose(base, (2, 0, 1)).astype(np.float32)
                feat[:5] = np.clip(feat[:5] / 10.0, -3.0, 3.0)
                tgt = (farea[t_idx + 1 : t_idx + 2] > 0.5).astype(np.uint8)
                tgt_3 = np.repeat(tgt, 3, axis=0)
                # Pixel-unit TSDF matching DifferentiableRandersEikonal (dx=1.0 grid units)
                tsdf_3 = np.repeat(_mask_to_tsdf(tgt[0] > 0.5, resolution_m=500.0)[None], 3, axis=0)
                cur = hist[-1].astype(np.uint8)
                self._samples.append(
                    (
                        feat.astype(np.float16),
                        cur,
                        cand.astype(np.uint8),
                        tgt_3,
                        tsdf_3.astype(np.float16),
                        wind_xy_t,
                        slope_xy,
                    )
                )

        if not self._samples:
            raise RuntimeError(
                f"No valid PyroStack pretraining samples built from {pyrostack_root}"
            )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        feat_h, cur_u, cand_u, tgt_u, tsdf_h, wind_h, slope_h = self._samples[index]
        feat_p, cur_p, cand_p, tgt_p, tsdf_p, orig_hw, extras = _pad_or_crop_case(
            feat_h.astype(np.float32),
            cur_u.astype(np.float32),
            cand_u.astype(np.float32),
            tgt_u.astype(np.float32),
            tsdf_h.astype(np.float32),
            crop_size=self.crop_size,
            rng=self.rng,
            extra_fields=(wind_h.astype(np.float32), slope_h.astype(np.float32)),
        )
        w_out, s_out = extras
        cur_t = torch.from_numpy(cur_p.copy()).unsqueeze(0)
        tgt_t = torch.from_numpy(tgt_p.copy())
        return {
            "features": torch.from_numpy(feat_p.copy()),
            "current": cur_t,
            "candidate": torch.from_numpy(cand_p.copy()).unsqueeze(0),
            "target_full": tgt_t,
            "target_growth": torch.clamp(tgt_t - cur_t, min=0.0, max=1.0),
            "target_tsdf": torch.from_numpy(tsdf_p.copy()),
            "wind_xy": torch.from_numpy(w_out.copy()),
            "slope_xy": torch.from_numpy(s_out.copy()),
            "orig_h": orig_hw[0],
            "orig_w": orig_hw[1],
        }


def build_track1_model(
    arch: str,
    *,
    in_channels: int = 11,
    base_channels: int = 24,
    eikonal_iters: int = 24,
    control_mode: ControlMode = "none",
    weather_horizon_dim: int = 0,
    physics_feature_channels: tuple[int, ...] = (),
    covariate_dropout: float = 0.0,
    eikonal_solver_mode: str = "compass8",
    hurdle_weather_residual_gate: bool = False,
) -> torch.nn.Module:
    if arch == "rh_nbnet":
        return RandersHurdleNBNet(
            RHNBNetSpec(
                in_channels=in_channels,
                base_channels=base_channels,
                eikonal_iters=eikonal_iters,
                control_mode=control_mode,
                weather_horizon_dim=weather_horizon_dim,
                physics_feature_channels=physics_feature_channels,
                covariate_dropout=covariate_dropout,
                eikonal_solver_mode=eikonal_solver_mode,
                hurdle_weather_residual_gate=hurdle_weather_residual_gate,
            )
        )
    if arch == "hj_nbnet":
        return HJNarrowBandNet(
            RHNBNetSpec(
                in_channels=in_channels,
                base_channels=base_channels,
                eikonal_iters=eikonal_iters,
                control_mode=control_mode,
                weather_horizon_dim=weather_horizon_dim,
                physics_feature_channels=physics_feature_channels,
                covariate_dropout=covariate_dropout,
            )
        )
    if arch == "firegraph":
        return FireGraphNet(
            FireGraphNetSpec(
                in_channels=in_channels,
                hidden_dim=max(32, base_channels * 2),
                control_mode=control_mode,
            )
        )
    if arch == "decoupled_selling":
        return DecoupledSellingHurdleNBNet(
            DecoupledSellingHurdleSpec(
                in_channels=in_channels,
                base_channels=base_channels,
                dx_m=2000.0,
                horizons=(1.0, 2.0, 3.0),
                weather_horizon_dim=weather_horizon_dim,
                physics_feature_channels=physics_feature_channels,
                eikonal_iters=eikonal_iters,
                covariate_dropout=covariate_dropout,
                control_mode=control_mode,
            )
        )
    raise ValueError(f"Unsupported Track 1 architecture {arch!r}")


def _apply_d4_track1_batch(
    feats: torch.Tensor,
    cur: torch.Tensor,
    cand: torch.Tensor,
    wind: torch.Tensor,
    op_idx: int,
    slope: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if op_idx == 0:
        return feats, cur, cand, wind, slope
    feat_pairs: tuple[tuple[int, int], ...] = (
        ((5, 6), (11, 12), (19, 20)) if feats.shape[1] >= 21 else ((5, 6),)
    )
    f_w = _apply_d4_vec_tensor(feats, feat_pairs, op_idx)
    w_w = _apply_d4_vec_tensor(wind, ((0, 1),), op_idx)
    s_w = _apply_d4_vec_tensor(slope, ((0, 1),), op_idx) if slope is not None else None
    c_w = transform_sincos_channels_d4(cur, (), op_idx)
    ca_w = transform_sincos_channels_d4(cand, (), op_idx)
    return f_w, c_w, ca_w, w_w, s_w


@torch.no_grad()
def evaluate_gofer_val(
    model: torch.nn.Module | Sequence[torch.nn.Module],
    val_ds: Sequence[dict[str, Any]] | GOFERHourlyDataset,
    device: torch.device,
    *,
    p_threshold: float = 0.45,
    thresholds: Sequence[float] | None = None,
    val_batch_size: int = 8,
    tta_views: int = 1,
    control_mode_override: ControlMode | None = None,
) -> dict[str, Any]:
    """Evaluate pooled GOFER VAL growth_iou on native uncropped resolutions with batched GPU forward passes."""
    del p_threshold
    models = list(model) if isinstance(model, (list, tuple, torch.nn.ModuleList)) else [model]
    was_training = [m.training for m in models]
    for m in models:
        m.eval()
    thr_list = (
        tuple(float(t) for t in thresholds)
        if thresholds is not None
        else (0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.55)
    )
    use_bf16 = device.type == "cuda"
    val_bs = max(1, int(val_batch_size))
    n_views = max(1, min(8, int(tta_views)))
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        stats: dict[float, dict[str, Any]] = {
            t: {
                "inter": {1: 0, 2: 0, 3: 0},
                "union": {1: 0, 2: 0, 3: 0},
                "zero_pred_active": {1: 0, 2: 0, 3: 0},
                "active_origins": {1: 0, 2: 0, 3: 0},
                "dormant_fp_px": {1: 0, 2: 0, 3: 0},
                "dormant_correct": {1: 0, 2: 0, 3: 0},
                "dormant_total": {1: 0, 2: 0, 3: 0},
                "case_ious": {1: [], 2: [], 3: []},
            }
            for t in thr_list
        }

        n_cases = len(val_ds)
        indexed_items: list[tuple[int, dict[str, Any]]] = []
        for idx in range(n_cases):
            it = val_ds[idx]
            h_i = int(it.get("orig_h", it["features"].shape[1]))
            w_i = int(it.get("orig_w", it["features"].shape[2]))
            indexed_items.append((h_i * w_i, it))
        indexed_items.sort(key=lambda pair: pair[0])

        chunks: list[list[dict[str, Any]]] = []
        pos = 0
        while pos < n_cases:
            first_area, first_it = indexed_items[pos]
            area_budget = max(val_bs * 160 * 160, first_area)
            chunk: list[dict[str, Any]] = [first_it]
            chunk_max_h = int(first_it["features"].shape[1])
            chunk_max_w = int(first_it["features"].shape[2])
            pos += 1
            while pos < n_cases and len(chunk) < val_bs:
                _, cand_it = indexed_items[pos]
                cand_h = max(chunk_max_h, int(cand_it["features"].shape[1]))
                cand_w = max(chunk_max_w, int(cand_it["features"].shape[2]))
                if (len(chunk) + 1) * cand_h * cand_w > area_budget:
                    break
                chunk.append(cand_it)
                chunk_max_h = cand_h
                chunk_max_w = cand_w
                pos += 1
            chunks.append(chunk)

        for chunk_idx, chunk in enumerate(chunks):
            bs = len(chunk)
            in_ch = int(chunk[0]["features"].shape[0])
            raw_max_h = max(int(it["features"].shape[1]) for it in chunk)
            raw_max_w = max(int(it["features"].shape[2]) for it in chunk)
            pad_h = ((raw_max_h + 3) // 4) * 4
            pad_w = ((raw_max_w + 3) // 4) * 4

            feats_b = torch.zeros((bs, in_ch, pad_h, pad_w), dtype=torch.float32)
            feats_b[:, : min(3, in_ch)] = 3.0
            cur_b = torch.zeros((bs, 1, pad_h, pad_w), dtype=torch.float32)
            cand_b = torch.zeros((bs, 1, pad_h, pad_w), dtype=torch.float32)
            wind_b = torch.zeros((bs, 2, pad_h, pad_w), dtype=torch.float32)
            has_slope = all("slope_xy" in it for it in chunk)
            slope_b = torch.zeros((bs, 2, pad_h, pad_w), dtype=torch.float32) if has_slope else None
            has_wh = all("weather_horizon" in it for it in chunk)
            wh_b = (
                torch.stack([it["weather_horizon"] for it in chunk], dim=0).to(dtype=torch.float32)
                if has_wh
                else None
            )
            for b_i, it in enumerate(chunk):
                hi, wi = int(it["features"].shape[1]), int(it["features"].shape[2])
                feats_b[b_i, :, :hi, :wi] = it["features"]
                cur_b[b_i, :, :hi, :wi] = it["current"]
                cand_b[b_i, :, :hi, :wi] = it["candidate"]
                if "wind_xy" in it:
                    wind_b[b_i, :, :hi, :wi] = it["wind_xy"]
                if slope_b is not None:
                    slope_b[b_i, :, :hi, :wi] = it["slope_xy"]

            feats_dev = feats_b.to(device, non_blocking=True)
            cur_dev = cur_b.to(device, non_blocking=True)
            cand_dev = cand_b.to(device, non_blocking=True)
            wind_dev = wind_b.to(device, non_blocking=True)
            slope_dev = slope_b.to(device, non_blocking=True) if slope_b is not None else None
            wh_dev = wh_b.to(device, non_blocking=True) if wh_b is not None else None
            prob_acc: torch.Tensor | None = None
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                for op_idx in range(n_views):
                    f_v, c_v, ca_v, w_v, s_v = _apply_d4_track1_batch(
                        feats_dev, cur_dev, cand_dev, wind_dev, op_idx, slope=slope_dev
                    )
                    for mod in models:
                        extra_kw: dict[str, Any] = {}
                        if isinstance(mod, (RandersHurdleNBNet, DecoupledSellingHurdleNBNet)):
                            if wh_dev is not None:
                                extra_kw["weather_horizon"] = wh_dev
                            if control_mode_override is not None:
                                extra_kw["control_mode_override"] = control_mode_override
                            eff_eval_ctrl = (
                                control_mode_override
                                if control_mode_override is not None
                                else mod.spec.control_mode
                            )
                            if eff_eval_ctrl == "constant":
                                extra_kw["neutral_constant_ctrl"] = True
                        out = mod(
                            f_v,
                            c_v,
                            ca_v,
                            wind_xy=w_v,
                            slope_xy=s_v,
                            control_seed=1337 + chunk_idx,
                            **extra_kw,
                        )
                        p_v = out["marginal_prob"].float()
                        if op_idx != 0:
                            p_v = invert_spatial_d4(p_v, op_idx)
                        prob_acc = p_v if prob_acc is None else (prob_acc + p_v)
            assert prob_acc is not None
            probs_b = (prob_acc / float(n_views * len(models))).detach().cpu().numpy()

            for b_i, it in enumerate(chunk):
                h0, w0 = int(it["orig_h"]), int(it["orig_w"])
                probs = probs_b[b_i, :, :h0, :w0]
                cur_np = (it["current"][0, :h0, :w0].numpy()) > 0.5
                not_cur = ~cur_np
                tgt_np = (it["target_full"][:, :h0, :w0].numpy()) > 0.5

                for k, h_hr in enumerate((1, 2, 3)):
                    tgt_g = tgt_np[k] & not_cur
                    is_active_gt = bool(tgt_np[k].any() and tgt_g.any())
                    tgt_g_cnt = int(np.count_nonzero(tgt_g)) if is_active_gt else 0
                    prob_k = probs[k]
                    for thr in thr_list:
                        st = stats[thr]
                        pred_growth = (prob_k >= thr) & not_cur
                        if is_active_gt:
                            st["active_origins"][h_hr] += 1
                            pred_cnt = int(np.count_nonzero(pred_growth))
                            if pred_cnt == 0:
                                st["zero_pred_active"][h_hr] += 1
                                st["union"][h_hr] += tgt_g_cnt
                                st["case_ious"][h_hr].append(0.0)
                            else:
                                inter_k = int(np.count_nonzero(pred_growth & tgt_g))
                                union_k = int(np.count_nonzero(pred_growth | tgt_g))
                                st["inter"][h_hr] += inter_k
                                st["union"][h_hr] += union_k
                                st["case_ious"][h_hr].append(
                                    float(inter_k / union_k) if union_k > 0 else 0.0
                                )
                        else:
                            fp_px = int(np.count_nonzero(pred_growth))
                            st["dormant_total"][h_hr] += 1
                            st["dormant_fp_px"][h_hr] += fp_px
                            if fp_px == 0:
                                st["dormant_correct"][h_hr] += 1

        pooled_iou: dict[int, float] = {}
        mean_case_iou: dict[int, float] = {}
        active_origins: dict[int, int] = {}
        zero_pred_active: dict[int, int] = {}
        dormant_accuracy: dict[int, float] = {}
        dormant_fp_pixels: dict[int, int] = {}
        thresholds_by_horizon: dict[int, float] = {}

        for h_hr in (1, 2, 3):
            best_h_thr = thr_list[0]
            best_h_iou = -1.0
            for thr in thr_list:
                st_t = stats[thr]
                u_h = st_t["union"][h_hr]
                iou_h = (st_t["inter"][h_hr] / u_h) if u_h > 0 else 0.0
                if iou_h > best_h_iou:
                    best_h_iou = iou_h
                    best_h_thr = thr
            st_best = stats[best_h_thr]
            thresholds_by_horizon[h_hr] = best_h_thr
            pooled_iou[h_hr] = best_h_iou
            mean_case_iou[h_hr] = (
                float(np.mean(st_best["case_ious"][h_hr])) if st_best["case_ious"][h_hr] else 0.0
            )
            active_origins[h_hr] = st_best["active_origins"][h_hr]
            zero_pred_active[h_hr] = st_best["zero_pred_active"][h_hr]
            d_tot = st_best["dormant_total"][h_hr]
            dormant_accuracy[h_hr] = (
                float(st_best["dormant_correct"][h_hr] / d_tot) if d_tot > 0 else 1.0
            )
            dormant_fp_pixels[h_hr] = st_best["dormant_fp_px"][h_hr]

        dormant_guarded_iou: dict[int, float] = {}
        for h_hr in (1, 2, 3):
            best_g_iou = 0.0
            for thr in thr_list:
                st_t = stats[thr]
                d_tot_t = st_t["dormant_total"][h_hr]
                d_acc_t = float(st_t["dormant_correct"][h_hr] / d_tot_t) if d_tot_t > 0 else 1.0
                if d_acc_t >= 0.85 and st_t["union"][h_hr] > 0:
                    best_g_iou = max(best_g_iou, float(st_t["inter"][h_hr] / st_t["union"][h_hr]))
            dormant_guarded_iou[h_hr] = best_g_iou

        return {
            "pooled_growth_iou": pooled_iou,
            "dormant_guarded_iou": dormant_guarded_iou,
            "mean_case_growth_iou": mean_case_iou,
            "active_origins": active_origins,
            "zero_pred_active_origins": zero_pred_active,
            "dormant_accuracy": dormant_accuracy,
            "dormant_fp_pixels": dormant_fp_pixels,
            "beats_dormant6_all_horizons": all(
                pooled_iou[h] > VAL_LEADER_GROWTH_IOU[h] for h in (1, 2, 3)
            ),
            "thresholds_by_horizon": thresholds_by_horizon,
            "threshold": dict(thresholds_by_horizon),
        }
    finally:
        for m, wt in zip(models, was_training, strict=True):
            m.train(wt)


def _evaluate_inference_controls(
    model: torch.nn.Module | Sequence[torch.nn.Module],
    val_ds: Sequence[dict[str, Any]] | GOFERHourlyDataset,
    device: torch.device,
    *,
    eval_tta: int = 1,
) -> dict[str, Any]:
    """Run level-matched inference-only physics controls on identical frozen model weights."""
    models = list(model) if isinstance(model, (list, tuple, torch.nn.ModuleList)) else [model]
    for m in models:
        if not isinstance(m, (RandersHurdleNBNet, DecoupledSellingHurdleNBNet)):
            raise ValueError(
                "Inference-only control_mode_override requires RandersHurdleNBNet or DecoupledSellingHurdleNBNet"
            )

    def _run_for_tta(n_tta: int) -> dict[str, Any]:
        by_mode: dict[str, Any] = {}
        for ctrl in VALID_CONTROL_MODES:
            res = evaluate_gofer_val(
                model,
                val_ds,
                device,
                val_batch_size=8,
                tta_views=n_tta,
                control_mode_override=ctrl,
            )
            iou = {str(h): float(res["pooled_growth_iou"][h]) for h in (1, 2, 3)}
            by_mode[ctrl] = {
                "pooled_growth_iou": iou,
                "mean_growth_iou": float(np.mean([iou["1"], iou["2"], iou["3"]])),
                "zero_pred_active_origins": {
                    str(k): int(v) for k, v in res["zero_pred_active_origins"].items()
                },
                "dormant_accuracy": {str(k): float(v) for k, v in res["dormant_accuracy"].items()},
                "beats_dormant6_all_horizons": bool(res["beats_dormant6_all_horizons"]),
            }
        none_iou = by_mode["none"]["pooled_growth_iou"]
        deltas = {
            f"delta_none_minus_{ctrl}": {
                h: round(none_iou[h] - by_mode[ctrl]["pooled_growth_iou"][h], 6)
                for h in ("1", "2", "3")
            }
            for ctrl in ("constant", "shuffled")
        }
        return {"modes": by_mode, "deltas": deltas}

    payload: dict[str, Any] = {"single_view": _run_for_tta(1)}
    if int(eval_tta) > 1:
        payload["tta_views"] = int(eval_tta)
        payload["tta"] = _run_for_tta(int(eval_tta))
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Track 1 RH-NBNet / FireGraphNet")
    parser.add_argument("--data-root", type=Path, default=ROOT / "outputs" / "hourly_v1")
    parser.add_argument("--covariates-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "track1_rh_nbnet_dev")
    parser.add_argument(
        "--arch",
        choices=("rh_nbnet", "hj_nbnet", "firegraph", "decoupled_selling"),
        default="rh_nbnet",
    )
    parser.add_argument("--eikonal-solver", choices=("compass8", "selling20"), default="compass8")
    parser.add_argument("--control-mode", choices=VALID_CONTROL_MODES, default="none")
    parser.add_argument("--covariate-dropout", type=float, default=0.0)
    parser.add_argument("--hurdle-pos-weight", type=float, default=1.4)
    parser.add_argument("--w-upwind", type=float, default=0.0)
    parser.add_argument("--hurdle-weather-gate", action="store_true")
    parser.add_argument("--eval-ensemble-ckpts", nargs="*", type=Path, default=())
    parser.add_argument("--run-inference-controls", action="store_true")
    parser.add_argument("--eval-only-ckpt", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-size", type=int, default=96)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--eikonal-iters", type=int, default=24)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-2)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--ema-decay", type=float, default=0.992)
    parser.add_argument("--eval-tta", type=int, default=4)
    parser.add_argument("--dry-run-max-cases", type=int, default=None)
    parser.add_argument("--pretrain-pyrostack-dir", type=Path, default=None)
    parser.add_argument("--pretrain-save-ckpt", type=Path, default=None)
    parser.add_argument("--pretrain-load-ckpt", type=Path, default=None)
    parser.add_argument("--firewall-json", type=Path, default=None)
    parser.add_argument("--pretrain-epochs", type=int, default=3)
    parser.add_argument("--pretrain-max-samples", type=int, default=600)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    if args.covariates_dir is not None and args.pretrain_pyrostack_dir is not None:
        raise ValueError(
            "--pretrain-pyrostack-dir (11ch) cannot be combined with --covariates-dir (25ch)"
        )

    is_enriched = args.covariates_dir is not None
    if args.eval_ensemble_ckpts:
        ens_models: list[torch.nn.Module] = []
        ckpt_names: list[str] = []
        ckpt_cov = None
        for c_path in args.eval_ensemble_ckpts:
            if not c_path.is_file():
                raise FileNotFoundError(f"Missing ensemble checkpoint: {c_path}")
            ck = torch.load(c_path, map_location=device, weights_only=True)
            ck_args = ck.get("args", {}) if isinstance(ck, dict) else {}
            arch_c = str(ck_args.get("arch", args.arch))
            bc_c = int(ck_args.get("base_channels", args.base_channels))
            iters_c = int(ck_args.get("eikonal_iters", args.eikonal_iters))
            sol_c = str(ck_args.get("eikonal_solver", args.eikonal_solver))
            hgate_c = bool(
                str(ck_args.get("hurdle_weather_gate", args.hurdle_weather_gate)).lower() == "true"
                if not isinstance(ck_args.get("hurdle_weather_gate"), bool)
                else ck_args.get("hurdle_weather_gate")
            )
            mod_c = build_track1_model(
                arch_c,
                in_channels=ENRICHED_IN_CHANNELS if is_enriched else 11,
                base_channels=bc_c,
                eikonal_iters=iters_c,
                control_mode=args.control_mode,
                weather_horizon_dim=WEATHER_HORIZON_DIM if is_enriched else 0,
                physics_feature_channels=ENRICHED_PHYSICS_CHANNELS if is_enriched else (),
                covariate_dropout=0.0,
                eikonal_solver_mode=sol_c,
                hurdle_weather_residual_gate=hgate_c,
            ).to(device)
            mod_c.load_state_dict(ck["model"])
            mod_c.eval()
            ens_models.append(mod_c)
            ckpt_names.append(str(c_path))
            if ckpt_cov is None and isinstance(ck, dict):
                ckpt_cov = ck.get("cov_stats")
        if is_enriched and ckpt_cov is None:
            tmp_tr = GOFERHourlyDataset(
                args.data_root,
                split="train",
                max_cases=args.dry_run_max_cases,
                crop_size=args.crop_size,
                augment_d4=False,
                seed=args.seed,
                covariates_dir=args.covariates_dir,
                cov_stats=None,
            )
            ckpt_cov = tmp_tr.cov_stats
        val_ds = GOFERHourlyDataset(
            args.data_root,
            split="val",
            max_cases=args.dry_run_max_cases,
            crop_size=None,
            augment_d4=False,
            seed=args.seed + 1,
            covariates_dir=args.covariates_dir,
            cov_stats=ckpt_cov,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        tta_res = evaluate_gofer_val(
            ens_models, val_ds, device, val_batch_size=8, tta_views=int(args.eval_tta)
        )
        inf_ctrl = (
            _evaluate_inference_controls(ens_models, val_ds, device, eval_tta=int(args.eval_tta))
            if args.run_inference_controls
            else None
        )
        ens_rep = {
            "schema": "wfd_track1_gofer_ensemble_v1",
            "checkpoints": ckpt_names,
            "tta_views": int(args.eval_tta),
            "test_evaluated": False,
            "best_val_tta_metrics": tta_res,
            "inference_only_controls": inf_ctrl,
        }
        (args.out_dir / "REPORT_gofer_ensemble.json").write_text(
            json.dumps(ens_rep, indent=2, default=str) + "\n", encoding="utf-8"
        )
        return 0

    model = build_track1_model(
        args.arch,
        in_channels=ENRICHED_IN_CHANNELS if is_enriched else 11,
        base_channels=args.base_channels,
        eikonal_iters=args.eikonal_iters,
        control_mode=args.control_mode,
        weather_horizon_dim=WEATHER_HORIZON_DIM if is_enriched else 0,
        physics_feature_channels=ENRICHED_PHYSICS_CHANNELS if is_enriched else (),
        covariate_dropout=float(args.covariate_dropout),
        eikonal_solver_mode=args.eikonal_solver,
        hurdle_weather_residual_gate=bool(args.hurdle_weather_gate),
    ).to(device)
    if args.eval_only_ckpt is not None:
        if not args.eval_only_ckpt.is_file():
            raise FileNotFoundError(f"Missing eval checkpoint: {args.eval_only_ckpt}")
        eval_ckpt = torch.load(args.eval_only_ckpt, map_location=device, weights_only=True)
        ckpt_state = (
            eval_ckpt["model"]
            if isinstance(eval_ckpt, dict) and "model" in eval_ckpt
            else eval_ckpt
        )
        model.load_state_dict(ckpt_state)
        ckpt_cov = eval_ckpt.get("cov_stats") if isinstance(eval_ckpt, dict) else None
        if is_enriched and ckpt_cov is None:
            tmp_train = GOFERHourlyDataset(
                args.data_root,
                split="train",
                max_cases=args.dry_run_max_cases,
                crop_size=args.crop_size,
                augment_d4=False,
                seed=args.seed,
                covariates_dir=args.covariates_dir,
                cov_stats=None,
            )
            ckpt_cov = tmp_train.cov_stats
        val_ds = GOFERHourlyDataset(
            args.data_root,
            split="val",
            max_cases=args.dry_run_max_cases,
            crop_size=None,
            augment_d4=False,
            seed=args.seed + 1,
            covariates_dir=args.covariates_dir,
            cov_stats=ckpt_cov,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        inf_rep = {
            "schema": "wfd_track1_inference_controls_v1",
            "checkpoint_path": str(args.eval_only_ckpt),
            "checkpoint_sha256": hashlib.sha256(args.eval_only_ckpt.read_bytes()).hexdigest(),
            "in_channels": ENRICHED_IN_CHANNELS if is_enriched else 11,
            "tta_views": int(args.eval_tta),
            "test_evaluated": False,
            "baseline_dormant6_val_iou": VAL_LEADER_GROWTH_IOU,
            "inference_only_controls": _evaluate_inference_controls(
                model, val_ds, device, eval_tta=int(args.eval_tta)
            ),
        }
        inf_path = args.out_dir / "INFERENCE_CONTROLS_REPORT.json"
        inf_path.write_text(json.dumps(inf_rep, indent=2, default=str) + "\n", encoding="utf-8")
        print(json.dumps(inf_rep["inference_only_controls"], indent=2), flush=True)
        return 0
    criterion: torch.nn.Module = (
        DecoupledSellingHurdleLoss()
        if args.arch == "decoupled_selling"
        else DecoupledRandersHurdleLoss(
            hurdle_pos_weight=float(args.hurdle_pos_weight),
            w_upwind=float(args.w_upwind),
        )
    )
    use_bf16 = device.type == "cuda"
    last_ckpt_path = args.out_dir / f"last_{args.arch}_{args.control_mode}.pt"
    can_resume = args.resume and last_ckpt_path.is_file()

    # Stage A: Load shared Stage A weights OR run PyroStack pretraining (skipped if resuming fine-tune)
    if not can_resume and args.pretrain_load_ckpt is not None and args.pretrain_load_ckpt.is_file():
        st_ckpt = torch.load(args.pretrain_load_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(st_ckpt["model"])
        print(
            f"[Track1 Pretrain Load] Loaded shared Stage A init from {args.pretrain_load_ckpt}",
            flush=True,
        )
    elif (
        args.pretrain_pyrostack_dir is not None
        and args.pretrain_pyrostack_dir.is_dir()
        and not can_resume
    ):
        ps_ds = PyroStackSubDailyDataset(
            args.pretrain_pyrostack_dir,
            firewall_json=args.firewall_json,
            max_samples=args.pretrain_max_samples,
            crop_size=args.crop_size,
            seed=args.seed,
        )
        num_w = 0 if os.name == "nt" else min(4, os.cpu_count() or 2)
        ps_loader = DataLoader(
            ps_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=num_w,
            pin_memory=(device.type == "cuda"),
        )
        ps_opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        for p_ep in range(1, args.pretrain_epochs + 1):
            model.train()
            p_loss_t = torch.zeros((), device=device)
            for b_idx, batch in enumerate(ps_loader):
                ps_opt.zero_grad(set_to_none=True)
                feats = batch["features"].to(device, non_blocking=True)
                cur = batch["current"].to(device, non_blocking=True)
                cand = batch["candidate"].to(device, non_blocking=True)
                tgt_g = batch["target_growth"].to(device, non_blocking=True)
                tgt_tsdf = batch["target_tsdf"].to(device, non_blocking=True)
                w_xy = batch["wind_xy"].to(device, non_blocking=True)
                s_xy = batch["slope_xy"].to(device, non_blocking=True)
                c_seed = args.seed + p_ep * 1000 + b_idx
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if args.arch in {"rh_nbnet", "decoupled_selling"}:
                        out = model(
                            feats,
                            cur,
                            cand,
                            wind_xy=w_xy,
                            slope_xy=s_xy,
                            horizons=(2.0, 2.0, 2.0),
                            control_seed=c_seed,
                        )
                    else:
                        out = model(
                            feats, cur, cand, wind_xy=w_xy, slope_xy=s_xy, control_seed=c_seed
                        )
                    if isinstance(criterion, DecoupledSellingHurdleLoss):
                        loss = criterion(
                            out, tgt_g, cand, target_tsdf=tgt_tsdf, wind_xy=w_xy, slope_xy=s_xy
                        )["total"]
                    else:
                        loss = criterion(out, tgt_g, cand, target_tsdf=tgt_tsdf)["total"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                ps_opt.step()
                p_loss_t = p_loss_t + loss.detach()
            print(
                f"[Track1 PyroStack Pretrain] ep={p_ep}/{args.pretrain_epochs} "
                f"loss={float(p_loss_t.item()) / max(1, len(ps_loader)):.4f}",
                flush=True,
            )
        if args.pretrain_save_ckpt is not None:
            args.pretrain_save_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model": model.state_dict(), "pretrain_epochs": args.pretrain_epochs},
                args.pretrain_save_ckpt,
            )
            print(
                f"[Track1 Pretrain Save] Saved shared Stage A init to {args.pretrain_save_ckpt}",
                flush=True,
            )

    train_ds = GOFERHourlyDataset(
        args.data_root,
        split="train",
        max_cases=args.dry_run_max_cases,
        crop_size=args.crop_size,
        augment_d4=True,
        seed=args.seed,
        covariates_dir=args.covariates_dir,
        cov_stats=None,
    )
    val_ds = GOFERHourlyDataset(
        args.data_root,
        split="val",
        max_cases=args.dry_run_max_cases,
        crop_size=None,
        augment_d4=False,
        seed=args.seed + 1,
        covariates_dir=args.covariates_dir,
        cov_stats=train_ds.cov_stats,
    )
    num_w_main = 0 if (args.dry_run_max_cases or os.name == "nt") else min(2, os.cpu_count() or 2)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_w_main,
        pin_memory=(device.type == "cuda"),
    )

    ema = ModelEMA(model, decay=args.ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = min(total_steps - 1, max(0, int(args.warmup_epochs) * len(train_loader)))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 1
    best_mean_iou = -1.0
    best_source = "raw"
    history: list[dict[str, Any]] = []
    if can_resume:
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            ema.shadow = {k: v.to(device) for k, v in ckpt["ema"].items()}
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_mean_iou = float(ckpt.get("best_mean_iou", -1.0))
        best_source = str(ckpt.get("best_source", "raw"))
        history = list(ckpt.get("history", []))
        print(
            f"[Track1 Resume] Resuming {args.arch}/{args.control_mode} from epoch {start_epoch}",
            flush=True,
        )

    best_path = args.out_dir / f"best_{args.arch}_{args.control_mode}.pt"
    rep_path = args.out_dir / f"REPORT_{args.arch}_{args.control_mode}.json"

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum = torch.zeros((), device=device)
        n_batches = 0
        for b_idx, batch in enumerate(train_loader):
            feats = batch["features"].to(device, non_blocking=True)
            cur = batch["current"].to(device, non_blocking=True)
            cand = batch["candidate"].to(device, non_blocking=True)
            wind = batch["wind_xy"].to(device, non_blocking=True)
            slope = batch["slope_xy"].to(device, non_blocking=True) if "slope_xy" in batch else None
            wh = (
                batch["weather_horizon"].to(device, non_blocking=True)
                if "weather_horizon" in batch
                else None
            )
            tgt_g = batch["target_growth"].to(device, non_blocking=True)
            tgt_tsdf = batch["target_tsdf"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            extra_kw: dict[str, Any] = {}
            if wh is not None and isinstance(
                model, (RandersHurdleNBNet, DecoupledSellingHurdleNBNet)
            ):
                extra_kw["weather_horizon"] = wh
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    feats,
                    cur,
                    cand,
                    wind_xy=wind,
                    slope_xy=slope,
                    control_seed=args.seed + epoch * 1000 + b_idx,
                    **extra_kw,
                )
                if isinstance(criterion, DecoupledSellingHurdleLoss):
                    losses = criterion(
                        out,
                        tgt_g,
                        cand,
                        target_tsdf=tgt_tsdf,
                        wind_xy=wind,
                        slope_xy=slope,
                    )
                else:
                    losses = criterion(
                        out,
                        tgt_g,
                        cand,
                        target_tsdf=tgt_tsdf,
                        wind_xy=wind,
                        slope_xy=slope,
                    )
                loss = losses["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)
            loss_sum = loss_sum + loss.detach()
            n_batches += 1

        if not torch.isfinite(loss_sum):
            raise FloatingPointError(f"Non-finite cumulative loss at epoch {epoch}")
        mean_train_loss = float(loss_sum.item()) / max(1, n_batches)

        # Threshold sweep strictly inside VAL (batched GPU pass + independent horizon thresholds)
        val_thrs = (0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.55)
        raw_res = evaluate_gofer_val(
            model, val_ds, device, thresholds=val_thrs, val_batch_size=8, tta_views=1
        )
        cand_res = raw_res
        cand_avg = float(np.mean(list(raw_res["pooled_growth_iou"].values())))
        cand_src = "raw"

        if epoch >= 2:
            saved_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            try:
                model.load_state_dict(ema.shadow)
                ema_res = evaluate_gofer_val(
                    model, val_ds, device, thresholds=val_thrs, val_batch_size=8, tta_views=1
                )
                ema_avg = float(np.mean(list(ema_res["pooled_growth_iou"].values())))
                if ema_avg > cand_avg:
                    cand_res = ema_res
                    cand_avg = ema_avg
                    cand_src = "ema"
            finally:
                model.load_state_dict(saved_state)

        epoch_row = {
            "epoch": epoch,
            "train_loss": mean_train_loss,
            "val_mean_growth_iou": cand_avg,
            "selected_source": cand_src,
            "val": cand_res,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        history.append(epoch_row)
        print(
            f"[Track1 {args.arch} ctrl={args.control_mode}] ep={epoch}/{args.epochs} src={cand_src} "
            f"loss={epoch_row['train_loss']:.4f} val_iou={cand_res['pooled_growth_iou']} "
            f"thr={cand_res['thresholds_by_horizon']} zero_active={cand_res['zero_pred_active_origins']}",
            flush=True,
        )

        if cand_avg > best_mean_iou:
            best_mean_iou = cand_avg
            best_source = cand_src
            best_weights = ema.shadow if cand_src == "ema" else model.state_dict()
            torch.save(
                {
                    "epoch": epoch,
                    "source": best_source,
                    "model": best_weights,
                    "val": cand_res,
                    "cov_stats": train_ds.cov_stats,
                    "args": {k: str(v) for k, v in vars(args).items()},
                },
                best_path,
            )
            ckpt_sha = hashlib.sha256(best_path.read_bytes()).hexdigest()
            receipt = {
                "schema": "wfd_track1_rh_nbnet_receipt_v1",
                "arch": args.arch,
                "eikonal_solver": args.eikonal_solver,
                "control_mode": args.control_mode,
                "covariate_dropout": float(args.covariate_dropout),
                "in_channels": ENRICHED_IN_CHANNELS if is_enriched else 11,
                "weather_horizon_dim": WEATHER_HORIZON_DIM if is_enriched else 0,
                "cov_stats": train_ds.cov_stats,
                "best_epoch": epoch,
                "best_source": best_source,
                "best_val_mean_growth_iou": best_mean_iou,
                "best_val_metrics": cand_res,
                "baseline_dormant6_val_iou": VAL_LEADER_GROWTH_IOU,
                "checkpoint_sha256": ckpt_sha,
                "test_evaluated": False,
                "history": history,
            }
            rep_path.write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "ema": ema.shadow,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_mean_iou": best_mean_iou,
                "best_source": best_source,
                "cov_stats": train_ds.cov_stats,
                "history": history,
            },
            last_ckpt_path,
        )

    if (
        best_path.is_file()
        and rep_path.is_file()
        and (args.eval_tta > 1 or args.run_inference_controls)
    ):
        best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(best_ckpt["model"])
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        rep["history"] = history
        if args.eval_tta > 1:
            tta_res = evaluate_gofer_val(
                model, val_ds, device, val_batch_size=8, tta_views=args.eval_tta
            )
            rep["best_val_tta_views"] = int(args.eval_tta)
            rep["best_val_tta_metrics"] = tta_res
            print(
                f"[Track1 {args.arch} ctrl={args.control_mode} TTA={args.eval_tta}] "
                f"val_iou={tta_res['pooled_growth_iou']} zero_active={tta_res['zero_pred_active_origins']}",
                flush=True,
            )
        if args.run_inference_controls and isinstance(
            model, (RandersHurdleNBNet, DecoupledSellingHurdleNBNet)
        ):
            rep["inference_only_controls"] = _evaluate_inference_controls(
                model, val_ds, device, eval_tta=int(args.eval_tta)
            )
        rep_path.write_text(json.dumps(rep, indent=2, default=str) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
