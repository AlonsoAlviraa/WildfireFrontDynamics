"""Train & evaluate Track 2 Physics-Gated UTAE-AR on native WSTS HDF5 (Fold-0 VAL -> 12-Fold).

Strictly enforces:
- Fold-0 (`train=[2018, 2019], val=2020`, `2021` strictly prohibited!).
- Official 12-fold TEST gated behind `RECIPE_FROZEN=True` + SHA-256 contract
  (`wildfire_front.ml.wsts_recipe_contract.recipe_errors`).
- Exact `EventAPAccumulator` + `preserve_training_mode` + tiled-128 evaluation.
- Vector-synchronized D4 augmentation & TTA + EMA + Focal/Dice/TSDF + constant/shuffled controls.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import sys
import time
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.nn import functional as functional
from torch.utils.data import DataLoader, Dataset, Sampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wildfire_front.ml.d4_vector_aug import (
    WSTS_VECTOR_CHANNEL_PAIRS,
    predict_with_d4_tta,
    transform_sincos_channels_d4,
)
from wildfire_front.ml.evaluation_mode import preserve_training_mode
from wildfire_front.ml.physics_controls import VALID_CONTROL_MODES
from wildfire_front.ml.wsts_12fold_protocol import official_fold_row
from wildfire_front.ml.wsts_circular import WSTS_DEGREE_SOURCE_CHANNELS, sine_encode_and_cosines
from wildfire_front.ml.wsts_event_metrics import EventAPAccumulator, ordered_event_id
from wildfire_front.ml.wsts_recipe_contract import recipe_errors
from wildfire_front.ml.wsts_utae_ar_physics import (
    WSTS_FEATURE_SUBSETS,
    ModelEMA,
    PhysicsGatedUTAEAR,
    calibrate_temperature_and_area_threshold,
    spec_for_wsts_subset,
    wsts_bce_tsdf_loss,
    wsts_clean_focal_loss,
    wsts_focal_dice_tsdf_loss,
)


def vector_pairs_for_subset(feature_subset: str) -> tuple[tuple[int, int], ...]:
    """Return D4-synchronized (sin, cos) index pairs in the sliced tensor space."""
    if feature_subset not in WSTS_FEATURE_SUBSETS:
        raise ValueError(f"Unsupported feature_subset={feature_subset!r}")
    return tuple(WSTS_FEATURE_SUBSETS[feature_subset]["vector_pairs"])


def slice_wsts_feature_subset(tensor: torch.Tensor, feature_subset: str) -> torch.Tensor:
    """Slice 43-channel WSTS tensor [..., 43, H, W] to the requested feature subset."""
    if feature_subset not in WSTS_FEATURE_SUBSETS:
        raise ValueError(f"Unsupported feature_subset={feature_subset!r}")
    if feature_subset == "all" or tensor.shape[-3] != 43:
        return tensor
    indices = WSTS_FEATURE_SUBSETS[feature_subset]["indices"]
    idx_t = torch.tensor(indices, device=tensor.device, dtype=torch.long)
    return tensor.index_select(-3, idx_t)

FOLD0_PARENT_AP = 0.4420984000355214
FOLD0_FREEZE_GATE_AP = 0.455217
SOTA_12FOLD_TARGET_AP = 0.478


def _resolve_amp(device: torch.device, backbone: str = "") -> tuple[bool, torch.dtype, bool]:
    """Return (amp_enabled, autocast_dtype, use_grad_scaler), keeping ConvNeXt/ViT in fp32 on Turing SM<8."""
    if device.type != "cuda":
        return False, torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    bf16_hw = bool(major >= 8 and torch.cuda.is_bf16_supported())
    if bf16_hw:
        return True, torch.bfloat16, False
    bb_low = backbone.lower()
    if any(tok in bb_low for tok in ("convnext", "swin", "eva", "vit")):
        return False, torch.float32, False
    return True, torch.float16, True


def _resolve_year_dir(hdf5_root: Path, year: int) -> Path:
    """Resolve `<year>`, `hdf5/<year>`, `hdf5_v1/<year>`, or recursive year directory with HDF5 files."""
    y_str = str(int(year))
    candidates = (
        hdf5_root / y_str,
        hdf5_root / "hdf5" / y_str,
        hdf5_root / "hdf5_v1" / y_str,
    )
    for cand in candidates:
        if cand.is_dir() and (any(cand.glob("*.hdf5")) or any(cand.glob("*.h5"))):
            return cand
    for sub in sorted(hdf5_root.rglob(y_str)):
        if sub.is_dir() and (any(sub.glob("*.hdf5")) or any(sub.glob("*.h5"))):
            return sub
    raise FileNotFoundError(
        f"Missing year directory for year={y_str} in WSTS HDF5 root {hdf5_root} "
        "(checked <root>/<year>, <root>/hdf5/<year>, <root>/hdf5_v1/<year>)"
    )


def _binary_tsdf(mask: np.ndarray, tau: float = 3.0) -> np.ndarray:
    b = np.asarray(mask, dtype=bool)
    if not b.any():
        return np.full(b.shape, float(tau), dtype=np.float32)
    if b.all():
        return np.full(b.shape, -float(tau), dtype=np.float32)
    return np.clip(distance_transform_edt(~b) - distance_transform_edt(b), -tau, tau).astype(np.float32)


def expand_wsts_23_to_43(
    raw_seq: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    """Expand raw [T, 23, H, W] WSTS tensor to exact causal [T, 43, H, W] representation.

    Mirrors `FireSpreadDataset.py`: replaces landcover ch 16 with 17 one-hot channels,
    adds binary active-fire mask at ch 39, and appends exact cosine companions at (40, 41, 42).
    """
    t_len, ch, height, width = raw_seq.shape
    if ch == 43:
        return np.nan_to_num(raw_seq, nan=0.0).astype(np.float32)
    if ch != 23:
        raise ValueError(f"Expected 23 or 43 input channels, got {ch}")

    x = torch.from_numpy(np.asarray(raw_seq, dtype=np.float32).copy())
    # Preprocess active-fire hhmm -> hh and binary AF mask BEFORE standardization
    af_raw = torch.nan_to_num(x[:, -1:, :, :], nan=0.0)
    binary_af = (af_raw > 0.0).float()

    # Keep raw landcover indices [1..17]; preserve NaN-padded pixels as all-zero one-hot
    lc_raw_f = x[:, 16, :, :]
    lc_is_nan = torch.isnan(lc_raw_f)
    lc_raw = torch.nan_to_num(lc_raw_f, nan=17.0).long() - 1
    lc_clamped = torch.where((lc_raw < 0) | (lc_raw > 16), torch.full_like(lc_raw, 16), lc_raw)
    one_hot = torch.zeros((t_len, 17, height, width), dtype=torch.float32)
    one_hot.scatter_(1, lc_clamped.unsqueeze(1), 1.0)
    one_hot = one_hot.masked_fill(lc_is_nan.unsqueeze(1), 0.0)

    x_sine, degree_cos = sine_encode_and_cosines(x, WSTS_DEGREE_SOURCE_CHANNELS)
    m_t = torch.from_numpy(means.astype(np.float32)).view(1, 23, 1, 1)
    s_t = torch.from_numpy(np.maximum(stds.astype(np.float32), 1e-6)).view(1, 23, 1, 1)
    # Channels 7, 13, 16, 19 carry orientation / landcover -> keep mean=0, std=1
    keep_raw = torch.zeros(23, dtype=torch.bool)
    keep_raw[[7, 13, 16, 19]] = True
    m_t[:, keep_raw] = 0.0
    s_t[:, keep_raw] = 1.0
    x_norm = torch.nan_to_num((x_sine - m_t) / s_t, nan=0.0)
    # Zero out standardized continuous active fire (ch 22 -> ch 38) where no fire occurred (af_raw <= 0)
    af_norm = torch.where(binary_af > 0.5, x_norm[:, -1:], torch.zeros_like(x_norm[:, -1:]))
    x_norm = torch.clamp(torch.cat((x_norm[:, :-1], af_norm), dim=1), -10.0, 10.0)

    expanded = torch.cat((x_norm[:, :16], one_hot, x_norm[:, 17:], binary_af, degree_cos), dim=1)
    return torch.nan_to_num(expanded, nan=0.0).numpy()


def expand_wsts_23_to_43_torch(
    raw_batch: torch.Tensor,
    means_t: torch.Tensor,
    stds_t: torch.Tensor,
) -> torch.Tensor:
    """Vectorized torch [B, T, 23, H, W] -> [B, T, 43, H, W] matching `expand_wsts_23_to_43` on CPU/GPU."""
    if raw_batch.ndim != 5:
        raise ValueError(f"Expected 5D [B, T, C, H, W] tensor, got {tuple(raw_batch.shape)}")
    b_sz, t_len, ch, height, width = raw_batch.shape
    x = raw_batch.float()
    if ch == 43:
        return torch.nan_to_num(x, nan=0.0)
    if ch != 23:
        raise ValueError(f"Expected 23 or 43 input channels, got {ch}")

    af_raw = torch.nan_to_num(x[:, :, -1:, :, :], nan=0.0)
    binary_af = (af_raw > 0.0).float()

    lc_raw_f = x[:, :, 16, :, :]
    lc_is_nan = torch.isnan(lc_raw_f)
    lc_raw = torch.nan_to_num(lc_raw_f, nan=17.0).long() - 1
    lc_clamped = torch.where((lc_raw < 0) | (lc_raw > 16), torch.full_like(lc_raw, 16), lc_raw)
    one_hot = torch.zeros((b_sz, t_len, 17, height, width), dtype=torch.float32, device=x.device)
    one_hot.scatter_(2, lc_clamped.unsqueeze(2), 1.0)
    one_hot = one_hot.masked_fill(lc_is_nan.unsqueeze(2), 0.0)

    x_flat = x.reshape(b_sz * t_len, 23, height, width)
    x_sine_f, deg_cos_f = sine_encode_and_cosines(x_flat, WSTS_DEGREE_SOURCE_CHANNELS)
    x_sine = x_sine_f.reshape(b_sz, t_len, 23, height, width)
    degree_cos = deg_cos_f.reshape(b_sz, t_len, len(WSTS_DEGREE_SOURCE_CHANNELS), height, width)

    m_v = means_t.reshape(1, 1, 23, 1, 1).to(device=x.device, dtype=torch.float32).clone()
    s_v = stds_t.reshape(1, 1, 23, 1, 1).clamp_min(1e-6).to(device=x.device, dtype=torch.float32).clone()
    m_v[:, :, [7, 13, 16, 19]] = 0.0
    s_v[:, :, [7, 13, 16, 19]] = 1.0
    x_norm = torch.nan_to_num((x_sine - m_v) / s_v, nan=0.0)
    af_norm = torch.where(binary_af > 0.5, x_norm[:, :, -1:], torch.zeros_like(x_norm[:, :, -1:]))
    x_norm = torch.clamp(torch.cat((x_norm[:, :, :-1], af_norm), dim=2), -10.0, 10.0)

    expanded = torch.cat((x_norm[:, :, :16], one_hot, x_norm[:, :, 17:], binary_af, degree_cos), dim=2)
    return torch.nan_to_num(expanded, nan=0.0)


def _stage_one_fp16_npy(fp: Path, out_y_dir: Path) -> None:
    dst = out_y_dir / f"{fp.stem}.npy"
    if dst.is_file():
        return
    with h5py.File(fp, "r") as f:
        raw = np.asarray(f["data"][:], dtype=np.float32)
    finite = np.isfinite(raw)
    fp16_arr = np.where(finite, np.clip(raw, -65000.0, 65000.0), np.nan).astype(np.float16)
    tmp = out_y_dir / f".tmp_{fp.stem}.npy"
    with tmp.open("wb") as fh:
        np.save(fh, fp16_arr, allow_pickle=False)
    tmp.replace(dst)


def stage_fold_to_fp16_mmap(
    hdf5_root: Path,
    years: Sequence[int],
    stage_dir: Path,
    *,
    max_workers: int = 4,
) -> Path:
    """Decompress WSTS HDF5 events once into float16 uncompressed `.npy` files for fast mmap slicing."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    for year in sorted({int(y) for y in years}):
        y_dir = _resolve_year_dir(hdf5_root, year)
        fps = sorted(y_dir.glob("*.hdf5")) + sorted(y_dir.glob("*.h5"))
        out_y_dir = stage_dir / str(year)
        out_y_dir.mkdir(parents=True, exist_ok=True)
        done_marker = out_y_dir / ".DONE"
        if done_marker.is_file() and all((out_y_dir / f"{fp.stem}.npy").is_file() for fp in fps):
            print(f"[Track2 Stage] year={year} already staged ({len(fps)} files)", flush=True)
            continue

        t0 = time.perf_counter()
        done_count = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
            futs = [pool.submit(_stage_one_fp16_npy, fp, out_y_dir) for fp in fps]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
                done_count += 1
                if done_count % 50 == 0 or done_count == len(fps):
                    print(
                        f"[Track2 Stage] year={year} done={done_count}/{len(fps)} elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )
        done_marker.write_text(f"{len(fps)}\n", encoding="utf-8")
    return stage_dir


def compute_fold_stats_and_pos_weight(
    hdf5_root: Path,
    train_years: Sequence[int],
    *,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute (and cache) fold-local channel mean/std and inverse positive weight in one vectorized pass."""
    sorted_years = [int(y) for y in sorted(train_years)]
    target_cache_dir = cache_dir if cache_dir is not None else hdf5_root
    cache_path = target_cache_dir / f".wsts_fold_stats_v2_{'_'.join(str(y) for y in sorted_years)}.json"

    year_files: list[Path] = []
    for year in sorted_years:
        year_dir = _resolve_year_dir(hdf5_root, year)
        year_files.extend(sorted(year_dir.glob("*.hdf5")) + sorted(year_dir.glob("*.h5")))

    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                int(cached.get("file_count", -1)) == len(year_files)
                and len(cached.get("means", [])) == 23
                and len(cached.get("stds", [])) == 23
            ):
                return (
                    np.asarray(cached["means"], dtype=np.float32),
                    np.asarray(cached["stds"], dtype=np.float32),
                    float(cached["pos_weight"]),
                )
        except (OSError, ValueError, KeyError, TypeError):
            pass

    sum_c = np.zeros(23, dtype=np.float64)
    sum_sq = np.zeros(23, dtype=np.float64)
    cnt_c = np.zeros(23, dtype=np.int64)
    pos_px = 0
    tot_px = 0
    saw_23 = False
    saw_any = False
    for fp in year_files:
        with h5py.File(fp, "r") as f:
            arr = np.asarray(f["data"][:])
        saw_any = True
        y_frames = np.nan_to_num(arr[:, -1, :, :], nan=0.0) > 0.0
        pos_px += int(y_frames.sum())
        tot_px += int(y_frames.size)
        if arr.shape[1] != 23:
            continue
        saw_23 = True
        sub = arr[:, :, ::2, ::2] if arr.size > 5_000_000 else arr
        fin = np.isfinite(sub).copy()
        # Channel 22 (continuous fire hour): compute stats strictly over active detections (> 0)
        # so 99.9% zero background does not collapse std and amplify active detections to +45 sigma.
        fin[:, 22] = fin[:, 22] & (sub[:, 22] > 0.0)
        clean = np.where(fin, sub, 0.0)
        sum_c += clean.sum(axis=(0, 2, 3), dtype=np.float64)
        sum_sq += np.square(clean, dtype=np.float64).sum(axis=(0, 2, 3))
        cnt_c += fin.sum(axis=(0, 2, 3), dtype=np.int64)

    if not saw_any or (not saw_23 and tot_px == 0):
        raise FileNotFoundError(
            f"No valid 23-ch WSTS HDF5 data found for train_years={list(train_years)} under {hdf5_root}"
        )
    pos_w = float(min(100.0, max(1.0, (tot_px - pos_px) / max(1, pos_px))))
    if not saw_23:
        means_out = np.zeros(23, dtype=np.float32)
        stds_out = np.ones(23, dtype=np.float32)
    else:
        means_d = np.divide(sum_c, np.maximum(cnt_c, 1))
        vars_d = np.maximum(np.divide(sum_sq, np.maximum(cnt_c, 1)) - np.square(means_d), 1e-6)
        stds_d = np.sqrt(vars_d)
        if cnt_c[22] == 0:
            means_d[22] = 0.0
            stds_d[22] = 1.0
        for ch_keep in (7, 13, 16, 19):
            means_d[ch_keep] = 0.0
            stds_d[ch_keep] = 1.0
        means_out = means_d.astype(np.float32)
        stds_out = stds_d.astype(np.float32)

    with contextlib.suppress(OSError):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "file_count": len(year_files),
                    "means": means_out.tolist(),
                    "stds": stds_out.tolist(),
                    "pos_weight": pos_w,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return means_out, stds_out, pos_w


def compute_fold_stats(hdf5_root: Path, train_years: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Compute fold-local channel mean/std strictly from `train_years` HDF5 files (zero leakage)."""
    means, stds, _ = compute_fold_stats_and_pos_weight(hdf5_root, train_years)
    return means, stds


class FirePoolSampler(Sampler[int]):
    """Yield every training sample index per epoch grouped into random pools of `pool_fires` fires."""

    def __init__(
        self,
        index_map: Sequence[tuple[int, str, Path, int]],
        *,
        pool_fires: int = 8,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.total = len(index_map)
        self.pool_fires = max(1, int(pool_fires))
        self.seed = int(seed)
        self._epoch = 0
        grouped: dict[Path, list[int]] = {}
        for idx, (_, _, fp, _) in enumerate(index_map):
            grouped.setdefault(fp, []).append(idx)
        self._fire_groups: list[tuple[Path, list[int]]] = sorted(
            grouped.items(), key=lambda kv: str(kv[0])
        )

    def __len__(self) -> int:
        return self.total

    def __iter__(self) -> Iterator[int]:
        self._epoch += 1
        rng = np.random.default_rng(self.seed + self._epoch)
        order = rng.permutation(len(self._fire_groups))
        indices_out: list[int] = []
        for p_start in range(0, len(order), self.pool_fires):
            pool_indices: list[int] = []
            for g_idx in order[p_start : p_start + self.pool_fires]:
                pool_indices.extend(self._fire_groups[int(g_idx)][1])
            if pool_indices:
                perm = rng.permutation(len(pool_indices))
                indices_out.extend(pool_indices[int(k)] for k in perm)
        return iter(indices_out)


class WSTSHDF5Dataset(Dataset[Any]):
    """Official WSTS [5, 43, H, W] sequence dataset strictly obeying fold year splits."""

    def __init__(
        self,
        hdf5_root: Path,
        years: Sequence[int],
        *,
        means: np.ndarray,
        stds: np.ndarray,
        history_steps: int = 5,
        crop_size: int = 128,
        is_train: bool = True,
        augment_d4: bool = True,
        return_event_meta: bool = False,
        cache_dir: Path | None = None,
        max_cache_bytes: int = 3_000_000_000,
        mmap_dir: Path | None = None,
        return_raw_23: bool = False,
        include_next_target: bool = False,
        seed: int = 42,
    ) -> None:
        self.hdf5_root = hdf5_root
        self.years = tuple(int(y) for y in sorted(years))
        self.means = means
        self.stds = stds
        self.history_steps = history_steps
        self.crop_size = crop_size
        self.is_train = is_train
        self.augment_d4 = augment_d4 and is_train
        self.return_event_meta = return_event_meta
        self.mmap_dir = mmap_dir
        self.return_raw_23 = bool(return_raw_23)
        self.include_next_target = bool(include_next_target)
        self.rng = np.random.default_rng(seed)
        self._fire_cache: OrderedDict[Path, np.ndarray] = OrderedDict()
        self._mmap_cache: OrderedDict[Path, np.ndarray] = OrderedDict()
        self._cache_bytes = 0
        self._max_cache_bytes = max(1, int(max_cache_bytes))

        year_files: list[tuple[int, Path]] = []
        for year in self.years:
            y_dir = _resolve_year_dir(hdf5_root, year)
            for fp in sorted(y_dir.glob("*.hdf5")) + sorted(y_dir.glob("*.h5")):
                year_files.append((year, fp))

        self.index_map: list[tuple[int, str, Path, int]] = []
        idx_cache_path = (
            cache_dir / f".wsts_index_{'_'.join(str(y) for y in self.years)}.json"
            if cache_dir is not None
            else None
        )
        file_counts: list[tuple[int, str, int]] | None = None
        if idx_cache_path is not None and idx_cache_path.is_file():
            with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
                cached = json.loads(idx_cache_path.read_text(encoding="utf-8"))
                entries = cached.get("entries", [])
                if (
                    int(cached.get("file_count", -1)) == len(year_files)
                    and len(entries) == len(year_files)
                    and str(cached.get("hdf5_root", "")) == str(hdf5_root)
                ):
                    file_counts = [(int(e[0]), str(e[1]), int(e[2])) for e in entries]

        if file_counts is None:
            file_counts = []
            for year, fp in year_files:
                with h5py.File(fp, "r") as f:
                    n_frames = int(f["data"].shape[0])
                file_counts.append((year, str(fp), n_frames))
            if idx_cache_path is not None:
                with contextlib.suppress(OSError):
                    idx_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    idx_cache_path.write_text(
                        json.dumps(
                            {
                                "hdf5_root": str(hdf5_root),
                                "file_count": len(year_files),
                                "entries": file_counts,
                            }
                        )
                        + "\n",
                        encoding="utf-8",
                    )

        self._file_n_frames: dict[Path, int] = {}
        for year, fp_str, n_frames in file_counts:
            fp = Path(fp_str)
            self._file_n_frames[fp] = n_frames
            n_samples = max(0, n_frames - history_steps)
            for local_idx in range(n_samples):
                self.index_map.append((year, fp.stem, fp, local_idx))
        if not self.index_map:
            raise RuntimeError(f"No valid WSTS samples found for years={self.years} in {hdf5_root}")

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_fire_cache"] = OrderedDict()
        state["_mmap_cache"] = OrderedDict()
        state["_cache_bytes"] = 0
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._fire_cache = OrderedDict()
        self._mmap_cache = OrderedDict()
        self._cache_bytes = 0

    def _get_mmap(self, year: int, fp: Path) -> np.ndarray | None:
        if self.mmap_dir is None:
            return None
        npy_path = self.mmap_dir / str(year) / f"{fp.stem}.npy"
        if not npy_path.is_file():
            return None
        mm = self._mmap_cache.get(npy_path)
        if mm is None:
            mm = np.load(npy_path, mmap_mode="r")
            self._mmap_cache[npy_path] = mm
            while len(self._mmap_cache) > 128:
                self._mmap_cache.popitem(last=False)
        else:
            self._mmap_cache.move_to_end(npy_path)
        return mm

    def _get_fire_slice(self, year: int, fp: Path, start: int, end: int) -> np.ndarray:
        mm = self._get_mmap(year, fp)
        if mm is not None:
            return np.asarray(mm[start:end], dtype=np.float32)
        return self._get_fire_array(fp)[start:end]

    def _get_fire_array(self, fp: Path) -> np.ndarray:
        arr = self._fire_cache.get(fp)
        if arr is not None:
            self._fire_cache.move_to_end(fp)
            return arr
        with h5py.File(fp, "r") as f:
            arr = np.asarray(f["data"][:], dtype=np.float32)
        self._fire_cache[fp] = arr
        self._cache_bytes += int(arr.nbytes)
        while len(self._fire_cache) > 1 and self._cache_bytes > self._max_cache_bytes:
            _, evicted = self._fire_cache.popitem(last=False)
            self._cache_bytes -= int(evicted.nbytes)
        return arr

    def close(self) -> None:
        self._fire_cache.clear()
        self._mmap_cache.clear()
        self._cache_bytes = 0

    def find_image_index_from_dataset_index(self, index: int) -> tuple[int, str, int]:
        year, name, _, local_idx = self.index_map[index]
        return year, name, local_idx

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        year, _, fp, local_idx = self.index_map[index]
        start, end = local_idx, local_idx + self.history_steps + 1
        n_frames = self._file_n_frames.get(fp, end)
        has_y2 = bool(self.is_train and self.include_next_target and (end < n_frames))
        if self.return_raw_23:
            mm = self._get_mmap(year, fp)
            if mm is not None:
                if self.is_train:
                    _, _, height, width = mm.shape
                    size = self.crop_size
                    if height < size or width < size:
                        raw_x = np.array(mm[start : end - 1], dtype=np.float16, copy=True)
                        y = (
                            np.nan_to_num(np.asarray(mm[end - 1, -1], dtype=np.float32), nan=0.0)
                            > 0.0
                        ).astype(np.float32)
                        y2_raw = (
                            (
                                np.nan_to_num(np.asarray(mm[end, -1], dtype=np.float32), nan=0.0) > 0.0
                            ).astype(np.float32)
                            if has_y2
                            else np.zeros_like(y)
                        )
                        raw_crop, y_crop, top, left = self._fire_offset_crop(
                            raw_x, y, size, return_box=True
                        )
                        if self.include_next_target:
                            ph, pw = max(0, size - height), max(0, size - width)
                            if ph > 0 or pw > 0:
                                y2_raw = np.pad(y2_raw, ((0, ph), (0, pw)))
                            y2_crop = y2_raw[top : top + size, left : left + size].copy()
                    else:
                        af_slice = np.asarray(mm[start:end, -1], dtype=np.float32)
                        y_full = (np.nan_to_num(af_slice[-1], nan=0.0) > 0.0).astype(np.float32)
                        af_any = cast(
                            np.ndarray,
                            np.any(np.nan_to_num(af_slice[:-1], nan=0.0) > 0.0, axis=0),
                        )
                        if height == size and width == size:
                            top, left = 0, 0
                        else:
                            best_score = -1.0
                            top, left = 0, 0
                            for _ in range(10):
                                t_cand = int(self.rng.integers(0, height - size + 1))
                                l_cand = int(self.rng.integers(0, width - size + 1))
                                score = float(
                                    af_any[t_cand : t_cand + size, l_cand : l_cand + size].mean()
                                ) + 1000.0 * float(
                                    y_full[t_cand : t_cand + size, l_cand : l_cand + size].mean()
                                )
                                if score > best_score:
                                    best_score = score
                                    top, left = t_cand, l_cand
                        raw_crop = np.array(
                            mm[start : end - 1, :, top : top + size, left : left + size],
                            dtype=np.float16,
                            copy=True,
                        )
                        y_crop = y_full[top : top + size, left : left + size].copy()
                        if self.include_next_target:
                            y2_crop = (
                                (
                                    np.nan_to_num(
                                        np.asarray(mm[end, -1, top : top + size, left : left + size], dtype=np.float32),
                                        nan=0.0,
                                    )
                                    > 0.0
                                ).astype(np.float32)
                                if has_y2
                                else np.zeros_like(y_crop)
                            )
                    tsdf_raw = torch.from_numpy(_binary_tsdf(y_crop > 0.5)).unsqueeze(0)
                    if self.include_next_target:
                        return (
                            torch.from_numpy(raw_crop),
                            torch.from_numpy(y_crop),
                            tsdf_raw,
                            torch.from_numpy(y2_crop),
                            torch.tensor(1.0 if has_y2 else 0.0, dtype=torch.float32),
                        )
                    return (
                        torch.from_numpy(raw_crop),
                        torch.from_numpy(y_crop),
                        tsdf_raw,
                    )
                raw_x = np.array(mm[start : end - 1], dtype=np.float16, copy=True)
                y = (
                    np.nan_to_num(np.asarray(mm[end - 1, -1], dtype=np.float32), nan=0.0) > 0.0
                ).astype(np.float32)
                return torch.from_numpy(raw_x), torch.from_numpy(y)

        imgs = self._get_fire_slice(year, fp, start, min(n_frames, end + 1) if self.include_next_target else end)

        raw_x = imgs[: self.history_steps]  # [T, C, H, W]
        y_raw = imgs[self.history_steps, -1]
        y = (np.nan_to_num(y_raw, nan=0.0) > 0.0).astype(np.float32)  # [H, W]

        if self.is_train:
            # Crop 23-ch tensor BEFORE 23->43 expansion (4-8x less allocation & faster I/O)
            raw_crop, y_crop, top, left = self._fire_offset_crop(raw_x, y, self.crop_size, return_box=True)
            if self.include_next_target:
                h_orig, w_orig = y.shape
                y2_full = (
                    (np.nan_to_num(imgs[self.history_steps + 1, -1], nan=0.0) > 0.0).astype(np.float32)
                    if (has_y2 and imgs.shape[0] > self.history_steps + 1)
                    else np.zeros_like(y)
                )
                ph, pw = max(0, self.crop_size - h_orig), max(0, self.crop_size - w_orig)
                if ph > 0 or pw > 0:
                    y2_full = np.pad(y2_full, ((0, ph), (0, pw)))
                y2_crop = y2_full[top : top + self.crop_size, left : left + self.crop_size].copy()
            if self.return_raw_23:
                tsdf_raw = torch.from_numpy(_binary_tsdf(y_crop > 0.5)).unsqueeze(0)
                if self.include_next_target:
                    return (
                        torch.from_numpy(np.asarray(raw_crop, dtype=np.float32).copy()),
                        torch.from_numpy(y_crop.copy()),
                        tsdf_raw,
                        torch.from_numpy(y2_crop),
                        torch.tensor(1.0 if has_y2 else 0.0, dtype=torch.float32),
                    )
                return (
                    torch.from_numpy(np.asarray(raw_crop, dtype=np.float32).copy()),
                    torch.from_numpy(y_crop.copy()),
                    tsdf_raw,
                )
            x = expand_wsts_23_to_43(raw_crop, self.means, self.stds)
            xt = torch.from_numpy(x)
            yt = torch.from_numpy(y_crop).unsqueeze(0)
            yt2 = torch.from_numpy(y2_crop).unsqueeze(0) if self.include_next_target else None
            if self.augment_d4:
                op_idx = int(self.rng.integers(0, 8))
                xt = transform_sincos_channels_d4(xt.unsqueeze(0), WSTS_VECTOR_CHANNEL_PAIRS, op_idx).squeeze(0)
                yt = transform_sincos_channels_d4(yt.unsqueeze(0), (), op_idx).squeeze(0)
                if yt2 is not None:
                    yt2 = transform_sincos_channels_d4(yt2.unsqueeze(0), (), op_idx).squeeze(0)
            y_sq = yt.squeeze(0)
            tsdf = torch.from_numpy(_binary_tsdf(y_sq.numpy() > 0.5)).unsqueeze(0)
            if yt2 is not None:
                return (
                    xt,
                    y_sq,
                    tsdf,
                    yt2.squeeze(0),
                    torch.tensor(1.0 if has_y2 else 0.0, dtype=torch.float32),
                )
            return xt, y_sq, tsdf

        if self.return_raw_23:
            return (
                torch.from_numpy(np.asarray(raw_x, dtype=np.float32).copy()),
                torch.from_numpy(y.copy()),
            )
        x = expand_wsts_23_to_43(raw_x, self.means, self.stds)
        return torch.from_numpy(x), torch.from_numpy(y)

    def _fire_offset_crop(
        self,
        x: np.ndarray,
        y: np.ndarray,
        size: int,
        *,
        return_box: bool = False,
    ) -> Any:
        _, ch, height, width = x.shape
        if height < size or width < size:
            ph, pw = max(0, size - height), max(0, size - width)
            if ch == 23:
                x_f = x.astype(np.float32) if not np.issubdtype(x.dtype, np.floating) else x
                x = np.pad(x_f, ((0, 0), (0, 0), (0, ph), (0, pw)), constant_values=np.nan)
            else:
                x = np.pad(x, ((0, 0), (0, 0), (0, ph), (0, pw)))
            y = np.pad(y, ((0, ph), (0, pw)))
            _, _, height, width = x.shape
        if height == size and width == size:
            return (x, y, 0, 0) if return_box else (x, y)

        af_ch = 39 if ch == 43 else -1
        af_any = np.greater(np.nan_to_num(x[:, af_ch], nan=0.0), 0.0).any(axis=0)
        best_score = -1.0
        best_crop: tuple[np.ndarray, np.ndarray, int, int] | None = None
        for _ in range(10):
            top = int(self.rng.integers(0, height - size + 1))
            left = int(self.rng.integers(0, width - size + 1))
            yc = y[top : top + size, left : left + size]
            afc = af_any[top : top + size, left : left + size]
            score = float(afc.mean()) + 1000.0 * float(yc.mean())
            if score > best_score:
                best_score = score
                best_crop = (x[:, :, top : top + size, left : left + size], yc, top, left)
        assert best_crop is not None
        if return_box:
            return best_crop
        return best_crop[0], best_crop[1]


def _iter_tiled_scene_logits(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    device: torch.device,
    *,
    tile_size: int = 128,
    tta_views: int = 1,
    tile_batch_size: int = 64,
    means_t: torch.Tensor | None = None,
    stds_t: torch.Tensor | None = None,
    ctrl_seed: int = 1337,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Infer all non-overlapping `tile_size` tiles of [1, T, C, H, W] in batched GPU chunks."""
    _, steps, ch, height, width = inputs.shape
    coords = [
        (top, left, min(tile_size, height - top), min(tile_size, width - left))
        for top in range(0, height, tile_size)
        for left in range(0, width, tile_size)
    ]
    if not coords:
        return []

    def _predict_chunk(z: torch.Tensor) -> torch.Tensor:
        out = model(z, control_seed=ctrl_seed)
        assert isinstance(out, torch.Tensor)
        return out

    spec_m = getattr(model, "spec", None)
    bb_name = str(getattr(spec_m, "backbone_name", ""))
    subset = str(getattr(spec_m, "feature_subset", "all"))
    vec_pairs = vector_pairs_for_subset(subset)
    use_amp, amp_dtype, _ = _resolve_amp(device, bb_name)
    tile_bs = max(1, int(tile_batch_size))
    scene = inputs[0].to(device, non_blocking=True)
    pad_h = (tile_size - height % tile_size) % tile_size
    pad_w = (tile_size - width % tile_size) % tile_size
    if pad_h > 0 or pad_w > 0:
        if ch == 23:
            scene_pad = functional.pad(scene.float(), (0, pad_w, 0, pad_h), value=float("nan"))
        else:
            scene_pad = functional.pad(scene, (0, pad_w, 0, pad_h), value=0.0)
    else:
        scene_pad = scene
    ny = (height + pad_h) // tile_size
    nx = (width + pad_w) // tile_size
    tiles_gpu = (
        scene_pad.reshape(steps, ch, ny, tile_size, nx, tile_size)
        .permute(2, 4, 0, 1, 3, 5)
        .reshape(ny * nx, steps, ch, tile_size, tile_size)
    )
    results: list[tuple[int, int, int, int, np.ndarray]] = []
    for start in range(0, len(coords), tile_bs):
        batch_tiles = tiles_gpu[start : start + tile_bs].contiguous()
        if ch == 23:
            if means_t is None or stds_t is None:
                raise ValueError("means_t and stds_t are required when evaluating raw 23-channel scenes")
            batch_tiles = expand_wsts_23_to_43_torch(batch_tiles, means_t, stds_t)
        batch_tiles_sub = slice_wsts_feature_subset(batch_tiles, subset)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            if tta_views > 1:
                logits_b = predict_with_d4_tta(
                    _predict_chunk,
                    batch_tiles_sub,
                    vec_pairs,
                    num_views=tta_views,
                )
            else:
                logits_b = _predict_chunk(batch_tiles_sub)
        assert isinstance(logits_b, torch.Tensor)
        logits_np = logits_b[:, 0].float().detach().cpu().numpy()
        for local_i, (top, left, vh, vw) in enumerate(coords[start : start + tile_bs]):
            results.append((top, left, vh, vw, logits_np[local_i, :vh, :vw]))
    return results


@preserve_training_mode
def evaluate_tiled128(
    model: torch.nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    expected_year: int | None,
    tile_size: int = 128,
    tta_views: int = 1,
    tile_batch_size: int = 64,
    fit_calibration: bool = True,
    fixed_temperature: float = 1.0,
    fixed_threshold: float = 0.5,
    max_cal_pixels: int = 2_000_000,
    export_npz_path: Path | None = None,
    export_size: int = 64,
    means: np.ndarray | None = None,
    stds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate pooled valid-pixel AP across exact non-overlapping 128px tiles (zero TEST calibration leak)."""
    acc = EventAPAccumulator()
    cal_logits: list[np.ndarray] = []
    cal_targets: list[np.ndarray] = []
    cal_kept = 0
    n_total = len(loader)
    per_sample_budget = max(256, max_cal_pixels // max(1, n_total))
    cal_cap = int(max_cal_pixels * 1.5)

    means_t = torch.from_numpy(means.astype(np.float32)).to(device) if means is not None else None
    stds_t = torch.from_numpy(stds.astype(np.float32)).to(device) if stds is not None else None

    tp_tot, fp_tot, fn_tot, pos_tot, pred_tot = 0.0, 0.0, 0.0, 0.0, 0.0
    temp_safe = max(1e-3, float(fixed_temperature))
    feat_idx = [39, 38, 7, 40, 13, 41, 35, 42, 0, 1, 2, 12]
    feats_out: list[np.ndarray] = []
    logits_out: list[np.ndarray] = []
    targets_out: list[np.ndarray] = []
    events_out: list[str] = []
    t_ev0 = time.perf_counter()

    with torch.no_grad():
        for idx, batch in enumerate(loader):
            inputs, labels = batch[0], batch[1]
            if expected_year is not None:
                event_id = ordered_event_id(loader, idx, expected_year=expected_year)
            else:
                event_id = f"synthetic/ev_{idx:03d}"

            tile_preds = _iter_tiled_scene_logits(
                model,
                inputs,
                device,
                tile_size=tile_size,
                tta_views=tta_views,
                tile_batch_size=tile_batch_size,
                means_t=means_t,
                stds_t=stds_t,
                ctrl_seed=1337 + idx,
            )
            _, _, ch_in, height, width = inputs.shape
            scene_stride = max(1, (int(height) * int(width)) // per_sample_budget)
            full_logits: torch.Tensor | None = None
            if export_npz_path is not None:
                full_logits = torch.zeros((1, 1, height, width), dtype=torch.float32)

            for top, left, vh, vw, tile_logits_2d in tile_preds:
                if full_logits is not None:
                    full_logits[0, 0, top : top + vh, left : left + vw] = torch.from_numpy(tile_logits_2d)
                tile_logits = tile_logits_2d.ravel()
                probs = 1.0 / (1.0 + np.exp(-np.clip(tile_logits, -40.0, 40.0)))
                t_np = (labels[0, top : top + vh, left : left + vw].numpy() > 0.5).astype(np.uint8).ravel()
                acc.add(event_id, probs, t_np)

                if fit_calibration:
                    if cal_kept < cal_cap:
                        l_sub = tile_logits[::scene_stride].astype(np.float32)
                        t_sub = t_np[::scene_stride].astype(np.float32)
                        cal_logits.append(l_sub)
                        cal_targets.append(t_sub)
                        cal_kept += int(l_sub.size)
                else:
                    p_frozen = 1.0 / (1.0 + np.exp(-np.clip(tile_logits / temp_safe, -40.0, 40.0)))
                    pred_m = p_frozen >= float(fixed_threshold)
                    tgt_m = t_np > 0
                    inter = float(np.logical_and(pred_m, tgt_m).sum())
                    pred_area = float(pred_m.sum())
                    tgt_area = float(tgt_m.sum())
                    tp_tot += inter
                    pred_tot += pred_area
                    pos_tot += tgt_area
                    fp_tot += pred_area - inter
                    fn_tot += tgt_area - inter

            if full_logits is not None:
                if ch_in == 23:
                    assert means_t is not None and stds_t is not None
                    last_exp = expand_wsts_23_to_43_torch(inputs[:, -1:].to(device), means_t, stds_t)
                    feat_last = last_exp[:, 0, feat_idx].cpu()
                else:
                    feat_last = inputs[:, -1, feat_idx].float()
                labels_4d = labels.float().unsqueeze(1)
                if height < export_size or width < export_size:
                    pad_h, pad_w = max(0, export_size - height), max(0, export_size - width)
                    feat_last = functional.pad(feat_last, (0, pad_w, 0, pad_h))
                    full_logits = functional.pad(full_logits, (0, pad_w, 0, pad_h))
                    labels_4d = functional.pad(labels_4d, (0, pad_w, 0, pad_h))
                f_ds = functional.adaptive_avg_pool2d(feat_last, (export_size, export_size))[0].numpy()
                l_ds = functional.adaptive_avg_pool2d(full_logits, (export_size, export_size))[0, 0].numpy()
                t_ds = functional.adaptive_max_pool2d(labels_4d, (export_size, export_size))[0, 0].numpy() > 0.5
                feats_out.append(f_ds.astype(np.float32))
                logits_out.append(l_ds.astype(np.float32))
                targets_out.append(t_ds.astype(np.uint8))
                events_out.append(event_id)

            if n_total >= 500 and (idx + 1) % 1000 == 0:
                print(
                    f"[Track2 Eval] {idx + 1}/{n_total} elapsed={time.perf_counter() - t_ev0:.1f}s",
                    flush=True,
                )

    if export_npz_path is not None and events_out:
        export_npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            export_npz_path,
            features=np.stack(feats_out, axis=0),
            logits=np.stack(logits_out, axis=0),
            targets=np.stack(targets_out, axis=0),
            event_ids=np.asarray(events_out),
        )

    ap_report = acc.finish()
    ap_report["area_calibrated"] = _finalize_area_calibration(
        fit_calibration=fit_calibration,
        cal_logits=cal_logits,
        cal_targets=cal_targets,
        temp_safe=temp_safe,
        fixed_threshold=float(fixed_threshold),
        tp_tot=tp_tot,
        fp_tot=fp_tot,
        fn_tot=fn_tot,
        pred_tot=pred_tot,
        pos_tot=pos_tot,
    )
    return ap_report


def _finalize_area_calibration(
    *,
    fit_calibration: bool,
    cal_logits: Sequence[np.ndarray],
    cal_targets: Sequence[np.ndarray],
    temp_safe: float,
    fixed_threshold: float,
    tp_tot: float,
    fp_tot: float,
    fn_tot: float,
    pred_tot: float,
    pos_tot: float,
) -> dict[str, Any]:
    if fit_calibration:
        cal: dict[str, Any] = (
            dict(
                calibrate_temperature_and_area_threshold(
                    np.concatenate(cal_logits), np.concatenate(cal_targets)
                )
            )
            if cal_logits
            else {"temperature": 1.0, "threshold": 0.5, "val_f1": 0.0, "val_iou": 0.0, "area_ratio": 1.0}
        )
        cal["calibration_fitted_on"] = "val"
        return cal
    f1 = (2.0 * tp_tot) / max(1.0, 2.0 * tp_tot + fp_tot + fn_tot) if pos_tot > 0 else 0.0
    iou = tp_tot / max(1.0, tp_tot + fp_tot + fn_tot) if pos_tot > 0 else 0.0
    return {
        "temperature": float(temp_safe),
        "threshold": float(fixed_threshold),
        "val_f1": f1,
        "val_iou": iou,
        "area_ratio": pred_tot / max(1.0, pos_tot),
        "calibration_fitted_on": "val_frozen",
    }


@torch.no_grad()
def evaluate_ensemble_tiled128(
    models_and_temps: Sequence[tuple[torch.nn.Module, float]],
    loader: DataLoader[Any],
    device: torch.device,
    *,
    expected_year: int | None,
    tile_size: int = 128,
    tta_views: int = 4,
    tile_batch_size: int = 64,
    fit_calibration: bool = True,
    fixed_blend_mode: str | None = None,
    fixed_temperature: float = 1.0,
    fixed_threshold: float = 0.5,
    max_cal_pixels: int = 2_000_000,
    means: np.ndarray | None = None,
    stds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate multi-backbone ensemble AP across exact 128px tiles (zero TEST leak when fit_calibration=False)."""
    if not models_and_temps:
        raise ValueError("models_and_temps must be non-empty")
    if fixed_blend_mode is not None and fixed_blend_mode not in {"logit_mean", "prob_mean"}:
        raise ValueError(f"Unsupported fixed_blend_mode={fixed_blend_mode!r}")
    if not fit_calibration and fixed_blend_mode not in {"logit_mean", "prob_mean"}:
        raise ValueError("fixed_blend_mode is required when fit_calibration=False")
    was_training = [m.training for m, _ in models_and_temps]
    for m, _ in models_and_temps:
        m.eval()
    means_t = torch.from_numpy(means.astype(np.float32)).to(device) if means is not None else None
    stds_t = torch.from_numpy(stds.astype(np.float32)).to(device) if stds is not None else None
    acc_prob = EventAPAccumulator()
    acc_logit = EventAPAccumulator()
    cal_logits_prob: list[np.ndarray] = []
    cal_logits_logit: list[np.ndarray] = []
    cal_targets: list[np.ndarray] = []
    cal_kept = 0
    tp_tot, fp_tot, fn_tot, pos_tot, pred_tot = 0.0, 0.0, 0.0, 0.0, 0.0
    temp_safe = max(1e-3, float(fixed_temperature))
    n_total = len(loader)
    per_sample_budget = max(256, max_cal_pixels // max(1, n_total))
    cal_cap = int(max_cal_pixels * 1.5)
    t_ev0 = time.perf_counter()

    try:
        for idx, batch in enumerate(loader):
            inputs, labels = batch[0], batch[1]
            _, _, _, height, width = inputs.shape
            scene_stride = max(1, (int(height) * int(width)) // per_sample_budget)
            event_id = (
                ordered_event_id(loader, idx, expected_year=expected_year)
                if expected_year is not None
                else f"synthetic/ev_{idx:03d}"
            )
            preds_per_model = [
                _iter_tiled_scene_logits(
                    m,
                    inputs,
                    device,
                    tile_size=tile_size,
                    tta_views=tta_views,
                    tile_batch_size=tile_batch_size,
                    means_t=means_t,
                    stds_t=stds_t,
                    ctrl_seed=1337 + idx,
                )
                for m, _ in models_and_temps
            ]
            n_models = float(len(models_and_temps))
            for tile_i, (top, left, vh, vw, _) in enumerate(preds_per_model[0]):
                prob_sum = np.zeros((vh * vw,), dtype=np.float64)
                logit_sum = np.zeros((vh * vw,), dtype=np.float64)
                for m_idx, (_, temp_m) in enumerate(models_and_temps):
                    lg_m = preds_per_model[m_idx][tile_i][4].ravel().astype(np.float64)
                    t_safe = max(1e-3, float(temp_m))
                    scaled_m = np.clip(lg_m / t_safe, -40.0, 40.0)
                    logit_sum += scaled_m
                    prob_sum += 1.0 / (1.0 + np.exp(-scaled_m))
                probs_mean = np.clip(prob_sum / n_models, 1e-6, 1.0 - 1e-6).astype(np.float32)
                logits_from_prob = np.log(probs_mean / (1.0 - probs_mean)).astype(np.float32)
                logits_mean = np.clip(logit_sum / n_models, -40.0, 40.0).astype(np.float32)
                probs_from_logit = np.clip(
                    1.0 / (1.0 + np.exp(-logits_mean)), 1e-6, 1.0 - 1e-6
                ).astype(np.float32)
                t_np = (labels[0, top : top + vh, left : left + vw].numpy() > 0.5).astype(np.uint8).ravel()
                acc_prob.add(event_id, probs_mean, t_np)
                acc_logit.add(event_id, probs_from_logit, t_np)
                if fit_calibration:
                    if cal_kept < cal_cap:
                        cal_logits_prob.append(logits_from_prob[::scene_stride])
                        cal_logits_logit.append(logits_mean[::scene_stride])
                        t_sub = t_np[::scene_stride].astype(np.float32)
                        cal_targets.append(t_sub)
                        cal_kept += int(t_sub.size)
                else:
                    chosen_logits = logits_mean if fixed_blend_mode == "logit_mean" else logits_from_prob
                    p_frozen = 1.0 / (
                        1.0 + np.exp(-np.clip(chosen_logits.astype(np.float64) / temp_safe, -40.0, 40.0))
                    )
                    pred_m = p_frozen >= float(fixed_threshold)
                    tgt_m = t_np > 0
                    inter = float(np.logical_and(pred_m, tgt_m).sum())
                    pred_area = float(pred_m.sum())
                    tgt_area = float(tgt_m.sum())
                    tp_tot += inter
                    pred_tot += pred_area
                    pos_tot += tgt_area
                    fp_tot += pred_area - inter
                    fn_tot += tgt_area - inter
            if n_total >= 500 and (idx + 1) % 1000 == 0:
                print(
                    f"[Track2 Ensemble Eval] {idx + 1}/{n_total} elapsed={time.perf_counter() - t_ev0:.1f}s",
                    flush=True,
                )
    finally:
        for (m, _), wt in zip(models_and_temps, was_training, strict=True):
            m.train(wt)

    rep_prob = acc_prob.finish()
    rep_logit = acc_logit.finish()
    prob_ap = float(rep_prob["micro_average_precision"])
    logit_ap = float(rep_logit["micro_average_precision"])
    if fixed_blend_mode == "logit_mean":
        blend_mode = "logit_mean"
        ap_report = rep_logit
        chosen_cal_logits = cal_logits_logit
    elif fixed_blend_mode == "prob_mean":
        blend_mode = "prob_mean"
        ap_report = rep_prob
        chosen_cal_logits = cal_logits_prob
    elif logit_ap > prob_ap:
        blend_mode = "logit_mean"
        ap_report = rep_logit
        chosen_cal_logits = cal_logits_logit
    else:
        blend_mode = "prob_mean"
        ap_report = rep_prob
        chosen_cal_logits = cal_logits_prob
    ap_report["prob_mean_ap"] = prob_ap
    ap_report["logit_mean_ap"] = logit_ap
    ap_report["ensemble_blend_mode"] = blend_mode
    ap_report["area_calibrated"] = _finalize_area_calibration(
        fit_calibration=fit_calibration,
        cal_logits=chosen_cal_logits,
        cal_targets=cal_targets,
        temp_safe=temp_safe,
        fixed_threshold=float(fixed_threshold),
        tp_tot=tp_tot,
        fp_tot=fp_tot,
        fn_tot=fn_tot,
        pred_tot=pred_tot,
        pos_tot=pos_tot,
    )
    return ap_report


@preserve_training_mode
def export_val_logits_npz(
    model: torch.nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    expected_year: int | None,
    out_npz: Path,
    export_size: int = 64,
    tile_size: int = 128,
    tta_views: int = 1,
    tile_batch_size: int = 64,
    means: np.ndarray | None = None,
    stds: np.ndarray | None = None,
) -> Path:
    """Export tiled-reconstructed downsampled VAL features, logits, binary targets & event_ids for Track 3 DUDES."""
    feat_idx = [39, 38, 7, 40, 13, 41, 35, 42, 0, 1, 2, 12]
    feats_out: list[np.ndarray] = []
    logits_out: list[np.ndarray] = []
    targets_out: list[np.ndarray] = []
    events_out: list[str] = []

    means_t = torch.from_numpy(means.astype(np.float32)).to(device) if means is not None else None
    stds_t = torch.from_numpy(stds.astype(np.float32)).to(device) if stds is not None else None
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            inputs, labels = batch[0], batch[1]
            ev = (
                ordered_event_id(loader, idx, expected_year=expected_year)
                if expected_year is not None
                else f"synthetic/ev_{idx:03d}"
            )
            _, _, ch_in, height, width = inputs.shape
            full_logits = torch.zeros((1, 1, height, width), dtype=torch.float32)
            tile_preds = _iter_tiled_scene_logits(
                model,
                inputs,
                device,
                tile_size=tile_size,
                tta_views=tta_views,
                tile_batch_size=tile_batch_size,
                means_t=means_t,
                stds_t=stds_t,
                ctrl_seed=1337 + idx,
            )
            for top, left, vh, vw, tile_logits_2d in tile_preds:
                full_logits[0, 0, top : top + vh, left : left + vw] = torch.from_numpy(tile_logits_2d)

            if ch_in == 23:
                assert means_t is not None and stds_t is not None
                last_exp = expand_wsts_23_to_43_torch(inputs[:, -1:].to(device), means_t, stds_t)
                feat_last = last_exp[:, 0, feat_idx].cpu()
            else:
                feat_last = inputs[:, -1, feat_idx].float()
            labels_4d = labels.float().unsqueeze(1)
            if height < export_size or width < export_size:
                pad_h, pad_w = max(0, export_size - height), max(0, export_size - width)
                feat_last = functional.pad(feat_last, (0, pad_w, 0, pad_h))
                full_logits = functional.pad(full_logits, (0, pad_w, 0, pad_h))
                labels_4d = functional.pad(labels_4d, (0, pad_w, 0, pad_h))

            f_ds = functional.adaptive_avg_pool2d(feat_last, (export_size, export_size))[0].numpy()
            l_ds = functional.adaptive_avg_pool2d(full_logits, (export_size, export_size))[0, 0].numpy()
            t_ds = functional.adaptive_max_pool2d(labels_4d, (export_size, export_size))[0, 0].numpy() > 0.5
            feats_out.append(f_ds.astype(np.float32))
            logits_out.append(l_ds.astype(np.float32))
            targets_out.append(t_ds.astype(np.uint8))
            events_out.append(ev)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        features=np.stack(feats_out, axis=0),
        logits=np.stack(logits_out, axis=0),
        targets=np.stack(targets_out, axis=0),
        event_ids=np.asarray(events_out),
    )
    return out_npz


def _build_synthetic_datasets(
    seed: int = 42,
    *,
    include_next_target: bool = False,
) -> tuple[Dataset[Any], Dataset[Any]]:
    class _SynDS(Dataset[Any]):
        def __init__(self, n: int, s: int, with_next: bool = False) -> None:
            self.with_next = with_next
            rng = np.random.default_rng(s)
            self.x = rng.normal(0.0, 0.5, size=(n, 5, 43, 128, 128)).astype(np.float32)
            # Structured directional signal so wind & active fire carry learnable signal
            yy, xx = np.mgrid[:128, :128]
            self._y_list: list[np.ndarray] = []
            self._y2_list: list[np.ndarray] = []
            for i in range(n):
                cx, cy = 48 + (i % 5) * 8, 48 + (i % 4) * 8
                r2 = (xx - cx) ** 2 + (yy - cy) ** 2
                self.x[i, :, 39] = (r2 < 64).astype(np.float32)
                theta = float(i % 6) * math.pi / 3.0
                self.x[i, :, 7] = math.sin(theta)
                self.x[i, :, 40] = math.cos(theta)
                self.x[i, :, 35] = math.sin(theta)
                self.x[i, :, 42] = math.cos(theta)
                shift_x = int(round(3.0 * math.sin(theta)))
                shift_y = int(round(-3.0 * math.cos(theta)))
                r2_next = (xx - (cx + shift_x)) ** 2 + (yy - (cy + shift_y)) ** 2
                self._y_list.append((r2_next < 72).astype(np.float32))
                r2_next2 = (xx - (cx + 2 * shift_x)) ** 2 + (yy - (cy + 2 * shift_y)) ** 2
                self._y2_list.append((r2_next2 < 80).astype(np.float32))
            self.y = np.stack(self._y_list, axis=0)
            self.y2 = np.stack(self._y2_list, axis=0)

        def __len__(self) -> int:
            return len(self.x)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
            x_t = torch.from_numpy(self.x[idx])
            y_t = torch.from_numpy(self.y[idx])
            if self.with_next:
                ts_t = torch.from_numpy(_binary_tsdf(self.y[idx] > 0.5)).unsqueeze(0)
                return (
                    x_t,
                    y_t,
                    ts_t,
                    torch.from_numpy(self.y2[idx]),
                    torch.tensor(1.0, dtype=torch.float32),
                )
            return x_t, y_t

    return _SynDS(8, seed, with_next=include_next_target), _SynDS(4, seed + 100, with_next=False)


def _wsts_worker_init(worker_id: int) -> None:
    info = torch.utils.data.get_worker_info()
    if info is not None and isinstance(info.dataset, WSTSHDF5Dataset):
        base_seed = int(info.seed % (2**31))
        info.dataset.rng = np.random.default_rng(base_seed + worker_id * 1009)


def _make_train_loader(
    ds: Dataset[Any],
    *,
    batch_size: int,
    pool_fires: int,
    seed: int,
    pin_memory: bool,
    num_workers: int = 0,
) -> DataLoader[Any]:
    if isinstance(ds, WSTSHDF5Dataset) and ds.mmap_dir is None:
        sampler = FirePoolSampler(ds.index_map, pool_fires=pool_fires, seed=seed)
        return DataLoader(
            ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            worker_init_fn=_wsts_worker_init if num_workers > 0 else None,
            persistent_workers=(num_workers > 0),
            pin_memory=pin_memory,
        )
    if isinstance(ds, WSTSHDF5Dataset):
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            worker_init_fn=_wsts_worker_init if num_workers > 0 else None,
            persistent_workers=(num_workers > 0),
            pin_memory=pin_memory,
        )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Track 2 Physics-Gated UTAE-AR on WSTS")
    parser.add_argument("--hdf5-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "track2_wsts_utae_ar")
    parser.add_argument("--mode", choices=("fold0_val", "12fold_test"), default="fold0_val")
    parser.add_argument("--fold-id", type=int, default=0)
    parser.add_argument("--recipe-json", type=Path, default=None)
    parser.add_argument("--backbone", default="resnet18")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--control-mode", choices=VALID_CONTROL_MODES, default="none")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--drop-path-rate", type=float, default=0.05)
    parser.add_argument("--tta-views", type=int, default=4)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--pretrain-hdf5-root", type=Path, default=None)
    parser.add_argument("--pretrain-years", nargs="*", type=int, default=())
    parser.add_argument("--pretrain-epochs", type=int, default=3)
    parser.add_argument(
        "--feature-subset",
        choices=("all", "veg", "veg_topo"),
        default="all",
    )
    parser.add_argument(
        "--loss-mode",
        choices=("bce_tsdf", "focal_clean", "focal_dice_tsdf"),
        default="bce_tsdf",
    )
    parser.add_argument("--bce-pos-weight", type=float, default=10.0)
    parser.add_argument("--focal-alpha", type=float, default=0.75)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--dice-weight", type=float, default=0.0)
    parser.add_argument("--tsdf-weight", type=float, default=0.05)
    parser.add_argument("--rollout-steps", type=int, default=1)
    parser.add_argument("--rollout-weight", type=float, default=0.35)
    parser.add_argument("--use-physics-attention", action="store_true")
    parser.add_argument("--use-advection", action="store_true")
    parser.add_argument("--no-reliability-gate", action="store_true")
    parser.add_argument("--full-res-env-channels", type=int, default=24)
    parser.add_argument("--attention-heads", type=int, default=16)
    parser.add_argument("--bottleneck-dropout", type=float, default=0.05)
    parser.add_argument("--input-noise-std", type=float, default=0.0)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--encoder-lr-mult", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--eval-start", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--max-cache-bytes", type=int, default=2_000_000_000)
    parser.add_argument("--mmap-dir", type=Path, default=None)
    parser.add_argument("--export-val-npz", type=Path, default=None)
    parser.add_argument("--export-size", type=int, default=96)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)

    fold = official_fold_row(args.fold_id)
    if args.mode == "12fold_test":
        if args.recipe_json is None or not args.recipe_json.is_file():
            raise RuntimeError("12fold_test is LOCKED until --recipe-json is frozen via wsts_recipe_contract")
        recipe = json.loads(args.recipe_json.read_text(encoding="utf-8"))
        runner_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        errs = recipe_errors(recipe, fold_id=args.fold_id, runner_sha256=runner_sha)
        if errs:
            raise RuntimeError(f"Frozen 12-fold recipe verification failed: {errs}")
    elif args.mode == "fold0_val":
        if args.fold_id != 0:
            raise RuntimeError(
                f"SEALED FOLD-0 VIOLATION: --mode fold0_val permits ONLY --fold-id 0, got {args.fold_id}"
            )
        assert int(fold["test_year"]) == 2021
        if args.hdf5_root is not None:
            direct_2021 = list(args.hdf5_root.rglob("*2021*"))
            if direct_2021:
                raise RuntimeError(
                    f"SEALED FOLD-0 VIOLATION: 2021 data present under Fold-0 dir {args.hdf5_root}: {direct_2021[:3]}"
                )
        forbidden_years = {int(fold["test_year"])}
        assert not (forbidden_years & set(fold["train_years"])) and fold["val_year"] not in forbidden_years

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    use_amp, amp_dtype, use_scaler = _resolve_amp(device, args.backbone)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    use_mmap = args.mmap_dir is not None and not args.synthetic_smoke
    num_w = (
        0
        if (os.name == "nt" or args.synthetic_smoke)
        else (
            0
            if (args.num_workers < 0 and use_mmap)
            else (2 if args.num_workers < 0 else max(0, int(args.num_workers)))
        )
    )
    train_cache_bytes = (
        max(256_000_000, int(args.max_cache_bytes) // max(1, num_w))
        if num_w > 0
        else int(args.max_cache_bytes)
    )
    means: np.ndarray | None = None
    stds: np.ndarray | None = None
    means_t: torch.Tensor | None = None
    stds_t: torch.Tensor | None = None
    if args.synthetic_smoke:
        train_ds, val_ds = _build_synthetic_datasets(
            args.seed, include_next_target=(int(args.rollout_steps) >= 2)
        )
        expected_val_year: int | None = None
        pos_weight = 25.0
    else:
        if args.hdf5_root is None:
            raise ValueError("--hdf5-root is required unless --synthetic-smoke is set")
        if args.mode == "fold0_val" and fold["test_year"] in fold["train_years"]:
            raise RuntimeError("Fold leakage")
        means, stds, pos_weight = compute_fold_stats_and_pos_weight(
            args.hdf5_root, fold["train_years"], cache_dir=args.out_dir.parent
        )
        means_t = torch.from_numpy(means.astype(np.float32)).to(device)
        stds_t = torch.from_numpy(stds.astype(np.float32)).to(device)
        train_ds = WSTSHDF5Dataset(
            args.hdf5_root,
            fold["train_years"],
            means=means,
            stds=stds,
            is_train=True,
            cache_dir=args.out_dir.parent,
            max_cache_bytes=train_cache_bytes,
            mmap_dir=args.mmap_dir,
            return_raw_23=use_mmap,
            include_next_target=(int(args.rollout_steps) >= 2),
            seed=args.seed,
        )
        val_ds = WSTSHDF5Dataset(
            args.hdf5_root,
            [fold["val_year"]],
            means=means,
            stds=stds,
            is_train=False,
            cache_dir=args.out_dir.parent,
            max_cache_bytes=800_000_000,
            mmap_dir=args.mmap_dir,
            return_raw_23=use_mmap,
            seed=args.seed + 1,
        )
        expected_val_year = int(fold["val_year"])

    pin_mem = device.type == "cuda"
    train_loader = _make_train_loader(
        train_ds,
        batch_size=args.batch_size,
        pool_fires=8,
        seed=args.seed,
        pin_memory=pin_mem,
        num_workers=num_w,
    )
    val_num_w = 1 if (os.name != "nt" and not args.synthetic_smoke and num_w > 0) else 0
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        sampler=SequentialSampler(cast(Any, val_ds)),
        num_workers=val_num_w,
        persistent_workers=(val_num_w > 0),
        pin_memory=pin_mem,
    )

    model = PhysicsGatedUTAEAR(
        spec_for_wsts_subset(
            args.feature_subset,
            backbone_name=args.backbone,
            pretrained=bool(args.pretrained and not args.synthetic_smoke),
            attention_heads=int(args.attention_heads),
            rollout_steps=int(args.rollout_steps),
            use_physics_attention=bool(args.use_physics_attention),
            use_advection=bool(args.use_advection),
            use_reliability_gate=bool(not args.no_reliability_gate),
            full_res_env_channels=int(args.full_res_env_channels),
            drop_path_rate=float(args.drop_path_rate),
            bottleneck_dropout=float(args.bottleneck_dropout),
            input_noise_std=float(args.input_noise_std),
            control_mode=args.control_mode,
        )
    ).to(device)
    last_ckpt_path = args.out_dir / f"last_fold{args.fold_id}_{args.backbone}_{args.control_mode}.pt"
    can_resume = args.resume and last_ckpt_path.is_file()

    def _compute_loss(
        logits_t: torch.Tensor,
        target_t: torch.Tensor,
        *,
        focal_pos_w: float,
        tsdf_p: torch.Tensor | None = None,
        tsdf_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if args.loss_mode == "bce_tsdf":
            return wsts_bce_tsdf_loss(
                logits_t,
                target_t,
                pos_weight=float(args.bce_pos_weight),
                dice_weight=float(args.dice_weight),
                tsdf_pred=tsdf_p,
                tsdf_target=tsdf_t,
                tsdf_weight=float(args.tsdf_weight),
            )
        if args.loss_mode == "focal_clean":
            return wsts_clean_focal_loss(
                logits_t,
                target_t,
                alpha=float(args.focal_alpha),
                gamma=float(args.focal_gamma),
                dice_weight=float(args.dice_weight),
                tsdf_pred=tsdf_p,
                tsdf_target=tsdf_t,
                tsdf_weight=float(args.tsdf_weight),
            )
        return wsts_focal_dice_tsdf_loss(
            logits_t,
            target_t,
            positive_class_weight=focal_pos_w,
            tsdf_pred=tsdf_p,
            tsdf_target=tsdf_t,
        )

    # Optional external multi-year pretraining (strictly disjoint from fold val & test years)
    if args.pretrain_hdf5_root is not None and args.pretrain_years and not args.synthetic_smoke and not can_resume:
        pt_years = [int(y) for y in args.pretrain_years]
        overlap = set(pt_years) & {int(fold["val_year"]), int(fold["test_year"])}
        if overlap:
            raise RuntimeError(f"PRETRAIN LEAKAGE: years {sorted(overlap)} overlap fold VAL/TEST")
        pt_means, pt_stds, pt_pos_w = compute_fold_stats_and_pos_weight(
            args.pretrain_hdf5_root, pt_years, cache_dir=args.out_dir.parent
        )
        pt_ds = WSTSHDF5Dataset(
            args.pretrain_hdf5_root,
            pt_years,
            means=pt_means,
            stds=pt_stds,
            is_train=True,
            cache_dir=args.out_dir.parent,
            max_cache_bytes=3_000_000_000,
            seed=args.seed,
        )
        pt_loader = _make_train_loader(
            pt_ds,
            batch_size=args.batch_size,
            pool_fires=8,
            seed=args.seed + 11,
            pin_memory=pin_mem,
        )
        pt_opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        for p_ep in range(1, args.pretrain_epochs + 1):
            model.train()
            p_acc_t = torch.zeros((), device=device)
            for b_idx, batch in enumerate(pt_loader):
                xb = slice_wsts_feature_subset(
                    batch[0].to(device, non_blocking=True), args.feature_subset
                )
                yb = batch[1].to(device, non_blocking=True)
                if yb.ndim == 3:
                    yb = yb.unsqueeze(1)
                pt_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(xb, return_aux=True, control_seed=args.seed + p_ep * 1000 + b_idx)
                    assert isinstance(out, dict)
                    loss = _compute_loss(out["logits"], yb, focal_pos_w=pt_pos_w)
                scaler.scale(loss).backward()
                scaler.unscale_(pt_opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(pt_opt)
                scaler.update()
                p_acc_t = p_acc_t + loss.detach()
            print(
                f"[Track2 Pretrain] ep={p_ep}/{args.pretrain_epochs} "
                f"loss={float(p_acc_t.item()) / max(1, len(pt_loader)):.4f}",
                flush=True,
            )
        pt_ds.close()

    # Initialize EMA AFTER optional external pretraining so random weights never enter shadow
    ema = ModelEMA(model, decay=float(args.ema_decay))
    enc_mult = float(args.encoder_lr_mult)
    if not model.pretrained_loaded and enc_mult < 1.0:
        enc_mult = 1.0
    if abs(enc_mult - 1.0) > 1e-6:
        enc_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
        other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
        optimizer = torch.optim.AdamW(
            [
                {"params": enc_params, "lr": args.lr * enc_mult},
                {"params": other_params, "lr": args.lr},
            ],
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = min(total_steps - 1, max(0, int(args.warmup_epochs) * len(train_loader)))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    gpu_rng = np.random.default_rng(args.seed + 77)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 1
    best_ap = -1.0
    best_val_temp = 1.0
    best_val_thresh = 0.5
    best_source = "raw"
    history: list[dict[str, Any]] = []

    if can_resume:
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        ema.shadow = {k: v.to(device) for k, v in ckpt["ema"].items()}
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_ap = float(ckpt.get("best_ap", -1.0))
        best_val_temp = float(ckpt.get("best_val_temp", 1.0))
        best_val_thresh = float(ckpt.get("best_val_thresh", 0.5))
        best_source = str(ckpt.get("best_source", "raw"))
        history = list(ckpt.get("history", []))
        print(f"[Track2 Resume] Resuming fold={args.fold_id} {args.backbone}/{args.control_mode} from epoch {start_epoch}", flush=True)

    print(
        f"[Track2 Init] fold={args.fold_id} {args.backbone}/{args.control_mode} "
        f"train_samples={len(cast(Any, train_ds))} val_samples={len(cast(Any, val_ds))} "
        f"amp_dtype={amp_dtype} scaler={use_scaler} workers={num_w}",
        flush=True,
    )
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_acc_t = torch.zeros((), device=device)
        n_b = 0
        consecutive_nonfinite = 0
        for b_idx, batch in enumerate(train_loader):
            xb = batch[0].to(device, non_blocking=True)
            yb = batch[1].to(device, non_blocking=True)
            if yb.ndim == 3:
                yb = yb.unsqueeze(1)
            if len(batch) >= 3:
                tsdf_tgt = batch[2].to(device, non_blocking=True)
            else:
                tsdf_tgt = torch.from_numpy(
                    np.stack([_binary_tsdf(yb[i, 0].detach().cpu().numpy() > 0.5) for i in range(yb.shape[0])], axis=0)
                ).unsqueeze(1).to(device)
            yb2 = batch[3].to(device, non_blocking=True) if len(batch) >= 5 else None
            has_y2 = batch[4].to(device, non_blocking=True) if len(batch) >= 5 else None
            if yb2 is not None and yb2.ndim == 3:
                yb2 = yb2.unsqueeze(1)

            if xb.shape[2] == 23:
                assert means_t is not None and stds_t is not None
                xb = expand_wsts_23_to_43_torch(xb, means_t, stds_t)
                if isinstance(train_ds, WSTSHDF5Dataset) and train_ds.augment_d4:
                    ops = gpu_rng.integers(0, 8, size=xb.shape[0])
                    xb_aug: list[torch.Tensor] = []
                    yb_aug: list[torch.Tensor] = []
                    ts_aug: list[torch.Tensor] = []
                    yb2_aug: list[torch.Tensor] = []
                    for i_b in range(xb.shape[0]):
                        op_i = int(ops[i_b])
                        if op_i == 0:
                            xb_aug.append(xb[i_b])
                            yb_aug.append(yb[i_b])
                            ts_aug.append(tsdf_tgt[i_b])
                            if yb2 is not None:
                                yb2_aug.append(yb2[i_b])
                        else:
                            xb_aug.append(
                                transform_sincos_channels_d4(
                                    xb[i_b : i_b + 1], WSTS_VECTOR_CHANNEL_PAIRS, op_i
                                )[0]
                            )
                            yb_aug.append(
                                transform_sincos_channels_d4(yb[i_b : i_b + 1], (), op_i)[0]
                            )
                            ts_aug.append(
                                transform_sincos_channels_d4(tsdf_tgt[i_b : i_b + 1], (), op_i)[0]
                            )
                            if yb2 is not None:
                                yb2_aug.append(
                                    transform_sincos_channels_d4(yb2[i_b : i_b + 1], (), op_i)[0]
                                )
                    xb = torch.stack(xb_aug, dim=0)
                    yb = torch.stack(yb_aug, dim=0)
                    tsdf_tgt = torch.stack(ts_aug, dim=0)
                    if yb2 is not None:
                        yb2 = torch.stack(yb2_aug, dim=0)
            xb = slice_wsts_feature_subset(xb, args.feature_subset)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(
                    xb,
                    rollout_steps=int(args.rollout_steps),
                    return_aux=True,
                    control_seed=args.seed + epoch * 1000 + b_idx,
                )
                assert isinstance(out, dict)
                loss = _compute_loss(
                    out["logits"],
                    yb,
                    focal_pos_w=pos_weight,
                    tsdf_p=out["tsdf"],
                    tsdf_t=tsdf_tgt,
                )
                if (
                    int(args.rollout_steps) >= 2
                    and yb2 is not None
                    and has_y2 is not None
                    and "rollout_logits" in out
                ):
                    valid_y2 = has_y2 > 0.5
                    if bool(valid_y2.any()):
                        loss2 = _compute_loss(
                            out["rollout_logits"][valid_y2, 1],
                            yb2[valid_y2],
                            focal_pos_w=pos_weight,
                            tsdf_p=None,
                            tsdf_t=None,
                        )
                        loss = loss + float(args.rollout_weight) * loss2
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                consecutive_nonfinite += 1
                print(
                    f"[Track2 Warn] Non-finite batch loss at ep={epoch} batch={b_idx} "
                    f"({consecutive_nonfinite}/5); skipping step",
                    flush=True,
                )
                if consecutive_nonfinite >= 5:
                    raise FloatingPointError(f"Non-finite Track 2 loss at epoch {epoch}")
                continue
            consecutive_nonfinite = 0
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            prev_scale = scaler.get_scale() if use_scaler else 1.0
            scaler.step(optimizer)
            scaler.update()
            step_skipped = bool(use_scaler and (scaler.get_scale() < prev_scale))
            if not step_skipped:
                scheduler.step()
                ema.update(model)
            loss_acc_t = loss_acc_t + loss.detach()
            n_b += 1
            if epoch == 1 and b_idx in (50, 200, 400):
                print(
                    f"[Track2 fold={args.fold_id} {args.backbone}] ep=1 "
                    f"batch={b_idx}/{len(train_loader)} elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

        if n_b == 0 or not torch.isfinite(loss_acc_t):
            raise FloatingPointError(f"Non-finite Track 2 loss at epoch {epoch}")
        mean_train_loss = float(loss_acc_t.item()) / max(1, n_b)
        t_train_end = time.perf_counter()
        train_sec = t_train_end - t0

        eval_every = max(1, int(args.eval_every))
        eval_start = max(1, int(args.eval_start))
        do_eval = (
            (epoch == args.epochs)
            or (epoch >= eval_start and epoch % eval_every == 0)
            or (args.epochs <= 5 and epoch == 1)
        )
        do_ema = do_eval and (epoch == args.epochs or (args.epochs >= 6 and epoch >= (args.epochs * 2) // 3))

        if do_eval:
            raw_rep = evaluate_tiled128(
                model,
                val_loader,
                device,
                expected_year=expected_val_year,
                tta_views=1,
                tile_batch_size=64,
                fit_calibration=True,
                means=means,
                stds=stds,
            )
            assert model.training is True, "preserve_training_mode must restore model.train()"
            raw_ap = float(raw_rep["micro_average_precision"])
            cand_rep = raw_rep
            cand_ap = raw_ap
            cand_source = "raw"

            # Also evaluate EMA shadow weights cleanly on final / midpoint checkpoints
            if do_ema:
                saved_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                try:
                    model.load_state_dict(ema.shadow)
                    ema_rep = evaluate_tiled128(
                        model,
                        val_loader,
                        device,
                        expected_year=expected_val_year,
                        tta_views=1,
                        tile_batch_size=64,
                        fit_calibration=True,
                        means=means,
                        stds=stds,
                    )
                    ema_ap = float(ema_rep["micro_average_precision"])
                    if ema_ap > cand_ap:
                        cand_ap = ema_ap
                        cand_rep = ema_rep
                        cand_source = "ema"
                finally:
                    model.load_state_dict(saved_state)
                assert model.training is True

            eval_sec = time.perf_counter() - t_train_end
            row: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": mean_train_loss,
                "val_ap": cand_ap,
                "raw_val_ap": raw_ap,
                "selected_source": cand_source,
                "area_calibrated": cand_rep["area_calibrated"],
                "train_sec": round(train_sec, 2),
                "eval_sec": round(eval_sec, 2),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            history.append(row)
            print(
                f"[Track2 fold={args.fold_id} {args.backbone} ctrl={args.control_mode}] "
                f"ep={epoch}/{args.epochs} src={cand_source} loss={row['train_loss']:.4f} val_ap={cand_ap:.5f} "
                f"f1@tau*={cand_rep['area_calibrated']['val_f1']:.4f} ratio={cand_rep['area_calibrated']['area_ratio']:.2f} "
                f"train_s={train_sec:.0f}s eval_s={eval_sec:.0f}s",
                flush=True,
            )

            if cand_ap > best_ap:
                best_ap = cand_ap
                best_source = cand_source
                best_val_temp = float(cand_rep["area_calibrated"]["temperature"])
                best_val_thresh = float(cand_rep["area_calibrated"]["threshold"])
                weights_path = args.out_dir / f"best_fold{args.fold_id}_{args.backbone}_{args.control_mode}_weights.pt"
                ema_path = args.out_dir / f"best_fold{args.fold_id}_{args.backbone}_{args.control_mode}_ema.pt"
                torch.save(ema.shadow if cand_source == "ema" else model.state_dict(), weights_path)
                torch.save(ema.shadow, ema_path)
                receipt = {
                    "schema": "wfd_track2_utae_ar_receipt_v1",
                    "fold_id": args.fold_id,
                    "mode": args.mode,
                    "backbone": args.backbone,
                    "feature_subset": args.feature_subset,
                    "attention_heads": int(args.attention_heads),
                    "loss_mode": args.loss_mode,
                    "bce_pos_weight": float(args.bce_pos_weight),
                    "focal_alpha": float(args.focal_alpha),
                    "focal_gamma": float(args.focal_gamma),
                    "dice_weight": float(args.dice_weight),
                    "tsdf_weight": float(args.tsdf_weight),
                    "rollout_steps": int(args.rollout_steps),
                    "rollout_weight": float(args.rollout_weight),
                    "use_physics_attention": bool(args.use_physics_attention),
                    "use_advection": bool(args.use_advection),
                    "use_reliability_gate": bool(not args.no_reliability_gate),
                    "full_res_env_channels": int(args.full_res_env_channels),
                    "ema_decay": float(args.ema_decay),
                    "drop_path_rate": float(args.drop_path_rate),
                    "input_noise_std": float(args.input_noise_std),
                    "pretrained_loaded": bool(model.pretrained_loaded),
                    "control_mode": args.control_mode,
                    "best_epoch": epoch,
                    "best_source": best_source,
                    "best_val_ap": best_ap,
                    "best_val_temperature": best_val_temp,
                    "best_val_threshold": best_val_thresh,
                    "parent_fold0_ap": FOLD0_PARENT_AP,
                    "freeze_gate_ap": FOLD0_FREEZE_GATE_AP,
                    "clears_freeze_gate": bool(best_ap > FOLD0_FREEZE_GATE_AP),
                    "area_calibrated": cand_rep["area_calibrated"],
                    "checkpoint_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
                    "ema_sha256": hashlib.sha256(ema_path.read_bytes()).hexdigest(),
                    "test_evaluated": False,
                    "history": history,
                }
                (args.out_dir / f"REPORT_fold{args.fold_id}_{args.backbone}_{args.control_mode}.json").write_text(
                    json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8"
                )
        else:
            row = {
                "epoch": epoch,
                "train_loss": mean_train_loss,
                "val_ap": None,
                "train_sec": round(train_sec, 2),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            history.append(row)
            print(
                f"[Track2 fold={args.fold_id} {args.backbone} ctrl={args.control_mode}] "
                f"ep={epoch}/{args.epochs} loss={mean_train_loss:.4f} train_s={train_sec:.0f}s (eval skipped)",
                flush=True,
            )

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "ema": ema.shadow,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_ap": best_ap,
                "best_val_temp": best_val_temp,
                "best_val_thresh": best_val_thresh,
                "best_source": best_source,
                "history": history,
            },
            last_ckpt_path,
        )

    rep_path = args.out_dir / f"REPORT_fold{args.fold_id}_{args.backbone}_{args.control_mode}.json"
    best_weights_path = args.out_dir / f"best_fold{args.fold_id}_{args.backbone}_{args.control_mode}_weights.pt"
    if best_weights_path.is_file() and (args.tta_views > 1 or args.export_val_npz is not None):
        model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))
        tta_rep = evaluate_tiled128(
            model,
            val_loader,
            device,
            expected_year=expected_val_year,
            tta_views=args.tta_views,
            tile_batch_size=64,
            fit_calibration=True,
            export_npz_path=args.export_val_npz,
            export_size=int(args.export_size),
            means=means,
            stds=stds,
        )
        tta_ap = float(tta_rep["micro_average_precision"])
        print(
            f"[Track2 Final TTA={args.tta_views} fold={args.fold_id} {args.backbone} ctrl={args.control_mode}] "
            f"val_ap={tta_ap:.5f} f1@tau*={tta_rep['area_calibrated']['val_f1']:.4f} "
            f"ratio={tta_rep['area_calibrated']['area_ratio']:.2f}",
            flush=True,
        )
        if rep_path.is_file():
            rep_final = json.loads(rep_path.read_text(encoding="utf-8"))
            rep_final["final_tta_views"] = int(args.tta_views)
            rep_final["final_tta_val_ap"] = tta_ap
            rep_final["final_tta_area_calibrated"] = tta_rep["area_calibrated"]
            if tta_ap >= best_ap:
                best_ap = tta_ap
                best_val_temp = float(tta_rep["area_calibrated"]["temperature"])
                best_val_thresh = float(tta_rep["area_calibrated"]["threshold"])
                rep_final["best_val_ap"] = best_ap
                rep_final["best_val_temperature"] = best_val_temp
                rep_final["best_val_threshold"] = best_val_thresh
                rep_final["clears_freeze_gate"] = bool(best_ap > FOLD0_FREEZE_GATE_AP)
                rep_final["area_calibrated"] = tta_rep["area_calibrated"]
            rep_final["history"] = history
            rep_path.write_text(json.dumps(rep_final, indent=2, default=str) + "\n", encoding="utf-8")
    elif rep_path.is_file():
        rep_final = json.loads(rep_path.read_text(encoding="utf-8"))
        rep_final["history"] = history
        rep_path.write_text(json.dumps(rep_final, indent=2, default=str) + "\n", encoding="utf-8")

    if args.mode == "12fold_test" and args.hdf5_root is not None and not args.synthetic_smoke:
        model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))
        means_test, stds_test, _ = compute_fold_stats_and_pos_weight(
            args.hdf5_root, fold["train_years"], cache_dir=args.out_dir.parent
        )
        test_ds = WSTSHDF5Dataset(
            args.hdf5_root,
            [fold["test_year"]],
            means=means_test,
            stds=stds_test,
            is_train=False,
            cache_dir=args.out_dir.parent,
            max_cache_bytes=800_000_000,
            mmap_dir=args.mmap_dir,
            return_raw_23=use_mmap,
            seed=args.seed + 99,
        )
        test_loader = DataLoader(test_ds, batch_size=1, sampler=SequentialSampler(cast(Any, test_ds)), num_workers=0)
        # Strictly apply frozen VAL calibration (temperature, threshold); NEVER fit on TEST
        test_rep = evaluate_tiled128(
            model,
            test_loader,
            device,
            expected_year=int(fold["test_year"]),
            tta_views=args.tta_views,
            tile_batch_size=64,
            fit_calibration=False,
            fixed_temperature=best_val_temp,
            fixed_threshold=best_val_thresh,
            means=means_test,
            stds=stds_test,
        )
        test_ds.close()
        test_report = {
            "schema": "wfd_track2_12fold_single_test_v1",
            "fold_id": args.fold_id,
            "test_year": fold["test_year"],
            "test_evaluated": True,
            "best_val_temperature_applied": best_val_temp,
            "best_val_threshold_applied": best_val_thresh,
            "tiled128_test_ap": float(test_rep["micro_average_precision"]),
            "test_event_metrics": test_rep,
            "checkpoint_sha256": hashlib.sha256(best_weights_path.read_bytes()).hexdigest(),
        }
        (args.out_dir / f"FOLD_{args.fold_id:02d}_TEST_REPORT.json").write_text(
            json.dumps(test_report, indent=2, default=str) + "\n", encoding="utf-8"
        )
    if hasattr(train_ds, "close"):
        train_ds.close()
    if hasattr(val_ds, "close"):
        val_ds.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
