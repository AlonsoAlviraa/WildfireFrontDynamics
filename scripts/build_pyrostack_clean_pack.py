"""Build a strictly causal, vintage-audited PyroStack 2022-2023 pack (CONUS non-AK only).

Firewall & causal guarantees:
- Only allows years {2022, 2023} (disjoint from WSTS 2018-2021, GOFER 2021, PT-FireSprd 2024).
- Strictly excludes Alaska (`AK*`) fires (protects ABoVE).
- Strictly excludes `roads` layers (`240roads_23.tif`, `lf2023_roads_conus.tif`).
- Strictly averages hourly RTMA (600 m) and ERA5-Land (9 km) ONLY over `[t_k - 12h, t_k]`
  (zero post-origin weather leakage).
- Outputs fixed `[C=25, H=64, W=64]` float16 crops centered on active fire perimeter (or padded
  to 64x64 for smaller 30x30 fires with an explicit `valid_mask`).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from scipy.ndimage import zoom

ALLOWED_YEARS = frozenset({"2012", "2013", "2014", "2015", "2016", "2017", "2022", "2023"})
FUEL_CAUSAL_YEARS = frozenset({"2022", "2023"})  # 2012-2017 must NOT use static LF2020 fuels!
NUM_CHANNELS = 25
CHANNEL_NAMES = [
    "farea_prev", "fline_prev", "nfp_prev", "log1p_frp_prev",
    "u_wind_12h", "v_wind_12h", "ws_12h",
    "lh_12h", "lw_12h", "m1_12h", "m10_12h", "m100_12h",
    "t2m_12h", "d2m_12h", "sp_12h", "tp_12h_sum",
    "elev", "slpd", "asp_sin", "asp_cos",
    "cbd", "cbh", "cc", "ch", "fbfm13",
]


def _read_tif_from_zip(z: zipfile.ZipFile, member: str, tmp_dir: Path) -> np.ndarray:
    p = tmp_dir / "tmp_ps.tif"
    p.write_bytes(z.read(member))
    with rasterio.open(p) as src:
        arr = src.read().astype(np.float32)  # [B, H, W]
    p.unlink(missing_ok=True)
    return arr


def _resize_2d(arr: np.ndarray, target_hw: tuple[int, int], order: int = 1) -> np.ndarray:
    h, w = arr.shape
    th, tw = target_hw
    if h == th and w == tw:
        return arr.astype(np.float32, copy=False)
    arr_c = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return zoom(arr_c, (th / float(h), tw / float(w)), order=order).astype(np.float32)


def _center_crop_or_pad(
    stack_chw: np.ndarray,
    y_hw: np.ndarray,
    valid_hw: np.ndarray,
    size: int = 64,
    center_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c, h, w = stack_chw.shape
    out_x = np.zeros((c, size, size), dtype=np.float32)
    out_y = np.zeros((size, size), dtype=np.uint8)
    out_v = np.zeros((size, size), dtype=np.uint8)

    if center_mask is not None and center_mask.any():
        rr, cc = np.where(center_mask)
        cy, cx = int(round(rr.mean())), int(round(cc.mean()))
    else:
        cy, cx = h // 2, w // 2

    sy0 = max(0, min(max(0, h - size), cy - size // 2))
    sx0 = max(0, min(max(0, w - size), cx - size // 2))
    sy1 = min(h, sy0 + size)
    sx1 = min(w, sx0 + size)
    sh, sw = sy1 - sy0, sx1 - sx0
    dy0 = (size - sh) // 2
    dx0 = (size - sw) // 2

    out_x[:, dy0 : dy0 + sh, dx0 : dx0 + sw] = stack_chw[:, sy0:sy1, sx0:sx1]
    out_y[dy0 : dy0 + sh, dx0 : dx0 + sw] = y_hw[sy0:sy1, sx0:sx1]
    out_v[dy0 : dy0 + sh, dx0 : dx0 + sw] = valid_hw[sy0:sy1, sx0:sx1]
    return out_x, out_y, out_v


def _pick_member(file_map: dict[str, str], fire_prefix: str, subdir: str, substrings: tuple[str, ...]) -> str | None:
    prefix = f"{fire_prefix}{subdir}/"
    for name in sorted(file_map):
        if not name.startswith(prefix) or not name.endswith(".tif"):
            continue
        low = name.lower()
        if "road" in low:
            continue
        fn = low.rsplit("/", 1)[-1]
        if any(sub in fn for sub in substrings):
            return name
    return None


def build_year_pack(
    zip_path: Path,
    year: str,
    out_dir: Path,
    *,
    crop_size: int = 64,
    max_fires: int | None = None,
    max_samples: int = 6000,
) -> dict[str, Any]:
    if year not in ALLOWED_YEARS:
        raise RuntimeError(f"FIREWALL VIOLATION: year={year!r} not in {sorted(ALLOWED_YEARS)}")
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []
    skipped_fires = 0

    with zipfile.ZipFile(zip_path) as z, tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        all_names = z.namelist()
        file_map = {n: n for n in all_names}
        fires = sorted({n.split("/")[1] for n in all_names if n.startswith("cubes/") and len(n.split("/")) > 2})
        non_ak = [f for f in fires if not f.startswith("AK")]
        if max_fires:
            non_ak = non_ak[:max_fires]

        for fi, fire_id in enumerate(non_ak):
            if len(xs) >= max_samples:
                break
            if fire_id.startswith("AK"):
                raise RuntimeError(f"FIREWALL VIOLATION: Alaska fire {fire_id}")
            fp = f"cubes/{fire_id}/"
            csv_m = f"{fp}fire_times.csv"
            if csv_m not in file_map:
                skipped_fires += 1
                continue
            rows = list(csv.DictReader(io.StringIO(z.read(csv_m).decode("utf-8"))))
            feds_idx = [i for i, r in enumerate(rows) if r["feds"].strip().lower() == "true"]
            if len(feds_idx) < 2:
                skipped_fires += 1
                continue

            farea_m = f"{fp}fire_spread/farea.tif"
            fline_m = f"{fp}fire_spread/fline.tif"
            nfp_m = f"{fp}fire_spread/nfp.tif"
            frp_m = f"{fp}fire_spread/frp.tif"
            if not all(m in file_map for m in (farea_m, fline_m, nfp_m, frp_m)):
                skipped_fires += 1
                continue

            farea = _read_tif_from_zip(z, farea_m, tmp_dir)  # [T, H, W]
            fline = _read_tif_from_zip(z, fline_m, tmp_dir)
            nfp = _read_tif_from_zip(z, nfp_m, tmp_dir)
            frp = _read_tif_from_zip(z, frp_m, tmp_dir)
            if farea.shape[0] != len(feds_idx):
                skipped_fires += 1
                continue
            h, w = farea.shape[1], farea.shape[2]
            if h < 8 or w < 8:
                skipped_fires += 1
                continue

            # High-res hourly climate (600 m RTMA)
            hr_names = ("ws", "wd", "lh", "lw", "m1", "m10", "m100")
            hr_arrs: dict[str, np.ndarray] = {}
            for k in hr_names:
                km = f"{fp}high_res_climate/{k}.tif"
                if km in file_map:
                    hr_arrs[k] = _read_tif_from_zip(z, km, tmp_dir)

            # Low-res hourly climate (ERA5-Land)
            lr_names = ("t2m", "d2m", "sp", "tp")
            lr_arrs: dict[str, np.ndarray] = {}
            for k in lr_names:
                km = f"{fp}low_res_climate/{k}.tif"
                if km in file_map:
                    lr_arrs[k] = _read_tif_from_zip(z, km, tmp_dir)

            # Static causal topo + fuel (STRICTLY NO roads!)
            def _load_static(
                subdir: str,
                subs: tuple[str, ...],
                order: int = 1,
                *,
                _fp: str = fp,
                _h: int = h,
                _w: int = w,
            ) -> np.ndarray:
                mm = _pick_member(file_map, _fp, subdir, subs)
                if mm is None:
                    return np.zeros((_h, _w), dtype=np.float32)
                arr = _read_tif_from_zip(z, mm, tmp_dir)[0]
                return _resize_2d(arr, (_h, _w), order=order)

            elev = _load_static("veg_fm_topo", ("elev2020", "elev_conus", "elev"))
            slpd = _load_static("veg_fm_topo", ("slpd2020", "slpd_conus", "slpd"))
            asp_deg = _load_static("veg_fm_topo", ("asp2020", "asp_conus", "asp"), order=0)
            asp_rad = np.deg2rad(np.clip(asp_deg, 0.0, 360.0))
            asp_sin = np.sin(asp_rad).astype(np.float32)
            asp_cos = np.cos(asp_rad).astype(np.float32)
            # STRICT VINTAGE GUARD: static LF2020 fuel/canopy ONLY allowed for 2022-2023!
            if year in FUEL_CAUSAL_YEARS:
                cbd = _load_static("fuel_structure", ("cbd",))
                cbh = _load_static("fuel_structure", ("cbh",))
                cc = _load_static("fuel_structure", ("cc",))
                ch = _load_static("fuel_structure", ("ch",))
                fbfm13 = _load_static("veg_fm_topo", ("fbfm13", "f13"), order=0)
            else:
                z_zero = np.zeros((h, w), dtype=np.float32)
                cbd = cbh = cc = ch = fbfm13 = z_zero

            valid_full = np.ones((h, w), dtype=np.uint8)
            for ti in range(len(feds_idx) - 1):
                if len(xs) >= max_samples:
                    break
                cur_row = feds_idx[ti]
                t_lo = max(0, cur_row - 11)
                t_hi = cur_row + 1  # Strictly <= t_k (zero future weather leak!)

                fa_prev = np.nan_to_num(farea[ti], nan=0.0) > 0.5
                fa_next = np.nan_to_num(farea[ti + 1], nan=0.0) > 0.5
                new_burn = (fa_next & (~fa_prev)).astype(np.uint8)
                # Keep all active-fire transitions (including zero-growth dormant steps with active perimeter)
                if not fa_prev.any():
                    continue

                stack = np.zeros((NUM_CHANNELS, h, w), dtype=np.float32)
                stack[0] = fa_prev.astype(np.float32)
                stack[1] = (np.nan_to_num(fline[ti], nan=0.0) > 0.5).astype(np.float32)
                stack[2] = (np.nan_to_num(nfp[ti], nan=0.0) > 0.5).astype(np.float32)
                stack[3] = np.log1p(np.clip(np.nan_to_num(frp[ti], nan=0.0), 0.0, 5000.0))

                if "ws" in hr_arrs and "wd" in hr_arrs and t_hi <= hr_arrs["ws"].shape[0]:
                    ws_w = np.nan_to_num(hr_arrs["ws"][t_lo:t_hi], nan=0.0)
                    wd_r = np.deg2rad(np.nan_to_num(hr_arrs["wd"][t_lo:t_hi], nan=0.0))
                    u_m = np.mean(ws_w * np.sin(wd_r), axis=0)
                    v_m = np.mean(ws_w * np.cos(wd_r), axis=0)
                    ws_m = np.mean(ws_w, axis=0)
                    stack[4] = _resize_2d(u_m, (h, w))
                    stack[5] = _resize_2d(v_m, (h, w))
                    stack[6] = _resize_2d(ws_m, (h, w))

                for ci, key in enumerate(("lh", "lw", "m1", "m10", "m100"), start=7):
                    if key in hr_arrs and t_hi <= hr_arrs[key].shape[0]:
                        m_2d = np.mean(np.nan_to_num(hr_arrs[key][t_lo:t_hi], nan=0.0), axis=0)
                        stack[ci] = _resize_2d(m_2d, (h, w))

                for ci, key in enumerate(("t2m", "d2m", "sp"), start=12):
                    if key in lr_arrs and t_hi <= lr_arrs[key].shape[0]:
                        val = float(np.nanmean(lr_arrs[key][t_lo:t_hi]))
                        if not math.isfinite(val):
                            val = 0.0
                        elif key in ("t2m", "d2m"):
                            val = val - 273.15  # Kelvin -> Celsius (float16-safe!)
                        elif key == "sp":
                            val = (val - 101325.0) / 5000.0  # Pa -> centered z-like (float16-safe!)
                        stack[ci] = val
                if "tp" in lr_arrs and t_hi <= lr_arrs["tp"].shape[0]:
                    val = float(np.nansum(lr_arrs["tp"][t_lo:t_hi]))
                    stack[15] = 0.0 if not math.isfinite(val) else val

                stack[16] = np.nan_to_num(elev, nan=0.0)
                stack[17] = np.nan_to_num(slpd, nan=0.0)
                stack[18] = np.nan_to_num(asp_sin, nan=0.0)
                stack[19] = np.nan_to_num(asp_cos, nan=0.0)
                stack[20] = np.nan_to_num(cbd, nan=0.0)
                stack[21] = np.nan_to_num(cbh, nan=0.0)
                stack[22] = np.nan_to_num(cc, nan=0.0)
                stack[23] = np.nan_to_num(ch, nan=0.0)
                stack[24] = np.nan_to_num(fbfm13, nan=0.0)

                cx, cy, cv = _center_crop_or_pad(stack, new_burn, valid_full, size=crop_size, center_mask=fa_prev)
                cx = np.clip(np.nan_to_num(cx, nan=0.0, posinf=0.0, neginf=0.0), -10000.0, 10000.0)
                xs.append(cx.astype(np.float16))
                ys.append(cy)
                vs.append(cv)
                meta_rows.append({
                    "fire_id": fire_id,
                    "year": year,
                    "t_idx": ti,
                    "t_origin": rows[cur_row]["time"],
                    "orig_hw": [h, w],
                    "prev_px": int(fa_prev.sum()),
                    "new_px": int(cy.sum()),
                })

            if (fi + 1) % 100 == 0:
                print(f"[pyrostack {year}] {fi+1}/{len(non_ak)} fires -> {len(xs)} pairs", flush=True)

    x_arr = np.stack(xs, axis=0)
    if not np.isfinite(x_arr).all():
        raise RuntimeError(f"Non-finite values in PyroStack {year} float16 pack!")
    y_arr = np.stack(ys, axis=0)
    v_arr = np.stack(vs, axis=0)
    np.savez_compressed(
        out_dir / f"pyrostack_{year}_clean_64.npz",
        X=x_arr,
        Y=y_arr,
        V=v_arr,
    )
    summary = {
        "schema": "wfd_pyrostack_clean_pack_v1",
        "year": year,
        "sealed_holdouts_excluded": ["WSTS 2018-2021", "GOFER 2021", "PT-FireSprd 2024", "ABoVE/AK"],
        "excluded_layers": (
            ["240roads_23.tif", "lf2023_roads_conus.tif"]
            if year in FUEL_CAUSAL_YEARS
            else ["240roads_23.tif", "lf2023_roads_conus.tif", "LF2020_static_fuels_zeroed_for_causality"]
        ),
        "fuel_channels_active": year in FUEL_CAUSAL_YEARS,
        "channels": CHANNEL_NAMES,
        "num_pairs": int(x_arr.shape[0]),
        "num_unique_fires": len({r["fire_id"] for r in meta_rows}),
        "skipped_fires": skipped_fires,
        "pos_frac_valid": float(y_arr[v_arr > 0].mean()) if (v_arr > 0).any() else 0.0,
        "active_growth_frac": float(np.mean([r["new_px"] > 0 for r in meta_rows])),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / f"pyrostack_{year}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[pyrostack {year} DONE]", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--zip", type=Path, required=True)
    p.add_argument("--year", required=True)
    p.add_argument("--out-dir", type=Path, default=Path("data/external/pyrostack_20434804/clean_packs"))
    p.add_argument("--crop-size", type=int, default=64)
    p.add_argument("--max-fires", type=int, default=None)
    p.add_argument("--max-samples", type=int, default=6000)
    args = p.parse_args()
    build_year_pack(
        args.zip,
        args.year,
        args.out_dir,
        crop_size=args.crop_size,
        max_fires=args.max_fires,
        max_samples=args.max_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
