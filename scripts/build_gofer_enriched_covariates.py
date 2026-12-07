"""Build leak-free causal enriched covariates (HRRR + 30m SRTM + 30m LANDFIRE) for GOFER TRAIN/VAL.

Strictly reads ONLY `train` and `val` cases from `outputs/hourly_v1/DATASET.json`
and asserts zero exposure to the 6 sealed 2021 GOFER TEST fires or future weather.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import rasterio
import shapefile
from rasterio.crs import CRS
from rasterio.merge import merge as rasterio_merge
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely.geometry import shape
from shapely.ops import transform

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wildfire_front.ml.hourly_front import causal_grid  # noqa: E402

GOFER_SEALED_TEST_FIRES: tuple[str, ...] = (
    "KNP Complex",
    "McCash",
    "McFarland",
    "Monument",
    "River Complex",
    "Windy",
)
TARGET_CRS = "EPSG:3310"
RESOLUTION_M = 500
MARGIN_M = 15000


def _assert_no_sealed_fires(events: Sequence[str]) -> None:
    sealed_low = {s.lower() for s in GOFER_SEALED_TEST_FIRES}
    for ev in events:
        name = str(ev).split("_", 1)[-1].replace("_", " ").strip().lower()
        if name in sealed_low or any(s in name for s in sealed_low):
            raise RuntimeError(f"SEALED GOFER TEST VIOLATION: forbidden event {ev!r}")


def _magnus_vpd_kpa(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    es = 0.6108 * np.exp((17.27 * temp_c) / np.maximum(temp_c + 237.3, 1.0))
    return np.maximum(0.0, es * (1.0 - np.clip(rh_pct, 0.0, 100.0) / 100.0)).astype(np.float32)


def _load_hrrr_weather(
    hrrr_dir: Path,
    case_id: str,
    cutoff_epoch: int,
) -> tuple[np.ndarray, bool]:
    json_path = hrrr_dir / f"{case_id}.json"
    if not json_path.is_file():
        return np.zeros((3, 5), dtype=np.float32), False
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    run_utc_str = str(payload.get("run_utc", ""))
    if run_utc_str:
        run_ts = int(datetime.fromisoformat(run_utc_str).timestamp())
        if run_ts > int(cutoff_epoch):
            raise RuntimeError(
                f"FUTURE HRRR LEAKAGE in {case_id}: run_utc={run_utc_str} ({run_ts}) > cutoff={cutoff_epoch}"
            )
    vars_dict = payload["variables"]
    ugrd = np.asarray(vars_dict["UGRD"]["values"][:3], dtype=np.float32)
    vgrd = np.asarray(vars_dict["VGRD"]["values"][:3], dtype=np.float32)
    tmp_k = np.asarray(vars_dict["TMP"]["values"][:3], dtype=np.float32)
    rh = np.clip(np.asarray(vars_dict["RH"]["values"][:3], dtype=np.float32), 0.0, 100.0)
    if ugrd.shape != (3,) or vgrd.shape != (3,) or tmp_k.shape != (3,) or rh.shape != (3,):
        return np.zeros((3, 5), dtype=np.float32), False

    tmp_c = tmp_k - 273.15
    vpd = _magnus_vpd_kpa(tmp_c, rh)
    # Image coordinates: +x = East (UGRD), +y = South/down (-VGRD)
    vx = ugrd
    vy = -vgrd
    w_3x5 = np.stack((vx, vy, tmp_c, rh, vpd), axis=1).astype(np.float32)
    if not np.all(np.isfinite(w_3x5)):
        w_3x5 = np.nan_to_num(w_3x5, nan=0.0, posinf=0.0, neginf=0.0)
        return w_3x5, False
    return w_3x5, True


def _index_raster_tiles(paths: Sequence[Path], dst_crs: str) -> list[tuple[Path, tuple[float, float, float, float]]]:
    indexed: list[tuple[Path, tuple[float, float, float, float]]] = []
    for fp in paths:
        with rasterio.open(fp) as src:
            b = transform_bounds(src.crs, dst_crs, *src.bounds, densify_pts=8)
        indexed.append((fp, b))
    return indexed


def _bounds_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def _raster_canvas_bounds(hw: tuple[int, int], tf: Any) -> tuple[float, float, float, float]:
    h, w = hw
    left = float(tf.c)
    top = float(tf.f)
    right = left + float(w) * float(tf.a)
    bottom = top + float(h) * float(tf.e)
    return (min(left, right), min(bottom, top), max(left, right), max(bottom, top))


def _reproject_event_srtm(
    tile_paths: Sequence[Path],
    dst_hw: tuple[int, int],
    dst_tf: Any,
    dst_crs: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (elev_km [H,W], slope_tan [H,W], upslope_xy [2,H,W]) over exact event canvas."""
    h, w = dst_hw
    if not tile_paths:
        return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32), np.zeros((2, h, w), dtype=np.float32)

    srcs = [rasterio.open(p) for p in tile_paths]
    try:
        mosaic, mosaic_tf = rasterio_merge(srcs, nodata=-32768.0)
        src_crs = srcs[0].crs
    finally:
        for s in srcs:
            s.close()

    mosaic_f = mosaic[0].astype(np.float32)
    mosaic_f[mosaic_f <= -32700.0] = np.nan
    elev_m = np.full((h, w), np.nan, dtype=np.float32)
    reproject(
        source=mosaic_f,
        destination=elev_m,
        src_transform=mosaic_tf,
        src_crs=src_crs,
        src_nodata=float("nan"),
        dst_transform=dst_tf,
        dst_crs=CRS.from_string(dst_crs),
        dst_nodata=float("nan"),
        resampling=Resampling.bilinear,
    )
    valid = np.isfinite(elev_m)
    fill_val = float(np.nanmedian(elev_m)) if bool(valid.any()) else 0.0
    elev_filled = np.where(valid, elev_m, fill_val).astype(np.float32)

    # np.gradient axis 0 is +row (+y down/South), axis 1 is +col (+x right/East)
    dz_dy_px, dz_dx_px = np.gradient(elev_filled, float(RESOLUTION_M))
    slope_tan = np.clip(np.hypot(dz_dx_px, dz_dy_px), 0.0, 1.5).astype(np.float32)
    upslope_xy = np.stack(
        (np.clip(dz_dx_px, -1.5, 1.5), np.clip(dz_dy_px, -1.5, 1.5)),
        axis=0,
    ).astype(np.float32)
    elev_km = (elev_filled / 1000.0).astype(np.float32)
    return elev_km, slope_tan, upslope_xy


def _reproject_event_landfire(
    tile_paths: Sequence[Path],
    dst_hw: tuple[int, int],
    dst_tf: Any,
    dst_crs: str,
) -> np.ndarray:
    """Return [5, H, W] fractions: burnable (1..13), barrier (91..99), grass_shrub (1..7), timber (8..13), nodata."""
    h, w = dst_hw
    if not tile_paths:
        out = np.zeros((5, h, w), dtype=np.float32)
        out[4] = 1.0
        return out

    srcs = [rasterio.open(p) for p in tile_paths]
    try:
        ev_bounds_5070 = transform_bounds(dst_crs, srcs[0].crs, *_raster_canvas_bounds(dst_hw, dst_tf), densify_pts=16)
        mosaic, mosaic_tf = rasterio_merge(srcs, bounds=ev_bounds_5070, nodata=-9999.0)
        src_crs = srcs[0].crs
    finally:
        for s in srcs:
            s.close()

    arr = mosaic[0]
    valid = (arr > 0) & (arr != -9999)
    indicators = np.stack(
        (
            ((arr >= 1) & (arr <= 13)).astype(np.float32),
            np.isin(arr, [91, 92, 93, 98, 99]).astype(np.float32),
            ((arr >= 1) & (arr <= 7)).astype(np.float32),
            ((arr >= 8) & (arr <= 13)).astype(np.float32),
            valid.astype(np.float32),
        ),
        axis=0,
    )
    out = np.zeros((5, h, w), dtype=np.float32)
    for k in range(5):
        reproject(
            source=indicators[k],
            destination=out[k],
            src_transform=mosaic_tf,
            src_crs=src_crs,
            src_nodata=None,
            dst_transform=dst_tf,
            dst_crs=CRS.from_string(dst_crs),
            dst_nodata=0.0,
            resampling=Resampling.average,
        )
    valid_frac = np.clip(out[4], 0.0, 1.0)
    burnable = np.clip(out[0], 0.0, 1.0)
    barrier = np.clip(out[1], 0.0, 1.0)
    grass_shrub = np.clip(out[2], 0.0, 1.0)
    timber = np.clip(out[3], 0.0, 1.0)
    nodata_frac = np.clip(1.0 - valid_frac, 0.0, 1.0)
    return np.stack((burnable, barrier, grass_shrub, timber, nodata_frac), axis=0).astype(np.float32)


def build_gofer_covariates(
    *,
    hourly_dir: Path,
    gofer_shp: Path,
    hrrr_dir: Path,
    srtm_dir: Path,
    landfire_dir: Path,
    out_cov_dir: Path,
    tar_out: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ds = json.loads((hourly_dir / "DATASET.json").read_text(encoding="utf-8"))
    cases = [c for c in ds.get("cases", []) if c.get("split") in ("train", "val")]
    if not cases:
        raise RuntimeError(f"No train/val cases found in {hourly_dir / 'DATASET.json'}")
    _assert_no_sealed_fires(sorted({str(c["event"]) for c in cases}))

    wanted_keys = {(str(c["event"]), int(c["input_times_utc"][-1])) for c in cases}
    proj_3310 = pyproj.Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True).transform
    sf = shapefile.Reader(str(gofer_shp))
    bounds_map: dict[tuple[str, int], tuple[float, float, float, float]] = {}
    for sr in sf.iterShapeRecords():
        rec = sr.record.as_dict()
        ev = f"{int(rec['fyear'])}_{rec['fname']}"
        dt = datetime.strptime(rec["tUTC"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
        ts = int(dt.timestamp())
        if (ev, ts) in wanted_keys:
            geom = transform(proj_3310, shape(sr.shape.__geo_interface__))
            b = geom.bounds
            prev = bounds_map.get((ev, ts))
            bounds_map[(ev, ts)] = (
                b
                if prev is None
                else (min(prev[0], b[0]), min(prev[1], b[1]), max(prev[2], b[2]), max(prev[3], b[3]))
            )

    case_grids: dict[str, tuple[tuple[int, int], Any, tuple[float, float, float, float]]] = {}
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cases:
        cid = str(c["id"])
        ev = str(c["event"])
        key = (ev, int(c["input_times_utc"][-1]))
        if key not in bounds_map:
            raise KeyError(f"Missing GOFER shapefile record for {cid} key={key}")
        b = bounds_map[key]
        hw, tf = causal_grid(b, resolution=RESOLUTION_M, margin=MARGIN_M)
        if tuple(hw) != tuple(c["shape"]):
            raise RuntimeError(f"Grid shape mismatch for {cid}: causal_grid={hw} vs case={c['shape']}")
        case_grids[cid] = (hw, tf, b)
        by_event[ev].append(c)

    hgt_indexed = _index_raster_tiles(sorted(srtm_dir.glob("*.hgt")), TARGET_CRS)
    lf_indexed = _index_raster_tiles(sorted(landfire_dir.rglob("FBFM13.tif")), TARGET_CRS)

    out_cov_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val"):
        (out_cov_dir / sp).mkdir(parents=True, exist_ok=True)

    hrrr_ok_count = 0
    srtm_cov_events = 0
    lf_cov_events = 0
    for _ev, ev_cases in sorted(by_event.items()):
        ubs = [case_grids[str(c["id"])][2] for c in ev_cases]
        ev_poly_bounds = (
            min(b[0] for b in ubs),
            min(b[1] for b in ubs),
            max(b[2] for b in ubs),
            max(b[3] for b in ubs),
        )
        ev_hw, ev_tf = causal_grid(ev_poly_bounds, resolution=RESOLUTION_M, margin=MARGIN_M)
        ev_canvas_b = _raster_canvas_bounds(ev_hw, ev_tf)

        ev_hgts = [p for p, tb in hgt_indexed if _bounds_intersect(ev_canvas_b, tb)]
        ev_lfs = [p for p, tb in lf_indexed if _bounds_intersect(ev_canvas_b, tb)]
        if ev_hgts:
            srtm_cov_events += 1
        if ev_lfs:
            lf_cov_events += 1

        ev_elev_km, ev_slope_tan, ev_upslope_xy = _reproject_event_srtm(ev_hgts, ev_hw, ev_tf, TARGET_CRS)
        ev_fuel = _reproject_event_landfire(ev_lfs, ev_hw, ev_tf, TARGET_CRS)

        for c in ev_cases:
            cid = str(c["id"])
            sp = str(c["split"])
            hw, tf, _ = case_grids[cid]
            h_c, w_c = hw
            c0 = int(round((float(tf.c) - float(ev_tf.c)) / float(RESOLUTION_M)))
            r0 = int(round((float(ev_tf.f) - float(tf.f)) / float(RESOLUTION_M)))
            if r0 < 0 or c0 < 0 or r0 + h_c > ev_hw[0] or c0 + w_c > ev_hw[1]:
                raise RuntimeError(f"Subgrid alignment error for {cid}: r0={r0} c0={c0} hw={hw} ev_hw={ev_hw}")
            if abs(float(ev_tf.c) + c0 * RESOLUTION_M - float(tf.c)) > 1e-4 or abs(
                float(ev_tf.f) - r0 * RESOLUTION_M - float(tf.f)
            ) > 1e-4:
                raise RuntimeError(f"Transform alignment error for {cid}")

            terrain = np.stack(
                (
                    ev_elev_km[r0 : r0 + h_c, c0 : c0 + w_c],
                    ev_slope_tan[r0 : r0 + h_c, c0 : c0 + w_c],
                ),
                axis=0,
            ).astype(np.float16)
            upslope = ev_upslope_xy[:, r0 : r0 + h_c, c0 : c0 + w_c].astype(np.float16)
            fuel = ev_fuel[:, r0 : r0 + h_c, c0 : c0 + w_c].astype(np.float16)
            w_3x5, w_valid = _load_hrrr_weather(hrrr_dir, cid, int(c["input_times_utc"][-1]))
            if w_valid:
                hrrr_ok_count += 1
            for arr_check in (terrain, upslope, fuel, w_3x5):
                if not np.all(np.isfinite(arr_check)):
                    raise ValueError(f"Non-finite covariate value in {cid}")

            np.savez_compressed(
                out_cov_dir / sp / f"{cid}.npz",
                terrain=terrain,
                upslope_xy=upslope,
                fuel=fuel,
                weather_3x5=w_3x5,
                hrrr_valid=np.uint8(1 if w_valid else 0),
            )

    audit = {
        "schema": "wfd_gofer_enriched_covariates_v1",
        "status": "PASS",
        "total_cases": len(cases),
        "train_cases": sum(1 for c in cases if c["split"] == "train"),
        "val_cases": sum(1 for c in cases if c["split"] == "val"),
        "exact_shape_matches": len(case_grids),
        "total_events": len(by_event),
        "srtm_covered_events": srtm_cov_events,
        "landfire_covered_events": lf_cov_events,
        "hrrr_valid_cases": hrrr_ok_count,
        "sealed_test_excluded": True,
        "sealed_test_fires": list(GOFER_SEALED_TEST_FIRES),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    audit_path = out_cov_dir / "COVARIATES_AUDIT.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    if tar_out is not None:
        tar_out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_out, "w:gz") as tf_out:
            tf_out.add(hourly_dir / "DATASET.json", arcname="hourly_v1/DATASET.json")
            for sub in ("cases/train", "cases/val"):
                p_sub = hourly_dir / sub
                if p_sub.is_dir():
                    tf_out.add(p_sub, arcname=f"hourly_v1/{sub}")
            tf_out.add(out_cov_dir, arcname=f"hourly_v1/{out_cov_dir.name}")
        audit["tar_out"] = str(tar_out)
        audit["tar_bytes"] = tar_out.stat().st_size
        audit["tar_sha256"] = hashlib.sha256(tar_out.read_bytes()).hexdigest()
        audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build leak-free enriched HRRR+SRTM+LANDFIRE covariates for GOFER")
    parser.add_argument("--hourly-dir", type=Path, default=ROOT / "outputs" / "hourly_v1")
    parser.add_argument(
        "--gofer-shp",
        type=Path,
        default=ROOT / "data" / "external" / "gofer" / "extracted" / "GOFER" / "GOFER_Combined" / "GOFERC_fireProg.shp",
    )
    parser.add_argument("--hrrr-dir", type=Path, default=ROOT / "data" / "external" / "hrrr_hourly" / "cases")
    parser.add_argument("--srtm-dir", type=Path, default=ROOT / "data" / "external" / "hourly_gofer_terrain_skadi_v1")
    parser.add_argument("--landfire-dir", type=Path, default=ROOT / "data" / "external" / "hourly_gofer_fuel_native_v1")
    parser.add_argument("--out-cov-dir", type=Path, default=ROOT / "outputs" / "hourly_v1" / "covariates_v1")
    parser.add_argument("--tar-out", type=Path, default=ROOT / "outputs" / "gofer_enriched_trainval_v1.tar.gz")
    args = parser.parse_args(list(argv) if argv is not None else None)

    audit = build_gofer_covariates(
        hourly_dir=args.hourly_dir,
        gofer_shp=args.gofer_shp,
        hrrr_dir=args.hrrr_dir,
        srtm_dir=args.srtm_dir,
        landfire_dir=args.landfire_dir,
        out_cov_dir=args.out_cov_dir,
        tar_out=args.tar_out,
    )
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
