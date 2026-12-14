"""Gate 2A: Pre-ignition fuel leakage audit & causal masking (no geopandas dependency).

Implements Section 6.2 Script 2A of `unified_technical_blueprint.md` using rasterio,
shapely, pyproj, and numpy so any static post-2015..2025 fuel raster (e.g., ZAFM-DW 2026)
is causally masked on every fire scar occurring ON OR AFTER an event's ignition timestamp
with strictly pre-ignition land-cover crosswalks (Dynamic World / CORINE / COS).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds
from shapely.geometry import shape
from shapely.ops import transform as shapely_transform


def _parse_utc(ts: str) -> datetime:
    dt = datetime.fromisoformat(str(ts).strip().replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _load_geojson_features(path: Path) -> tuple[str, list[dict[str, Any]]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    crs_name = (
        doc.get("crs", {}).get("properties", {}).get("name")
        or "EPSG:4326"
    )
    return str(crs_name), list(doc.get("features", []))


def _reproject_geom(geom: Any, src_crs: Any, dst_crs: Any) -> Any:
    c_src = pyproj.CRS.from_user_input(src_crs)
    c_dst = pyproj.CRS.from_user_input(dst_crs)
    if c_src == c_dst:
        return geom
    tx = pyproj.Transformer.from_crs(c_src, c_dst, always_xy=True).transform
    return shapely_transform(tx, geom)


# Dynamic World (0..8) & CORINE CLC (100..523) crosswalk tables to fuel codes (<=10)
_DW_TO_FUEL: dict[int, int] = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8}
_CORINE_TO_FUEL: dict[int, int] = {
    111: 6, 112: 6, 121: 6, 122: 6, 123: 6, 124: 6, 131: 7, 132: 7, 133: 7, 141: 2, 142: 2,
    211: 4, 212: 4, 213: 4, 221: 4, 222: 4, 223: 4, 231: 2, 241: 4, 242: 4, 243: 5, 244: 1,
    311: 1, 312: 1, 313: 1, 321: 2, 322: 5, 323: 5, 324: 5, 331: 7, 332: 7, 333: 7, 334: 7, 335: 8,
    411: 3, 412: 3, 421: 3, 422: 3, 423: 3, 511: 0, 512: 0, 521: 0, 522: 0, 523: 0,
}


def _crosswalk_to_fuel_uint8(raw_arr: np.ndarray, *, source_kind: str) -> np.ndarray:
    """Safely map int32 reprojected Dynamic World / CORINE / CLC classes into uint8 fuel codes."""
    out = np.zeros(raw_arr.shape, dtype=np.uint8)
    for code_i in np.unique(raw_arr).tolist():
        val = int(code_i)
        if val <= 0:
            continue
        if source_kind == "corine":
            mapped = _CORINE_TO_FUEL.get(val, 5 if 200 <= val < 400 else 7)
        elif val in _DW_TO_FUEL:
            mapped = _DW_TO_FUEL[val]
        elif val in _CORINE_TO_FUEL:
            mapped = _CORINE_TO_FUEL[val]
        else:
            mapped = int(min(255, max(1, val)))
        out[raw_arr == val] = np.uint8(mapped)
    return out


def load_and_crosswalk_preignition_fuel(
    *,
    t_ign: datetime,
    pre_dw_path: Path | None,
    corine_path: Path | None,
    shape_hw: tuple[int, int],
    transform: Any,
    dst_crs: Any,
) -> np.ndarray:
    """Reproject strictly pre-ignition fallback fuel raster onto the target event window."""
    cand_path: Path | None = None
    source_kind = "dw"
    if t_ign.year >= 2021 and pre_dw_path is not None and pre_dw_path.is_file():
        cand_path = pre_dw_path
        source_kind = "dw"
    elif corine_path is not None and corine_path.is_file():
        cand_path = corine_path
        source_kind = "corine"
    elif pre_dw_path is not None and pre_dw_path.is_file():
        cand_path = pre_dw_path
        source_kind = "dw"
    if cand_path is None:
        return np.zeros(shape_hw, dtype=np.uint8)

    raw = np.zeros(shape_hw, dtype=np.int32)
    with rasterio.open(cand_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=raw,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=dst_crs,
            resampling=Resampling.nearest,
            src_nodata=src.nodata if src.nodata is not None else 0,
            dst_nodata=0,
        )
    return _crosswalk_to_fuel_uint8(raw, source_kind=source_kind)


def build_causal_fuel_raster(
    *,
    event_id: str,
    ignition_utc: str,
    event_geom_in_raster_crs: Any,
    zafm_src: Any,
    scars: Sequence[tuple[datetime, Any]],
    pre_dw_path: Path | None,
    corine_path: Path | None,
    out_path: Path,
    buffer_m: float = 15_000.0,
) -> dict[str, Any]:
    """Repair post-ignition burn-scar leakage inside `zafm_src` around one wildfire event."""
    t_ign = _parse_utc(ignition_utc)
    if zafm_src.crs is not None and zafm_src.crs.is_geographic:
        metric_geom = _reproject_geom(event_geom_in_raster_crs, zafm_src.crs, "EPSG:3035")
        buf_geom = _reproject_geom(metric_geom.buffer(buffer_m), "EPSG:3035", zafm_src.crs)
    else:
        buf_geom = event_geom_in_raster_crs.buffer(buffer_m)

    full_win = Window(0, 0, zafm_src.width, zafm_src.height)
    raw_win = from_bounds(*buf_geom.bounds, transform=zafm_src.transform)
    win = raw_win.round_offsets().round_lengths().intersection(full_win)
    if win.width <= 0 or win.height <= 0:
        raise ValueError(f"Event {event_id} buffer lies outside ZAFM raster bounds")

    zafm = zafm_src.read(1, window=win)
    win_tf = zafm_src.window_transform(win)

    cutoff_date = (t_ign - timedelta(days=7)).date()
    leaked_geoms = [
        (geom, 1)
        for fire_dt, geom in scars
        if fire_dt.date() >= cutoff_date and geom.intersects(buf_geom)
    ]
    if leaked_geoms:
        leaked_mask = rasterize(
            leaked_geoms,
            out_shape=zafm.shape,
            transform=win_tf,
            fill=0,
            dtype=np.uint8,
        ).astype(bool)
    else:
        leaked_mask = np.zeros(zafm.shape, dtype=bool)

    pre_fuel = load_and_crosswalk_preignition_fuel(
        t_ign=t_ign,
        pre_dw_path=pre_dw_path,
        corine_path=corine_path,
        shape_hw=(int(zafm.shape[0]), int(zafm.shape[1])),
        transform=win_tf,
        dst_crs=zafm_src.crs,
    )
    causal_fuel = np.where(leaked_mask, pre_fuel, zafm).astype(zafm.dtype, copy=False)

    n_leaked_raw = int(leaked_mask.sum())
    n_unresolved = int((leaked_mask & (pre_fuel == 0)).sum())
    if n_unresolved != 0:
        raise AssertionError(
            f"Gate 2A FAIL on {event_id}: {n_unresolved} unmasked post-ignition scar pixels!"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(zafm_src.profile)
    profile.update(height=int(causal_fuel.shape[0]), width=int(causal_fuel.shape[1]), transform=win_tf, count=1)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(causal_fuel, 1)

    return {
        "event_id": str(event_id),
        "ignition_utc": t_ign.isoformat(),
        "leaked_px_repaired": n_leaked_raw,
        "unresolved_px": 0,
        "out_raster": str(out_path),
    }


def run_gate2a_audit(
    *,
    zafm_raster: Path,
    effis_scars: Path,
    events_geojson: Path,
    out_dir: Path,
    dw_pre_dir: Path | None = None,
    corine_archive: Path | None = None,
    buffer_m: float = 15_000.0,
) -> dict[str, Any]:
    """Run causal pre-ignition masking across all events and emit `gate2a_fuel_leakage_audit.json`."""
    scar_crs, scar_feats = _load_geojson_features(effis_scars)
    ev_crs, ev_feats = _load_geojson_features(events_geojson)

    results: list[dict[str, Any]] = []
    with rasterio.open(zafm_raster) as zafm_src:
        scars_proj: list[tuple[datetime, Any]] = []
        for feat in scar_feats:
            props = feat.get("properties") or {}
            geom_r = _reproject_geom(shape(feat["geometry"]), scar_crs, zafm_src.crs)
            scars_proj.append((_parse_utc(str(props["fire_date_utc"])), geom_r))

        for feat in ev_feats:
            props = feat.get("properties") or {}
            eid = str(props["event_id"])
            ign_str = str(props["ignition_utc"])
            geom_ev = _reproject_geom(shape(feat["geometry"]), ev_crs, zafm_src.crs)
            pre_dw_fp: Path | None = None
            if dw_pre_dir is not None:
                cand = dw_pre_dir / f"{eid}.tif"
                pre_dw_fp = cand if cand.is_file() else dw_pre_dir
                if pre_dw_fp.is_dir():
                    pre_dw_fp = None
            corine_fp = corine_archive if (corine_archive is not None and corine_archive.is_file()) else None
            row = build_causal_fuel_raster(
                event_id=eid,
                ignition_utc=ign_str,
                event_geom_in_raster_crs=geom_ev,
                zafm_src=zafm_src,
                scars=scars_proj,
                pre_dw_path=pre_dw_fp,
                corine_path=corine_fp,
                out_path=out_dir / "rasters" / f"{eid}_causal_fuel.tif",
                buffer_m=buffer_m,
            )
            results.append(row)

    audit = {
        "schema": "wfd_gate2a_fuel_leakage_audit_v1",
        "status": "PASS",
        "num_events": len(results),
        "total_leaked_px_repaired": int(sum(r["leaked_px_repaired"] for r in results)),
        "total_unresolved_px": int(sum(r["unresolved_px"] for r in results)),
        "events": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate2a_fuel_leakage_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    return audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate 2A causal pre-ignition fuel masking")
    parser.add_argument("--zafm-raster", type=Path, required=True)
    parser.add_argument("--effis-scars", type=Path, required=True)
    parser.add_argument("--events-geojson", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dw-pre-dir", type=Path, default=None)
    parser.add_argument("--corine-archive", type=Path, default=None)
    parser.add_argument("--buffer-m", type=float, default=15_000.0)
    args = parser.parse_args(list(argv) if argv is not None else None)

    audit = run_gate2a_audit(
        zafm_raster=args.zafm_raster,
        effis_scars=args.effis_scars,
        events_geojson=args.events_geojson,
        out_dir=args.out_dir,
        dw_pre_dir=args.dw_pre_dir,
        corine_archive=args.corine_archive,
        buffer_m=args.buffer_m,
    )
    print(json.dumps(audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
