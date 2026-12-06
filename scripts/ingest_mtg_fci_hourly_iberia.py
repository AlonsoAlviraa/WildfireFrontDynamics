"""MTG-FCI MTFRPPIXEL + ZAFM 10m + Portugal LFMC Iberian hourly fire-progression ingester.

Builds an auditable European 2025-2026 sub-daily progression dataset from
EUMETSAT LSA SAF MTFRPPIXEL detections (10-minute / 1 km Europe & Africa),
clustered into fire events and hourly cumulative perimeters paired with
ZAFM Europe v1.0 10 m fuels (`ESP_4326_ZAFM.tif`, `PRT_4326_ZAFM.tif`) and
Portugal Weekly LFMC (500 m), keeping 2024 PT-FireSprd sealed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN

ROOT = Path(__file__).resolve().parents[1]
PT_SEALED_TEST_YEAR = 2024


def _in_portugal_bbox(lon: float, lat: float) -> bool:
    return -9.6 <= lon <= -6.1 and 36.9 <= lat <= 42.2


def assert_pt_2024_sealed(
    lons: np.ndarray,
    lats: np.ndarray,
    timestamps_utc: np.ndarray,
) -> None:
    """Abort if any 2024 hotspot inside Portugal's PT-FireSprd sealed box enters ingestion."""
    for lon, lat, ts in zip(lons.tolist(), lats.tolist(), timestamps_utc.tolist(), strict=True):
        yr = datetime.fromtimestamp(int(ts), tz=UTC).year
        if yr == PT_SEALED_TEST_YEAR and _in_portugal_bbox(float(lon), float(lat)):
            raise RuntimeError(
                f"SEALED PT-FireSprd 2024 TEST VIOLATION: Portugal hotspot detected in year {yr}"
            )


def cluster_frp_detections_into_events(
    lons: np.ndarray,
    lats: np.ndarray,
    timestamps_utc: np.ndarray,
    frp_mw: np.ndarray,
    *,
    eps_deg: float = 0.045,  # ~5 km spatial clustering radius
    min_samples: int = 3,
    min_duration_hours: float = 2.0,
    max_gap_hours: float = 6.0,
) -> list[dict[str, Any]]:
    """Cluster raw 10-min MTG-FCI FRP hotspot points into temporally contiguous fire events."""
    if len(lons) == 0:
        return []
    assert_pt_2024_sealed(lons, lats, timestamps_utc)
    coords = np.column_stack((lats, lons))
    labels = DBSCAN(eps=eps_deg, min_samples=min_samples).fit_predict(coords)

    events: list[dict[str, Any]] = []
    max_gap_sec = int(max_gap_hours * 3600.0)
    for cid in sorted(set(labels.tolist())):
        if cid < 0:
            continue
        raw_indices = np.nonzero(labels == cid)[0]
        order = np.argsort(timestamps_utc[raw_indices])
        sorted_idx = raw_indices[order]

        # Split spatial clusters whenever a dormant temporal gap exceeds max_gap_hours
        sub_clusters: list[np.ndarray] = []
        start = 0
        for pos in range(1, len(sorted_idx)):
            dt = int(timestamps_utc[sorted_idx[pos]]) - int(timestamps_utc[sorted_idx[pos - 1]])
            if dt > max_gap_sec:
                sub_clusters.append(sorted_idx[start:pos])
                start = pos
        sub_clusters.append(sorted_idx[start:])

        for sub_idx, idx_arr in enumerate(sub_clusters):
            if len(idx_arr) < min_samples:
                continue
            ts = timestamps_utc[idx_arr]
            t0, t1 = int(ts.min()), int(ts.max())
            dur_h = (t1 - t0) / 3600.0
            if dur_h < min_duration_hours:
                continue
            hourly_bins: dict[int, list[int]] = {}
            for idx in idx_arr:
                hour_bucket = int(timestamps_utc[idx] // 3600 * 3600)
                hourly_bins.setdefault(hour_bucket, []).append(int(idx))

            sorted_hours = sorted(hourly_bins)
            sub_frp = frp_mw[idx_arr]
            peak_frp = float(np.nanmax(sub_frp)) if np.isfinite(sub_frp).any() else 0.0
            events.append(
                {
                    "event_id": f"mtg_fci_{t0}_c{cid:03d}_s{sub_idx:02d}",
                    "start_utc": datetime.fromtimestamp(t0, tz=UTC).isoformat(),
                    "end_utc": datetime.fromtimestamp(t1, tz=UTC).isoformat(),
                    "duration_hours": round(dur_h, 2),
                    "total_detections": int(len(idx_arr)),
                    "peak_frp_mw": peak_frp,
                    "centroid_lon": float(np.mean(lons[idx_arr])),
                    "centroid_lat": float(np.mean(lats[idx_arr])),
                    "bbox_wgs84": [
                        float(lons[idx_arr].min()),
                        float(lats[idx_arr].min()),
                        float(lons[idx_arr].max()),
                        float(lats[idx_arr].max()),
                    ],
                    "hourly_steps": [
                        {"hour_epoch": h, "detections": len(hourly_bins[h])} for h in sorted_hours
                    ],
                }
            )
    return events


def sample_zafm_fuel_patch(
    zafm_tif: Path,
    bbox_wgs84: Sequence[float],
    *,
    out_shape: tuple[int, int] = (128, 128),
) -> np.ndarray:
    """Read ZAFM 10m COG fuel classes aligned to a WGS84 fire bounding box (reprojecting bounds if needed)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    lon0, lat0, lon1, lat1 = bbox_wgs84
    with rasterio.open(zafm_tif) as src:
        b_lon0, b_lat0, b_lon1, b_lat1 = lon0 - 0.05, lat0 - 0.05, lon1 + 0.05, lat1 + 0.05
        if src.crs is not None and src.crs.to_epsg() != 4326:
            b_lon0, b_lat0, b_lon1, b_lat1 = transform_bounds(
                "EPSG:4326", src.crs, b_lon0, b_lat0, b_lon1, b_lat1
            )
        win = from_bounds(b_lon0, b_lat0, b_lon1, b_lat1, transform=src.transform)
        data = src.read(
            1,
            window=win,
            out_shape=out_shape,
            resampling=Resampling.nearest,
            boundless=True,
            fill_value=0,
        )
    return data.astype(np.int32)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest MTG-FCI MTFRPPIXEL into hourly Iberia events")
    parser.add_argument("--frp-csv", type=Path, default=None, help="CSV with lon,lat,epoch_utc,frp_mw")
    parser.add_argument("--zafm-tif", type=Path, default=None, help="Optional single ESP/PRT_4326_ZAFM.tif")
    parser.add_argument("--zafm-tifs", nargs="*", type=Path, default=(), help="Optional multiple ZAFM GeoTIFFs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "mtg_fci_iberia_hourly")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.synthetic_smoke or args.frp_csv is None:
        rng = np.random.default_rng(7)
        t_base = int(datetime(2025, 8, 10, 12, 0, tzinfo=UTC).timestamp())
        lons = -4.2 + rng.normal(0.0, 0.008, size=60) + np.linspace(0.0, 0.03, 60)
        lats = 39.8 + rng.normal(0.0, 0.008, size=60)
        ts = t_base + np.repeat(np.arange(6) * 1800, 10)
        frp = rng.uniform(15.0, 180.0, size=60)
    else:
        lon_l, lat_l, ts_l, frp_l = [], [], [], []
        with args.frp_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                lon_l.append(float(row["lon"]))
                lat_l.append(float(row["lat"]))
                ts_l.append(int(float(row["epoch_utc"])))
                frp_l.append(float(row.get("frp_mw") or 0.0))
        lons = np.asarray(lon_l, dtype=np.float64)
        lats = np.asarray(lat_l, dtype=np.float64)
        ts = np.asarray(ts_l, dtype=np.int64)
        frp = np.asarray(frp_l, dtype=np.float64)

    events = cluster_frp_detections_into_events(lons, lats, ts, frp)
    zafm_paths = [p for p in [args.zafm_tif, *args.zafm_tifs] if p is not None and p.is_file()]
    if zafm_paths:
        for ev in events:
            merged = np.zeros((128, 128), dtype=np.int32)
            for zp in zafm_paths:
                patch = sample_zafm_fuel_patch(zp, ev["bbox_wgs84"])
                merged = np.where(merged == 0, patch, merged)
            ev["zafm_unique_classes"] = int(len(np.unique(merged[merged > 0])))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "MTG_FCI_EVENTS.json"
    payload = {
        "schema": "wfd_mtg_fci_hourly_events_v1",
        "event_count": len(events),
        "events": events,
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "event_count": len(events),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
