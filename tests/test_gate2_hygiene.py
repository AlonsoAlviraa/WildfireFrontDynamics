"""Tests for Phase 2 Gate 2 data-hygiene pipelines (pre-ignition masking & deduplication)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, box, mapping

pytest.importorskip("networkx")
pytest.importorskip("sklearn")

from scripts.gate2_deduplicate_pt_medeu import _load_records, deduplicate_and_split
from scripts.gate2_mask_preignition_fuels import run_gate2a_audit


def _write_uint8_tif(path: Path, arr: np.ndarray, transform: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="uint8",
        crs="EPSG:3035",
        transform=transform,
        nodata=0,
    ) as dst:
        dst.write(arr.astype(np.uint8), 1)


def test_gate2a_masks_post_ignition_scars_and_catches_unresolved(tmp_path: Path) -> None:
    # Build 64x64 raster in EPSG:3035 (100m px -> 6.4km x 6.4km)
    tf = from_origin(3000000.0, 2006400.0, 100.0, 100.0)
    zafm = np.full((64, 64), 3, dtype=np.uint8)  # class 3 forest
    zafm[20:40, 20:40] = 9  # contaminated post-fire scar class 9
    zafm_path = tmp_path / "zafm.tif"
    _write_uint8_tif(zafm_path, zafm, tf)

    # Pre-ignition Dynamic World raster has class 4 everywhere except an optional hole
    pre_dw = np.full((64, 64), 4, dtype=np.uint8)
    dw_path = tmp_path / "dw" / "ev_2022.tif"
    _write_uint8_tif(dw_path, pre_dw, tf)

    # Scar occurring AFTER ignition (must be masked), and an older 2019 scar (must NOT be masked)
    ev_poly = box(3002500.0, 2002500.0, 3003500.0, 2003500.0)
    post_scar = box(3002000.0, 2002400.0, 3004000.0, 2004400.0)
    old_scar = box(3000500.0, 2005000.0, 3001000.0, 2005500.0)

    scars_fp = tmp_path / "scars.geojson"
    scars_fp.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "crs": {"type": "name", "properties": {"name": "EPSG:3035"}},
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"fire_date_utc": "2022-08-10T12:00:00Z"},
                        "geometry": mapping(post_scar),
                    },
                    {
                        "type": "Feature",
                        "properties": {"fire_date_utc": "2019-07-01T12:00:00Z"},
                        "geometry": mapping(old_scar),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    ev_fp = tmp_path / "events.geojson"
    ev_fp.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "crs": {"type": "name", "properties": {"name": "EPSG:3035"}},
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"event_id": "ev_2022", "ignition_utc": "2022-08-01T12:00:00Z"},
                        "geometry": mapping(ev_poly),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    audit = run_gate2a_audit(
        zafm_raster=zafm_path,
        effis_scars=scars_fp,
        events_geojson=ev_fp,
        out_dir=tmp_path / "out_ok",
        dw_pre_dir=tmp_path / "dw",
        buffer_m=5000.0,
    )
    assert audit["status"] == "PASS"
    assert audit["total_leaked_px_repaired"] > 0
    assert audit["total_unresolved_px"] == 0
    out_tif = Path(audit["events"][0]["out_raster"])
    with rasterio.open(out_tif) as src:
        repaired = src.read(1)
    assert not np.any(repaired == 9)
    assert np.any(repaired == 4)

    # Zero inside pre-ignition raster under a post-ignition scar MUST raise AssertionError
    pre_dw[25:30, 25:30] = 0
    _write_uint8_tif(dw_path, pre_dw, tf)
    with pytest.raises(AssertionError, match="Gate 2A FAIL"):
        run_gate2a_audit(
            zafm_raster=zafm_path,
            effis_scars=scars_fp,
            events_geojson=ev_fp,
            out_dir=tmp_path / "out_fail",
            dw_pre_dir=tmp_path / "dw",
            buffer_m=5000.0,
        )


def test_gate2b_deduplicates_clusters_and_quarantines_2024(tmp_path: Path) -> None:
    pt_features = []
    med_features = []
    # 10 pre-2024 clusters separated by >42 km (5 pine + 5 eucalyptus for 5-fold StratifiedGroupKFold);
    # cluster 0 has a spatiotemporal duplicate in MedEU, cluster 1 shares EFFIS_id across PT and MedEU,
    # and cluster 10 is a 2023 MedEU duplicate of a 2024 fire (both quarantined).
    for idx in range(10):
        lon = -9.0 + idx * 0.5
        pt_features.append(
            {
                "type": "Feature",
                "properties": {
                    "event_id": f"pt_{idx}",
                    "ignition_utc": f"2021-07-{10 + idx:02d}T12:00:00Z",
                    "EFFIS_id": "EFF_SHARED_1" if idx == 1 else None,
                    "biome_stratum": "pine" if idx % 2 == 0 else "eucalyptus",
                },
                "geometry": mapping(Point(lon, 40.0)),
            }
        )
    # MedEU duplicate of pt_0 (~2.8 km away, +2 days) and EFFIS match for pt_1 (>250 km away, same EFFIS_id)
    med_features.append(
        {
            "type": "Feature",
            "properties": {
                "event_id": "med_dup_0",
                "ignition_utc": "2021-07-12T12:00:00Z",
                "EFFIS_id": None,
                "biome_stratum": "pine",
            },
            "geometry": mapping(Point(-8.98, 40.02)),
        }
    )
    med_features.append(
        {
            "type": "Feature",
            "properties": {
                "event_id": "med_eff_1",
                "ignition_utc": "2021-07-15T12:00:00Z",
                "EFFIS_id": "EFF_SHARED_1",
                "biome_stratum": "eucalyptus",
            },
            "geometry": mapping(Point(-5.0, 42.5)),
        }
    )
    # Sealed 2024 cluster touching a 2023 MedEU duplicate -> BOTH must go to sealed_lock!
    pt_features.append(
        {
            "type": "Feature",
            "properties": {
                "event_id": "pt_2024_sealed",
                "ignition_utc": "2024-09-15T12:00:00Z",
                "EFFIS_id": "EFF_2024_MIX",
                "biome_stratum": "pine",
            },
            "geometry": mapping(Point(-2.0, 41.0)),
        }
    )
    med_features.append(
        {
            "type": "Feature",
            "properties": {
                "event_id": "med_2023_linked_to_2024",
                "ignition_utc": "2023-09-15T12:00:00Z",
                "EFFIS_id": "EFF_2024_MIX",
                "biome_stratum": "pine",
            },
            "geometry": mapping(Point(-2.01, 41.0)),
        }
    )

    pt_fp = tmp_path / "pt.geojson"
    med_fp = tmp_path / "med.geojson"
    pt_fp.write_text(json.dumps({"type": "FeatureCollection", "features": pt_features}), encoding="utf-8")
    med_fp.write_text(json.dumps({"type": "FeatureCollection", "features": med_features}), encoding="utf-8")

    dev, sealed, manifest = deduplicate_and_split(
        _load_records(pt_fp, "PT_FireSprd"),
        _load_records(med_fp, "FireSpread_MedEU"),
        n_splits=5,
    )
    assert manifest["status"] == "PASS"
    assert manifest["total_clusters"] == 11
    assert manifest["dev_clusters"] == 10
    assert manifest["sealed_clusters"] == 1
    assert {r["event_id"] for r in sealed} == {"pt_2024_sealed", "med_2023_linked_to_2024"}
    assert len(manifest["sealed_lock_sha256"]) == 64

    dev_map = {r["event_id"]: r for r in dev}
    assert dev_map["pt_0"]["cluster_id"] == dev_map["med_dup_0"]["cluster_id"]
    assert dev_map["pt_0"]["cv_fold"] == dev_map["med_dup_0"]["cv_fold"]
    assert dev_map["pt_1"]["cluster_id"] == dev_map["med_eff_1"]["cluster_id"]
    assert dev_map["pt_1"]["cv_fold"] == dev_map["med_eff_1"]["cv_fold"]


def test_gate2a_corine_int32_crosswalk_and_7day_self_scar_guard(tmp_path: Path) -> None:
    tf = from_origin(3000000.0, 2006400.0, 100.0, 100.0)
    zafm = np.full((64, 64), 3, dtype=np.uint8)
    zafm[20:35, 20:35] = 9
    zafm_path = tmp_path / "zafm.tif"
    _write_uint8_tif(zafm_path, zafm, tf)

    # CORINE raster stored as uint16 code 311 (>255) must not overflow uint8 during reprojection
    corine = np.full((64, 64), 311, dtype=np.uint16)
    corine_path = tmp_path / "corine_u16.tif"
    with rasterio.open(
        corine_path,
        "w",
        driver="GTiff",
        height=64,
        width=64,
        count=1,
        dtype="uint16",
        crs="EPSG:3035",
        transform=tf,
        nodata=0,
    ) as dst:
        dst.write(corine, 1)

    ev_poly = box(3002500.0, 2002500.0, 3003500.0, 2003500.0)
    # Self-scar 3 days BEFORE ignition falls inside 7-day uncertainty buffer -> must be repaired!
    near_scar = box(3002000.0, 2002900.0, 3003600.0, 2004500.0)
    scars_fp = tmp_path / "scars_near.geojson"
    scars_fp.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "crs": {"type": "name", "properties": {"name": "EPSG:3035"}},
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"fire_date_utc": "2020-07-29T12:00:00Z"},
                        "geometry": mapping(near_scar),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ev_fp = tmp_path / "ev_2020.geojson"
    ev_fp.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "crs": {"type": "name", "properties": {"name": "EPSG:3035"}},
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"event_id": "ev_2020", "ignition_utc": "2020-08-01T12:00:00Z"},
                        "geometry": mapping(ev_poly),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    audit = run_gate2a_audit(
        zafm_raster=zafm_path,
        effis_scars=scars_fp,
        events_geojson=ev_fp,
        out_dir=tmp_path / "out_corine",
        corine_archive=corine_path,
        buffer_m=5000.0,
    )
    assert audit["total_leaked_px_repaired"] > 0
    with rasterio.open(audit["events"][0]["out_raster"]) as src:
        rep = src.read(1)
    assert np.any(rep == 1)  # CORINE 311 -> forest fuel class 1 (not overflow 311%256=55!)
    assert not np.any(rep == 55)
