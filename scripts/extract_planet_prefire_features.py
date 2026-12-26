"""Extract strictly causal pre-fire spectral & heterogeneity features from Planet SR GeoTIFFs.

Supports:
- PSScene 8-band SuperDove (`PSB.SD`, 3 m): 1=CB, 2=B, 3=G_I, 4=G, 5=Y, 6=R, 7=RE, 8=NIR (scale 10000)
- PSScene 4-band (`PS2`/`PS2.SD`, 3 m): 1=B, 2=G, 3=R, 4=NIR (scale 10000)
- REOrthoTile RapidEye 5-band (`RE*`, 5 m): 1=B, 2=G, 3=R, 4=RE, 5=NIR (scale 10000)

Outputs per-fire summary CSV + JSON with NDVI, NDRE (when Red-Edge present), GNDVI,
MSAVI2, intra-scene spatial heterogeneity (std, IQR, Sobel edge density), UDM clear fraction,
causal lead days (`start_date - acquired`), and `Planet Team (2026)` provenance.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from scipy.ndimage import sobel

ATTRIBUTION = "Planet Team (2026). Planet Application Program Interface: In Space for Life on Earth. https://api.planet.com"


def _safe_idx(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.clip((a - b) / (a + b + 1e-6), -1.0, 1.0)


def _extract_scene(tif_path: Path, udm_path: Path | None) -> dict[str, Any]:
    with rasterio.open(tif_path) as src:
        arr = src.read().astype(np.float32)
        nbands = arr.shape[0]
        res_x = float(abs(src.res[0]))
        crs = str(src.crs)

    if nbands == 8:
        blue, green, red, re, nir = arr[1] / 1e4, arr[3] / 1e4, arr[5] / 1e4, arr[6] / 1e4, arr[7] / 1e4
        sensor_mode = "ps_8band_superdove"
    elif nbands == 5:
        blue, green, red, re, nir = arr[0] / 1e4, arr[1] / 1e4, arr[2] / 1e4, arr[3] / 1e4, arr[4] / 1e4
        sensor_mode = "re_5band_rapideye"
    elif nbands == 4:
        blue, green, red, nir = arr[0] / 1e4, arr[1] / 1e4, arr[2] / 1e4, arr[3] / 1e4
        re = None
        sensor_mode = "ps_4band"
    else:
        raise ValueError(f"Unsupported band count {nbands} in {tif_path}")

    valid = (nir > 0.001) & (red > 0.001) & np.isfinite(nir) & np.isfinite(red)
    udm_clear_frac = None
    if udm_path is not None and udm_path.is_file():
        with rasterio.open(udm_path) as us:
            udm = us.read()
        if udm.shape[1:] == valid.shape:
            # UDM2 band 0 == 1 means clear pixel; legacy UDM band 0 == 0 means clear.
            is_udm2 = udm.shape[0] >= 6
            clear_mask = (udm[0] == 1) if is_udm2 else (udm[0] == 0)
            valid = valid & clear_mask
            udm_clear_frac = round(float(clear_mask.mean()), 4)

    n_valid = int(valid.sum())
    if n_valid < 25:
        return {"sensor_mode": sensor_mode, "bands": nbands, "res_m": res_x, "crs": crs, "valid_px": n_valid, "total_px": int(red.size), "udm_clear_frac": udm_clear_frac}

    ndvi = _safe_idx(nir, red)
    gndvi = _safe_idx(nir, green)
    msavi2 = 0.5 * (2.0 * nir + 1.0 - np.sqrt(np.maximum(0.0, (2.0 * nir + 1.0) ** 2 - 8.0 * (nir - red))))
    nv = ndvi[valid]
    gv = gndvi[valid]
    mv = np.clip(msavi2[valid], -1.0, 1.5)

    # Spatial heterogeneity via Sobel gradient magnitude on NDVI (captures firebreaks / roads / fuel edges)
    ndvi_fill = np.where(valid, ndvi, float(np.median(nv)))
    grad = np.hypot(sobel(ndvi_fill, axis=0), sobel(ndvi_fill, axis=1)) / 8.0
    grad_v = grad[valid]

    feats: dict[str, Any] = {
        "sensor_mode": sensor_mode,
        "bands": nbands,
        "res_m": round(res_x, 2),
        "crs": crs,
        "valid_px": n_valid,
        "total_px": int(red.size),
        "valid_frac": round(n_valid / float(red.size), 4),
        "udm_clear_frac": udm_clear_frac,
        "ndvi_mean": round(float(nv.mean()), 5),
        "ndvi_std": round(float(nv.std()), 5),
        "ndvi_p10": round(float(np.percentile(nv, 10)), 5),
        "ndvi_p50": round(float(np.percentile(nv, 50)), 5),
        "ndvi_p90": round(float(np.percentile(nv, 90)), 5),
        "ndvi_iqr": round(float(np.percentile(nv, 75) - np.percentile(nv, 25)), 5),
        "ndvi_edge_mean": round(float(grad_v.mean()), 5),
        "ndvi_edge_p90": round(float(np.percentile(grad_v, 90)), 5),
        "gndvi_mean": round(float(gv.mean()), 5),
        "msavi2_mean": round(float(mv.mean()), 5),
        "blue_mean": round(float(blue[valid].mean()), 5),
        "nir_mean": round(float(nir[valid].mean()), 5),
        "nir_std": round(float(nir[valid].std()), 5),
    }
    if re is not None:
        ndre = _safe_idx(nir, re)[valid]
        feats["ndre_mean"] = round(float(ndre.mean()), 5)
        feats["ndre_std"] = round(float(ndre.std()), 5)
        feats["ndre_p90"] = round(float(np.percentile(ndre, 90)), 5)
    else:
        feats["ndre_mean"] = None
        feats["ndre_std"] = None
        feats["ndre_p90"] = None
    return feats


def extract_manifest(manifest_path: Path) -> dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenes_root = manifest_path.parent / "scenes"
    rows: list[dict[str, Any]] = []
    for o in data.get("orders", []):
        if not o.get("order_id"):
            continue
        fk = o["fire_key"]
        safe_fk = fk.replace("/", "__").replace(" ", "_")
        sdir = scenes_root / safe_fk
        if not sdir.is_dir():
            continue
        tifs = sorted(sdir.glob("*AnalyticMS_SR*.tif")) + sorted(sdir.glob("*_analytic_sr*.tif")) + sorted(sdir.glob("*_SR_clip.tif"))
        tifs = list(dict.fromkeys(tifs))
        if not tifs:
            continue
        udms = sorted(sdir.glob("*udm2*.tif")) + sorted(sdir.glob("*_udm*.tif"))
        udm_path = udms[0] if udms else None
        acq = str(o.get("acquired", ""))[:10]
        start_dt = str(o.get("start_date", o.get("ign_date", "")))[:10]
        if acq and start_dt and not (acq < start_dt and int(acq[:4]) <= 2023):
            raise RuntimeError(f"CAUSAL/FIREWALL VIOLATION: {fk} acquired={acq} start={start_dt}")
        lead_days = (date.fromisoformat(start_dt) - date.fromisoformat(acq)).days if (acq and start_dt) else None
        feats = _extract_scene(tifs[0], udm_path)
        rows.append({
            "fire_key": fk,
            "acquired": acq,
            "start_date": start_dt,
            "lead_days_prefire": lead_days,
            "item_id": o.get("item_id", ""),
            "bundle": o.get("bundle", ""),
            "area_km2": o.get("area_km2", ""),
            "tif_file": tifs[0].name,
            **feats,
        })

    out_json = manifest_path.parent / "PLANET_PREFIRE_FEATURES.json"
    out_csv = manifest_path.parent / "PLANET_PREFIRE_FEATURES.csv"
    payload = {
        "schema": "wfd_planet_prefire_features_v1",
        "attribution": ATTRIBUTION,
        "sealed_2024_excluded": True,
        "strictly_prefire_verified": True,
        "num_extracted": len(rows),
        "rows": rows,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if rows:
        keys = list(rows[0].keys())
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print(f"EXTRACTED {len(rows)} scenes -> {out_csv}")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    args = ap.parse_args()
    extract_manifest(args.manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
