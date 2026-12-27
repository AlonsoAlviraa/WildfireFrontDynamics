"""Fetch strictly causal pre-fire PlanetScope (3 m, 8-band SuperDove) clipped scenes for PT-FireSprd <= 2023.

Hard firewall & quota guardrails:
- STRICTLY refuses any year >= 2024 (PT-FireSprd 2024 sealed holdout is NEVER read or queried!).
- STRICTLY requires scene acquisition timestamp < fire ignition date (`acquired < t_ign`), searching
  `[t_ign - 30d, t_ign - 1d]` (fallback `[t_ign - 60d, t_ign - 1d]`).
- Uses Planet Orders API `clip` tool to tight fire bbox + buffer (never wastes km2 on full 30x20 km scenes!).
- Default mode is `--dry-run` (0 km2 spent, Data API catalog search only!).
- Prints ZERO tokens/keys. Always writes provenance receipt citing `Planet Team (2026)`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
import time
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pyproj
import requests
import shapefile
from shapely.geometry import shape as shapely_shape


def _aoi_coverage_ratio(aoi_geojson: dict[str, Any], feat: dict[str, Any]) -> float:
    """Return fraction of AOI polygon covered by the scene footprint geometry."""
    f_geom = feat.get("geometry")
    if not f_geom:
        return 0.0
    try:
        aoi_poly = shapely_shape(aoi_geojson)
        if aoi_poly.is_empty or aoi_poly.area <= 0.0:
            return 0.0
        sc_poly = shapely_shape(f_geom)
        if sc_poly.is_empty:
            return 0.0
        return float(aoi_poly.intersection(sc_poly).area / aoi_poly.area)
    except Exception:
        return 0.0

ZIP_PATH = Path("data/external/pt_firesprd_v2/ZENODO_PT-FireSprd_v2.0.zip")
OUT_DIR = Path("data/external/planet_pt_prefire_le2023")
DATA_API_SEARCH = "https://api.planet.com/data/v1/quick-search"
ORDERS_API = "https://api.planet.com/compute/ops/orders/v2"


def _get_planet_headers() -> dict[str, str]:
    import subprocess

    r = subprocess.run(
        ["planet", "auth", "print-access-token"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    tok = (r.stdout or "").strip()
    if r.returncode == 0 and tok:
        return {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
    r2 = subprocess.run(
        ["planet", "auth", "print-api-key"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    key = (r2.stdout or "").strip()
    if r2.returncode == 0 and key:
        return {"Authorization": f"api-key {key}", "Content-Type": "application/json"}
    raise RuntimeError("No Planet auth credential available. Run `planet auth login`.")


def _extract_fire_date(folder_name: str, yr: int) -> datetime | None:
    m = re.search(r"(\d{2})(\d{2})(\d{4})", folder_name)
    if m:
        dd, mm, yyyy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if yyyy <= 2023 and 1 <= mm <= 12 and 1 <= dd <= 31:
            return datetime(yyyy, mm, dd, 0, 0, 0, tzinfo=UTC)
    return datetime(yr, 7, 1, 0, 0, 0, tzinfo=UTC)


def _approx_area_km2(min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> float:
    mid_lat = math.radians(0.5 * (min_lat + max_lat))
    w_km = (max_lon - min_lon) * 111.32 * math.cos(mid_lat)
    h_km = (max_lat - min_lat) * 110.574
    return max(0.0, w_km * h_km)


def load_pt_fires_le2023(zip_path: Path, years: set[int] | None = None, buf_m: float = 400.0) -> list[dict[str, Any]]:
    tr_cache: dict[str, pyproj.Transformer] = {}
    def _get_tr(prj_text: str | None, bx0: float, by0: float) -> pyproj.Transformer:
        if prj_text:
            key = prj_text[:200]
            if key not in tr_cache:
                crs = pyproj.CRS.from_wkt(prj_text)
                tr_cache[key] = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
            return tr_cache[key]
        epsg = "EPSG:32629" if by0 > 3_500_000 else "EPSG:3763"
        if epsg not in tr_cache:
            tr_cache[epsg] = pyproj.Transformer.from_crs(epsg, "EPSG:4326", always_xy=True)
        return tr_cache[epsg]

    fires: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(zip_path) as z, tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        names_set = set(z.namelist())
        for n in sorted(names_set):
            parts = n.split("/")
            if len(parts) < 4 or parts[0] != "L1_FireProgressions" or not parts[1].isdigit():
                continue
            yr = int(parts[1])
            # HARD SEALED-HOLDOUT FIREWALL:
            if yr >= 2024:
                continue
            if years is not None and yr not in years:
                continue
            if not n.endswith(".shp"):
                continue
            fire_folder = parts[2]
            fire_key = f"{yr}/{fire_folder}"
            stem = n[:-4]
            if not all((stem + ext) in names_set for ext in (".shp", ".shx", ".dbf")):
                continue
            for ext in (".shp", ".shx", ".dbf", ".prj"):
                if (stem + ext) in names_set:
                    (tdir / ("f" + ext)).write_bytes(z.read(stem + ext))
            sf = shapefile.Reader(str(tdir / "f.shp"))
            bx0, by0, bx1, by1 = sf.bbox
            sf.close()
            prj_txt = (tdir / "f.prj").read_text(errors="ignore") if (tdir / "f.prj").exists() else None
            tr = _get_tr(prj_txt, bx0, by0)
            bx0, by0, bx1, by1 = bx0 - buf_m, by0 - buf_m, bx1 + buf_m, by1 + buf_m
            lons = []
            lats = []
            for x, y in ((bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)):
                lo, la = tr.transform(x, y)
                lons.append(lo)
                lats.append(la)
            min_lo, max_lo = min(lons), max(lons)
            min_la, max_la = min(lats), max(lats)
            # Sanity check: continental Portugal bounds
            if not (-10.0 <= min_lo <= -5.8 and 36.5 <= min_la <= 42.5):
                continue
            area_km2 = _approx_area_km2(min_lo, min_la, max_lo, max_la)
            ign_dt = _extract_fire_date(fire_folder, yr)
            if ign_dt is None or ign_dt.year >= 2024:
                raise RuntimeError(f"SEALED 2024 GUARD triggered on {fire_key}")
            prev = fires.get(fire_key)
            if prev is None or area_km2 > prev["area_km2"]:
                fires[fire_key] = {
                    "fire_key": fire_key,
                    "year": yr,
                    "folder": fire_folder,
                    "ign_date": ign_dt.strftime("%Y-%m-%d"),
                    "bbox_4326": [round(min_lo, 5), round(min_la, 5), round(max_lo, 5), round(max_la, 5)],
                    "area_km2": round(area_km2, 2),
                }
    # Prioritize 2023 (VAL) -> 2022 -> 2021 -> 2020 -> older, and tighter high-value fires
    return sorted(fires.values(), key=lambda f: (-f["year"], f["area_km2"]))


def _search_best_prefire_scene(
    headers: dict[str, str],
    fire: dict[str, Any],
    *,
    lookback_days: int = 30,
    max_cloud: float = 0.15,
    min_aoi_coverage: float = 0.80,
) -> dict[str, Any] | None:
    ign_dt = datetime.strptime(fire["ign_date"], "%Y-%m-%d").replace(tzinfo=UTC)
    if ign_dt.year >= 2024:
        raise RuntimeError(f"SEALED 2024 GUARD: {fire}")
    gte_dt = ign_dt - timedelta(days=lookback_days)
    lte_dt = ign_dt - timedelta(days=1)  # Strictly BEFORE ignition date!
    x0, y0, x1, y1 = fire["bbox_4326"]
    geom = {
        "type": "Polygon",
        "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
    }
    body = {
        "item_types": ["PSScene"],
        "filter": {
            "type": "AndFilter",
            "config": [
                {"type": "GeometryFilter", "field_name": "geometry", "config": geom},
                {
                    "type": "DateRangeFilter",
                    "field_name": "acquired",
                    "config": {
                        "gte": gte_dt.strftime("%Y-%m-%dT00:00:00.000Z"),
                        "lte": lte_dt.strftime("%Y-%m-%dT23:59:59.999Z"),
                    },
                },
                {"type": "RangeFilter", "field_name": "cloud_cover", "config": {"lte": max_cloud}},
                {"type": "PermissionFilter", "config": ["assets:download"]},
            ],
        },
    }
    r = requests.post(DATA_API_SEARCH, headers=headers, json=body, timeout=30)
    if r.status_code != 200:
        return None
    feats = r.json().get("features", [])
    if not feats:
        return None
    # Filter out swath-edge partial clips that waste Planet E&R km2 quota
    covered: list[tuple[float, dict[str, Any]]] = []
    for ft in feats:
        cov = _aoi_coverage_ratio(geom, ft)
        if cov >= min_aoi_coverage:
            covered.append((cov, ft))
    if not covered:
        return None
    # Prefer 8-band SuperDove analytic_8b_sr_udm2, lowest cloud cover, most recent strictly pre-ign
    def _rank(item: tuple[float, dict[str, Any]]):
        cov, ft = item
        pr = ft.get("properties", {})
        assets = ft.get("assets", [])
        has_8b = 1 if "ortho_analytic_8b_sr" in assets else 0
        has_4b = 1 if "ortho_analytic_4b_sr" in assets else 0
        cc = float(pr.get("cloud_cover", 1.0))
        acq = str(pr.get("acquired", ""))
        return (has_8b, has_4b, round(cov, 2), -cc, acq)

    best_cov, best = sorted(covered, key=_rank, reverse=True)[0]
    pr = best.get("properties", {})
    acq = str(pr.get("acquired", ""))
    if acq[:4].isdigit() and int(acq[:4]) >= 2024:
        raise RuntimeError(f"SEALED 2024 SCENE RETURNED: {acq}")
    if acq[:10] >= fire["ign_date"]:
        return None
    bundle = "analytic_8b_sr_udm2" if "ortho_analytic_8b_sr" in best.get("assets", []) else "analytic_sr_udm2"
    return {
        "item_id": best["id"],
        "item_type": "PSScene",
        "acquired": acq,
        "cloud_cover": float(pr.get("cloud_cover", -1.0)),
        "aoi_coverage": round(best_cov, 4),
        "product_bundle": bundle,
        "instrument": pr.get("instrument"),
        "aoi": geom,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--years", default="2023,2022,2021,2020,2019", help="Comma-separated <=2023 years")
    p.add_argument("--buf-m", type=float, default=350.0)
    p.add_argument("--max-cloud", type=float, default=0.15)
    p.add_argument("--min-aoi-coverage", type=float, default=0.80, help="Reject swath-edge partial clips below this AOI fraction")
    p.add_argument("--max-fire-km2", type=float, default=90.0, help="Skip mega bounding boxes to maximize fire count per quota")
    p.add_argument("--max-total-km2", type=float, default=2800.0)
    p.add_argument("--execute", action="store_true", help="Actually submit Orders API clipped orders")
    args = p.parse_args()

    years = {int(v.strip()) for v in args.years.split(",") if v.strip()}
    if any(y >= 2024 for y in years):
        raise RuntimeError("SEALED 2024 GUARD: refusing year >= 2024")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fires = load_pt_fires_le2023(ZIP_PATH, years=years, buf_m=args.buf_m)
    print(f"[PT <=2023] loaded {len(fires)} unique fires in years {sorted(years)} (buf={args.buf_m}m)", flush=True)
    headers = _get_planet_headers()

    plan: list[dict[str, Any]] = []
    used_km2 = 0.0
    no_hit = 0
    skipped_big = 0

    for i, f in enumerate(fires):
        if f["area_km2"] > args.max_fire_km2:
            skipped_big += 1
            continue
        if used_km2 + f["area_km2"] > args.max_total_km2:
            break
        hit = _search_best_prefire_scene(
            headers,
            f,
            lookback_days=30,
            max_cloud=args.max_cloud,
            min_aoi_coverage=args.min_aoi_coverage,
        )
        if hit is None:
            hit = _search_best_prefire_scene(
                headers,
                f,
                lookback_days=60,
                max_cloud=min(0.25, args.max_cloud + 0.10),
                min_aoi_coverage=args.min_aoi_coverage,
            )
        if hit is None:
            no_hit += 1
            continue
        used_km2 += f["area_km2"]
        rec = {**f, **hit}
        plan.append(rec)
        if (i + 1) % 15 == 0:
            print(f"  scanned {i+1}/{len(fires)} -> {len(plan)} matched ({used_km2:.1f} km2)", flush=True)

    n_8b = sum(1 for r in plan if r["product_bundle"] == "analytic_8b_sr_udm2")
    summary = {
        "schema": "wfd_planet_pt_prefire_le2023_plan_v1",
        "attribution": "Planet Team (2026). Planet Application Program Interface: In Space for Life on Earth. https://api.planet.com",
        "sealed_2024_excluded": True,
        "mode": "execute" if args.execute else "dry_run",
        "years": sorted(years),
        "num_matched_fires": len(plan),
        "num_8band_superdove": n_8b,
        "num_4band_fallback": len(plan) - n_8b,
        "num_no_hit": no_hit,
        "num_skipped_large_bbox": skipped_big,
        "total_clipped_km2_est": round(used_km2, 2),
        "orders": [],
    }

    if args.execute and plan:
        for rec in plan:
            order_name = f"wfd_pt_{rec['year']}_{rec['folder'][:30]}"
            payload = {
                "name": order_name,
                "products": [
                    {
                        "item_ids": [rec["item_id"]],
                        "item_type": "PSScene",
                        "product_bundle": rec["product_bundle"],
                    }
                ],
                "tools": [
                    {"clip": {"aoi": rec["aoi"]}},
                ],
            }
            resp = requests.post(ORDERS_API, headers=headers, json=payload, timeout=30)
            if resp.status_code in (200, 202):
                od = resp.json()
                summary["orders"].append({
                    "fire_key": rec["fire_key"],
                    "order_id": od.get("id"),
                    "state": od.get("state"),
                    "item_id": rec["item_id"],
                    "acquired": rec["acquired"],
                    "ign_date": rec["ign_date"],
                    "bundle": rec["product_bundle"],
                    "area_km2": rec["area_km2"],
                })
                print(f"  [ORDER OK] {rec['fire_key']} ({rec['area_km2']} km2, {rec['product_bundle']}, acq={rec['acquired'][:10]} < {rec['ign_date']}) -> {od.get('id')}", flush=True)
            else:
                summary["orders"].append({
                    "fire_key": rec["fire_key"],
                    "error_status": resp.status_code,
                    "error_body": resp.text[:300],
                })
                print(f"  [ORDER ERR] {rec['fire_key']} -> HTTP {resp.status_code}: {resp.text[:180]}", flush=True)
            time.sleep(0.25)

    out_json = OUT_DIR / ("PLANET_PT_PREFIRE_ORDERS.json" if args.execute else "PLANET_PT_PREFIRE_DRYRUN.json")
    # Save compact manifest (omit verbose polygon duplicates)
    compact_plan = [{k: v for k, v in r.items() if k != "aoi"} for r in plan]
    summary["matched_scenes"] = compact_plan
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("matched_scenes", "orders")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
