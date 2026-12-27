"""Fetch strictly causal pre-fire Planet imagery for:
1) 5 failed 2016 PT-FireSprd fires via RapidEye 5m Red-Edge (`REOrthoTile`, `analytic_sr_udm2` / `analytic_sr`).
2) Non-duplicate FireSpread_MedEU (EFFIS 2017-2023, ZERO 2024!) fires prioritizing 8-band SuperDove 3m.

Firewall & quota guardrails:
- Strictly `acquired_date < t_fire_start` (causal pre-fire only, zero post-fire leakage).
- Strictly `year <= 2023` (never touches sealed `PT-FireSprd 2024`).
- Hard `--max-total-km2` cap (default 880 km2) to stay safely inside Dec 2026 Planet E&R quota.
- Uses `clip` Orders API tool so only the buffered fire bbox is billed.
- Stamps `Planet Team (2026)` provenance.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import shapefile
from pyproj import Transformer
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

ROOT = Path(__file__).resolve().parents[1]
PT_ORDERS_JSON = ROOT / "data/external/planet_pt_prefire_le2023/PLANET_PT_PREFIRE_ORDERS.json"
MEDEU_SHP = ROOT / "data/external/firespread_medeu/FireSpread_MedEU.shp"
OUT_DIR = ROOT / "data/external/planet_medeu_and_re_pt_le2023"
ATTRIBUTION = "Planet Team (2026). Planet Application Program Interface: In Space for Life on Earth. https://api.planet.com"


def _get_token() -> str:
    tok = subprocess.check_output(["planet", "auth", "print-access-token"], text=True, timeout=60).strip()
    if not tok:
        raise RuntimeError("Empty Planet access token; run `planet auth login`.")
    return tok


def _post_json(url: str, body: dict[str, Any], tok: str, timeout: int = 30) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, {"raw": raw}


def _bbox_poly(bbox: list[float]) -> dict[str, Any]:
    x0, y0, x1, y1 = bbox
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def _search_best_prefire(
    bbox_4326: list[float],
    start_date: str,
    tok: str,
    *,
    allow_psscene: bool = True,
    max_lookback_days: int = 45,
    max_cloud: float = 0.15,
    min_aoi_coverage: float = 0.80,
) -> dict[str, Any] | None:
    d0 = date.fromisoformat(start_date[:10])
    if d0.year > 2023:
        raise RuntimeError(f"FIREWALL VIOLATION: year={d0.year} > 2023")
    gte = (d0 - timedelta(days=max_lookback_days)).isoformat() + "T00:00:00Z"
    lte = (d0 - timedelta(days=1)).isoformat() + "T23:59:59Z"
    geom = _bbox_poly(bbox_4326)

    candidates: list[tuple[str, str, list[str], str]] = []
    if allow_psscene:
        candidates.append(("PSScene", "analytic_8b_sr_udm2", ["ortho_analytic_8b_sr", "ortho_udm2"], "assets.ortho_analytic_8b_sr:download"))
        candidates.append(("PSScene", "analytic_sr_udm2", ["ortho_analytic_4b_sr", "ortho_udm2"], "assets.ortho_analytic_4b_sr:download"))
    candidates.append(("REOrthoTile", "analytic_sr", ["analytic_sr"], "assets.analytic_sr:download"))

    for item_type, bundle, req_assets, perm in candidates:
        if item_type == "REOrthoTile" and d0.year > 2020:
            continue
        # For RapidEye fallback allow slightly wider window (60d)
        cur_gte = (d0 - timedelta(days=max(max_lookback_days, 60))).isoformat() + "T00:00:00Z" if item_type == "REOrthoTile" else gte
        body = {
            "item_types": [item_type],
            "filter": {
                "type": "AndFilter",
                "config": [
                    {"type": "GeometryFilter", "field_name": "geometry", "config": geom},
                    {"type": "DateRangeFilter", "field_name": "acquired", "config": {"gte": cur_gte, "lte": lte}},
                    {"type": "RangeFilter", "field_name": "cloud_cover", "config": {"lte": max_cloud}},
                    {"type": "AssetFilter", "config": req_assets},
                    {"type": "PermissionFilter", "config": [perm]},
                ],
            },
        }
        code, res = _post_json("https://api.planet.com/data/v1/quick-search?_page_size=25", body, tok, timeout=25)
        if code != 200:
            continue
        feats = res.get("features", [])
        # Strict causal filter + AOI coverage guard (avoid swath-edge partial clips)
        good: list[tuple[float, dict[str, Any]]] = []
        for f in feats:
            acq_s = f.get("properties", {}).get("acquired", "")
            if acq_s[:10] < start_date[:10] and int(acq_s[:4] if acq_s[:4].isdigit() else "9999") <= 2023:
                cov = _aoi_coverage_ratio(geom, f)
                if cov >= min_aoi_coverage:
                    good.append((cov, f))
        if not good:
            continue
        # Prefer newest acquisition (closest pre-fire), tie-break by coverage then lowest cloud_cover
        good.sort(
            key=lambda item: (
                -date.fromisoformat(item[1]["properties"]["acquired"][:10]).toordinal(),
                -round(item[0], 2),
                float(item[1]["properties"].get("cloud_cover", 1.0)),
            )
        )
        best_cov, best = good[0]
        return {
            "item_type": item_type,
            "product_bundle": bundle,
            "item_id": best["id"],
            "acquired": best["properties"]["acquired"],
            "cloud_cover": float(best["properties"].get("cloud_cover", 0.0)),
            "aoi_coverage": round(best_cov, 4),
            "instrument": best["properties"].get("instrument", item_type),
        }
    return None


def _load_medeu_targets(pt_bboxes: list[list[float]]) -> list[dict[str, Any]]:
    tr = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    sf = shapefile.Reader(str(MEDEU_SHP))
    by_ev: dict[int, dict[str, Any]] = {}
    for i in range(len(sf)):
        sh = sf.shape(i)
        if sh.shapeType == 0 or not hasattr(sh, "bbox"):
            continue
        r = sf.record(i).as_dict()
        eid = int(r["EFFIS_id"])
        dt = str(r["Acqu_date"])[:10]
        if int(dt[:4]) > 2023:
            continue
        info = by_ev.setdefault(eid, {"dates": [], "bboxes": [], "quality": r.get("Quality", ""), "steps": 0})
        info["dates"].append(dt)
        info["bboxes"].append(list(sh.bbox))
        info["steps"] += 1

    targets: list[dict[str, Any]] = []
    for eid, info in by_ev.items():
        xs0 = min(b[0] for b in info["bboxes"])
        ys0 = min(b[1] for b in info["bboxes"])
        xs1 = max(b[2] for b in info["bboxes"])
        ys1 = max(b[3] for b in info["bboxes"])
        # Pad 300 m around fire perimeter for pre-fire context
        xs0 -= 300.0
        ys0 -= 300.0
        xs1 += 300.0
        ys1 += 300.0
        area_km2 = round((xs1 - xs0) * (ys1 - ys0) / 1e6, 2)
        if area_km2 > 60.0 or area_km2 < 0.2:
            continue
        lon0, lat0 = tr.transform(xs0, ys0)
        lon1, lat1 = tr.transform(xs1, ys1)
        lon2, lat2 = tr.transform(xs0, ys1)
        lon3, lat3 = tr.transform(xs1, ys0)
        bb = [round(min(lon0, lon1, lon2, lon3), 5), round(min(lat0, lat1, lat2, lat3), 5),
              round(max(lon0, lon1, lon2, lon3), 5), round(max(lat0, lat1, lat2, lat3), 5)]
        # Skip if bbox heavily overlaps an already-ordered PT-FireSprd scene
        dup = False
        for pb in pt_bboxes:
            if not (bb[2] < pb[0] or bb[0] > pb[2] or bb[3] < pb[1] or bb[1] > pb[3]):
                dup = True
                break
        if dup:
            continue
        start_dt = min(info["dates"])
        targets.append({
            "source": "medeu",
            "fire_key": f"medeu_{start_dt[:4]}_effis{eid}",
            "year": int(start_dt[:4]),
            "start_date": start_dt,
            "steps": info["steps"],
            "quality": info["quality"],
            "area_km2": area_km2,
            "bbox_4326": bb,
        })
    # Prioritize newest (8-band SuperDove 2020-2023) & most progression steps, then compact high-ROI fires
    targets.sort(key=lambda t: (-(1 if t["year"] >= 2020 else 0), -t["steps"], t["area_km2"]))
    return targets


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--max-total-km2", type=float, default=880.0)
    ap.add_argument("--max-orders", type=int, default=90)
    ap.add_argument("--min-aoi-coverage", type=float, default=0.80, help="Reject swath-edge partial clips below this AOI fraction")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = _get_token()

    pt_data = json.loads(PT_ORDERS_JSON.read_text(encoding="utf-8"))
    ok_pt_keys = {o["fire_key"] for o in pt_data["orders"] if o.get("order_id")}
    pt_ok_bboxes = [s["bbox_4326"] for s in pt_data["matched_scenes"] if s["fire_key"] in ok_pt_keys]
    pt_failed_2016 = [s for s in pt_data["matched_scenes"] if s["fire_key"] not in ok_pt_keys]

    matched: list[dict[str, Any]] = []
    used_km2 = 0.0
    no_hit = 0

    # 1) Retry 5 failed 2016 PT-FireSprd fires with RapidEye 5m Red-Edge
    for s in pt_failed_2016:
        if used_km2 + s["area_km2"] > args.max_total_km2:
            continue
        hit = _search_best_prefire(
            s["bbox_4326"],
            s["ign_date"],
            tok,
            allow_psscene=False,
            max_lookback_days=60,
            min_aoi_coverage=args.min_aoi_coverage,
        )
        if hit:
            rec = {
                "source": "pt_2016_rapideye_fallback",
                "fire_key": s["fire_key"],
                "year": s["year"],
                "start_date": s["ign_date"],
                "area_km2": s["area_km2"],
                "bbox_4326": s["bbox_4326"],
                **hit,
            }
            matched.append(rec)
            used_km2 += s["area_km2"]
        else:
            no_hit += 1

    # 2) FireSpread_MedEU (2017-2023, non-duplicate w/ PT)
    medeu_targets = _load_medeu_targets(pt_ok_bboxes)
    print(f"MedEU non-dup <=60km2 candidates: {len(medeu_targets)} | PT 2016 retries: {len(pt_failed_2016)}", flush=True)
    for t in medeu_targets:
        if len(matched) >= args.max_orders:
            break
        if used_km2 + t["area_km2"] > args.max_total_km2:
            continue
        hit = _search_best_prefire(
            t["bbox_4326"],
            t["start_date"],
            tok,
            allow_psscene=True,
            max_lookback_days=45,
            min_aoi_coverage=args.min_aoi_coverage,
        )
        if hit:
            rec = {**t, **hit}
            matched.append(rec)
            used_km2 += t["area_km2"]
        else:
            no_hit += 1

    by_bundle: dict[str, int] = {}
    for m in matched:
        k = f"{m['item_type']}:{m['product_bundle']}"
        by_bundle[k] = by_bundle.get(k, 0) + 1

    plan = {
        "schema": "wfd_planet_medeu_and_re_pt_le2023_v1",
        "attribution": ATTRIBUTION,
        "sealed_2024_excluded": True,
        "mode": "execute" if args.execute else "dry_run",
        "num_matched": len(matched),
        "num_no_hit": no_hit,
        "total_clipped_km2_est": round(used_km2, 2),
        "by_bundle": by_bundle,
        "orders": [],
        "matched_scenes": matched,
    }

    if args.execute:
        for m in matched:
            name = f"wfd_{m['fire_key'].replace('/', '_')}"[:60]
            bundle = m["product_bundle"]
            # RapidEye analytic_sr_udm sometimes needs 'analytic_sr' if udm missing; we filtered AssetFilter
            order_body = {
                "name": name,
                "products": [{
                    "item_ids": [m["item_id"]],
                    "item_type": m["item_type"],
                    "product_bundle": bundle,
                }],
                "tools": [{"clip": {"aoi": _bbox_poly(m["bbox_4326"])}}],
            }
            code, res = _post_json("https://api.planet.com/compute/ops/orders/v2", order_body, tok, timeout=30)
            if code in (200, 202):
                plan["orders"].append({
                    "fire_key": m["fire_key"],
                    "source": m["source"],
                    "order_id": res["id"],
                    "state": res.get("state", "queued"),
                    "item_id": m["item_id"],
                    "item_type": m["item_type"],
                    "bundle": bundle,
                    "acquired": m["acquired"],
                    "start_date": m["start_date"],
                    "area_km2": m["area_km2"],
                })
            else:
                plan["orders"].append({
                    "fire_key": m["fire_key"],
                    "source": m["source"],
                    "error_status": code,
                    "error_body": json.dumps(res)[:300],
                })
            time.sleep(0.2)

    out_file = OUT_DIR / ("PLANET_MEDEU_RE_PT_ORDERS.json" if args.execute else "PLANET_MEDEU_RE_PT_DRYRUN.json")
    out_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    ok_cnt = sum(1 for o in plan["orders"] if o.get("order_id"))
    print(f"SAVED {out_file} | matched={len(matched)} km2={round(used_km2,2)} by_bundle={by_bundle} orders_ok={ok_cnt} no_hit={no_hit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
