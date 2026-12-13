"""Gate 2B: Spatiotemporal deduplication & leakage-free event-blocked CV (no geopandas dependency).

Implements Section 6.2 Script 2B of `unified_technical_blueprint.md` across `PT-FireSprd v2.0`
and `FireSpread_MedEU` catalogs using shapely, pyproj, networkx, and StratifiedGroupKFold:
- Links incidents sharing exact `EFFIS_id` OR within <=20 km AND |dt| <= 7 days (EPSG:3035 meters).
- Treats each connected component as an atomic `cluster_id`.
- Quarantines every cluster intersecting year >= 2024 with a SHA-256 manifest lock.
- Emits deterministic K-fold StratifiedGroupKFold splits on pre-2024 clusters with zero leakage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pyproj
from shapely import STRtree
from shapely.geometry import shape
from shapely.ops import transform as shapely_transform
from sklearn.model_selection import StratifiedGroupKFold


def _parse_utc(ts: str) -> datetime:
    dt = datetime.fromisoformat(str(ts).strip().replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _load_records(path: Path, source_tag: str) -> list[dict[str, Any]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    crs_name = str(doc.get("crs", {}).get("properties", {}).get("name") or "EPSG:4326")
    tx = pyproj.Transformer.from_crs(
        pyproj.CRS.from_user_input(crs_name),
        pyproj.CRS.from_user_input("EPSG:3035"),
        always_xy=True,
    ).transform
    rows: list[dict[str, Any]] = []
    for idx, feat in enumerate(doc.get("features", [])):
        props = dict(feat.get("properties") or {})
        geom = shapely_transform(tx, shape(feat["geometry"]))
        ign_dt = _parse_utc(str(props["ignition_utc"]))
        effis = props.get("EFFIS_id")
        effis_norm = None if effis in (None, "", "null") else str(effis).strip()
        rows.append(
            {
                "source": source_tag,
                "event_id": str(props.get("event_id", f"{source_tag}_{idx}")),
                "ignition_utc": ign_dt,
                "year": int(ign_dt.year),
                "effis_id": effis_norm,
                "biome_stratum": str(props.get("biome_stratum", "default")),
                "geometry": geom,
            }
        )
    return rows


def deduplicate_and_split(
    pt_records: Sequence[dict[str, Any]],
    medeu_records: Sequence[dict[str, Any]],
    *,
    dist_km: float = 20.0,
    time_days: float = 7.0,
    n_splits: int = 5,
    seal_year: int = 2024,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Merge spatiotemporal duplicates, quarantine year >= seal_year, and emit event-blocked CV."""
    records = [dict(r) for r in (*pt_records, *medeu_records)]
    if not records:
        raise ValueError("Cannot deduplicate empty catalogs")

    graph = nx.Graph()
    for idx, row in enumerate(records):
        graph.add_node(idx, source=row["source"], year=row["year"], effis_id=row["effis_id"])

    dist_m_thr = float(dist_km) * 1000.0
    geoms = [row["geometry"] for row in records]
    tree = STRtree(geoms)
    by_effis: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(records):
        if row["effis_id"] is not None:
            by_effis[row["effis_id"]].append(idx)

    for idxs in by_effis.values():
        for k in range(1, len(idxs)):
            graph.add_edge(idxs[0], idxs[k], reason="EFFIS_id")

    for i, r_i in enumerate(records):
        buf = r_i["geometry"].buffer(dist_m_thr)
        for j_raw in tree.query(buf):
            j = int(j_raw)
            if j <= i:
                continue
            r_j = records[j]
            dt_days = abs((r_i["ignition_utc"] - r_j["ignition_utc"]).total_seconds()) / 86400.0
            dist_m = float(r_i["geometry"].distance(r_j["geometry"]))
            if dist_m <= dist_m_thr and dt_days <= float(time_days):
                graph.add_edge(i, j, reason=f"spatiotemporal_{dist_m:.0f}m_{dt_days:.1f}d")

    for cid, comp in enumerate(nx.connected_components(graph)):
        for node_i in comp:
            records[node_i]["cluster_id"] = int(cid)

    cluster_max_year: dict[int, int] = defaultdict(int)
    for r in records:
        cid = int(r["cluster_id"])
        cluster_max_year[cid] = max(cluster_max_year[cid], int(r["year"]))

    sealed_recs = [r for r in records if cluster_max_year[int(r["cluster_id"])] >= int(seal_year)]
    dev_recs = [r for r in records if cluster_max_year[int(r["cluster_id"])] < int(seal_year)]

    dev_clusters = sorted({int(r["cluster_id"]) for r in dev_recs})
    if len(dev_clusters) < n_splits:
        raise ValueError(
            f"Need at least n_splits={n_splits} pre-{seal_year} clusters, got {len(dev_clusters)}"
        )

    y_strat = np.array([r["biome_stratum"] for r in dev_recs])
    groups = np.array([int(r["cluster_id"]) for r in dev_recs], dtype=np.int64)
    dummy_x = np.zeros((len(dev_recs), 1), dtype=np.float32)
    sgkf = StratifiedGroupKFold(n_splits=int(n_splits))
    for r in dev_recs:
        r["cv_fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(dummy_x, y_strat, groups)):
        for vi in val_idx:
            dev_recs[int(vi)]["cv_fold"] = int(fold_idx)

    # Hard Gate 2B assertions: zero cross-fold cluster split and zero sealed-year leakage
    cluster_folds: dict[int, set[int]] = defaultdict(set)
    for r in dev_recs:
        assert int(r["cv_fold"]) >= 0
        cluster_folds[int(r["cluster_id"])].add(int(r["cv_fold"]))
    if any(len(fs) != 1 for fs in cluster_folds.values()):
        raise AssertionError("Gate 2B FAIL: cluster split across multiple CV folds!")

    sealed_cids = {int(r["cluster_id"]) for r in sealed_recs}
    if not set(cluster_folds.keys()).isdisjoint(sealed_cids):
        raise AssertionError(f"Gate 2B FAIL: year >= {seal_year} cluster leaked into dev CV!")

    sealed_payload = sorted(
        (int(r["cluster_id"]), r["source"], r["event_id"], r["ignition_utc"].isoformat())
        for r in sealed_recs
    )
    sealed_sha = hashlib.sha256(
        json.dumps(sealed_payload, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    def _serialize(rows: Sequence[dict[str, Any]], include_fold: bool) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            item = {
                "source": r["source"],
                "event_id": r["event_id"],
                "ignition_utc": r["ignition_utc"].isoformat(),
                "year": r["year"],
                "effis_id": r["effis_id"],
                "biome_stratum": r["biome_stratum"],
                "cluster_id": int(r["cluster_id"]),
            }
            if include_fold:
                item["cv_fold"] = int(r["cv_fold"])
            out.append(item)
        return out

    dev_ser = _serialize(dev_recs, include_fold=True)
    sealed_ser = _serialize(sealed_recs, include_fold=False)
    manifest = {
        "schema": "wfd_gate2b_dedup_split_v1",
        "status": "PASS",
        "total_records": len(records),
        "total_clusters": len(cluster_max_year),
        "dev_records": len(dev_ser),
        "dev_clusters": len(dev_clusters),
        "sealed_records": len(sealed_ser),
        "sealed_clusters": len(sealed_cids),
        "sealed_year_min": int(seal_year),
        "sealed_lock_sha256": sealed_sha,
        "n_splits": int(n_splits),
        "dev": dev_ser,
        "sealed_lock": sealed_ser,
    }
    return dev_ser, sealed_ser, manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate 2B PT-FireSprd vs MedEU deduplication & CV split")
    parser.add_argument("--pt-geojson", type=Path, required=True)
    parser.add_argument("--medeu-geojson", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--dist-km", type=float, default=20.0)
    parser.add_argument("--time-days", type=float, default=7.0)
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args(list(argv) if argv is not None else None)

    pt_rows = _load_records(args.pt_geojson, "PT_FireSprd")
    med_rows = _load_records(args.medeu_geojson, "FireSpread_MedEU")
    _, _, manifest = deduplicate_and_split(
        pt_rows,
        med_rows,
        dist_km=args.dist_km,
        time_days=args.time_days,
        n_splits=args.n_splits,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({k: v for k, v in manifest.items() if k not in {"dev", "sealed_lock"}}, indent=2),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
