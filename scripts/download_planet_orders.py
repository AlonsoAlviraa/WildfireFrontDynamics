"""Idempotent downloader for Planet Orders API v2 manifests (strictly <= 2023, causal pre-fire).

Downloads clipped GeoTIFF + UDM2 + metadata assets for completed orders into
`<manifest_dir>/scenes/<safe_fire_key>/` and writes `DOWNLOAD_STATUS.json` with
strict `Planet Team (2026)` attribution and causal checks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

ATTRIBUTION = "Planet Team (2026). Planet Application Program Interface: In Space for Life on Earth. https://api.planet.com"


def _get_token() -> str:
    tok = subprocess.check_output(["planet", "auth", "print-access-token"], text=True, timeout=60).strip()
    if not tok:
        raise RuntimeError("Empty Planet access token; run `planet auth login`.")
    return tok


def _get_json(url: str, tok: str, timeout: int = 25) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _download_file(url: str, dest: Path, tok: str, timeout: int = 120) -> int:
    # Planet result URLs redirect to signed GCS URLs; urllib preserves or drops auth appropriately.
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        if e.code in (400, 401, 403) and "storage.googleapis.com" in url:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                data = r.read()
        else:
            raise
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return len(data)


def process_manifest(manifest_path: Path, *, max_downloads: int = 200, skip_metadata_xml: bool = False) -> dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    tok = _get_token()
    out_root = manifest_path.parent / "scenes"
    out_root.mkdir(parents=True, exist_ok=True)

    orders = [o for o in data.get("orders", []) if o.get("order_id")]
    states = Counter()
    downloaded_orders = 0
    downloaded_files = 0
    downloaded_bytes = 0
    skipped_existing = 0
    errors: list[dict[str, Any]] = []
    order_details: list[dict[str, Any]] = []

    for o in orders:
        oid = o["order_id"]
        fk = o["fire_key"]
        acq = str(o.get("acquired", ""))[:10]
        start_dt = str(o.get("start_date", o.get("ign_date", "")))[:10]
        if acq and start_dt and not (acq < start_dt and int(acq[:4]) <= 2023):
            raise RuntimeError(f"CAUSAL/FIREWALL VIOLATION on {fk}: acquired={acq} start={start_dt}")

        safe_fk = fk.replace("/", "__").replace(" ", "_")
        fire_dir = out_root / safe_fk

        try:
            od = _get_json(f"https://api.planet.com/compute/ops/orders/v2/{oid}", tok, timeout=25)
        except Exception as e:
            states["poll_err"] += 1
            errors.append({"fire_key": fk, "order_id": oid, "stage": "poll", "err": str(e)[:200]})
            continue

        st = od.get("state", "unknown")
        states[st] += 1
        rec: dict[str, Any] = {"fire_key": fk, "order_id": oid, "state": st, "acquired": acq, "start_date": start_dt, "files": 0, "bytes": 0}

        if st in ("success", "partial") and downloaded_orders < max_downloads:
            results = od.get("_links", {}).get("results", [])
            any_new = False
            for r in results:
                rname = r.get("name", "")
                if not rname or rname.endswith("manifest.json"):
                    continue
                fn = Path(rname).name
                if skip_metadata_xml and fn.endswith(".xml"):
                    continue
                # Download clipped analytic SR GeoTIFF, UDM/UDM2, and metadata JSON/XML
                dest = fire_dir / fn
                if dest.is_file() and dest.stat().st_size > 0:
                    skipped_existing += 1
                    rec["files"] += 1
                    rec["bytes"] += dest.stat().st_size
                    continue
                loc = r.get("location")
                if not loc:
                    continue
                try:
                    nb = _download_file(loc, dest, tok, timeout=180)
                    downloaded_files += 1
                    downloaded_bytes += nb
                    rec["files"] += 1
                    rec["bytes"] += nb
                    any_new = True
                except Exception as e:
                    errors.append({"fire_key": fk, "order_id": oid, "file": fn, "stage": "download", "err": str(e)[:200]})
            if any_new:
                downloaded_orders += 1
        elif st == "failed":
            errors.append({"fire_key": fk, "order_id": oid, "stage": "order_failed", "err": str(od.get("error_hints", ""))[:200]})
        order_details.append(rec)

    summary = {
        "schema": "wfd_planet_download_status_v1",
        "attribution": ATTRIBUTION,
        "manifest": str(manifest_path),
        "total_orders": len(orders),
        "states": dict(states),
        "newly_downloaded_orders": downloaded_orders,
        "newly_downloaded_files": downloaded_files,
        "newly_downloaded_mb": round(downloaded_bytes / (1024 * 1024), 2),
        "skipped_existing_files": skipped_existing,
        "error_count": len(errors),
        "errors_sample": errors[:10],
        "orders": order_details,
    }
    status_path = manifest_path.parent / "DOWNLOAD_STATUS.json"
    status_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "orders"}, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--max-downloads", type=int, default=200)
    ap.add_argument("--skip-xml", action="store_true")
    args = ap.parse_args()
    process_manifest(args.manifest, max_downloads=args.max_downloads, skip_metadata_xml=args.skip_xml)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
