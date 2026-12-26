"""Download strictly disjoint, causally-vintaged FAH-2014-2025 subset (CONUS 2022-2025 only).

Firewall guarantees:
- Strictly allows ONLY years {2022, 2023, 2024, 2025} (ZERO overlap w/ WSTS 2018-2021, GOFER 2021, PT-FireSprd 2024).
- Strictly enforces CONUS bounding box (-125 <= lon <= -66, 24 <= lat <= 50) -> ZERO Alaska/ABoVE.
- Uses `huggingface_hub.snapshot_download` with explicit per-fire `allow_patterns` (never downloads 2018-2021!).
- Preserves raw upstream files unmodified and records `DOWNLOAD_MANIFEST.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
CATALOG_CSV = ROOT / "data/external/hf_fah_2014_2025/catalog/fires.csv"
OUT_DIR = ROOT / "data/external/hf_fah_2014_2025"
ALLOWED_YEARS = frozenset({2022, 2023, 2024, 2025})
DEFAULT_CHANNELS = ("perimeters", "firms", "goes", "hrrr", "hrrr_next", "gridmet", "landfire")


def select_fires(years: set[int], *, min_acres: float = 1000.0, max_fires: int | None = None) -> list[dict[str, str]]:
    bad = years - ALLOWED_YEARS
    if bad:
        raise RuntimeError(f"FIREWALL VIOLATION: disallowed years {sorted(bad)}; allowed={sorted(ALLOWED_YEARS)}")
    rows: list[dict[str, str]] = []
    with open(CATALOG_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            yr = int(r["year"])
            if yr not in years:
                continue
            acres = float(r.get("max_gis_acres") or 0.0)
            if acres < min_acres:
                continue
            w, s, e, n = float(r["west"]), float(r["south"]), float(r["east"]), float(r["north"])
            if not (w >= -125.0 and e <= -66.0 and s >= 24.0 and n <= 50.0):
                continue
            rows.append(r)
    # Prioritize largest / most multi-day fires first for max scientific ROI
    rows.sort(key=lambda r: (-int(r.get("days") or 0), -float(r.get("max_gis_acres") or 0.0)))
    if max_fires:
        rows = rows[:max_fires]
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2022, 2023])
    ap.add_argument("--channels", nargs="+", default=list(DEFAULT_CHANNELS))
    ap.add_argument("--min-acres", type=float, default=1000.0)
    ap.add_argument("--max-fires", type=int, default=260)
    ap.add_argument("--max-workers", type=int, default=6)
    ap.add_argument("--chunk-size", type=int, default=50)
    args = ap.parse_args()

    selected = select_fires(set(args.years), min_acres=args.min_acres, max_fires=args.max_fires)
    print(f"Selected {len(selected)} clean CONUS fires for years={sorted(args.years)} channels={args.channels}", flush=True)
    if not selected:
        return 0

    t0 = time.perf_counter()
    for i in range(0, len(selected), args.chunk_size):
        chunk = selected[i : i + args.chunk_size]
        pats = [f"fires/{r['fire_id']}/{ch}/*" for r in chunk for ch in args.channels]
        print(f"[chunk {i//args.chunk_size + 1}] downloading {len(chunk)} fires ({len(pats)} patterns)...", flush=True)
        for attempt in range(4):
            try:
                snapshot_download(
                    repo_id="SamuelWu318/FAH-2014-2025",
                    repo_type="dataset",
                    local_dir=str(OUT_DIR),
                    allow_patterns=pats,
                    max_workers=args.max_workers,
                )
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                wait_s = 5 * (2**attempt)
                print(f"[chunk {i//args.chunk_size + 1}] retry {attempt + 1}/3 in {wait_s}s: {exc}", flush=True)
                time.sleep(wait_s)

    manifest = {
        "schema": "wfd_fah_clean_subset_v1",
        "repo_id": "SamuelWu318/FAH-2014-2025",
        "sealed_excluded": ["WSTS 2018-2021", "GOFER 2021", "PT-FireSprd 2024", "ABoVE/AK"],
        "years": sorted(args.years),
        "channels": list(args.channels),
        "min_acres": args.min_acres,
        "num_fires": len(selected),
        "fire_ids": [r["fire_id"] for r in selected],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "attribution": "Fires And Humans (2014-2025): NIFC/USFS/DOI, NASA FIRMS/LAADS/LPDAAC, NOAA GOES/HRRR/GFS, UI GRIDMET, USGS LANDFIRE, Copernicus DEM GLO-30.",
    }
    tag = "_".join(str(y) for y in sorted(args.years))
    mp = OUT_DIR / f"DOWNLOAD_MANIFEST_{tag}.json"
    mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"DONE -> {mp} ({manifest['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
