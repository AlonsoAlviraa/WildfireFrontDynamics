"""Verified multi-dataset downloader, disk preflight guard, and leakage firewall builder.

Implements Choice 1A:
- Main training tracks strictly allow MIT / CC-BY-4.0 datasets only.
- `DailyWildfireCAN` (`CC-BY-NC-SA-4.0`) is blocked unless `--allow-non-commercial`
  is explicitly set AND is forced into `<drive_root>/research_nc_only/`.
- Enforces free-disk preflight checks and forbids downloading the full 156.21 GB
  `WSTS_v2.zip` onto Colab `/content` (uses HTTP-range selective year extraction).
- Generates `dataset_leakage_firewall_v1.json` blocking GOFER 2021 TEST fires,
  PT-FireSprd 2024 fires, and active WSTS Fold VAL/TEST years from pretraining.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wildfire_front.ml.wsts_12fold_protocol import official_fold_row

REGISTRY_PATH = ROOT / "config" / "colab_datasets_registry_v1.json"

GOFER_TRAIN_YEARS = (2019, 2020)
GOFER_TRAIN_FIRES: tuple[str, ...] = (
    "August Complex",
    "Bobcat",
    "CZU Lightning Complex",
    "Creek",
    "Dolan",
    "Glass",
    "July Complex",
    "Kincade",
    "LNU Lightning Complex",
    "North Complex",
    "Red Salmon Complex",
    "SCU Lightning Complex",
    "SQF Complex",
    "Slater and Devil",
    "W-5 Cold Springs",
    "Walker",
    "Zogg",
)
GOFER_VAL_FIRES: tuple[str, ...] = ("Antelope", "Beckwourth Complex", "Caldor", "Dixie", "Tamarack")
GOFER_SEALED_TEST_FIRES: tuple[str, ...] = (
    "KNP Complex",
    "McCash",
    "McFarland",
    "Monument",
    "River Complex",
    "Windy",
)
PT_SEALED_TEST_YEAR = 2024
WSTS_V2_MAX_FULL_ZIP_GB = 100.0


def _norm_fire_name(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").split())


def prepare_gofer_trainval_from_zip(
    gofer_zip: Path,
    out_dir: Path,
    *,
    resolution_m: int = 500,
    margin_m: int = 15000,
    stride_hours: int = 1,
) -> Path:
    """Materialize causal TRAIN/VAL GOFER cases from GOFER.zip; never reads 6 sealed 2021 TEST fires."""
    import zipfile
    from collections import defaultdict
    from datetime import UTC, datetime

    import numpy as np
    import shapefile
    from pyproj import Transformer
    from rasterio.features import rasterize
    from shapely.geometry import box, shape
    from shapely.ops import transform as project

    from wildfire_front.ml.hourly_front import causal_grid

    manifest_out = out_dir / "DATASET.json"
    if manifest_out.is_file():
        return manifest_out

    extract_dir = gofer_zip.parent / "extracted"
    shp_candidates = list(extract_dir.rglob("GOFERC_fireProg.shp")) if extract_dir.is_dir() else []
    if not shp_candidates:
        with zipfile.ZipFile(gofer_zip, "r") as zf:
            zf.extractall(extract_dir)
        shp_candidates = list(extract_dir.rglob("GOFERC_fireProg.shp"))
    if not shp_candidates:
        raise FileNotFoundError(f"GOFERC_fireProg.shp not found inside {gofer_zip}")
    source_path = shp_candidates[0]

    reader = shapefile.Reader(str(source_path))
    events: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for idx, rec in enumerate(reader.iterRecords()):
        r = rec.as_dict()
        name, year = str(r["fname"]), int(r["fyear"])
        if year in GOFER_TRAIN_YEARS:
            split = "train"
        elif name in GOFER_VAL_FIRES:
            split = "val"
        else:
            split = "test"
        epoch = int(datetime.strptime(r["tUTC"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC).timestamp())
        events[f"{year}_{name}"][epoch] = {"record": idx, "split": split, "name": name}

    projection = Transformer.from_crs(4326, 3310, always_xy=True).transform
    to_lonlat = Transformer.from_crs(3310, 4326, always_xy=True).transform
    rows, event_report = [], []
    sealed_set = {_norm_fire_name(f) for f in GOFER_SEALED_TEST_FIRES}

    for event, clocks in sorted(events.items()):
        first_meta = next(iter(clocks.values()))
        split = str(first_meta["split"])
        if split == "test" or _norm_fire_name(str(first_meta["name"])) in sealed_set:
            event_report.append(
                {"event": event, "split": "test", "geometry_read": False, "records": len(clocks)}
            )
            continue

        cache: dict[int, Any] = {}

        def _geom(ep: int, _cache: dict[int, Any] = cache, _clocks: dict[int, Any] = clocks) -> Any:
            if ep not in _cache:
                raw = reader.shape(_clocks[ep]["record"]).__geo_interface__
                geo = project(projection, shape(raw))
                if not geo.is_valid:
                    geo = geo.buffer(0)
                _cache[ep] = geo
            return _cache[ep]

        accepted = 0
        first_ep = min(clocks)
        for ep in sorted(clocks):
            if ((ep - first_ep) // 3600) % stride_hours:
                continue
            stamps = [ep + h * 3600 for h in (-2, -1, 0, 1, 2, 3)]
            if not all(t in clocks for t in stamps):
                continue
            current = _geom(ep)
            size, affine = causal_grid(current.bounds, resolution=resolution_m, margin=margin_m)
            masks = np.stack(
                [rasterize([(_geom(t), 1)], out_shape=size, transform=affine, dtype="uint8") for t in stamps]
            )
            if not all(bool(masks[k].any()) for k in range(3)):
                continue
            grid_box = box(
                affine.c,
                affine.f - size[0] * resolution_m,
                affine.c + size[1] * resolution_m,
                affine.f,
            )
            outside = [float(_geom(t).difference(grid_box).area) for t in stamps[3:]]
            lon = float(to_lonlat(current.centroid.x, current.centroid.y)[0])
            solar_hour = (datetime.fromtimestamp(ep, UTC).hour + lon / 15.0) % 24.0
            identifier = f"{event.replace(' ', '_')}_{ep}"
            dest = out_dir / "cases" / split / f"{identifier}.npz"
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest, history=masks[:3], targets=masks[3:], solar_hour=solar_hour)
            rows.append(
                {
                    "id": identifier,
                    "event": event,
                    "split": split,
                    "path": str(dest.relative_to(out_dir)).replace("\\", "/"),
                    "input_times_utc": stamps[:3],
                    "target_times_utc": stamps[3:],
                    "shape": list(size),
                    "target_area_outside_grid_m2": outside,
                }
            )
            accepted += 1
        event_report.append(
            {"event": event, "split": split, "geometry_read": True, "records": len(clocks), "cases": accepted}
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "wfd_gofer_hourly_trainval_v1",
        "source_shp_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "test_geometry_read": False,
        "sealed_test_fires": list(GOFER_SEALED_TEST_FIRES),
        "events": event_report,
        "cases": rows,
    }
    manifest_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_out


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def check_disk_budget(target_dir: Path, required_gb: float, *, safety_margin_gb: float = 5.0) -> None:
    """Abort before download if destination filesystem lacks required space + safety margin."""
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    free_gb = usage.free / (1024**3)
    if free_gb < required_gb + safety_margin_gb:
        raise RuntimeError(
            f"Insufficient free disk at {target_dir}: free={free_gb:.2f} GB, "
            f"need={required_gb:.2f} + margin={safety_margin_gb:.2f} GB"
        )


def validate_dataset_selection(
    dataset_entry: dict[str, Any],
    *,
    allow_non_commercial: bool,
    allow_full_wsts_v2_zip: bool = False,
) -> None:
    """Enforce commercial MIT/CC-BY hygiene and disk safety guards."""
    ds_id = str(dataset_entry.get("id", "unknown"))
    commercial = bool(dataset_entry.get("commercial_allowed", False))
    if not commercial and not allow_non_commercial:
        raise PermissionError(
            f"Dataset {ds_id!r} has non-commercial license ({dataset_entry.get('license')}). "
            "Pass --allow-non-commercial to stage strictly into research_nc_only/."
        )
    if ds_id == "wsts_v2_external" and allow_full_wsts_v2_zip:
        full_gb = float(dataset_entry.get("full_archive_size_gb", 0.0))
        raise RuntimeError(
            f"Refusing full download of {full_gb:.2f} GB WSTS_v2.zip onto runtime disk; "
            "use selective HTTP-range year extraction instead."
        )


def _parse_zip64_comp_size(cd: bytes, pos: int, comp_sz: int, uncomp_sz: int, n_len: int, e_len: int) -> int:
    """Resolve 64-bit compressed entry size from Zip64 extra field 0x0001 when 32-bit field saturates."""
    import struct

    if comp_sz != 0xFFFFFFFF:
        return int(comp_sz)
    extra = cd[pos + 46 + n_len : pos + 46 + n_len + e_len]
    ep = 0
    while ep + 4 <= len(extra):
        hdr_id, data_sz = struct.unpack("<HH", extra[ep : ep + 4])
        ep += 4
        if hdr_id == 0x0001:
            idx = 0
            if uncomp_sz == 0xFFFFFFFF and idx + 8 <= data_sz:
                idx += 8
            if idx + 8 <= data_sz:
                return int(struct.unpack("<Q", extra[ep + idx : ep + idx + 8])[0])
            break
        ep += data_sz
    return int(comp_sz)


def list_wsts_v2_remote_year_entries(
    years: Sequence[int],
    *,
    url: str = "https://huggingface.co/datasets/saadlahrichi/WSTS_v2/resolve/main/WSTS_v2.zip",
    hf_token: str | None = None,
) -> list[tuple[str, int]]:
    """Read Zip64 Central Directory via HTTP Range and list .tif entries only for safe external years."""
    import struct

    allowed = {int(y) for y in years}
    forbidden = {2018, 2019, 2020, 2021}
    if allowed & forbidden:
        raise RuntimeError(
            f"WSTS_v2 external pretrain extractor refuses overlapping WSTS years {sorted(allowed & forbidden)}"
        )

    headers = {"User-Agent": "WFD-Stager/1.0"}
    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"

    req_head = urllib.request.Request(url, method="HEAD", headers=headers)
    with urllib.request.urlopen(req_head, timeout=20) as resp:
        final_url = resp.geturl()
        raw_len = resp.headers.get("Content-Length")

    if raw_len is not None and int(raw_len) > 0:
        total_size = int(raw_len)
    else:
        probe_headers = dict(headers)
        probe_headers["Range"] = "bytes=0-0"
        req_probe = urllib.request.Request(final_url, headers=probe_headers)
        with urllib.request.urlopen(req_probe, timeout=20) as resp:
            c_range = resp.headers.get("Content-Range", "")
            if "/" not in c_range:
                raise RuntimeError(f"Could not determine remote archive size for {final_url}")
            total_size = int(c_range.rsplit("/", 1)[-1])

    tail_start = max(0, total_size - 65536)
    tail_headers = dict(headers)
    tail_headers["Range"] = f"bytes={tail_start}-{total_size - 1}"
    req_tail = urllib.request.Request(final_url, headers=tail_headers)
    with urllib.request.urlopen(req_tail, timeout=20) as resp:
        tail = resp.read()
    loc64 = tail.rfind(b"PK\x06\x07")
    if loc64 < 0:
        raise RuntimeError("Missing Zip64 EOCD locator in remote WSTS_v2.zip")
    _, off64, _ = struct.unpack("<IQI", tail[loc64 + 4 : loc64 + 20])
    off64_rel = off64 - tail_start
    if off64_rel < 0:
        eocd_headers = dict(headers)
        eocd_headers["Range"] = f"bytes={off64}-{off64 + 55}"
        with urllib.request.urlopen(urllib.request.Request(final_url, headers=eocd_headers), timeout=20) as resp:
            eocd_bytes = resp.read()
        cd_size, cd_offset = struct.unpack("<QQ", eocd_bytes[40:56])
    else:
        cd_size, cd_offset = struct.unpack("<QQ", tail[off64_rel + 40 : off64_rel + 56])

    cd_headers = dict(headers)
    cd_headers["Range"] = f"bytes={cd_offset}-{cd_offset + cd_size - 1}"
    req_cd = urllib.request.Request(final_url, headers=cd_headers)
    with urllib.request.urlopen(req_cd, timeout=60) as resp:
        cd = resp.read()
    entries: list[tuple[str, int]] = []
    pos = 0
    while pos + 46 <= len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        comp_sz, uncomp_sz, n_len, e_len, c_len = struct.unpack("<IIHHH", cd[pos + 20 : pos + 34])
        fname = cd[pos + 46 : pos + 46 + n_len].decode("utf-8", "replace")
        if fname.endswith(".tif"):
            year_segs = [int(seg) for seg in fname.split("/") if len(seg) == 4 and seg.isdigit()]
            if any(y in allowed for y in year_segs):
                real_comp = _parse_zip64_comp_size(cd, pos, comp_sz, uncomp_sz, n_len, e_len)
                entries.append((fname, real_comp))
        pos += 46 + n_len + e_len + c_len
    return entries


def build_pyrostack_leakage_firewall(
    manifest_csv: Path,
    *,
    active_wsts_fold_id: int = 0,
    allow_non_commercial: bool = False,
) -> dict[str, Any]:
    """Filter PyroStack manifest rows, blocking GOFER 2021 VAL+TEST fires & WSTS Fold VAL/TEST years."""
    fold = official_fold_row(active_wsts_fold_id)
    blocked_wsts_years = {int(fold["val_year"]), int(fold["test_year"])}
    gofer_sealed_test_norm = {_norm_fire_name(f) for f in GOFER_SEALED_TEST_FIRES}
    gofer_val_norm = {_norm_fire_name(f) for f in GOFER_VAL_FIRES}
    gofer_2021_all_norm = gofer_sealed_test_norm | gofer_val_norm

    allowed_ids: list[str] = []
    excluded: list[dict[str, str]] = []

    with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            event_id = str(row.get("Event_ID", "")).strip()
            inc_name = str(row.get("Incid_Name", "")).strip()
            inc_norm = _norm_fire_name(inc_name)
            year = int(row.get("Year", 0))
            reason: str | None = None
            if year == 2021 and any(tok in inc_norm for tok in gofer_sealed_test_norm):
                reason = "gofer_2021_sealed_test_fire"
            elif year == 2021 and any(tok in inc_norm for tok in gofer_val_norm):
                reason = "gofer_2021_val_fire"
            elif year in blocked_wsts_years:
                reason = f"wsts_fold{active_wsts_fold_id}_val_or_test_year_{year}"
            elif year == 2021 and _norm_fire_name(event_id) in gofer_2021_all_norm:
                reason = "gofer_2021_fire"
            if reason is not None:
                excluded.append({"event_id": event_id, "incid_name": inc_name, "year": str(year), "reason": reason})
            else:
                allowed_ids.append(event_id)

    return {
        "schema": "wfd_dataset_leakage_firewall_v1",
        "license_mode": "MIT_CCBY_AND_RESEARCH_NC" if allow_non_commercial else "MIT_CCBY_CLEAN_ONLY",
        "active_wsts_fold_id": active_wsts_fold_id,
        "blocked_wsts_years": sorted(blocked_wsts_years),
        "blocked_gofer_2021_fires": list(GOFER_SEALED_TEST_FIRES),
        "blocked_gofer_2021_val_fires": list(GOFER_VAL_FIRES),
        "blocked_pt_years": [PT_SEALED_TEST_YEAR],
        "allowed_pyrostack_count": len(allowed_ids),
        "excluded_pyrostack_count": len(excluded),
        "allowed_pyrostack_event_ids": allowed_ids,
        "excluded_samples": excluded,
    }


def _md5_file(path: Path) -> str:
    h = hashlib.md5()  # nosec - matches Zenodo API md5 checksum format
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_stream(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "WildfireFrontDynamics-Stager/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
    os.replace(tmp, dest)


def fetch_zenodo_files(
    record_id: int,
    dest_dir: Path,
    *,
    only_filenames: Sequence[str] | None = None,
    exclude_substrings: Sequence[str] = (),
    verify_md5: bool = True,
) -> list[Path]:
    """Fetch verified files from a Zenodo record API with MD5 checking and skip-if-valid."""
    api_url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "WildfireFrontDynamics-Stager/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        record = json.loads(resp.read().decode("utf-8"))

    wanted = set(only_filenames) if only_filenames is not None else None
    files = record.get("files", [])
    selected = []
    total_gb = 0.0
    for f in files:
        key = str(f["key"])
        if wanted is not None and key not in wanted:
            continue
        if any(sub in key for sub in exclude_substrings):
            continue
        selected.append(f)
        target = dest_dir / key
        if not target.is_file():
            total_gb += float(f.get("size", 0)) / (1024**3)

    if only_filenames is not None and not selected:
        available = [str(f.get("key")) for f in files]
        raise FileNotFoundError(
            f"None of requested filenames {list(only_filenames)} exist in Zenodo record {record_id}. "
            f"Available: {available[:15]}"
        )
    if total_gb > 0:
        check_disk_budget(dest_dir, total_gb)

    saved: list[Path] = []
    for f in selected:
        key = str(f["key"])
        target = dest_dir / key
        expected_md5 = str(f.get("checksum", "")).removeprefix("md5:")
        if target.is_file() and expected_md5 and verify_md5 and _md5_file(target) == expected_md5:
            saved.append(target)
            continue
        file_gb = float(f.get("size", 0)) / (1024**3)
        if file_gb > 0:
            check_disk_budget(dest_dir, file_gb)
        dl_url = f["links"]["self"]
        print(f"Downloading {key} ({float(f.get('size', 0)) / 1024**2:.1f} MB) -> {target}", flush=True)
        _download_stream(dl_url, target)
        if expected_md5 and verify_md5:
            observed = _md5_file(target)
            if observed != expected_md5:
                raise RuntimeError(f"Checksum mismatch for {key}: expected={expected_md5} got={observed}")
        saved.append(target)
    return saved


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage WildfireFrontDynamics Colab datasets safely")
    parser.add_argument("--staging-dir", type=Path, default=ROOT / "outputs" / "staged_datasets")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=("gofer_hourly", "pt_firesprd_v2", "zafm_europe_10m", "portugal_weekly_lfmc"),
    )
    parser.add_argument(
        "--pyrostack-years",
        nargs="*",
        type=int,
        default=(2022, 2023, 2024),
        help="Safe non-Fold0-ValTest years to download first (2021 omitted by default for Fold0)",
    )
    parser.add_argument("--wsts-fold-id", type=int, default=0)
    parser.add_argument("--allow-non-commercial", action="store_true")
    parser.add_argument("--prepare-gofer", action="store_true")
    parser.add_argument("--gofer-out-dir", type=Path, default=ROOT / "outputs" / "hourly_v1")
    parser.add_argument("--dry-run-plan-only", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    reg = load_registry()
    by_id = {d["id"]: d for d in reg["datasets"]}
    planned_actions: list[dict[str, Any]] = []

    for ds_id in args.datasets:
        if ds_id not in by_id:
            raise KeyError(f"Unknown dataset id {ds_id!r} in {REGISTRY_PATH}")
        entry = by_id[ds_id]
        validate_dataset_selection(entry, allow_non_commercial=args.allow_non_commercial)
        target = (
            args.staging_dir / str(entry["isolated_dir"])
            if not entry.get("commercial_allowed", False)
            else args.staging_dir / ds_id
        )
        planned_actions.append({"id": ds_id, "target": str(target), "source_type": entry["source_type"]})
        if args.dry_run_plan_only:
            continue

        stype = entry["source_type"]
        if stype == "zenodo_record":
            if ds_id == "pyrostack":
                allowed_zips = [f"fires_{y}.zip" for y in args.pyrostack_years] + [
                    "manifest.csv",
                    "Dataset_README.md",
                ]
                fetch_zenodo_files(int(entry["zenodo_record_id"]), target, only_filenames=allowed_zips)
                manifest_csv = target / "manifest.csv"
                if manifest_csv.is_file():
                    fw = build_pyrostack_leakage_firewall(
                        manifest_csv,
                        active_wsts_fold_id=args.wsts_fold_id,
                        allow_non_commercial=args.allow_non_commercial,
                    )
                    (args.staging_dir / "dataset_leakage_firewall_v1.json").write_text(
                        json.dumps(fw, indent=2) + "\n", encoding="utf-8"
                    )
            else:
                only = entry.get("priority_files")
                fetch_zenodo_files(int(entry["zenodo_record_id"]), target, only_filenames=only)
                if ds_id == "gofer_hourly" and args.prepare_gofer:
                    gz = target / "GOFER.zip"
                    if gz.is_file():
                        prepare_gofer_trainval_from_zip(gz, args.gofer_out_dir)
        elif stype == "huggingface_remotezip_selective":
            print(
                f"[SAFE POLICY] {ds_id}: skipping full 156.21 GB archive; "
                "use selective remotezip in notebook 03 for years [2016, 2017, 2022, 2023]."
            )
        elif stype == "kaggle_private":
            print(
                f"[SAFE POLICY] {ds_id}: Kaggle private dataset handled via registry "
                f"kaggle_slugs_priority={entry.get('kaggle_slugs_priority')} in Colab."
            )
        else:
            raise NotImplementedError(
                f"Downloader for source_type={stype!r} ({ds_id}) is not implemented in stage_pyrostack_and_eu_datasets.py"
            )

    summary = {"planned_actions": planned_actions, "allow_non_commercial": args.allow_non_commercial}
    args.staging_dir.mkdir(parents=True, exist_ok=True)
    (args.staging_dir / "STAGING_PLAN.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
