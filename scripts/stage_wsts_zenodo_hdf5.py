"""Stage official CC-BY-4.0 Zenodo WildfireSpreadTS (2018-2021) into LZF HDF5 and FP16 mmap.

Supports two zero-credential Zenodo download modes (10.5281/zenodo.8006177):
- `full-zip`: fast multi-stream aria2c/curl download (48.36 GB) for high-disk hosts (Colab L4/A100).
- `remotezip`: streaming HTTP-Range fire-by-fire extraction using Python stdlib Zip64/HTTP Range,
  ideal for space-constrained runtimes (Kaggle 1-year `2021` or Colab Fold-0 `2018..2020`).

Also supports zero-copy directory symlinking of pre-existing HDF5 years (e.g. Kaggle input mount)
and strict `assert_no_2021` guards for sealed Fold-0 development experiments.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ZENODO_WSTS_URL = "https://zenodo.org/records/8006177/files/WildfireSpreadTS.zip?download=1"
EXPECTED_ZIP_BYTES = 48_359_369_821
EXPECTED_FIRE_COUNTS: dict[int, int] = {
    2018: 176,
    2019: 74,
    2020: 201,
    2021: 156,
}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


def _retry_sleep_seconds(attempt: int, exc: Exception) -> float:
    """Compute retry delay respecting HTTP Retry-After when available."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) or getattr(exc, "headers", None)
    if headers is not None:
        raw = headers.get("Retry-After")
        if raw is not None:
            try:
                return max(2.0, min(120.0, float(str(raw).strip())))
            except ValueError:
                pass
    return min(60.0, 2.0 * (1.6 ** max(0, int(attempt) - 1)))


class HTTPRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader with Keep-Alive (`requests`) + Zip64 compatibility."""

    def __init__(
        self,
        url: str,
        *,
        chunk_size: int = 16 * 1024 * 1024,
        timeout: float = 60.0,
        max_retries: int = 12,
    ) -> None:
        self.url = url
        self.chunk_size = max(65536, int(chunk_size))
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self._pos = 0
        self._cache_start = 0
        self._cache_data = b""
        self._session: Any = None
        self._reset_session()

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if self._session is not None:
                    resp = self._session.get(url, headers={"Range": "bytes=0-0"}, timeout=self.timeout)
                    resp.raise_for_status()
                    self.final_url = str(resp.url)
                    content_range = str(resp.headers.get("Content-Range", ""))
                    status_code = int(resp.status_code)
                    resp.close()
                else:
                    req = urllib.request.Request(
                        url, headers={"Range": "bytes=0-0", "User-Agent": "WFD-WSTS-Stager/1.0"}
                    )
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        self.final_url = resp.geturl()
                        content_range = str(resp.headers.get("Content-Range", ""))
                        status_code = int(resp.status)
                break
            except Exception as exc:
                last_exc = exc
                self._reset_session()
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"Failed HTTP Range probe for {url!r} after {self.max_retries} attempts"
                    ) from last_exc
                delay = _retry_sleep_seconds(attempt, exc)
                if attempt >= 3:
                    _log(f"HTTPRange probe retry {attempt}/{self.max_retries} ({delay:.1f}s): {exc}")
                time.sleep(delay)

        if "/" not in content_range:
            self.close()
            raise RuntimeError(
                f"Server did not honor HTTP Range request for {url!r} (status={status_code})"
            )
        self.size = int(content_range.rsplit("/", 1)[-1])

    def _reset_session(self) -> None:
        if self._session is not None:
            with contextlib.suppress(Exception):
                self._session.close()
            self._session = None
        try:
            import requests

            self._session = requests.Session()
            self._session.headers.update({"User-Agent": "WFD-WSTS-Stager/1.0"})
        except Exception:
            self._session = None

    def close(self) -> None:
        if self._session is not None:
            with contextlib.suppress(Exception):
                self._session.close()
            self._session = None
        super().close()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = int(offset)
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + int(offset)
        elif whence == io.SEEK_END:
            new_pos = self.size + int(offset)
        else:
            raise ValueError(f"Unsupported whence={whence!r}")
        if new_pos < 0:
            raise ValueError(f"Negative seek position {new_pos}")
        self._pos = min(new_pos, self.size)
        return self._pos

    def _fetch_range(self, start: int, end: int) -> bytes:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if self._session is not None:
                    resp = self._session.get(
                        self.final_url,
                        headers={"Range": f"bytes={start}-{end}"},
                        timeout=self.timeout,
                    )
                    resp.raise_for_status()
                    data = bytes(resp.content)
                    resp.close()
                else:
                    req = urllib.request.Request(
                        self.final_url,
                        headers={
                            "Range": f"bytes={start}-{end}",
                            "User-Agent": "WFD-WSTS-Stager/1.0",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        data = resp.read()
                if not data:
                    raise RuntimeError(f"Empty byte range {start}-{end}")
                return data
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    self._reset_session()
                    delay = _retry_sleep_seconds(attempt, exc)
                    if attempt >= 3:
                        _log(
                            f"HTTPRange {start}-{end} retry {attempt}/{self.max_retries} ({delay:.1f}s): {exc}"
                        )
                    time.sleep(delay)
        raise RuntimeError(f"Failed HTTP Range {start}-{end} after {self.max_retries} attempts") from last_exc

    def readinto(self, b: Any) -> int:
        if self._pos >= self.size:
            return 0
        mv = memoryview(b).cast("B")
        want = min(len(mv), self.size - self._pos)
        if want == 0:
            return 0
        if not (self._cache_start <= self._pos < self._cache_start + len(self._cache_data)):
            if self.size - self._pos <= self.chunk_size:
                fetch_start = max(0, self.size - self.chunk_size)
                fetch_end = self.size - 1
            else:
                fetch_start = self._pos
                fetch_end = min(self.size - 1, fetch_start + max(want, self.chunk_size) - 1)
            self._cache_data = self._fetch_range(fetch_start, fetch_end)
            self._cache_start = fetch_start
        offset = self._pos - self._cache_start
        avail = min(want, len(self._cache_data) - offset)
        mv[:avail] = self._cache_data[offset : offset + avail]
        self._pos += avail
        return avail


def _resolve_existing_year_dir(root: Path, year: int) -> Path | None:
    y_str = str(int(year))
    for cand in (root / y_str, root / "hdf5" / y_str, root / "hdf5_v1" / y_str):
        if cand.is_dir() and (any(cand.glob("*.hdf5")) or any(cand.glob("*.h5"))):
            return cand
    if root.is_dir():
        for sub in sorted(root.rglob(y_str)):
            if sub.is_dir() and (any(sub.glob("*.hdf5")) or any(sub.glob("*.h5"))):
                return sub
    return None


def assert_no_2021(hdf5_root: Path, years: Sequence[int] = ()) -> None:
    """Abort if 2021 is requested or any *2021* file/directory exists under `hdf5_root`."""
    if 2021 in {int(y) for y in years}:
        raise RuntimeError("SEALED FOLD-0 VIOLATION: year 2021 cannot be requested when --verify-no-2021 is set")
    if hdf5_root.exists():
        hits = sorted(p for p in hdf5_root.rglob("*2021*"))
        if hits:
            raise RuntimeError(
                f"SEALED FOLD-0 VIOLATION: 2021 data present under {hdf5_root}: {hits[:3]}"
            )


def symlink_existing_years(
    existing_dir: Path,
    hdf5_root: Path,
    years: Sequence[int],
    *,
    strict_counts: bool = False,
) -> dict[int, int]:
    """Expose pre-staged HDF5 year folders inside `hdf5_root/<year>` via symlink (with hardlink/copy fallback)."""
    hdf5_root.mkdir(parents=True, exist_ok=True)
    linked: dict[int, int] = {}
    for year in years:
        y = int(year)
        src = _resolve_existing_year_dir(existing_dir, y)
        if src is None:
            continue
        dst = hdf5_root / str(y)
        src_files = sorted(list(src.glob("*.hdf5")) + list(src.glob("*.h5")))
        if dst.is_symlink():
            pass
        elif not dst.exists():
            try:
                os.symlink(src.resolve(), dst, target_is_directory=True)
            except OSError:
                dst.mkdir(parents=True, exist_ok=True)
                for fp in src_files:
                    target_fp = dst / fp.name
                    if not target_fp.exists():
                        shutil.copy2(fp, target_fp)
        else:
            for fp in src_files:
                target_fp = dst / fp.name
                if not target_fp.exists():
                    try:
                        os.symlink(fp.resolve(), target_fp)
                    except OSError:
                        shutil.copy2(fp, target_fp)

        count = len(list(dst.glob("*.hdf5"))) + len(list(dst.glob("*.h5")))
        if strict_counts and y in EXPECTED_FIRE_COUNTS and count != EXPECTED_FIRE_COUNTS[y]:
            raise RuntimeError(
                f"Year {y} count mismatch from {src}: got {count}, expected {EXPECTED_FIRE_COUNTS[y]}"
            )
        linked[y] = count
        _log(f"Linked existing year {y}: {count} HDF5 files ({src} -> {dst})")
    return linked


def _group_year_tifs_by_fire(names: Sequence[str], year: int) -> dict[str, list[str]]:
    y_str = str(int(year))
    groups: dict[str, list[str]] = {}
    for name in names:
        p = PurePosixPath(name)
        if "__MACOSX" in p.parts or p.name.startswith("._") or not p.name.lower().endswith(".tif"):
            continue
        if len(p.parts) >= 3 and y_str in p.parts[:-2]:
            groups.setdefault(p.parts[-2], []).append(name)
    return {fire: sorted(files) for fire, files in sorted(groups.items())}


def convert_fire_tifs_to_hdf5(fire_dir: Path, out_h5: Path, year: int) -> Path:
    """Convert one fire directory of sorted daily GeoTIFFs into exact Gerard et al. LZF HDF5."""
    import rasterio

    tif_paths = sorted(fire_dir.glob("*.tif"))
    if not tif_paths:
        tif_paths = sorted(fire_dir.rglob("*.tif"))
    if not tif_paths:
        raise FileNotFoundError(f"No .tif frames found inside {fire_dir}")

    imgs: list[np.ndarray] = []
    lnglat: tuple[float, float] | None = None
    for tif_p in tif_paths:
        with rasterio.open(tif_p, "r") as ds:
            imgs.append(ds.read())
            if lnglat is None:
                lnglat = ds.lnglat()

    x = np.stack(imgs, axis=0).astype(np.float32, copy=False)
    img_dates = [p.name.split("_")[0].replace(".tif", "") for p in tif_paths]
    x[:, -1, ...] = np.nan_to_num(x[:, -1, ...], nan=0.0)
    x[:, -1, ...] = np.floor_divide(x[:, -1, ...], 100.0)

    out_h5.parent.mkdir(parents=True, exist_ok=True)
    tmp_h5 = out_h5.with_suffix(".hdf5.tmp")
    with h5py.File(tmp_h5, "w") as hf:
        dset = hf.create_dataset("data", x.shape, data=x, compression="lzf")
        dset.attrs["year"] = str(int(year))
        dset.attrs["fire_name"] = fire_dir.name
        dset.attrs["img_dates"] = img_dates
        if lnglat is not None:
            dset.attrs["lnglat"] = lnglat
    tmp_h5.replace(out_h5)
    return out_h5


def download_full_zenodo_zip(zip_path: Path, *, url: str = ZENODO_WSTS_URL) -> Path:
    """Download complete official WildfireSpreadTS.zip via aria2c (with curl fallback) and verify byte size."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    aria_ctl = Path(f"{zip_path}.aria2")
    if zip_path.is_file() and zip_path.stat().st_size == EXPECTED_ZIP_BYTES and not aria_ctl.exists():
        _log(f"Zenodo ZIP already verified: {zip_path} ({EXPECTED_ZIP_BYTES} bytes)")
        return zip_path

    if shutil.which("aria2c") is not None:
        cmd_aria = [
            "aria2c",
            "-x",
            "8",
            "-s",
            "8",
            "-k",
            "32M",
            "-c",
            "--max-tries=10",
            "--retry-wait=5",
            "--connect-timeout=30",
            "--timeout=60",
            "--file-allocation=none",
            "--summary-interval=20",
            "--show-console-readout=false",
            "--console-log-level=notice",
            "-d",
            str(zip_path.parent),
            "-o",
            zip_path.name,
            url,
        ]
        _log("Downloading WildfireSpreadTS.zip (48.36 GB) via 8-stream aria2c...")
        rc = subprocess.run(cmd_aria, check=False).returncode
        _log(f"aria2c exited rc={rc}")

    ok = zip_path.is_file() and zip_path.stat().st_size == EXPECTED_ZIP_BYTES and not aria_ctl.exists()
    if not ok:
        aria_ctl.unlink(missing_ok=True)
        _log("Downloading WildfireSpreadTS.zip via resumable curl -C - ...")
        cmd_curl = [
            "curl",
            "-fsSL",
            "--retry",
            "5",
            "--retry-delay",
            "5",
            "-C",
            "-",
            "-o",
            str(zip_path),
            url,
        ]
        subprocess.check_call(cmd_curl)

    actual = zip_path.stat().st_size if zip_path.exists() else -1
    if actual != EXPECTED_ZIP_BYTES:
        raise RuntimeError(f"Zenodo ZIP size mismatch: got {actual}, expected {EXPECTED_ZIP_BYTES}")
    _log(f"Verified Zenodo ZIP exact size: {actual} bytes")
    return zip_path


def _convert_year_from_zip_handle(
    zf: zipfile.ZipFile,
    names: Sequence[str],
    *,
    year: int,
    hdf5_root: Path,
    raw_root: Path,
) -> int:
    y_hdf5 = hdf5_root / str(int(year))
    y_hdf5.mkdir(parents=True, exist_ok=True)
    expected = EXPECTED_FIRE_COUNTS.get(int(year))
    existing = sorted(y_hdf5.glob("*.hdf5"))
    if expected is not None and len(existing) == expected:
        _log(f"Year {year}: already {len(existing)} HDF5 files in {y_hdf5}, skipping.")
        return len(existing)

    groups = _group_year_tifs_by_fire(names, year)
    if not groups:
        raise RuntimeError(f"No .tif entries found for year {year} inside Zenodo ZIP")

    y_raw = raw_root / str(int(year))
    y_raw.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    total = len(groups)
    for idx, (fire_name, members) in enumerate(groups.items(), start=1):
        out_h5 = y_hdf5 / f"{fire_name}.hdf5"
        if out_h5.is_file() and out_h5.stat().st_size > 0:
            continue
        fire_dirs: set[Path] = set()
        for member in members:
            extracted = Path(zf.extract(member, path=y_raw))
            fire_dirs.add(extracted.parent)
        assert len(fire_dirs) == 1, f"Unexpected multiple dirs for {fire_name}: {fire_dirs}"
        fire_dir = next(iter(fire_dirs))
        convert_fire_tifs_to_hdf5(fire_dir, out_h5, year)
        shutil.rmtree(fire_dir, ignore_errors=True)
        if idx % 25 == 0 or idx == total:
            _log(f"Year {year}: {idx}/{total} fires converted ({time.time() - t0:.1f}s)")

    shutil.rmtree(y_raw, ignore_errors=True)
    n_final = len(list(y_hdf5.glob("*.hdf5")))
    if expected is not None and n_final != expected:
        raise RuntimeError(f"Year {year} conversion count mismatch: got {n_final}, expected {expected}")
    return n_final


def stage_years_remotezip(
    *,
    years: Sequence[int],
    hdf5_root: Path,
    raw_root: Path,
    url: str = ZENODO_WSTS_URL,
    max_retries: int = 10,
) -> dict[int, int]:
    """Stream ONLY requested missing years from Zenodo over HTTP Range, fire by fire."""
    pending = [
        int(y)
        for y in years
        if len(list((hdf5_root / str(int(y))).glob("*.hdf5"))) != EXPECTED_FIRE_COUNTS.get(int(y), -1)
    ]
    counts: dict[int, int] = {}
    for y in years:
        yi = int(y)
        n_have = len(list((hdf5_root / str(yi)).glob("*.hdf5")))
        if yi not in pending:
            counts[yi] = n_have

    if not pending:
        return counts

    def _open_zip() -> tuple[io.BufferedReader, zipfile.ZipFile]:
        rf = HTTPRangeFile(url, chunk_size=16 * 1024 * 1024, timeout=60.0, max_retries=12)
        br = io.BufferedReader(rf, buffer_size=4 * 1024 * 1024)
        return br, zipfile.ZipFile(br, "r")

    br, zf = _open_zip()
    try:
        names = [info.filename for info in zf.infolist() if not info.is_dir()]
        for year in pending:
            y_hdf5 = hdf5_root / str(year)
            y_hdf5.mkdir(parents=True, exist_ok=True)
            groups = _group_year_tifs_by_fire(names, year)
            if not groups:
                raise RuntimeError(f"No .tif entries found for year {year} via remote HTTP Range")
            ordered_groups = sorted(
                (
                    (
                        fire_name,
                        sorted(members, key=lambda m: zf.getinfo(m).header_offset),
                    )
                    for fire_name, members in groups.items()
                ),
                key=lambda item: zf.getinfo(item[1][0]).header_offset,
            )
            y_raw = raw_root / str(year)
            y_raw.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            total = len(ordered_groups)
            for idx, (fire_name, members) in enumerate(ordered_groups, start=1):
                out_h5 = y_hdf5 / f"{fire_name}.hdf5"
                if out_h5.is_file() and out_h5.stat().st_size > 0:
                    continue
                for attempt in range(1, max_retries + 1):
                    fire_dirs: set[Path] = set()
                    try:
                        for member in members:
                            extracted = Path(zf.extract(member, path=y_raw))
                            fire_dirs.add(extracted.parent)
                        break
                    except Exception as exc:
                        for fd in fire_dirs:
                            shutil.rmtree(fd, ignore_errors=True)
                        if attempt >= max_retries:
                            raise RuntimeError(
                                f"Failed remote extraction for {year}/{fire_name}"
                            ) from exc
                        _log(f"Retry {attempt}/{max_retries} for {year}/{fire_name}: {exc}")
                        zf.close()
                        br.close()
                        time.sleep(min(60.0, 5.0 * attempt))
                        br, zf = _open_zip()
                fire_dir = next(iter(fire_dirs))
                convert_fire_tifs_to_hdf5(fire_dir, out_h5, year)
                shutil.rmtree(fire_dir, ignore_errors=True)
                if idx % 20 == 0 or idx == total:
                    _log(f"[RemoteZip] Year {year}: {idx}/{total} fires ({time.time() - t0:.1f}s)")
            shutil.rmtree(y_raw, ignore_errors=True)
            n_final = len(list(y_hdf5.glob("*.hdf5")))
            expected = EXPECTED_FIRE_COUNTS.get(year)
            if expected is not None and n_final != expected:
                raise RuntimeError(
                    f"Year {year} count mismatch after remotezip: {n_final} != {expected}"
                )
            counts[year] = n_final
    finally:
        zf.close()
        br.close()
    return counts


def stage_years_full_zip(
    *,
    years: Sequence[int],
    hdf5_root: Path,
    zip_path: Path,
    raw_root: Path,
    delete_zip: bool = False,
    url: str = ZENODO_WSTS_URL,
) -> dict[int, int]:
    """Download complete WildfireSpreadTS.zip if missing years exist, then convert requested years."""
    pending = [
        int(y)
        for y in years
        if len(list((hdf5_root / str(int(y))).glob("*.hdf5"))) != EXPECTED_FIRE_COUNTS.get(int(y), -1)
    ]
    counts: dict[int, int] = {
        int(y): len(list((hdf5_root / str(int(y))).glob("*.hdf5")))
        for y in years
        if int(y) not in pending
    }
    if not pending:
        return counts

    download_full_zenodo_zip(zip_path, url=url)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [info.filename for info in zf.infolist() if not info.is_dir()]
        for year in pending:
            counts[year] = _convert_year_from_zip_handle(
                zf, names, year=year, hdf5_root=hdf5_root, raw_root=raw_root
            )
    if delete_zip:
        zip_path.unlink(missing_ok=True)
        Path(f"{zip_path}.aria2").unlink(missing_ok=True)
        _log(f"Deleted temporary {zip_path} after verifying HDF5 counts.")
    return counts


def verify_hdf5_samples(hdf5_root: Path, years: Sequence[int]) -> None:
    for y in years:
        y_dir = _resolve_existing_year_dir(hdf5_root, int(y))
        if y_dir is None:
            raise FileNotFoundError(f"Missing HDF5 directory for year {y} under {hdf5_root}")
        files = sorted(list(y_dir.glob("*.hdf5")) + list(y_dir.glob("*.h5")))
        expected = EXPECTED_FIRE_COUNTS.get(int(y))
        if expected is not None and len(files) != expected:
            raise RuntimeError(f"Year {y} count mismatch under {y_dir}: {len(files)} != {expected}")
        with h5py.File(files[0], "r") as hf:
            shape = tuple(hf["data"].shape)
        if len(shape) != 4 or shape[1] != 23:
            raise RuntimeError(f"Unexpected HDF5 tensor shape {shape} in {files[0]} (expected T, 23, H, W)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage official Zenodo WildfireSpreadTS into LZF HDF5 + FP16 mmap")
    parser.add_argument("--hdf5-root", type=Path, required=True)
    parser.add_argument("--years", nargs="+", type=int, default=[2018, 2019, 2020, 2021])
    parser.add_argument("--mode", choices=("full-zip", "remotezip"), default="full-zip")
    parser.add_argument("--zip-path", type=Path, default=Path("/tmp/WildfireSpreadTS.zip"))
    parser.add_argument("--raw-root", type=Path, default=Path("/tmp/wsts_raw_extract"))
    parser.add_argument("--symlink-existing-dir", type=Path, default=None)
    parser.add_argument("--delete-zip", action="store_true")
    parser.add_argument("--verify-no-2021", action="store_true")
    parser.add_argument("--mmap-dir", type=Path, default=None)
    parser.add_argument("--mmap-years", nargs="*", type=int, default=())
    parser.add_argument("--mmap-workers", type=int, default=4)
    args = parser.parse_args(list(argv) if argv is not None else None)

    years = sorted({int(y) for y in args.years})
    if args.verify_no_2021:
        assert_no_2021(args.hdf5_root, years)

    if args.symlink_existing_dir is not None and args.symlink_existing_dir.exists():
        symlink_existing_years(args.symlink_existing_dir, args.hdf5_root, years)

    if args.mode == "remotezip":
        counts = stage_years_remotezip(
            years=years, hdf5_root=args.hdf5_root, raw_root=args.raw_root
        )
    else:
        counts = stage_years_full_zip(
            years=years,
            hdf5_root=args.hdf5_root,
            zip_path=args.zip_path,
            raw_root=args.raw_root,
            delete_zip=bool(args.delete_zip),
        )

    if args.verify_no_2021:
        assert_no_2021(args.hdf5_root, years)
    verify_hdf5_samples(args.hdf5_root, years)
    _log(f"Verified LZF HDF5 year counts: {counts}")

    if args.mmap_dir is not None:
        from scripts.train_track2_wsts_utae_ar import stage_fold_to_fp16_mmap

        mmap_years = sorted({int(y) for y in args.mmap_years}) if args.mmap_years else years
        if args.verify_no_2021:
            assert_no_2021(args.hdf5_root, mmap_years)
        stage_fold_to_fp16_mmap(
            args.hdf5_root, mmap_years, args.mmap_dir, max_workers=max(1, int(args.mmap_workers))
        )
        _log(f"FP16 mmap ready for years {mmap_years} at {args.mmap_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
