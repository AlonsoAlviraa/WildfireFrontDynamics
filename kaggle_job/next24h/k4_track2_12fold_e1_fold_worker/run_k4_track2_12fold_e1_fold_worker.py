"""Kaggle T4 sharded worker for Official Frozen Track 2 12-Fold E1 Campaign (configurable TARGET_FOLDS)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

# Edit TARGET_FOLDS or set env WFD_TARGET_FOLDS="10,11" (~4.5-5.5h per fold on Kaggle T4; max ~2 folds inside 12h cap)
TARGET_FOLDS = [11]

BRANCH = "feat/colab-physics-ml-breakthrough-202612"
REPO_URL = "https://github.com/AlonsoAlviraa/WildfireFrontDynamics.git"
REPO_DIR = Path("/tmp/WildfireFrontDynamics")
HDF5_ROOT = Path("/tmp/wsts_allfold")
RAW_ROOT = Path("/tmp/wsts_raw_extract")
MMAP_DIR = Path("/tmp/wsts_allfold_fp16")
WORK_DIR = Path("/kaggle/working/track2_12fold_e1")

EXPECTED_FROZEN_SHA256 = {
    "scripts/train_track2_wsts_utae_ar.py": "77bc80aa834d78dc7d419cc2e7ed7daf08531149f605fb2f3c5aa23698d6b3e5",
    "scripts/eval_track2_12fold_ensemble.py": "07811559cc4ff2c8172a7ae7c86d77481dea7f53e7af65a5cf55725b57786cb8",
    "config/wsts_frozen_12fold_recipe_v1.json": "3e488b3e43b967eaeecd028f9355c81e8a4853e68fd142b2dcb92d4a3a6505ae",
}


def _parse_target_folds() -> list[int]:
    raw = os.environ.get("WFD_TARGET_FOLDS", "").strip()
    if raw:
        return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    return list(TARGET_FOLDS)


def _ensure_repo_and_deps() -> Path:
    missing = [pkg for pkg in ("timm", "h5py", "scipy", "sklearn", "rasterio") if importlib.util.find_spec(pkg) is None]
    if missing:
        pkg_map = {"sklearn": "scikit-learn"}
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *[pkg_map.get(p, p) for p in missing]])

    if (Path.cwd() / "config" / "wsts_frozen_12fold_recipe_v1.json").is_file():
        repo = Path.cwd()
    else:
        repo = REPO_DIR
        if not repo.exists():
            subprocess.check_call(["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, str(repo)])
        else:
            subprocess.check_call(["git", "-C", str(repo), "fetch", "origin", BRANCH, "--depth", "1"])
            subprocess.check_call(["git", "-C", str(repo), "checkout", "-B", BRANCH, "FETCH_HEAD"])
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo


def _resolve_existing_fold0_input(input_root: Path) -> Path | None:
    for cand in (
        input_root / "wfd-wsts-fold0-trainval-hdf5-v1",
        input_root / "datasets" / "alonsoalvira" / "wfd-wsts-fold0-trainval-hdf5-v1",
    ):
        if (cand / "2018").is_dir():
            return cand
    for d2018 in sorted(input_root.rglob("2018")):
        if d2018.is_dir() and any(d2018.glob("*.hdf5")):
            return d2018.parent
    return None


def _stream(cmd: list[str], cwd: Path) -> None:
    proc = subprocess.Popen(
        cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def main() -> int:
    repo = _ensure_repo_and_deps()
    from wildfire_front.ml.wsts_12fold_protocol import official_fold_row
    from wildfire_front.ml.wsts_recipe_contract import recipe_errors

    for rel, exp_sha in EXPECTED_FROZEN_SHA256.items():
        obs_sha = hashlib.sha256((repo / rel).read_bytes()).hexdigest()
        if obs_sha != exp_sha:
            raise RuntimeError(f"Frozen SHA-256 mismatch for {rel}: {obs_sha} != {exp_sha}")

    folds = _parse_target_folds()
    recipe_path = repo / "config" / "wsts_frozen_12fold_recipe_v1.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    runner_sha = EXPECTED_FROZEN_SHA256["scripts/train_track2_wsts_utae_ar.py"]
    for fid in folds:
        errs = recipe_errors(recipe, fold_id=fid, runner_sha256=runner_sha)
        if errs:
            raise RuntimeError(f"Recipe contract failure for fold {fid}: {errs}")

    needed_years = sorted({
        y
        for fid in folds
        for y in [*official_fold_row(fid)["train_years"], int(official_fold_row(fid)["val_year"]), int(official_fold_row(fid)["test_year"])]
    })
    input_root = Path(os.environ.get("WFD_KAGGLE_INPUT", "/kaggle/input"))
    existing_dir = _resolve_existing_fold0_input(input_root)

    stage_cmd = [
        sys.executable, "-u", str(repo / "scripts" / "stage_wsts_zenodo_hdf5.py"),
        "--hdf5-root", str(HDF5_ROOT),
        "--raw-root", str(RAW_ROOT),
        "--years", *[str(y) for y in needed_years],
        "--mode", "remotezip",
        "--mmap-dir", str(MMAP_DIR),
        "--mmap-years", *[str(y) for y in needed_years],
        "--mmap-workers", "4",
    ]
    if existing_dir is not None:
        stage_cmd.extend(["--symlink-existing-dir", str(existing_dir)])
    _stream(stage_cmd, repo)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    common_flags = [
        "--hdf5-root", str(HDF5_ROOT), "--mmap-dir", str(MMAP_DIR), "--recipe-json", str(recipe_path),
        "--mode", "12fold_test", "--pretrained", "--feature-subset", "all",
        "--loss-mode", "bce_tsdf", "--bce-pos-weight", "10.0", "--tsdf-weight", "0.02", "--dice-weight", "0.0",
        "--rollout-steps", "1", "--rollout-weight", "0.35", "--attention-heads", "16", "--full-res-env-channels", "24",
        "--bottleneck-dropout", "0.05", "--input-noise-std", "0.0", "--batch-size", "16", "--lr", "3e-4",
        "--encoder-lr-mult", "0.5", "--weight-decay", "1e-2", "--warmup-epochs", "1", "--ema-decay", "0.996",
        "--tta-views", "4", "--epochs", "18", "--eval-start", "12", "--eval-every", "6",
        "--control-mode", "none", "--seed", "42", "--resume",
    ]
    for fid in folds:
        f_dir = WORK_DIR / f"fold_{fid:02d}"
        dir_cn = f_dir / "convnext_tiny"
        dir_rn = f_dir / "resnet18"
        dir_en = f_dir / "ensemble_e1"
        _stream([
            sys.executable, "-u", str(repo / "scripts" / "train_track2_wsts_utae_ar.py"),
            "--fold-id", str(fid), "--backbone", "convnext_tiny", "--drop-path-rate", "0.1",
            "--out-dir", str(dir_cn), *common_flags,
        ], repo)
        _stream([
            sys.executable, "-u", str(repo / "scripts" / "train_track2_wsts_utae_ar.py"),
            "--fold-id", str(fid), "--backbone", "resnet18", "--drop-path-rate", "0.05",
            "--out-dir", str(dir_rn), *common_flags,
        ], repo)
        _stream([
            sys.executable, "-u", str(repo / "scripts" / "eval_track2_12fold_ensemble.py"),
            "--fold-id", str(fid), "--hdf5-root", str(HDF5_ROOT), "--mmap-dir", str(MMAP_DIR),
            "--recipe-json", str(recipe_path), "--member-dirs", str(dir_cn), str(dir_rn),
            "--out-dir", str(dir_en), "--tta-views", "4", "--blend-mode", "logit_mean", "--seed", "42",
        ], repo)
        rep_cn = dir_cn / f"FOLD_{fid:02d}_TEST_REPORT.json"
        rep_rn = dir_rn / f"FOLD_{fid:02d}_TEST_REPORT.json"
        rep_en = dir_en / f"FOLD_{fid:02d}_ENSEMBLE_TEST_REPORT.json"
        if rep_cn.is_file() and rep_rn.is_file() and rep_en.is_file():
            (dir_cn / f"last_fold{fid}_convnext_tiny_none.pt").unlink(missing_ok=True)
            (dir_rn / f"last_fold{fid}_resnet18_none.pt").unlink(missing_ok=True)

    _stream([
        sys.executable, "-u", str(repo / "scripts" / "eval_track2_12fold_ensemble.py"),
        "--aggregate-root", str(WORK_DIR), "--out-json", str(WORK_DIR / "CAMPAIGN_12FOLD_SUMMARY.json"),
    ], repo)
    bundle = WORK_DIR / "fold_reports_bundle.tar.gz"
    with tarfile.open(bundle, "w:gz") as tf:
        for fp in sorted(WORK_DIR.rglob("*.json")):
            tf.add(fp, arcname=str(fp.relative_to(WORK_DIR)))
    print(f"K4 Track 2 E1 worker complete for folds={folds} | bundle={bundle}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
