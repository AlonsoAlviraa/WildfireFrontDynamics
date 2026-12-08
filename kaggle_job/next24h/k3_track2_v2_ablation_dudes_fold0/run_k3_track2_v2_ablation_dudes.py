"""Kaggle T4 runner: Track 2 v2 ResNet34d + ConvNeXt Rollout-2 (Sealed Fold-0 VAL) + Track 3 FCER/DUDES."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

BRANCH = "feat/colab-physics-ml-breakthrough-202612"
REPO_URL = "https://github.com/AlonsoAlviraa/WildfireFrontDynamics.git"
REPO_DIR = Path("/tmp/WildfireFrontDynamics")
MMAP_DIR = Path("/tmp/wsts_fold0_fp16")
WORK_DIR = Path("/kaggle/working/k3_fold0_ablation")

CANDIDATES = [
    ("resnet34d", "resnet34d", 16, 0.05, 1),
    ("convnext_tiny_rollout2", "convnext_tiny", 12, 0.10, 2),
]
EPOCHS = 18
TTA_VIEWS = 4
EXPORT_SIZE = 96


def _ensure_repo_and_deps() -> Path:
    missing = [pkg for pkg in ("timm", "h5py", "scipy", "sklearn", "rasterio") if importlib.util.find_spec(pkg) is None]
    if missing:
        pkg_map = {"sklearn": "scikit-learn"}
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *[pkg_map.get(p, p) for p in missing]])

    if (Path.cwd() / "scripts" / "train_track2_wsts_utae_ar.py").is_file():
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


def _resolve_fold0_hdf5_root(input_root: Path) -> Path:
    for cand in (
        input_root / "wfd-wsts-fold0-trainval-hdf5-v1",
        input_root / "datasets" / "alonsoalvira" / "wfd-wsts-fold0-trainval-hdf5-v1",
    ):
        if (cand / "2018").is_dir() and (cand / "2019").is_dir() and (cand / "2020").is_dir():
            return cand
    for d2018 in sorted(input_root.rglob("2018")):
        if d2018.is_dir() and any(d2018.glob("*.hdf5")):
            root = d2018.parent
            if (root / "2019").is_dir() and (root / "2020").is_dir():
                return root
    raise FileNotFoundError(f"Could not find WSTS Fold-0 (2018-2020) HDF5 under {input_root}")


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
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, SequentialSampler

    from scripts.stage_wsts_zenodo_hdf5 import assert_no_2021
    from scripts.train_track2_wsts_utae_ar import (
        WSTSHDF5Dataset,
        compute_fold_stats_and_pos_weight,
        evaluate_ensemble_tiled128,
        stage_fold_to_fp16_mmap,
    )
    from wildfire_front.ml.calibration_fit_contract import require_cache_contract
    from wildfire_front.ml.wsts_utae_ar_physics import PhysicsGatedUTAEAR, spec_for_wsts_subset

    input_root = Path(os.environ.get("WFD_KAGGLE_INPUT", "/kaggle/input"))
    hdf5_root = _resolve_fold0_hdf5_root(input_root)
    assert_no_2021(hdf5_root, (2018, 2019, 2020))
    stage_fold_to_fp16_mmap(hdf5_root, [2018, 2019, 2020], MMAP_DIR, max_workers=4)
    assert_no_2021(MMAP_DIR, (2018, 2019, 2020))

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    candidate_reports: dict[str, dict] = {}
    exported_npzs: list[Path] = []
    for key, backbone, bs, dp, rollout_steps in CANDIDATES:
        out_dir = WORK_DIR / key
        rep_path = out_dir / f"REPORT_fold0_{backbone}_none.json"
        npz_path = WORK_DIR / f"val_logits_fold0_{key}.npz"
        cmd = [
            sys.executable, "-u", str(repo / "scripts" / "train_track2_wsts_utae_ar.py"),
            "--mode", "fold0_val", "--fold-id", "0",
            "--hdf5-root", str(hdf5_root), "--mmap-dir", str(MMAP_DIR),
            "--backbone", backbone, "--pretrained", "--feature-subset", "all",
            "--loss-mode", "bce_tsdf", "--bce-pos-weight", "10.0", "--tsdf-weight", "0.02", "--dice-weight", "0.0",
            "--rollout-steps", str(rollout_steps), "--rollout-weight", "0.35",
            "--attention-heads", "16", "--full-res-env-channels", "24",
            "--batch-size", str(bs), "--lr", "3e-4", "--encoder-lr-mult", "0.5", "--weight-decay", "1e-2",
            "--warmup-epochs", "1", "--drop-path-rate", str(dp), "--ema-decay", "0.996",
            "--eval-start", "12", "--eval-every", "6", "--tta-views", str(TTA_VIEWS),
            "--epochs", str(EPOCHS), "--control-mode", "none", "--seed", "42", "--resume",
            "--export-val-npz", str(npz_path), "--export-size", str(EXPORT_SIZE),
            "--out-dir", str(out_dir),
        ]
        print(f"=== [K3] Training {key} ({backbone}, bs={bs}, rollout={rollout_steps}) ===", flush=True)
        _stream(cmd, repo)
        (out_dir / f"last_fold0_{backbone}_none.pt").unlink(missing_ok=True)
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        if rep.get("test_evaluated") is not False:
            raise RuntimeError(f"Sealed Fold-0 TEST violation in {rep_path}")
        candidate_reports[key] = rep
        exported_npzs.append(npz_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    means, stds, _ = compute_fold_stats_and_pos_weight(hdf5_root, [2018, 2019], cache_dir=WORK_DIR)
    val_ds = WSTSHDF5Dataset(
        hdf5_root, [2020], means=means, stds=stds, is_train=False,
        cache_dir=WORK_DIR, max_cache_bytes=800_000_000, mmap_dir=MMAP_DIR, return_raw_23=True, seed=43,
    )
    val_loader = DataLoader(val_ds, batch_size=1, sampler=SequentialSampler(val_ds), num_workers=0)
    models_and_temps = []
    for key, backbone, _, dp, rollout_steps in CANDIDATES:
        mod = PhysicsGatedUTAEAR(spec_for_wsts_subset(
            "all", backbone_name=backbone, pretrained=False, attention_heads=16,
            rollout_steps=rollout_steps, full_res_env_channels=24, drop_path_rate=dp, control_mode="none",
        )).to(device)
        mod.load_state_dict(torch.load(WORK_DIR / key / f"best_fold0_{backbone}_none_weights.pt", map_location=device, weights_only=True))
        models_and_temps.append((mod, float(candidate_reports[key].get("best_val_temperature", 1.0))))
    ens_val = evaluate_ensemble_tiled128(
        models_and_temps, val_loader, device, expected_year=2020,
        tta_views=TTA_VIEWS, tile_batch_size=64, fit_calibration=True,
        fixed_blend_mode="logit_mean", means=means, stds=stds,
    )
    val_ds.close()

    track3_dir = WORK_DIR / "track3_fcer_dudes"
    _stream([
        sys.executable, "-u", str(repo / "scripts" / "train_track3_fcer_dudes.py"),
        "--from-val-npzs", *[str(p) for p in exported_npzs],
        "--out-dir", str(track3_dir), "--epochs", "25",
    ], repo)
    track3_rep = json.loads((track3_dir / "TRACK3_FCER_DUDES_REPORT.json").read_text(encoding="utf-8"))
    require_cache_contract(
        np.load(track3_dir / "cal_cache_contract.npz", allow_pickle=False),
        track3_rep["student_calibrated"]["fit_contract"],
    )

    summary = {
        "schema": "wfd_k3_fold0_ablation_dudes_summary_v1",
        "fold_id": 0,
        "val_year": 2020,
        "test_evaluated": False,
        "e1_fold0_val_ref_ap": 0.49613503920693597,
        "candidates": {k: {"final_tta_val_ap": r.get("final_tta_val_ap", r["best_val_ap"]), "area_calibrated": r["area_calibrated"]} for k, r in candidate_reports.items()},
        "v2_ensemble_val": ens_val,
        "track3_fcer_dudes": track3_rep,
    }
    sum_path = Path("/kaggle/working/K3_FOLD0_ABLATION_DUDES_SUMMARY.json")
    sum_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    bundle = Path("/kaggle/working/k3_fold0_ablation_dudes_bundle.tar.gz")
    with tarfile.open(bundle, "w:gz") as tf:
        tf.add(sum_path, arcname=sum_path.name)
        for fp in sorted(WORK_DIR.rglob("*.json")):
            tf.add(fp, arcname=str(fp.relative_to(WORK_DIR)))
    print(f"K3 Ensemble VAL AP={ens_val['micro_average_precision']:.6f} vs E1=0.496135", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
