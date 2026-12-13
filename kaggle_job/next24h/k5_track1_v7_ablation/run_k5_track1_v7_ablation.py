"""Kaggle T4 runner: Track 1 v7 ablation (11ch vs 25ch + covariate_dropout + inference-only controls)."""

from __future__ import annotations

import importlib.util
import json
import os
import statistics
import subprocess
import sys
import tarfile
from pathlib import Path

BRANCH = "feat/colab-physics-ml-breakthrough-202612"
REPO_URL = "https://github.com/AlonsoAlviraa/WildfireFrontDynamics.git"
REPO_DIR = Path("/tmp/WildfireFrontDynamics")
GOFER_STAGE_DIR = Path("/tmp/gofer_enriched_v1")
WORK_DIR = Path("/kaggle/working/track1_v7_ablation")

EPOCHS = 20
BATCH_SIZE = 16
BASE_CHANNELS = 32
EIKONAL_ITERS = 24
LR = 5e-4
EVAL_TTA = 4


def _ensure_repo_and_deps() -> Path:
    missing = [pkg for pkg in ("scipy", "sklearn", "timm") if importlib.util.find_spec(pkg) is None]
    if missing:
        pkg_map = {"sklearn": "scikit-learn"}
        pip_pkgs = [pkg_map.get(p, p) for p in missing]
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pip_pkgs])

    if (Path.cwd() / "scripts" / "train_track1_rh_nbnet.py").is_file():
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


def _resolve_gofer_data(input_root: Path) -> Path:
    direct = [
        input_root / "wfd-gofer-enriched-trainval-v1",
        input_root / "datasets" / "alonsoalvira" / "wfd-gofer-enriched-trainval-v1",
    ]
    for base in direct:
        if (base / "hourly_v1" / "DATASET.json").is_file() and (
            base / "hourly_v1" / "covariates_v1" / "COVARIATES_AUDIT.json"
        ).is_file():
            return base / "hourly_v1"
        if (base / "DATASET.json").is_file() and (
            base / "covariates_v1" / "COVARIATES_AUDIT.json"
        ).is_file():
            return base

    for audit_p in sorted(input_root.rglob("COVARIATES_AUDIT.json")):
        cand_root = audit_p.parent.parent
        if (cand_root / "DATASET.json").is_file():
            return cand_root

    tar_hits = sorted(input_root.rglob("gofer_enriched_trainval_v1.tar.gz"))
    if tar_hits:
        GOFER_STAGE_DIR.mkdir(parents=True, exist_ok=True)
        out_hourly = GOFER_STAGE_DIR / "hourly_v1"
        if not (out_hourly / "DATASET.json").is_file():
            with tarfile.open(tar_hits[0], "r:gz") as tf:
                has_prefix = any(m.name.startswith("hourly_v1/") for m in tf.getmembers())
                dst = GOFER_STAGE_DIR if has_prefix else out_hourly
                dst.mkdir(parents=True, exist_ok=True)
                tf.extractall(dst, filter="data")
        return out_hourly

    raise FileNotFoundError(f"Could not locate GOFER enriched 25ch data under {input_root}")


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
    from scripts.train_track1_rh_nbnet import (
        GOFER_TRAIN_FIRES,
        GOFER_VAL_FIRES,
        VAL_LEADER_GROWTH_IOU,
        assert_hourly_split_sealed,
    )

    assert_hourly_split_sealed(GOFER_TRAIN_FIRES, GOFER_VAL_FIRES, pt_years_used=(2022, 2023))
    input_root = Path(os.environ.get("WFD_KAGGLE_INPUT", "/kaggle/input"))
    gofer_data = _resolve_gofer_data(input_root)

    audit = json.loads((gofer_data / "covariates_v1" / "COVARIATES_AUDIT.json").read_text(encoding="utf-8"))
    if (
        audit.get("status") != "PASS"
        or audit.get("sealed_test_excluded") is not True
        or int(audit.get("total_cases", 0)) != 2408
    ):
        raise RuntimeError(f"Unexpected GOFER covariates audit payload: {audit}")

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    runs = [
        ("rh_nbnet_11ch_geom_s42", False, 0.0, False, 42),
        ("rh_nbnet_11ch_geom_s1337", False, 0.0, False, 1337),
        ("rh_nbnet_25ch_covdrop035_s42", True, 0.35, True, 42),
        ("rh_nbnet_25ch_covdrop050_s42", True, 0.50, True, 42),
        ("rh_nbnet_25ch_covdrop050_s1337", True, 0.50, True, 1337),
    ]
    reports: dict[str, dict] = {}
    for tag, use_cov, cov_drop, run_inf_ctrl, seed in runs:
        out_dir = WORK_DIR / tag
        rep_path = out_dir / "REPORT_rh_nbnet_none.json"
        cmd = [
            sys.executable,
            "-u",
            str(repo / "scripts" / "train_track1_rh_nbnet.py"),
            "--data-root",
            str(gofer_data),
            "--out-dir",
            str(out_dir),
            "--arch",
            "rh_nbnet",
            "--control-mode",
            "none",
            "--covariate-dropout",
            str(cov_drop),
            "--epochs",
            str(EPOCHS),
            "--batch-size",
            str(BATCH_SIZE),
            "--base-channels",
            str(BASE_CHANNELS),
            "--eikonal-iters",
            str(EIKONAL_ITERS),
            "--lr",
            str(LR),
            "--eval-tta",
            str(EVAL_TTA),
            "--seed",
            str(seed),
            "--resume",
        ]
        if use_cov:
            cmd.extend(["--covariates-dir", str(gofer_data / "covariates_v1")])
        if run_inf_ctrl:
            cmd.append("--run-inference-controls")

        print(f"=== [K5 Track 1 v7] Running {tag} ===", flush=True)
        _stream(cmd, repo)
        (out_dir / "last_rh_nbnet_none.pt").unlink(missing_ok=True)
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        if rep.get("test_evaluated") is not False:
            raise RuntimeError(f"Sealed TEST leak detected in {rep_path}")
        reports[tag] = rep

    summary_rows: dict[str, dict] = {}
    for tag, rep in reports.items():
        m = rep.get("best_val_tta_metrics") or rep["best_val_metrics"]
        iou = {str(k): float(v) for k, v in m["pooled_growth_iou"].items()}
        row = {
            "in_channels": int(rep["in_channels"]),
            "covariate_dropout": float(rep.get("covariate_dropout", 0.0)),
            "pooled_growth_iou": iou,
            "mean_growth_iou": float(statistics.fmean([iou["1"], iou["2"], iou["3"]])),
            "zero_pred_active_origins": m["zero_pred_active_origins"],
            "beats_dormant6_all_horizons": bool(m.get("beats_dormant6_all_horizons", False)),
            "best_epoch": rep["best_epoch"],
            "checkpoint_sha256": rep["checkpoint_sha256"],
            "test_evaluated": False,
        }
        if "inference_only_controls" in rep:
            row["inference_only_controls"] = rep["inference_only_controls"]
        summary_rows[tag] = row

    summary = {
        "schema": "wfd_track1_v7_ablation_summary_v1",
        "test_evaluated": False,
        "baseline_dormant6_val_iou": {str(k): v for k, v in VAL_LEADER_GROWTH_IOU.items()},
        "runs": summary_rows,
    }
    sum_path = WORK_DIR / "TRACK1_V7_ABLATION_SUMMARY.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    bundle = WORK_DIR / "track1_v7_results_bundle.tar.gz"
    with tarfile.open(bundle, "w:gz") as tf:
        tf.add(sum_path, arcname=sum_path.name)
        for fp in sorted(WORK_DIR.rglob("REPORT_*.json")):
            tf.add(fp, arcname=str(fp.relative_to(WORK_DIR)))
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
