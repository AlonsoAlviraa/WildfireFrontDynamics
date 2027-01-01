"""Crash-proof Colab worker for Track 2 E3-Vagabond-Verbatim 12-fold LOYO (3-backbone ensemble).

Runs assigned LOYO folds on Colab Pro+ (`T4 --high-mem` / `L4` / `A100`), training:
- `caformer_s18.sail_in22k_ft_in1k` (`loss_mode=vagabond_verbatim`)
- `convnext_tiny.fb_in22k_ft_in1k` (`loss_mode=vagabond_verbatim`)
- `resnet34d` (`loss_mode=vagabond_verbatim`)

Strictly leak-free: fits simplex blend + Global/Size-Stratified Affine Platt strictly on VAL,
then runs single-shot TEST via `scripts/eval_track2_e2_12fold.py --allow-test-eval`.
Backs up every completed fold report + SHA-256 summary atomically to a private Kaggle Dataset
(`alonsoalvira/wfd-t2-e3-12fold-w{shard}`), wiping credential files inside `finally:`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

REPO_DIR = Path("/content/repo")
HDF5_ROOT = Path("/content/wsts_full_hdf5")
MMAP_DIR = Path("/content/wsts_full_fp16")
WORK_TMP = Path("/content/e3_12fold_work")
OUT_ROOT = Path("/content/e3_12fold_out")
BRANCH = "feat/colab-physics-ml-breakthrough-202612"
REPO_URL = "https://github.com/AlonsoAlviraa/WildfireFrontDynamics.git"
EXPECTED_COUNTS = {2018: 176, 2019: 74, 2020: 201, 2021: 156}
WSTS_DATASETS = [
    "alonsoalvira/wfd-wsts-fold0-trainval-hdf5-v1",
    "alonsoalviraaaa/wfd-wsts-fold00-test-hdf5-v1",
]
MEMBERS = [
    ("m_caformer_s18_verb", "caformer_s18.sail_in22k_ft_in1k", "0.10", 16, 12),
    ("m_convnext_tiny_verb", "convnext_tiny.fb_in22k_ft_in1k", "0.10", 16, 12),
    ("m_resnet34d_verb", "resnet34d", "0.10", 20, 16),
]


def _wipe_creds() -> None:
    for p in (Path("/content/.kjson"), Path("/root/.kaggle/kaggle.json"), Path("/root/.kaggle/access_token")):
        p.unlink(missing_ok=True)


def _read_token_once() -> str:
    kj = Path("/content/.kjson")
    if kj.is_file():
        tok = str(json.loads(kj.read_text(encoding="utf-8")).get("key", "")).strip()
        kj.unlink(missing_ok=True)
        return tok
    return os.environ.get("KAGGLE_API_TOKEN", "").strip()


def _with_kaggle_token(tok: str, fn):
    env = os.environ.copy()
    env.pop("KAGGLE_USERNAME", None)
    env.pop("KAGGLE_KEY", None)
    env["KAGGLE_API_TOKEN"] = tok
    Path("/root/.kaggle").mkdir(parents=True, exist_ok=True)
    Path("/root/.kaggle/access_token").write_text(tok, encoding="utf-8")
    try:
        return fn(env)
    finally:
        _wipe_creds()


def _sync_to_kaggle(tok: str, ds_slug: str, msg: str) -> bool:
    meta = {"title": ds_slug.split("/")[-1], "id": ds_slug, "licenses": [{"name": "other"}]}
    (OUT_ROOT / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    def _push(env: dict[str, str]) -> int:
        for attempt in (1, 2):
            r = subprocess.run(
                ["kaggle", "datasets", "version", "-p", str(OUT_ROOT), "-m", msg, "--dir-mode", "zip"],
                env=env, capture_output=True, text=True, timeout=240,
            )
            if r.returncode == 0:
                print(f"[KBACKUP] updated {ds_slug}: {msg}", flush=True)
                return 0
            rc = subprocess.run(
                ["kaggle", "datasets", "create", "-p", str(OUT_ROOT), "--dir-mode", "zip"],
                env=env, capture_output=True, text=True, timeout=240,
            )
            if rc.returncode == 0:
                print(f"[KBACKUP] created {ds_slug}: {msg}", flush=True)
                return 0
            print(
                f"[KBACKUP] attempt={attempt} FAIL slug={ds_slug} ver_rc={r.returncode} create_rc={rc.returncode}\n"
                f"  ver_out={(r.stdout + r.stderr).strip()[:400]}\n"
                f"  crt_out={(rc.stdout + rc.stderr).strip()[:400]}",
                flush=True,
            )
            time.sleep(5)
        return 1

    try:
        return _with_kaggle_token(tok, _push) == 0
    except Exception as exc:
        print(f"[KBACKUP] warn (non-fatal): {type(exc).__name__}: {exc}", flush=True)
        return False


def _setup_repo() -> None:
    if not (REPO_DIR / "scripts" / "train_track2_e2_sota.py").is_file():
        subprocess.check_call(["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, str(REPO_DIR)])
    else:
        subprocess.check_call(["git", "-C", str(REPO_DIR), "fetch", "origin", BRANCH, "--depth", "1"])
        subprocess.check_call(["git", "-C", str(REPO_DIR), "checkout", "-B", BRANCH, "FETCH_HEAD"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle", "timm", "h5py", "scipy", "scikit-learn"])
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))


def _setup_wsts_data(tok: str) -> Path | None:
    raw_dir = Path("/content/wsts_dl")
    raw_dir.mkdir(parents=True, exist_ok=True)
    HDF5_ROOT.mkdir(parents=True, exist_ok=True)

    def _count_ready() -> dict[int, int]:
        out: dict[int, int] = {}
        for yr in EXPECTED_COUNTS:
            yd = HDF5_ROOT / str(yr)
            yd.mkdir(parents=True, exist_ok=True)
            out[yr] = len(list(yd.glob("*.hdf5"))) + len(list(yd.glob("*.h5")))
        return out

    if _count_ready() != EXPECTED_COUNTS:
        def _dl(env: dict[str, str]) -> None:
            for ds in WSTS_DATASETS:
                print(f"[Data] downloading {ds}...", flush=True)
                subprocess.check_call(
                    ["kaggle", "datasets", "download", "-d", ds, "-p", str(raw_dir), "--unzip", "-q"],
                    env=env,
                )
        _with_kaggle_token(tok, _dl)
        for yr, exp in EXPECTED_COUNTS.items():
            yd = HDF5_ROOT / str(yr)
            yd.mkdir(parents=True, exist_ok=True)
            for fp in sorted(raw_dir.rglob("*.hdf5")) + sorted(raw_dir.rglob("*.h5")):
                if fp.parent.name == str(yr):
                    dst = yd / fp.name
                    if not dst.exists():
                        os.symlink(fp, dst)
            got = len(list(yd.glob("*.hdf5"))) + len(list(yd.glob("*.h5")))
            if got != exp:
                raise FileNotFoundError(f"year={yr} got={got} expected={exp}")

    free_gb = shutil.disk_usage("/content").free / (1024 ** 3)
    print(f"[Disk] /content free={free_gb:.1f} GB", flush=True)
    if free_gb >= 32.0:
        from scripts.train_track2_wsts_utae_ar import stage_fold_to_fp16_mmap
        stage_fold_to_fp16_mmap(HDF5_ROOT, [2018, 2019, 2020, 2021], MMAP_DIR, max_workers=4)
        return MMAP_DIR
    return None


def _run_stream(cmd: list[str], *, env: dict[str, str], prefix: str) -> tuple[int, str]:
    proc = subprocess.Popen(cmd, cwd=str(REPO_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: deque[str] = deque(maxlen=120)
    assert proc.stdout is not None
    for line in proc.stdout:
        tail.append(line)
        print(f"[{prefix}] {line}", end="", flush=True)
    return proc.wait(), "".join(tail)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=str, required=True, help="Comma-separated fold IDs, e.g. 0,1,2,3")
    ap.add_argument("--shard-name", type=str, default="w1")
    ap.add_argument("--two-bb", action="store_true", help="Run only CAFormer-S18 + ConvNeXt-Tiny (fits comfortably inside 11h T4 cap)")
    ap.add_argument("--only-member", type=str, default="", help="Train a single member slug only (e.g. m_convnext_tiny_verb) and skip eval-fold")
    ap.add_argument("--save-weights", action="store_true", help="Copy member .pt checkpoint into Kaggle backup folder for separate eval-only merge")
    ap.add_argument("--backup-members", action="store_true", help="Sync per-member report JSONs to Kaggle immediately after each backbone")
    args = ap.parse_args(argv)
    target_folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    if args.only_member:
        active_members = [m for m in MEMBERS if m[0] == args.only_member]
        if not active_members:
            raise ValueError(f"Unknown --only-member {args.only_member!r}; valid={[m[0] for m in MEMBERS]}")
    else:
        active_members = MEMBERS[:2] if args.two_bb else MEMBERS
    safe_shard = re.sub(r"[^a-z0-9-]+", "-", args.shard_name.lower()).strip("-") or "w1"
    backup_ds = f"alonsoalvira/wfd-t2-e3-12fold-{safe_shard}"
    print(f"[Config] folds={target_folds} members={[m[0] for m in active_members]} shard={safe_shard} backup_ds={backup_ds}", flush=True)

    t0 = time.perf_counter()
    tok = _read_token_once()
    if not tok:
        raise FileNotFoundError("Missing /content/.kjson token")
    _setup_repo()
    mmap_dir = _setup_wsts_data(tok)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    WORK_TMP.mkdir(parents=True, exist_ok=True)

    recipe_p = REPO_DIR / "config" / "wsts_e3_12fold_recipe_v1.json"
    summary: dict[str, object] = {
        "schema": "wfd_colab_t2_e3_12fold_worker_v1",
        "shard": args.shard_name,
        "target_folds": target_folds,
        "completed_folds": [],
        "folds": {},
    }

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_DIR)

    for fold_id in target_folds:
        ft0 = time.perf_counter()
        fold_tmp = WORK_TMP / f"fold_{fold_id:02d}"
        fold_out = OUT_ROOT / f"fold_{fold_id:02d}"
        ens_out = fold_out / "ensemble"
        ens_out.mkdir(parents=True, exist_ok=True)

        member_dirs: list[Path] = []
        for slug, bb, dp, bs, bs_fb in active_members:
            m_dir = fold_tmp / slug
            m_dir.mkdir(parents=True, exist_ok=True)
            member_dirs.append(m_dir)
            ok = False
            for cur_bs in (bs, bs_fb):
                cmd = [
                    sys.executable, "-u", str(REPO_DIR / "scripts" / "train_track2_e2_sota.py"),
                    "--fold-id", str(fold_id),
                    "--hdf5-root", str(HDF5_ROOT), "--out-dir", str(m_dir),
                    "--backbone", bb, "--pretrained", "--drop-path-rate", dp,
                    "--rollout-steps", "1", "--rollout-weight", "0.0",
                    "--loss-mode", "vagabond_verbatim", "--bce-pos-weight", "10.0",
                    "--soft-dice-weight", "0.0", "--tsdf-weight", "0.02",
                    "--size-pivot-pixels", "150.0", "--min-sample-weight", "0.85", "--max-sample-weight", "1.35",
                    "--epochs", "16", "--batch-size", str(cur_bs),
                    "--lr", "3e-4", "--encoder-lr-mult", "0.5", "--ema-decay", "0.995",
                    "--eval-start", "16", "--eval-every", "4",
                    "--mid-tta-views", "1", "--mid-tile-overlap", "0.0",
                    "--tile-overlap", "0.5", "--tta-views", "4", "--tile-batch-size", "48",
                    "--num-workers", "2", "--max-cache-bytes", "2000000000",
                    "--skip-oof-cal", "--seed", "42",
                ]
                if mmap_dir is not None:
                    cmd.extend(["--mmap-dir", str(mmap_dir)])
                rc, tail = _run_stream(cmd, env=env, prefix=f"f{fold_id:02d} {slug}")
                if rc == 0:
                    ok = True
                    break
                if cur_bs != bs_fb and "out of memory" in tail.lower():
                    shutil.rmtree(m_dir, ignore_errors=True)
                    m_dir.mkdir(parents=True, exist_ok=True)
                    continue
                raise RuntimeError(f"Fold {fold_id} {slug} failed rc={rc}:\n{tail[-1500:]}")
            if not ok:
                raise RuntimeError(f"Fold {fold_id} {slug} exhausted batch sizes")
            # Persist member report JSON immediately so zero completed backbones are ever lost!
            dst_m_now = fold_out / m_dir.name
            dst_m_now.mkdir(parents=True, exist_ok=True)
            for rep_f in m_dir.glob(f"REPORT_fold{fold_id}_*_none.json"):
                shutil.copy2(rep_f, dst_m_now / rep_f.name)
                try:
                    rj = json.loads(rep_f.read_text(encoding="utf-8"))
                    print(f"[MEMBER_DONE_JSON] {json.dumps({'fold': fold_id, 'slug': slug, 'val_ap': rj.get('final_val_micro_ap'), 'sha': rj.get('checkpoint_sha256', '')[:12]})}", flush=True)
                    if args.save_weights and rj.get("weights_path"):
                        wp = m_dir / str(rj["weights_path"])
                        if wp.is_file():
                            shutil.copy2(wp, dst_m_now / wp.name)
                            print(f"[WEIGHTS_STAGED] {wp.name} ({wp.stat().st_size / 1e6:.1f} MB)", flush=True)
                except Exception:
                    pass
            if args.backup_members or args.save_weights:
                _sync_to_kaggle(tok, backup_ds, msg=f"fold_{fold_id:02d} member {slug} done")

        if args.only_member:
            shutil.rmtree(fold_tmp, ignore_errors=True)
            print(f"[SINGLE_MEMBER_COMPLETE] fold={fold_id:02d} member={args.only_member} backup_ds={backup_ds}", flush=True)
            continue

        eval_cmd = [
            sys.executable, "-u", str(REPO_DIR / "scripts" / "eval_track2_e2_12fold.py"),
            "eval-fold", "--fold-id", str(fold_id),
            "--hdf5-root", str(HDF5_ROOT), "--out-dir", str(ens_out),
            "--recipe-json", str(recipe_p),
            "--tta-views", "4", "--tile-overlap", "0.5", "--tile-batch-size", "48",
            "--num-workers", "2", "--single-pass-val", "--skip-oof-cal", "--allow-test-eval",
            "--member-dirs", *[str(d) for d in member_dirs],
        ]
        if mmap_dir is not None:
            eval_cmd.extend(["--mmap-dir", str(mmap_dir)])
        rc_ev, tail_ev = _run_stream(eval_cmd, env=env, prefix=f"f{fold_id:02d} eval")
        if rc_ev != 0:
            raise RuntimeError(f"Fold {fold_id} eval failed rc={rc_ev}:\n{tail_ev[-1500:]}")

        for m_dir in member_dirs:
            dst_m = fold_out / m_dir.name
            dst_m.mkdir(parents=True, exist_ok=True)
            for rep_f in m_dir.glob(f"REPORT_fold{fold_id}_*_none.json"):
                shutil.copy2(rep_f, dst_m / rep_f.name)
        shutil.rmtree(fold_tmp, ignore_errors=True)

        tr = json.loads((ens_out / f"FOLD_{fold_id:02d}_E2_ENSEMBLE_TEST_REPORT.json").read_text(encoding="utf-8"))
        fold_rec = {
            "fold_id": fold_id,
            "elapsed_sec": round(time.perf_counter() - ft0, 2),
            "test_year": tr["test_year"],
            "members": tr.get("members"),
            "selected_weights": tr.get("selected_weights"),
            "tiled128_test_ap": tr["tiled128_test_ap"],
            "event_macro_ap": tr.get("event_macro_average_precision"),
            "size_stratified_event_ap": tr.get("size_stratified_event_ap"),
            "raw_05_f1": tr["raw_05_metrics"]["micro_f1"],
            "raw_05_iou": tr["raw_05_metrics"]["micro_iou"],
            "raw_05_ar": tr["raw_05_metrics"]["area_ratio"],
            "global_platt_f1": tr["global_platt_frozen_metrics"]["micro_f1"],
            "global_platt_ar": tr["global_platt_frozen_metrics"]["area_ratio"],
            "size_platt_f1": tr["size_stratified_platt_frozen_metrics"]["micro_f1"],
            "size_platt_ar": tr["size_stratified_platt_frozen_metrics"]["area_ratio"],
        }
        # Always emit full fold receipt to stdout BEFORE remote backup so zero metrics can ever be lost.
        print(f"[FOLD_RESULT_JSON] {json.dumps(fold_rec, separators=(',', ':'))}", flush=True)
        summary["completed_folds"].append(fold_id)  # type: ignore[union-attr]
        summary["folds"][f"fold_{fold_id:02d}"] = fold_rec  # type: ignore[index]
        summary["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
        (OUT_ROOT / f"WORKER_{safe_shard.upper().replace('-', '_')}_SUMMARY.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        ok_bak = _sync_to_kaggle(tok, backup_ds, msg=f"fold_{fold_id:02d} ap={tr['tiled128_test_ap']:.4f}")
        print(f"[KBACKUP_STATUS] fold={fold_id:02d} ok={ok_bak} ds={backup_ds}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        _wipe_creds()
