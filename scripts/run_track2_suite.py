"""Run the audited 4-config Track 2 Fold-0 suite (+ Fold-0 Deep Ensemble & Track 3) with live streaming."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any, cast

import torch
from torch.utils.data import DataLoader, SequentialSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_track2_wsts_utae_ar import (  # noqa: E402
    FOLD0_FREEZE_GATE_AP,
    FOLD0_PARENT_AP,
    SOTA_12FOLD_TARGET_AP,
    WSTSHDF5Dataset,
    _build_synthetic_datasets,
    compute_fold_stats_and_pos_weight,
    evaluate_ensemble_tiled128,
    stage_fold_to_fp16_mmap,
)
from wildfire_front.ml.wsts_12fold_protocol import official_fold_row  # noqa: E402
from wildfire_front.ml.wsts_utae_ar_physics import PhysicsGatedUTAEAR, WSTSUTAEARSpec  # noqa: E402


def _count_h5(path: Path) -> int:
    if not path.is_dir():
        return 0
    return len(list(path.rglob("*.hdf5"))) + len(list(path.rglob("*.h5")))


def detect_fold0_hdf5_root(explicit_root: Path | None = None) -> Path:
    """Resolve real WSTS Fold-0 HDF5 directory across Kaggle & Colab standard mounts."""
    if explicit_root is not None:
        return explicit_root
    candidates: list[Path] = [
        Path("/kaggle/input/wfd-wsts-fold0-trainval-hdf5-v1"),
        Path("/kaggle/input/datasets/alonsoalvira/wfd-wsts-fold0-trainval-hdf5-v1"),
        Path("/content/data/wsts_fold0"),
        ROOT / "outputs" / "wsts_fold0",
    ]
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        for child in sorted(kaggle_in.iterdir()):
            if child.is_dir() and "wsts" in child.name.lower() and "fold0" in child.name.lower():
                candidates.append(child)
            if child.is_dir():
                for sub in sorted(child.iterdir()):
                    if sub.is_dir() and "wsts" in sub.name.lower() and "fold0" in sub.name.lower():
                        candidates.append(sub)

    for cand in candidates:
        if _count_h5(cand) >= 451:
            return cand
    raise FileNotFoundError(
        "Unable to locate >= 451 real WSTS Fold-0 HDF5 files in standard Kaggle/Colab mounts. "
        f"Checked: {[str(c) for c in candidates]}"
    )


def assert_fold0_clean(hdf5_root: Path) -> int:
    """Enforce zero 2021 TEST leakage and >= 451 native Fold-0 HDF5 events."""
    forbidden_2021 = [p for p in hdf5_root.rglob("*") if "2021" in p.name]
    if forbidden_2021:
        raise RuntimeError(f"SEALED FOLD-0 VIOLATION: 2021 entries found: {forbidden_2021[:3]}")
    count = _count_h5(hdf5_root)
    if count < 451:
        raise RuntimeError(f"Expected >= 451 Fold-0 HDF5 files under {hdf5_root}, found {count}")
    return count


def _emit_line(line: str, log_handle: IO[str], lock: threading.Lock | None) -> None:
    if lock is None:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_handle.write(line)
        log_handle.flush()
        return
    with lock:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_handle.write(line)
        log_handle.flush()


def _stream_subprocess(
    cmd: list[str],
    log_handle: IO[str],
    *,
    lock: threading.Lock | None = None,
    prefix: str = "",
    extra_env: dict[str, str] | None = None,
) -> int:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        _emit_line(f"{prefix}{line}" if prefix else line, log_handle, lock)
    return int(proc.wait())


def _default_out_root() -> Path:
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working/track2_runs")
    if Path("/content/drive/MyDrive").is_dir():
        return Path("/content/drive/MyDrive/WildfireFrontDynamics_runs/track2_wsts_utae_ar")
    return ROOT / "outputs" / "track2_runs"


def _prewarm_fold0_caches(hdf5_root: Path, out_root: Path) -> None:
    fold0 = official_fold_row(0)
    means, stds, _ = compute_fold_stats_and_pos_weight(
        hdf5_root, fold0["train_years"], cache_dir=out_root
    )
    train_ds = WSTSHDF5Dataset(
        hdf5_root,
        fold0["train_years"],
        means=means,
        stds=stds,
        is_train=True,
        cache_dir=out_root,
        max_cache_bytes=64_000_000,
    )
    train_ds.close()
    val_ds = WSTSHDF5Dataset(
        hdf5_root,
        [fold0["val_year"]],
        means=means,
        stds=stds,
        is_train=False,
        cache_dir=out_root,
        max_cache_bytes=64_000_000,
    )
    val_ds.close()


def _default_mmap_dir() -> Path | None:
    if os.name != "nt" and Path("/tmp").is_dir():
        return Path("/tmp/wsts_fold0_fp16")
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live-streaming Track 2 Fold-0 + Ensemble + Track 3 suite")
    parser.add_argument("--hdf5-root", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=_default_out_root())
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--control-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--tta-views", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--num-gpus", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-cache-bytes", type=int, default=1_800_000_000)
    parser.add_argument("--mmap-dir", type=Path, default=_default_mmap_dir())
    parser.add_argument("--pretrain-hdf5-root", type=Path, default=None)
    parser.add_argument("--pretrain-years", nargs="*", type=int, default=())
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--skip-track3", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    mmap_dir: Path | None = None if args.synthetic_smoke else args.mmap_dir
    hdf5_root: Path | None = None
    if not args.synthetic_smoke:
        hdf5_root = detect_fold0_hdf5_root(args.hdf5_root)
        h5_count = assert_fold0_clean(hdf5_root)
        print(f"Track 2 Fold-0 verified clean: {h5_count} HDF5 files at {hdf5_root}", flush=True)

    args.out_root.mkdir(parents=True, exist_ok=True)
    if not args.synthetic_smoke:
        assert hdf5_root is not None
        _prewarm_fold0_caches(hdf5_root, args.out_root)
        if mmap_dir is not None:
            stage_fold_to_fp16_mmap(hdf5_root, [2018, 2019, 2020], mmap_dir, max_workers=4)

    effective_gpus = (
        1
        if args.synthetic_smoke
        else (int(args.num_gpus) if args.num_gpus > 0 else max(1, int(torch.cuda.device_count())))
    )

    log_path = args.out_root / "track2_suite.log"
    configs: tuple[tuple[str, str], ...] = (
        ("resnet18", "none"),
        ("resnet18", "constant"),
        ("resnet18", "shuffled"),
        ("convnext_tiny", "none"),
    )

    log_lock = threading.Lock()
    per_gpu_cache = min(int(args.max_cache_bytes), 1_600_000_000) if effective_gpus >= 2 else int(args.max_cache_bytes)

    def _run_config_queue(
        queue_items: Sequence[tuple[str, str]],
        gpu_id: int | None,
        log_f: IO[str],
    ) -> dict[tuple[str, str], tuple[dict[str, Any], Path | None]]:
        prefix = f"[GPU{gpu_id}] " if gpu_id is not None else ""
        extra_env = {"CUDA_VISIBLE_DEVICES": str(gpu_id)} if gpu_id is not None else None
        out_map: dict[tuple[str, str], tuple[dict[str, Any], Path | None]] = {}
        for backbone, ctrl in queue_items:
            tgt_epochs = int(args.epochs if ctrl == "none" else min(args.epochs, args.control_epochs))
            out_dir = args.out_root / f"fold0_{backbone}_{ctrl}"
            rep_file = out_dir / f"REPORT_fold0_{backbone}_{ctrl}.json"
            val_npz = args.out_root / f"val_logits_fold0_{backbone}.npz"
            if rep_file.is_file() and not args.force_retrain:
                rep = json.loads(rep_file.read_text(encoding="utf-8"))
                if len(rep.get("history", [])) >= tgt_epochs and (ctrl != "none" or val_npz.is_file()):
                    _emit_line(
                        f"{prefix}Skipping completed {backbone}/{ctrl} (already {len(rep['history'])} epochs)\n",
                        log_f,
                        log_lock if gpu_id is not None else None,
                    )
                    out_map[(backbone, ctrl)] = (rep, val_npz if (ctrl == "none" and val_npz.is_file()) else None)
                    continue

            cmd: list[str] = [
                sys.executable,
                "-u",
                str(ROOT / "scripts" / "train_track2_wsts_utae_ar.py"),
                "--mode",
                "fold0_val",
                "--fold-id",
                "0",
                "--backbone",
                backbone,
                "--control-mode",
                ctrl,
                "--epochs",
                str(tgt_epochs),
                "--batch-size",
                str(args.batch_size),
                "--lr",
                str(args.lr),
                "--weight-decay",
                str(args.weight_decay),
                "--warmup-epochs",
                str(args.warmup_epochs),
                "--tta-views",
                str(args.tta_views),
                "--eval-every",
                str(args.eval_every),
                "--num-workers",
                str(args.num_workers),
                "--max-cache-bytes",
                str(per_gpu_cache),
                "--out-dir",
                str(out_dir),
                "--resume",
            ]
            if mmap_dir is not None:
                cmd.extend(["--mmap-dir", str(mmap_dir)])
            if args.synthetic_smoke:
                cmd.append("--synthetic-smoke")
            else:
                assert hdf5_root is not None
                cmd.extend(["--hdf5-root", str(hdf5_root), "--pretrained"])
            if ctrl == "none":
                cmd.extend(["--export-val-npz", str(val_npz)])
            if args.pretrain_hdf5_root is not None and args.pretrain_years and ctrl == "none":
                cmd.extend(["--pretrain-hdf5-root", str(args.pretrain_hdf5_root), "--pretrain-years"])
                cmd.extend(str(y) for y in args.pretrain_years)

            header = (
                f"\n{prefix}=== LAUNCHING TRACK 2 {backbone} ctrl={ctrl} epochs={tgt_epochs} "
                f"bs={args.batch_size} tta={args.tta_views} mmap={mmap_dir is not None} ===\n"
            )
            _emit_line(header, log_f, log_lock if gpu_id is not None else None)
            rc = _stream_subprocess(
                cmd,
                log_f,
                lock=log_lock if gpu_id is not None else None,
                prefix=prefix,
                extra_env=extra_env,
            )
            if rc != 0:
                raise subprocess.CalledProcessError(rc, cmd)
            rep = json.loads(rep_file.read_text(encoding="utf-8"))
            out_map[(backbone, ctrl)] = (rep, val_npz if (ctrl == "none" and val_npz.is_file()) else None)
        return out_map

    results: list[tuple[str, str, dict[str, Any]]] = []
    exported_npzs: list[Path] = []
    with log_path.open("a", encoding="utf-8") as log_f:
        merged: dict[tuple[str, str], tuple[dict[str, Any], Path | None]] = {}
        if effective_gpus >= 2:
            q0 = [("resnet18", "none"), ("resnet18", "constant")]
            q1 = [("convnext_tiny", "none"), ("resnet18", "shuffled")]
            _emit_line(
                f"Dispatching Track 2 suite across 2 GPUs in parallel (workers={args.num_workers}, mmap={mmap_dir})\n",
                log_f,
                log_lock,
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut0 = pool.submit(_run_config_queue, q0, 0, log_f)
                fut1 = pool.submit(_run_config_queue, q1, 1, log_f)
                merged.update(fut0.result())
                merged.update(fut1.result())
        else:
            merged.update(_run_config_queue(configs, None, log_f))

        for backbone, ctrl in configs:
            rep, npz_p = merged[(backbone, ctrl)]
            results.append((backbone, ctrl, rep))
            if npz_p is not None:
                exported_npzs.append(npz_p)

        summary_lines = [
            f"\n=== TRACK 2 FOLD-0 VAL LEADERBOARD (parent={FOLD0_PARENT_AP:.6f} | freeze_gate={FOLD0_FREEZE_GATE_AP:.6f} | sota={SOTA_12FOLD_TARGET_AP:.3f}) ===\n"
        ]
        ap_by_key: dict[tuple[str, str], float] = {}
        for backbone, ctrl, rep in results:
            ap = float(rep["best_val_ap"])
            ap_by_key[(backbone, ctrl)] = ap
            cal = rep["area_calibrated"]
            summary_lines.append(
                f"{backbone:14s} ctrl={ctrl:8s} | best_val_ap={ap:.6f} | src={rep['best_source']:3s} | "
                f"f1@tau*={cal['val_f1']:.4f} | ratio={cal['area_ratio']:.2f} | clears_gate={rep['clears_freeze_gate']}\n"
            )
        if ("resnet18", "none") in ap_by_key:
            r_none = ap_by_key[("resnet18", "none")]
            if ("resnet18", "constant") in ap_by_key:
                summary_lines.append(f"control_delta(none - constant)={r_none - ap_by_key[('resnet18', 'constant')]:+.6f}\n")
            if ("resnet18", "shuffled") in ap_by_key:
                summary_lines.append(f"control_delta(none - shuffled)={r_none - ap_by_key[('resnet18', 'shuffled')]:+.6f}\n")

        # Full-resolution Fold-0 VAL Deep Ensemble evaluation (resnet18 + convnext_tiny)
        res_w = args.out_root / "fold0_resnet18_none" / "best_fold0_resnet18_none_weights.pt"
        cnv_w = args.out_root / "fold0_convnext_tiny_none" / "best_fold0_convnext_tiny_none_weights.pt"
        if res_w.is_file() and cnv_w.is_file():
            dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            rep_res = merged[("resnet18", "none")][0]
            rep_cnv = merged[("convnext_tiny", "none")][0]
            m_res = PhysicsGatedUTAEAR(WSTSUTAEARSpec(backbone_name="resnet18", pretrained=False)).to(dev)
            m_res.load_state_dict(torch.load(res_w, map_location=dev, weights_only=True))
            m_cnv = PhysicsGatedUTAEAR(WSTSUTAEARSpec(backbone_name="convnext_tiny", pretrained=False)).to(dev)
            m_cnv.load_state_dict(torch.load(cnv_w, map_location=dev, weights_only=True))
            if args.synthetic_smoke:
                _, val_ds_ens = _build_synthetic_datasets(42)
                ens_means, ens_stds, exp_y = None, None, None
            else:
                assert hdf5_root is not None
                fold0 = official_fold_row(0)
                ens_means, ens_stds, _ = compute_fold_stats_and_pos_weight(
                    hdf5_root, fold0["train_years"], cache_dir=args.out_root
                )
                val_ds_ens = WSTSHDF5Dataset(
                    hdf5_root,
                    [fold0["val_year"]],
                    means=ens_means,
                    stds=ens_stds,
                    is_train=False,
                    cache_dir=args.out_root,
                    max_cache_bytes=800_000_000,
                    mmap_dir=mmap_dir,
                    return_raw_23=(mmap_dir is not None),
                    seed=43,
                )
                exp_y = int(fold0["val_year"])
            val_loader_ens = DataLoader(
                val_ds_ens,
                batch_size=1,
                sampler=SequentialSampler(cast(Any, val_ds_ens)),
                num_workers=0,
            )
            ens_rep = evaluate_ensemble_tiled128(
                [
                    (m_res, float(rep_res.get("best_val_temperature", 1.0))),
                    (m_cnv, float(rep_cnv.get("best_val_temperature", 1.0))),
                ],
                val_loader_ens,
                dev,
                expected_year=exp_y,
                tta_views=args.tta_views,
                tile_batch_size=64,
                means=ens_means,
                stds=ens_stds,
            )
            if hasattr(val_ds_ens, "close"):
                val_ds_ens.close()
            ens_ap = float(ens_rep["micro_average_precision"])
            ens_cal = ens_rep["area_calibrated"]
            ens_payload = {
                "schema": "wfd_track2_fold0_ensemble_v1",
                "members": ["resnet18", "convnext_tiny"],
                "tta_views": int(args.tta_views),
                "ensemble_val_ap": ens_ap,
                "parent_fold0_ap": FOLD0_PARENT_AP,
                "freeze_gate_ap": FOLD0_FREEZE_GATE_AP,
                "sota_12fold_target_ap": SOTA_12FOLD_TARGET_AP,
                "clears_freeze_gate": bool(ens_ap > FOLD0_FREEZE_GATE_AP),
                "beats_sota_target": bool(ens_ap > SOTA_12FOLD_TARGET_AP),
                "area_calibrated": ens_cal,
                "test_evaluated": False,
            }
            (args.out_root / "ENSEMBLE_FOLD0_REPORT.json").write_text(
                json.dumps(ens_payload, indent=2, default=str) + "\n", encoding="utf-8"
            )
            summary_lines.append(
                f"ensemble_fold0_val | ap={ens_ap:.6f} | parent={FOLD0_PARENT_AP:.6f} | "
                f"freeze_gate={FOLD0_FREEZE_GATE_AP:.6f} | sota_target={SOTA_12FOLD_TARGET_AP:.6f} | "
                f"f1@tau*={ens_cal['val_f1']:.4f} | ratio={ens_cal['area_ratio']:.2f}\n"
            )

        if not args.skip_track3 and len(exported_npzs) >= 2:
            t3_dir = args.out_root / "track3_fcer_dudes"
            header3 = f"\n=== LAUNCHING TRACK 3 FCER + DUDES ON {len(exported_npzs)} FOLD-0 VAL EXPORTS ===\n"
            _emit_line(header3, log_f, None)
            cmd3 = [
                sys.executable,
                "-u",
                str(ROOT / "scripts" / "train_track3_fcer_dudes.py"),
                "--from-val-npzs",
                *[str(p) for p in exported_npzs],
                "--out-dir",
                str(t3_dir),
                "--batch-size",
                "32",
                "--epochs",
                "20",
            ]
            rc3 = _stream_subprocess(cmd3, log_f)
            if rc3 != 0:
                raise subprocess.CalledProcessError(rc3, cmd3)
            t3_rep = json.loads((t3_dir / "TRACK3_FCER_DUDES_REPORT.json").read_text(encoding="utf-8"))
            st_cal = t3_rep["student_calibrated"]["fcer_metrics"]
            summary_lines.append(
                f"track3_fcer_dudes | fcer_brier={st_cal['fcer_brier']:.5f} | "
                f"min_conf={st_cal['min_calibrated_confidence']:.4f} | "
                f"breaks_0699={t3_rep['breaks_legacy_0699_floor']}\n"
            )

        summary_text = "".join(summary_lines)
        _emit_line(summary_text, log_f, None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
