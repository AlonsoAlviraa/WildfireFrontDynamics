"""Run the audited 4-experiment Track 1 suite with live line streaming and Drive logging."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import IO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_track1_rh_nbnet import (  # noqa: E402
    GOFER_TRAIN_FIRES,
    GOFER_VAL_FIRES,
    assert_hourly_split_sealed,
)


def _default_paths() -> tuple[Path, Path, Path, Path]:
    nvme_base = Path("/content/data") if Path("/content").exists() else ROOT / "outputs"
    drive_base = (
        Path("/content/drive/MyDrive/WildfireFrontDynamics_runs")
        if Path("/content/drive/MyDrive").exists()
        else ROOT / "outputs" / "colab_local_runs"
    )
    data_root = nvme_base / "hourly_v1"
    out_root = drive_base / "track1_rh_nbnet"
    pyrostack_dir = nvme_base / "pyrostack_extracted"
    firewall_json = drive_base / "staged_datasets" / "dataset_leakage_firewall_v1.json"
    return data_root, out_root, pyrostack_dir, firewall_json


def _stream_subprocess(cmd: list[str], log_handle: IO[str]) -> int:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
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
        sys.stdout.write(line)
        sys.stdout.flush()
        log_handle.write(line)
        log_handle.flush()
    return int(proc.wait())


def main(argv: Sequence[str] | None = None) -> int:
    def_data, def_out, def_ps, def_fw = _default_paths()
    parser = argparse.ArgumentParser(description="Live-streaming Track 1 Colab runner")
    parser.add_argument("--data-root", type=Path, default=def_data)
    parser.add_argument("--out-root", type=Path, default=def_out)
    parser.add_argument("--pyrostack-dir", type=Path, default=def_ps)
    parser.add_argument("--firewall-json", type=Path, default=def_fw)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--control-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--eikonal-iters", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-2)
    parser.add_argument("--eval-tta", type=int, default=4)
    parser.add_argument("--dry-run-max-cases", type=int, default=None)
    parser.add_argument("--skip-firegraph", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    assert_hourly_split_sealed(GOFER_TRAIN_FIRES, GOFER_VAL_FIRES, pt_years_used=(2022, 2023))
    if not (args.data_root / "DATASET.json").is_file():
        raise FileNotFoundError(f"Missing GOFER manifest at {args.data_root / 'DATASET.json'}")

    args.out_root.mkdir(parents=True, exist_ok=True)
    log_path = args.out_root / "track1_suite.log"
    runs_list: list[tuple[str, str]] = [
        ("rh_nbnet", "none"),
        ("rh_nbnet", "constant"),
        ("rh_nbnet", "shuffled"),
    ]
    if not args.skip_firegraph:
        runs_list.append(("firegraph", "none"))
    runs: tuple[tuple[str, str], ...] = tuple(runs_list)

    pyrostack_ready = args.pyrostack_dir.is_dir() and (
        (args.pyrostack_dir / ".DONE").is_file() or any(args.pyrostack_dir.rglob("farea.tif"))
    )
    stage_a_ckpt = args.out_root / "pyrostack_stageA_init.pt"

    results: list[tuple[str, str, dict[str, object]]] = []
    with log_path.open("a", encoding="utf-8") as log_f:
        for arch, ctrl in runs:
            target_ep = int(args.epochs if ctrl == "none" else min(args.epochs, args.control_epochs))
            out_dir = args.out_root / f"{arch}_{ctrl}"
            rep_path = out_dir / f"REPORT_{arch}_{ctrl}.json"
            if rep_path.is_file() and not args.force_retrain:
                rep = json.loads(rep_path.read_text(encoding="utf-8"))
                if len(rep.get("history", [])) >= target_ep:
                    msg = f"Skipping completed {arch}/{ctrl} (already {len(rep['history'])} epochs)\n"
                    sys.stdout.write(msg)
                    sys.stdout.flush()
                    log_f.write(msg)
                    log_f.flush()
                    results.append((arch, ctrl, rep))
                    continue

            cmd: list[str] = [
                sys.executable,
                "-u",
                str(ROOT / "scripts" / "train_track1_rh_nbnet.py"),
                "--data-root",
                str(args.data_root),
                "--out-dir",
                str(out_dir),
                "--arch",
                arch,
                "--control-mode",
                ctrl,
                "--epochs",
                str(target_ep),
                "--batch-size",
                str(args.batch_size),
                "--base-channels",
                str(args.base_channels),
                "--eikonal-iters",
                str(args.eikonal_iters),
                "--lr",
                str(args.lr),
                "--weight-decay",
                str(args.weight_decay),
                "--eval-tta",
                str(args.eval_tta),
                "--resume",
            ]
            if args.dry_run_max_cases is not None:
                cmd.extend(["--dry-run-max-cases", str(args.dry_run_max_cases)])
            if arch == "rh_nbnet" and pyrostack_ready:
                if stage_a_ckpt.is_file():
                    cmd.extend(["--pretrain-load-ckpt", str(stage_a_ckpt)])
                else:
                    cmd.extend(
                        [
                            "--pretrain-pyrostack-dir",
                            str(args.pyrostack_dir),
                            "--pretrain-save-ckpt",
                            str(stage_a_ckpt),
                        ]
                    )
                    if args.firewall_json.is_file():
                        cmd.extend(["--firewall-json", str(args.firewall_json)])

            header = f"\n=== LAUNCHING {arch} ctrl={ctrl} epochs={target_ep} bs={args.batch_size} iters={args.eikonal_iters} ===\n"
            sys.stdout.write(header)
            sys.stdout.flush()
            log_f.write(header)
            log_f.flush()

            rc = _stream_subprocess(cmd, log_f)
            if rc != 0:
                raise subprocess.CalledProcessError(rc, cmd)
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            results.append((arch, ctrl, rep))

        banner = "\n=== TRACK 1 GOFER VAL LEADERBOARD (vs dormant6 0.09622 / 0.10322 / 0.11450) ===\n"
        sys.stdout.write(banner)
        log_f.write(banner)
        iou_map: dict[tuple[str, str], tuple[float, float, float]] = {}
        for arch, ctrl, rep in results:
            bvm = rep.get("best_val_tta_metrics") or rep["best_val_metrics"]
            assert isinstance(bvm, dict)
            iou = bvm["pooled_growth_iou"]
            z0 = bvm["zero_pred_active_origins"]
            thr = bvm.get("thresholds_by_horizon", bvm.get("threshold"))
            h1, h2, h3 = float(iou["1"]), float(iou["2"]), float(iou["3"])
            iou_map[(arch, ctrl)] = (h1, h2, h3)
            line = (
                f"arch={arch:10s} ctrl={ctrl:8s} | +1h={h1:.5f} +2h={h2:.5f} "
                f"+3h={h3:.5f} | zeros={z0} | thr={thr} | beats_all={bvm['beats_dormant6_all_horizons']}\n"
            )
            sys.stdout.write(line)
            log_f.write(line)
        if ("rh_nbnet", "none") in iou_map:
            n1, n2, n3 = iou_map[("rh_nbnet", "none")]
            for ctrl_name in ("constant", "shuffled"):
                if ("rh_nbnet", ctrl_name) in iou_map:
                    c1, c2, c3 = iou_map[("rh_nbnet", ctrl_name)]
                    dline = (
                        f"control_delta(none - {ctrl_name}): "
                        f"+1h={n1 - c1:+.5f}, +2h={n2 - c2:+.5f}, +3h={n3 - c3:+.5f}\n"
                    )
                    sys.stdout.write(dline)
                    log_f.write(dline)
        sys.stdout.flush()
        log_f.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
