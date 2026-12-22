"""Train & evaluate Track 3 boundary-aware FCER + DUDES single-pass uncertainty distillation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wildfire_front.ml.fcer_dudes import (
    DUDESDistillationLoss,
    DUDESStudentWrapper,
    _binary_entropy,
    _compute_fcer_region,
    calibrate_event_grouped_oof_probs,
    compute_asd_and_fcer_mask,
    compute_gt_fixed_band_mask,
    ensemble_predictive_uncertainty,
    evaluate_fcer_metrics,
    fit_event_grouped_temperature_and_contract,
    fit_omega_band_card_calibrator,
)


def _split_events_disjoint(
    event_ids: Sequence[str],
) -> tuple[list[int], list[int], list[str], list[str]]:
    """Split samples cleanly by unique event IDs (~60% train / ~40% holdout eval, zero leakage)."""
    unique_ev = sorted({str(e) for e in event_ids})
    if len(unique_ev) < 2:
        raise ValueError(
            f"Track 3 FCER/DUDES requires >= 2 unique events for disjoint holdout, got {unique_ev}"
        )
    n_train = max(1, min(len(unique_ev) - 1, int(round(0.6 * len(unique_ev)))))
    train_ev = unique_ev[:n_train]
    eval_ev = unique_ev[n_train:]
    train_set = set(train_ev)
    eval_set = set(eval_ev)
    assert train_set.isdisjoint(eval_set)
    train_idx = [i for i, e in enumerate(event_ids) if str(e) in train_set]
    eval_idx = [i for i, e in enumerate(event_ids) if str(e) in eval_set]
    if not train_idx or not eval_idx:
        raise RuntimeError("Empty train or eval index after event-grouped split")
    return train_idx, eval_idx, train_ev, eval_ev


def load_ensemble_from_val_npzs(
    npz_paths: Sequence[Path],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Align & stack M exported Track 2 VAL `.npz` predictions -> (features, member_logits, targets, event_ids)."""
    if len(npz_paths) < 2:
        raise ValueError("Require >= 2 Track 2 VAL export NPZs to construct a deep ensemble")
    loaded = [np.load(p, allow_pickle=False) for p in npz_paths]
    ref_events = [str(e) for e in loaded[0]["event_ids"]]
    n_ref = len(ref_events)
    for idx, arr in enumerate(loaded[1:], start=1):
        ev = [str(e) for e in arr["event_ids"]]
        if len(ev) != n_ref or ev != ref_events:
            raise ValueError(f"Event alignment mismatch in {npz_paths[idx]} vs {npz_paths[0]}")
    features = np.asarray(loaded[0]["features"], dtype=np.float32)
    targets = np.asarray(loaded[0]["targets"], dtype=bool)
    member_logits = np.stack(
        [np.asarray(arr["logits"], dtype=np.float32) for arr in loaded], axis=0
    )
    return features, member_logits, targets, ref_events


class _CompactStudentBackbone(nn.Module):
    def __init__(self, in_ch: int = 12, width: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, width), width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, width), width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, 1, kernel_size=1),
        )
        # Zero-init residual output so student starts at exact primary Track-2 logit (prevents Brier regression).
        out_conv = self.net[-1]
        assert isinstance(out_conv, nn.Conv2d)
        nn.init.zeros_(out_conv.weight)
        if out_conv.bias is not None:
            nn.init.zeros_(out_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, -1:] + 0.25 * self.net(x)


class _RichResidualStudentBackbone(nn.Module):
    """Multi-scale U-Net residual student exposing spatial decoder features for un-detached DUDES UQ."""

    def __init__(self, in_ch: int = 12, width: int = 48) -> None:
        super().__init__()
        self.width = int(width)
        c2 = width * 2
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, width, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, width), width),
            nn.SiLU(inplace=True),
        )
        self.enc1 = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, width), width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, width), width),
            nn.SiLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(width, c2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, c2), c2),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2, c2, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(min(8, c2), c2),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(width + c2, width, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, width), width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, width), width),
            nn.SiLU(inplace=True),
        )
        self.delta_head = nn.Conv2d(width, 1, kernel_size=1)
        nn.init.zeros_(self.delta_head.weight)
        if self.delta_head.bias is not None:
            nn.init.zeros_(self.delta_head.bias)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        s = self.stem(x)
        f1 = s + self.enc1(s)
        f2 = self.enc2(nn.functional.avg_pool2d(f1, kernel_size=2))
        f2_up = nn.functional.interpolate(
            f2, size=f1.shape[-2:], mode="bilinear", align_corners=False
        )
        feat = self.fuse(torch.cat((f1, f2_up), dim=1))
        logits = x[:, -1:] + 0.5 * self.delta_head(feat)
        return {"logits": logits, "features": feat}


def run_dudes_calibration(
    features: np.ndarray,
    member_logits: np.ndarray,
    targets: np.ndarray,
    event_ids: Sequence[str],
    out_dir: Path,
    *,
    epochs: int = 10,
    lr: float = 1e-3,
    batch_size: int = 4,
    seed: int = 42,
    uq_target: str = "mi",
    backbone_mode: str = "compact",
    backbone_width: int = 48,
    decouple_uq_head: bool = True,
    dual_uq_heads: bool = False,
    stratify_empty_band: bool = False,
    brier_good_cutoff: float = 0.08,
    w_rank: float = 0.0,
    w_gt_bce: float = 0.0,
    w_epistemic: float = 0.0,
) -> dict[str, Any]:
    """Distill M-member ensemble [M, N, H, W] on TRAIN events -> calibrate/evaluate on disjoint HOLDOUT events."""
    if uq_target not in {"mi", "total_entropy", "hybrid"}:
        raise ValueError(f"Unsupported uq_target={uq_target!r}; expected mi|total_entropy|hybrid")
    if backbone_mode not in {"compact", "rich"}:
        raise ValueError(f"Unsupported backbone_mode={backbone_mode!r}; expected compact|rich")
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feat_np = np.nan_to_num(np.asarray(features, dtype=np.float32), nan=0.0)
    ens_np = np.nan_to_num(np.asarray(member_logits, dtype=np.float32), nan=0.0)  # [M, N, H, W]
    y_bin = np.asarray(targets, dtype=bool)
    # Append primary single-pass ensemble member logit for 1x-latency boundary refinement
    primary_logit = np.clip(ens_np[0:1], -20.0, 20.0).transpose(1, 0, 2, 3)
    student_in = np.concatenate((feat_np, primary_logit), axis=1)

    train_idx, eval_idx, train_events, eval_events = _split_events_disjoint(event_ids)
    eval_event_ids = [str(event_ids[i]) for i in eval_idx]

    # Compute teacher targets per-sample on CPU/GPU cleanly to avoid full-dataset OOM
    teacher_mean_all: list[np.ndarray] = []
    teacher_mi_all: list[np.ndarray] = []
    teacher_target_uq_all: list[np.ndarray] = []
    fcer_masks_all: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(y_bin.shape[0]):
            m_i = torch.from_numpy(ens_np[:, i : i + 1]).unsqueeze(2).to(device)  # [M, 1, 1, H, W]
            p_i, mi_i = ensemble_predictive_uncertainty(m_i)
            p_c = p_i.clamp(1e-6, 1.0 - 1e-6)
            ent_i = -(p_c * torch.log(p_c) + (1.0 - p_c) * torch.log1p(-p_c))
            if uq_target == "mi":
                t_uq_i = mi_i
            elif uq_target == "total_entropy":
                t_uq_i = ent_i
            else:
                t_uq_i = 0.5 * ent_i + 2.5 * mi_i
            p_np = p_i[0, 0].detach().cpu().numpy()
            teacher_mean_all.append(p_np.astype(np.float32))
            teacher_mi_all.append(mi_i[0, 0].detach().cpu().numpy().astype(np.float32))
            teacher_target_uq_all.append(t_uq_i[0, 0].detach().cpu().numpy().astype(np.float32))
            fcer_masks_all.append(
                compute_asd_and_fcer_mask(p_np >= 0.5, y_bin[i])[1].astype(np.float32)
            )

    teacher_mean_arr = np.stack(teacher_mean_all, axis=0)
    teacher_mi_arr = np.stack(teacher_mi_all, axis=0)
    teacher_target_uq_arr = np.stack(teacher_target_uq_all, axis=0)
    fcer_arr = np.stack(fcer_masks_all, axis=0)

    teacher_eval_fcer = evaluate_fcer_metrics(
        teacher_mean_arr[eval_idx], teacher_mi_arr[eval_idx], y_bin[eval_idx]
    )
    teacher_entropy_fcer = evaluate_fcer_metrics(
        teacher_mean_arr[eval_idx], _binary_entropy(teacher_mean_arr[eval_idx]), y_bin[eval_idx]
    )

    train_ds = TensorDataset(
        torch.from_numpy(student_in[train_idx]),
        torch.from_numpy(teacher_mean_arr[train_idx]).unsqueeze(1),
        torch.from_numpy(teacher_target_uq_arr[train_idx]).unsqueeze(1),
        torch.from_numpy(fcer_arr[train_idx]).unsqueeze(1),
        torch.from_numpy(y_bin[train_idx].astype(np.float32)).unsqueeze(1),
        torch.from_numpy(teacher_mi_arr[train_idx]).unsqueeze(1),
    )
    eval_ds = TensorDataset(torch.from_numpy(student_in[eval_idx]))
    train_loader = DataLoader(train_ds, batch_size=max(1, batch_size), shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=max(1, batch_size * 2), shuffle=False)

    if backbone_mode == "rich":
        base_bb: nn.Module = _RichResidualStudentBackbone(
            in_ch=student_in.shape[1], width=backbone_width
        )
        feat_ch = int(backbone_width)
        uq_hidden = max(48, backbone_width)
    else:
        base_bb = _CompactStudentBackbone(in_ch=student_in.shape[1])
        feat_ch = 0
        uq_hidden = 32
    student = DUDESStudentWrapper(
        base_bb,
        uncertainty_hidden=uq_hidden,
        decouple_uq_head=bool(decouple_uq_head),
        feature_channels=feat_ch,
        dual_uq_heads=bool(dual_uq_heads),
        delta_scale=0.5 if backbone_mode == "rich" else 0.25,
    ).to(device)
    criterion = DUDESDistillationLoss(
        w_rank=float(w_rank),
        w_gt_bce=float(w_gt_bce),
        w_epistemic=float(w_epistemic),
    )
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    student.train()
    last_loss = 0.0
    for _ in range(epochs):
        ep_loss = 0.0
        n_b = 0
        for xb, tm_b, tuq_b, fcer_b, yb_b, tmi_b in train_loader:
            xb = xb.to(device)
            tm_b = tm_b.to(device)
            tuq_b = tuq_b.to(device)
            fcer_b = fcer_b.to(device)
            yb_b = yb_b.to(device)
            tmi_b = tmi_b.to(device)
            opt.zero_grad(set_to_none=True)
            s_logits, s_uq = student(xb)
            s_ep = student.last_aux.get("epistemic_uq")
            losses = criterion(
                s_logits,
                s_uq,
                tm_b,
                tuq_b,
                fcer_region=fcer_b,
                targets=yb_b,
                student_epistemic_uq=s_ep,
                teacher_epistemic_mi=tmi_b,
            )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step()
            ep_loss += float(losses["total"].item())
            n_b += 1
        sched.step()
        last_loss = ep_loss / max(1, n_b)

    student.eval()
    eval_logits_l: list[np.ndarray] = []
    eval_uq_l: list[np.ndarray] = []
    with torch.no_grad():
        for (xb,) in eval_loader:
            s_logits, s_uq = student(xb.to(device))
            eval_logits_l.append(s_logits[:, 0].detach().cpu().numpy())
            eval_uq_l.append(s_uq[:, 0].detach().cpu().numpy())

    eval_logits_np = np.concatenate(eval_logits_l, axis=0)
    eval_probs_np = 1.0 / (1.0 + np.exp(-np.clip(eval_logits_np, -40.0, 40.0)))
    eval_uq_np = np.concatenate(eval_uq_l, axis=0)
    eval_targets = y_bin[eval_idx]

    student_fcer_raw = evaluate_fcer_metrics(eval_probs_np, eval_uq_np, eval_targets)

    # Fixed shared evaluation regions eliminate F-02 background-dilution mask mismatches
    teacher_eval_p = np.clip(teacher_mean_arr[eval_idx], 1e-6, 1.0 - 1e-6)
    teacher_eval_logits = np.log(teacher_eval_p / (1.0 - teacher_eval_p))
    teacher_oof_probs, _, _ = calibrate_event_grouped_oof_probs(
        teacher_eval_logits, eval_targets, eval_event_ids
    )
    teacher_matched_reg = _compute_fcer_region(
        teacher_oof_probs, eval_targets, threshold=0.5, miss_fcer_radius_px=6
    )
    student_oof_probs, _, _ = calibrate_event_grouped_oof_probs(
        eval_logits_np, eval_targets, eval_event_ids
    )
    student_matched_reg = _compute_fcer_region(
        student_oof_probs, eval_targets, threshold=0.5, miss_fcer_radius_px=6
    )
    gt_r6_masks = [
        compute_gt_fixed_band_mask(eval_targets[i], radius_px=6)
        for i in range(eval_targets.shape[0])
    ]
    gt_r6_stack = np.stack(gt_r6_masks, axis=0)
    if not gt_r6_stack.any():
        gt_r6_stack = np.ones_like(eval_targets, dtype=bool)
    gt_r6_reg: tuple[np.ndarray, list[float]] = (gt_r6_stack, [6.0])
    union_stack = teacher_matched_reg[0] | student_matched_reg[0]
    if not union_stack.any():
        union_stack = np.ones_like(eval_targets, dtype=bool)
    union_reg: tuple[np.ndarray, list[float]] = (
        union_stack,
        list(teacher_matched_reg[1]) or list(student_matched_reg[1]),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "dudes_student.pt"
    val_blob = out_dir / "val_logits_targets.npz"
    teacher_blob = out_dir / "teacher_eval_logits_targets.npz"
    np.savez_compressed(
        val_blob,
        logits=eval_logits_np,
        targets=eval_targets.astype(np.uint8),
        student_uq=eval_uq_np,
    )
    np.savez_compressed(
        teacher_blob,
        logits=teacher_eval_logits,
        targets=eval_targets.astype(np.uint8),
    )
    torch.save({"student": student.state_dict()}, ckpt_path)
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    shared_masks: dict[str, tuple[np.ndarray, list[float]]] = {
        "matched_teacher_fcer": teacher_matched_reg,
        "matched_gt_fixed_band_r6": gt_r6_reg,
        "matched_union_fcer": union_reg,
    }
    matched_reports: dict[str, Any] = {}
    teacher_uq_eval = (
        _binary_entropy(teacher_eval_p)
        if uq_target == "total_entropy"
        else teacher_mi_arr[eval_idx]
    )
    for m_name, m_reg in shared_masks.items():
        t_cal = fit_event_grouped_temperature_and_contract(
            teacher_eval_logits,
            eval_targets,
            eval_event_ids,
            binding={
                "product_id": "wsts_4member_teacher_v1",
                "protocol_id": f"{m_name}_v1",
                "model_sha256": ckpt_sha,
            },
            val_paths=[teacher_blob],
            student_uq=teacher_uq_eval,
            fixed_region=m_reg,
        )
        s_cal = fit_event_grouped_temperature_and_contract(
            eval_logits_np,
            eval_targets,
            eval_event_ids,
            binding={
                "product_id": "dudes_single_pass_v1",
                "protocol_id": f"{m_name}_v1",
                "model_sha256": ckpt_sha,
            },
            val_paths=[val_blob],
            student_uq=eval_uq_np,
            fixed_region=m_reg,
        )
        matched_reports[m_name] = {
            "matched_fcer_pixels": float(m_reg[0].sum()),
            "teacher_oof_metrics": t_cal["fcer_metrics"],
            "student_oof_metrics": s_cal["fcer_metrics"],
            "student_vs_teacher_brier_delta": (
                float(t_cal["fcer_metrics"]["fcer_brier"])
                - float(s_cal["fcer_metrics"]["fcer_brier"])
            ),
        }

    cal_bundle = fit_event_grouped_temperature_and_contract(
        eval_logits_np,
        eval_targets,
        eval_event_ids,
        binding={
            "product_id": "dudes_single_pass_v1",
            "protocol_id": "fcer_matched_teacher_holdout_val_v2",
            "model_sha256": ckpt_sha,
        },
        val_paths=[val_blob],
        student_uq=eval_uq_np,
        fixed_region=teacher_matched_reg,
    )
    omega_card = fit_omega_band_card_calibrator(
        student_oof_probs,
        eval_uq_np,
        eval_targets,
        eval_event_ids,
        teacher_matched_reg[0],
        brier_good_cutoff=float(brier_good_cutoff),
        stratify_empty_band=bool(stratify_empty_band),
        include_extended_features=bool(stratify_empty_band),
    )
    omega_card_ops12 = fit_omega_band_card_calibrator(
        student_oof_probs,
        eval_uq_np,
        eval_targets,
        eval_event_ids,
        teacher_matched_reg[0],
        brier_good_cutoff=0.12,
        stratify_empty_band=bool(stratify_empty_band),
        include_extended_features=bool(stratify_empty_band),
    )
    # Write separate byte-bound cache contract container referencing `val_logits_targets.npz`
    np.savez_compressed(
        out_dir / "cal_cache_contract.npz",
        logits=eval_logits_np,
        targets=eval_targets.astype(np.uint8),
        student_uq=eval_uq_np,
        fit_contract_json=np.array(json.dumps(cal_bundle["fit_contract"])),
    )

    fcer_m = cal_bundle["fcer_metrics"]
    min_conf = float(fcer_m["min_calibrated_confidence"])
    report: dict[str, Any] = {
        "schema": "wfd_track3_fcer_dudes_report_v2",
        "test_evaluated": False,
        "uq_target": uq_target,
        "backbone_mode": backbone_mode,
        "decouple_uq_head": bool(decouple_uq_head),
        "dual_uq_heads": bool(dual_uq_heads),
        "stratify_empty_band": bool(stratify_empty_band),
        "split_disjoint": True,
        "num_train_events": len(train_events),
        "num_eval_events": len(eval_events),
        "train_events": train_events,
        "eval_events": eval_events,
        "distill_loss": last_loss,
        "teacher_ensemble_fcer": teacher_eval_fcer,
        "teacher_entropy_fcer": teacher_entropy_fcer,
        "student_raw_fcer": student_fcer_raw,
        "student_calibrated": cal_bundle,
        "matched_masks": matched_reports,
        "omega_band_card_calibration": omega_card,
        "omega_band_card_calibration_r012": omega_card_ops12,
        "teacher_vs_student_matched_brier_delta": matched_reports["matched_teacher_fcer"][
            "student_vs_teacher_brier_delta"
        ],
        "teacher_vs_student_brier_delta": float(teacher_eval_fcer["fcer_brier"])
        - float(fcer_m["fcer_brier"]),
        # True abstention test: legacy uncertainty_calibration_v1 had min_conf=0.6990 > abstain_below=0.45
        "breaks_legacy_0699_floor": bool(min_conf < 0.45),
    }
    (out_dir / "TRACK3_FCER_DUDES_REPORT.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train & calibrate Track 3 FCER + DUDES")
    parser.add_argument("--ensemble-npz", type=Path, default=None)
    parser.add_argument("--from-val-npzs", nargs="*", type=Path, default=())
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "track3_fcer_dudes")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--uq-target", choices=("mi", "total_entropy", "hybrid"), default="mi")
    parser.add_argument("--backbone-mode", choices=("compact", "rich"), default="compact")
    parser.add_argument("--backbone-width", type=int, default=48)
    parser.add_argument("--no-decouple-uq-head", action="store_true")
    parser.add_argument("--dual-uq-heads", action="store_true")
    parser.add_argument("--stratify-empty-band", action="store_true")
    parser.add_argument("--brier-good-cutoff", type=float, default=0.08)
    parser.add_argument("--w-rank", type=float, default=0.0)
    parser.add_argument("--w-gt-bce", type=float, default=0.0)
    parser.add_argument("--w-epistemic", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.from_val_npzs and len(args.from_val_npzs) >= 2:
        features, member_logits, targets, events = load_ensemble_from_val_npzs(args.from_val_npzs)
    elif args.ensemble_npz is not None and not args.synthetic_smoke:
        arr = np.load(args.ensemble_npz, allow_pickle=False)
        features = arr["features"]
        member_logits = arr["member_logits"]
        targets = arr["targets"]
        events = [str(e) for e in arr["event_ids"]]
    elif args.synthetic_smoke:
        rng = np.random.default_rng(args.seed)
        n, h, w = 10, 64, 64
        yy, xx = np.mgrid[:h, :w]
        features = rng.normal(0.0, 1.0, size=(n, 12, h, w)).astype(np.float32)
        member_logits = np.zeros((3, n, h, w), dtype=np.float32)
        targets = np.zeros((n, h, w), dtype=bool)
        events = []
        for i in range(n):
            r = np.sqrt((xx - 32) ** 2 + (yy - 32) ** 2)
            base_z = (10.0 - r) * 0.45
            features[i, 0] = base_z
            for m_idx in range(3):
                member_logits[m_idx, i] = base_z + rng.normal(0.0, 0.35, size=(h, w))
            targets[i] = (r + rng.normal(0.0, 0.5, size=(h, w))) <= 10.0
            events.append(f"ev_{i % 5}")
    else:
        raise ValueError("Pass --ensemble-npz, 2+ --from-val-npzs, or --synthetic-smoke")

    report = run_dudes_calibration(
        features,
        member_logits,
        targets,
        events,
        args.out_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
        uq_target=args.uq_target,
        backbone_mode=args.backbone_mode,
        backbone_width=args.backbone_width,
        decouple_uq_head=not args.no_decouple_uq_head,
        dual_uq_heads=args.dual_uq_heads,
        stratify_empty_band=args.stratify_empty_band,
        brier_good_cutoff=args.brier_good_cutoff,
        w_rank=args.w_rank,
        w_gt_bce=args.w_gt_bce,
        w_epistemic=args.w_epistemic,
    )
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
