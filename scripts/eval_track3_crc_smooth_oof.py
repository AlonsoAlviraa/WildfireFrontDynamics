"""Evaluate Smooth Sample-Size-Invariant UQ Recalibration + Tie-Safe CRC on real Track 3 OOF.

Runs strictly on event-disjoint 5-fold CV over real `VAL 2020` 4-member logits (`track3_f0_4member.npz`,
ZERO sealed 2021 access) on CPU (`0 CU`), evaluating BOTH:
1. FCER predicted boundary band (`0.05 <= p_ens <= 0.95`)
2. Prediction-independent GT `r=6` boundary band (`binary_dilation(y, 6) ^ binary_erosion(y, 6)`)

Writes verified JSON report to `outputs/track3_crc_smooth/TRACK3_CRC_SMOOTH_OOF_SUMMARY.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wildfire_front.ml.track3_crc_smooth import (  # noqa: E402
    _binary_entropy,
    _sigmoid,
    apply_smooth_pixel_recalibrator,
    compute_ece,
    extract_event_risk_features,
    fit_smooth_event_risk_scorer,
    fit_smooth_pixel_recalibrator,
    fit_tie_safe_crc_threshold,
    score_event_risk,
)


def _gt_r6_band(y_3d: np.ndarray, radius: int = 6) -> np.ndarray:
    out = np.zeros_like(y_3d, dtype=bool)
    for i in range(len(y_3d)):
        ym = y_3d[i] > 0
        if ym.any():
            out[i] = binary_dilation(ym, iterations=radius) ^ binary_erosion(ym, iterations=radius)
    return out


def _pixel_metrics(probs: np.ndarray, targets: np.ndarray, u_score: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    m = mask.astype(bool)
    p = np.clip(probs[m].astype(np.float64), 1e-6, 1.0 - 1e-6)
    y = (targets[m] > 0).astype(np.float64)
    u = u_score[m].astype(np.float64)
    err = ((p >= 0.5).astype(np.float64) != y).astype(np.float64)
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    ece = compute_ece(p, y)
    auroc = float(roc_auc_score(err, u)) if (0 < err.sum() < err.size) else 0.5
    auprc = float(average_precision_score(err, u)) if (0 < err.sum() < err.size) else 0.0
    return {
        "brier": round(brier, 6),
        "nll": round(nll, 6),
        "ece": round(ece, 6),
        "auroc": round(auroc, 6),
        "auprc": round(auprc, 6),
        "n_pixels": int(m.sum()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=ROOT / "scratch/track3_k2k3_bundle/track3_f0_4member.npz")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/track3_crc_smooth/TRACK3_CRC_SMOOTH_OOF_SUMMARY.json")
    ap.add_argument("--k-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    data = np.load(args.npz, allow_pickle=True)
    member_logits = data["member_logits"].astype(np.float32)  # (4, N, H, W)
    targets = (data["targets"] > 0).astype(np.uint8)          # (N, H, W)
    event_ids = np.asarray([str(e) for e in data["event_ids"]])
    if any("2021" in e for e in event_ids):
        raise RuntimeError("SEALED 2021 GUARD VIOLATION in Track 3 OOF NPZ!")

    # Compute 4-member ensemble mean logit, member0 single-pass, and MI + total entropy UQ.
    p_members = _sigmoid(member_logits)                       # (4, N, H, W)
    p_ens = p_members.mean(axis=0).astype(np.float32)
    z_ens = np.log(np.clip(p_ens, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - p_ens, 1e-6, 1.0 - 1e-6)).astype(np.float32)
    p_m0 = p_members[0].astype(np.float32)

    tot_ent = _binary_entropy(p_ens).astype(np.float32)
    mean_ent = _binary_entropy(p_members).mean(axis=0).astype(np.float32)
    mi = np.maximum(tot_ent - mean_ent, 0.0).astype(np.float32)
    u_comb = (0.70 * tot_ent + 0.30 * mi).astype(np.float32)

    fcer_mask = (p_ens >= 0.05) & (p_ens <= 0.95)
    gt_r6_mask = _gt_r6_band(targets, radius=6)

    uniq_ev = sorted(set(event_ids.tolist()))
    rng = np.random.default_rng(args.seed)
    perm_ev = rng.permutation(len(uniq_ev))
    ev_to_fold = {uniq_ev[idx]: int(k % args.k_folds) for k, idx in enumerate(perm_ev)}
    sample_folds = np.array([ev_to_fold[e] for e in event_ids], dtype=np.int32)

    p_cal_oof = np.zeros_like(p_ens, dtype=np.float32)
    fold_params: list[dict[str, Any]] = []

    for f in range(args.k_folds):
        tr = (sample_folds != f) & fcer_mask[:, None, None].any(axis=(1, 2))
        te = sample_folds == f
        tr_m = tr[:, None, None] & fcer_mask
        params = fit_smooth_pixel_recalibrator(z_ens[tr_m], u_comb[tr_m], targets[tr_m], seed=args.seed + f)
        p_cal_oof[te] = apply_smooth_pixel_recalibrator(z_ens[te], u_comb[te], params).astype(np.float32)
        fold_params.append({
            "fold": f,
            "scale_a": round(params.scale_a, 5),
            "bias_b": round(params.bias_b, 5),
            "u_damp_c": round(params.u_damp_c, 5),
            "n_train_pixels": params.n_train_pixels,
        })

    u_cal_ent = _binary_entropy(p_cal_oof).astype(np.float32)
    u_cal_score = (0.65 * u_cal_ent + 0.35 * mi).astype(np.float32)

    # Event-level OOF CRC evaluation (strictly event-disjoint 5-fold cross-fitting).
    ev_list: list[str] = []
    ev_fold_arr: list[int] = []
    ev_feats: list[np.ndarray] = []
    ev_briers_raw: list[float] = []
    ev_briers_cal: list[float] = []
    for ev in uniq_ev:
        idx = event_ids == ev
        bm = fcer_mask[idx]
        if not bm.any():
            continue
        ev_list.append(ev)
        ev_fold_arr.append(ev_to_fold[ev])
        ev_feats.append(extract_event_risk_features(p_cal_oof[idx], u_cal_score[idx], bm))
        y_ev = targets[idx][bm].astype(np.float64)
        ev_briers_raw.append(float(np.mean((p_ens[idx][bm] - y_ev) ** 2)))
        ev_briers_cal.append(float(np.mean((p_cal_oof[idx][bm] - y_ev) ** 2)))

    x_ev = np.stack(ev_feats, axis=0)
    b_raw = np.asarray(ev_briers_raw, dtype=np.float64)
    b_cal = np.asarray(ev_briers_cal, dtype=np.float64)
    f_ev = np.asarray(ev_fold_arr, dtype=np.int32)

    crc_results: dict[str, Any] = {}
    for alpha in (0.054, 0.040):
        oof_retained = np.zeros(len(ev_list), dtype=bool)
        for f in range(args.k_folds):
            tr_e = f_ev != f
            te_e = f_ev == f
            w, mu, sd, y_bar = fit_smooth_event_risk_scorer(x_ev[tr_e], b_cal[tr_e])
            cal_sc = score_event_risk(x_ev[tr_e], w, mu, sd, y_bar)
            te_sc = score_event_risk(x_ev[te_e], w, mu, sd, y_bar)
            thr = fit_tie_safe_crc_threshold(cal_sc, b_cal[tr_e], alpha=alpha, b_max=0.25)
            oof_retained[te_e] = te_sc <= thr.lam_threshold
        abst = float(1.0 - oof_retained.mean())
        ret_brier = float(b_cal[oof_retained].mean()) if oof_retained.any() else 0.0
        crc_results[f"alpha_{alpha:.3f}"] = {
            "oof_abstention_rate": round(abst, 6),
            "oof_retained_events": int(oof_retained.sum()),
            "oof_total_events": int(len(ev_list)),
            "oof_retained_brier": round(ret_brier, 6),
            "meets_alpha_empirical": bool(ret_brier <= alpha),
        }

    # Worst-quartile event monotonicity check.
    q75 = float(np.quantile(b_raw, 0.75))
    wq = b_raw >= q75
    wq_raw = float(b_raw[wq].mean())
    wq_cal = float(b_cal[wq].mean())

    report = {
        "schema": "wfd_track3_crc_smooth_oof_v1",
        "source_npz": str(args.npz),
        "sealed_2021_absent": True,
        "test_evaluated": False,
        "n_samples": int(len(targets)),
        "n_events_total": int(len(uniq_ev)),
        "n_events_with_fcer": int(len(ev_list)),
        "k_folds": int(args.k_folds),
        "fcer_band": {
            "member0_raw": _pixel_metrics(p_m0, targets, _binary_entropy(p_m0), fcer_mask),
            "teacher_4member_raw": _pixel_metrics(p_ens, targets, u_comb, fcer_mask),
            "smooth_recalibrated_oof": _pixel_metrics(p_cal_oof, targets, u_cal_score, fcer_mask),
        },
        "gt_r6_band": {
            "member0_raw": _pixel_metrics(p_m0, targets, _binary_entropy(p_m0), gt_r6_mask),
            "teacher_4member_raw": _pixel_metrics(p_ens, targets, u_comb, gt_r6_mask),
            "smooth_recalibrated_oof": _pixel_metrics(p_cal_oof, targets, u_cal_score, gt_r6_mask),
        },
        "crc_oof_selective": crc_results,
        "worst_quartile_event_brier": {
            "raw_mean": round(wq_raw, 6),
            "cal_mean": round(wq_cal, 6),
            "improved_or_equal": bool(wq_cal <= wq_raw + 1e-6),
        },
        "fold_recalibrator_params": fold_params,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
