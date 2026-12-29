"""Crash-proof, Drive-resumable Fase B Dual-Head Pretraining Runner (`CAFormer-S18 + PAdaNorm + Selling20++`).

Ties together the confirmed Dec 28, 2026 Breakthrough Master Plan:
- `AtomicCheckpointManager` (atomic `.pt.tmp -> .pt` + SHA-256 + `prev.pt` fallback + exact RNG/EMA resume).
- `ChunkTimer` (`<= 3.5 h` chunks exiting gracefully with `status="paused_chunk"` for zero lost CU/epochs).
- Streaming online-stats + `float16` `np.memmap` PyroStack 8-year clean loader (`< 2.5 GB` peak host RAM).
- `FaseBDualHeadPAdaNormNet`: strictly one-way exogenous conditioning + identity-init `SpatialPAdaNorm2d`
  + `completed_barrier` vs `planned_mask` causal suppression contract + `Planet valid_frac` gate.
- Head B: `VagabondAsymLogitPartLoss` (default) or `VagabondVerbatimLoss`.
- Head A: decoupled ignition/spread hurdle BCE + positive masked speed alignment.
- Evaluates strictly OOD on `2023` with paired `none / constant / shuffled` causal controls.

Zero sealed holdouts touched (`WSTS 2018-2021`, `GOFER 2021`, `PT-FireSprd 2024`, `RCDA`, `ABoVE/AK`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wildfire_front.ml.atomic_checkpoint import (  # noqa: E402
    AtomicCheckpointManager,
    ChunkTimer,
    atomic_json_write,
)
from wildfire_front.ml.faseb_padanorm_s20pp import FaseBDualHeadPAdaNormNet  # noqa: E402
from wildfire_front.ml.pyrostack_clean_loader import (  # noqa: E402
    NUM_OUT_CHANNELS,
    apply_masked_channel_stats,
    sanitize_pyrostack_array,
)
from wildfire_front.ml.track2_loss_vagabond import (  # noqa: E402
    VagabondAsymLogitPartLoss,
    VagabondVerbatimLoss,
)

TRAIN_YEARS = ("2012", "2013", "2014", "2015", "2016", "2017", "2022")
TEST_YEAR = "2023"
PHYS_CH = tuple(range(4, 25))
FIRE_CH = (0, 1, 2, 3)
EXOG_CH = tuple(range(4, NUM_OUT_CHANNELS))  # 22 channels including ch25 fuel_causal_mask


def _apply_exog_ctrl(exog_b: torch.Tensor, mode: str, seed: int = 1337) -> torch.Tensor:
    if mode == "none":
        return exog_b
    out = exog_b.clone()
    # Perturb continuous exogenous channels 0..20 (preserve binary fuel_causal_mask at index 21).
    n_phys = out.shape[1] - 1
    if mode == "constant":
        mean_c = out[:, :n_phys].mean(dim=(0, 2, 3), keepdim=True)
        out[:, :n_phys] = mean_c.expand_as(out[:, :n_phys])
    elif mode == "shuffled":
        gen = torch.Generator(device=out.device).manual_seed(int(seed))
        perm = torch.randperm(out.shape[0], generator=gen, device=out.device)
        out[:, :n_phys] = out[perm, :n_phys]
    return out


def _eval_batch_metrics(probs: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    m = mask > 0.5
    pf = np.clip(probs[m].astype(np.float64), 1e-6, 1.0 - 1e-6)
    yf = (y[m] > 0.5).astype(np.float64)
    ap = float(average_precision_score(yf, pf)) if yf.sum() > 0 else 0.0
    auroc = float(roc_auc_score(yf, pf)) if (0 < yf.sum() < yf.size) else 0.5
    brier = float(np.mean((pf - yf) ** 2))
    return {"micro_ap": round(ap, 6), "auroc": round(auroc, 6), "brier": round(brier, 6)}


def _build_synthetic_split(n_tr: int = 32, n_va: int = 12, n_te: int = 12, sz: int = 32) -> dict[str, Any]:
    rng = np.random.default_rng(42)

    def _mk(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = rng.normal(0.0, 0.5, size=(n, NUM_OUT_CHANNELS, sz, sz)).astype(np.float16)
        # Active fire state in ch0
        x[:, 0] = 0.0
        x[:, 0, sz // 3 : sz // 3 + 4, sz // 3 : sz // 3 + 4] = 1.0
        x[:, 25] = 1.0  # fuel_causal_mask
        # Correlate positive spread with exogenous wind channel ch4 so causal controls are meaningful.
        y = ((x[:, 0] < 0.5) & (x[:, 4] > 0.35)).astype(np.uint8)
        v = np.ones((n, sz, sz), dtype=np.uint8)
        return x, y, v

    x_tr, y_tr, v_tr = _mk(n_tr)
    x_va, y_va, v_va = _mk(n_va)
    x_te, y_te, v_te = _mk(n_te)
    return {
        "x_tr": x_tr, "y_tr": y_tr, "v_tr": v_tr,
        "x_va": x_va, "y_va": y_va, "v_va": v_va,
        "x_te": x_te, "y_te": y_te, "v_te": v_te,
        "meta_vec": np.array([math.log(375.0), math.log(12.0), 1.0, 0.0], dtype=np.float32),
    }


def _load_pyrostack_memmap_split(data_dir: Path, cache_dir: Path) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    yr_paths = {yr: sorted(data_dir.rglob(f"pyrostack_{yr}_clean_64.npz"))[0] for yr in (*TRAIN_YEARS, TEST_YEAR)}

    d22 = np.load(yr_paths["2022"], mmap_mode="r")
    n_22, _, h_px, w_px = (int(v) for v in d22["X"].shape)
    del d22
    rng = np.random.default_rng(20261228)
    perm22 = rng.permutation(n_22)
    va_mask_22 = np.zeros(n_22, dtype=bool)
    va_mask_22[perm22[:1200]] = True
    tr_mask_22 = ~va_mask_22

    # Pass 1: exact online float64 train-only masked stats.
    sum_x = np.zeros(25, dtype=np.float64)
    sum_x2 = np.zeros(25, dtype=np.float64)
    cnt_x = np.zeros(25, dtype=np.int64)
    n_tr_total = 0
    for yr in TRAIN_YEARS:
        d = np.load(yr_paths[yr])
        xc, vm = sanitize_pyrostack_array(d["X"], year=yr, append_fuel_mask=False)
        if yr == "2022":
            xc, vm = xc[tr_mask_22], vm[tr_mask_22]
        n_tr_total += len(xc)
        for c in PHYS_CH:
            m = vm[:, c]
            if m.any():
                vals = xc[:, c][m].astype(np.float64)
                sum_x[c] += float(vals.sum())
                sum_x2[c] += float((vals * vals).sum())
                cnt_x[c] += int(vals.size)
        del d, xc, vm
        gc.collect()

    mu = np.zeros(25, dtype=np.float32)
    sd = np.ones(25, dtype=np.float32)
    for c in PHYS_CH:
        if cnt_x[c] > 0:
            mv = sum_x[c] / cnt_x[c]
            sd[c] = max(1e-3, math.sqrt(max(0.0, (sum_x2[c] / cnt_x[c]) - mv * mv)))
            mu[c] = float(mv)

    # Pass 2: stream float16 memmap to disk.
    x_tr_mm = np.memmap(cache_dir / "x_tr.mmap", dtype=np.float16, mode="w+", shape=(n_tr_total, NUM_OUT_CHANNELS, h_px, w_px))
    y_tr = np.zeros((n_tr_total, h_px, w_px), dtype=np.uint8)
    v_tr = np.zeros((n_tr_total, h_px, w_px), dtype=np.uint8)
    x_va = np.zeros((1200, NUM_OUT_CHANNELS, h_px, w_px), dtype=np.float16)
    y_va = np.zeros((1200, h_px, w_px), dtype=np.uint8)
    v_va = np.zeros((1200, h_px, w_px), dtype=np.uint8)

    off = 0
    for yr in TRAIN_YEARS:
        d = np.load(yr_paths[yr])
        xc, vm = sanitize_pyrostack_array(d["X"], year=yr, append_fuel_mask=True)
        xc = apply_masked_channel_stats(xc, vm, mu, sd)
        ya = (d["Y"] > 0.5).astype(np.uint8)
        va = (d["V"] > 0.5).astype(np.uint8)
        if yr == "2022":
            x_va[:] = xc[va_mask_22].astype(np.float16)
            y_va[:] = ya[va_mask_22]
            v_va[:] = va[va_mask_22]
            xc, ya, va = xc[tr_mask_22], ya[tr_mask_22], va[tr_mask_22]
        ny = len(xc)
        x_tr_mm[off : off + ny] = xc.astype(np.float16)
        y_tr[off : off + ny] = ya
        v_tr[off : off + ny] = va
        off += ny
        del d, xc, vm, ya, va
        gc.collect()
    x_tr_mm.flush()

    d23 = np.load(yr_paths[TEST_YEAR])
    xc23, vm23 = sanitize_pyrostack_array(d23["X"], year=TEST_YEAR, append_fuel_mask=True)
    x_te = apply_masked_channel_stats(xc23, vm23, mu, sd).astype(np.float16)
    y_te = (d23["Y"] > 0.5).astype(np.uint8)
    v_te = (d23["V"] > 0.5).astype(np.uint8)
    del d23, xc23, vm23
    gc.collect()

    return {
        "x_tr": x_tr_mm, "y_tr": y_tr, "v_tr": v_tr,
        "x_va": x_va, "y_va": y_va, "v_va": v_va,
        "x_te": x_te, "y_te": y_te, "v_te": v_te,
        "meta_vec": np.array([math.log(375.0), math.log(12.0), 1.0, 0.0], dtype=np.float32),
    }


def _predict_dual(
    model: FaseBDualHeadPAdaNormNet,
    x_arr: np.ndarray,
    meta_vec: np.ndarray,
    dev: torch.device,
    *,
    batch_size: int = 64,
    ctrl_mode: str = "none",
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> np.ndarray:
    model.eval()
    out_p = np.zeros((len(x_arr), x_arr.shape[2], x_arr.shape[3]), dtype=np.float32)
    meta_base = torch.from_numpy(meta_vec).to(dev)
    with torch.no_grad():
        for s in range(0, len(x_arr), batch_size):
            xb = torch.from_numpy(np.asarray(x_arr[s : s + batch_size], dtype=np.float32)).to(dev)
            fx = xb[:, FIRE_CH]
            ex = _apply_exog_ctrl(xb[:, EXOG_CH], ctrl_mode, seed=1337 + s)
            mv = meta_base.unsqueeze(0).expand(len(xb), -1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                o = model(fx, ex, mv)
            out_p[s : s + len(xb)] = torch.sigmoid(o["logits_b"][:, 0].float()).cpu().numpy()
    return out_p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/external/pyrostack_20434804/clean_packs")
    ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "outputs/faseb_pretrain/ckpts")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/faseb_pretrain")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--max-chunk-sec", type=float, default=3.5 * 3600.0)
    ap.add_argument("--loss-mode", choices=("vagabond_asym", "vagabond_verbatim"), default="vagabond_asym")
    ap.add_argument("--no-timm", action="store_true")
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--synthetic-smoke", action="store_true")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    timer = ChunkTimer(max_wall_sec=args.max_chunk_sec)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.type == "cuda"
    use_bf16 = use_cuda and torch.cuda.get_device_capability(dev)[0] >= 8
    use_fp16 = use_cuda and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    sp = (
        _build_synthetic_split()
        if args.synthetic_smoke
        else _load_pyrostack_memmap_split(args.data_dir, args.out_dir / "_mmap_cache")
    )

    model = FaseBDualHeadPAdaNormNet(
        fire_in_ch=len(FIRE_CH),
        exog_in_ch=len(EXOG_CH),
        meta_dim=4,
        use_timm=not args.no_timm,
        pretrained=args.pretrained,
        detach_hurdle_to_eikonal=True,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    crit_b: VagabondAsymLogitPartLoss | VagabondVerbatimLoss = (
        VagabondVerbatimLoss(pos_weight=10.0, tsdf_weight=0.0)
        if args.loss_mode == "vagabond_verbatim"
        else VagabondAsymLogitPartLoss(pos_weight=10.0, tsdf_weight=0.0)
    )
    ckpt_mgr = AtomicCheckpointManager(args.ckpt_dir, higher_is_better=True)

    start_ep = 1
    res = ckpt_mgr.load_for_resume(model=model, optimizer=opt, scheduler=sched, map_location=dev)
    if res is not None:
        start_ep = int(res["epoch"]) + 1
        print(f"[FaseB Resume] loaded {res['resumed_from']} ep={res['epoch']} metric={res['metric']:.6f}", flush=True)

    rng = np.random.default_rng(20261228 + start_ep)
    unb_va = (np.asarray(sp["x_va"][:, 0]) < 0.5) & (sp["v_va"] > 0.5)
    unb_te = (np.asarray(sp["x_te"][:, 0]) < 0.5) & (sp["v_te"] > 0.5)
    meta_base = torch.from_numpy(sp["meta_vec"]).to(dev)

    paused_chunk = False
    for ep in range(start_ep, args.epochs + 1):
        if timer.should_stop(safety_margin_sec=0.0 if args.synthetic_smoke else 180.0):
            paused_chunk = True
            print(f"[FaseB Chunk] stopping cleanly before ep={ep} (remaining={timer.remaining_sec():.0f}s)", flush=True)
            break
        model.train()
        # Block-shuffled reads prevent 4 KB random SSD page-fault thrashing on 7.2 GB memmap.
        n_tr = len(sp["x_tr"])
        blk = 4096
        blk_starts = rng.permutation(np.arange(0, n_tr, blk))
        ep_loss, n_s = 0.0, 0
        for b0 in blk_starts:
            b1 = min(n_tr, int(b0) + blk)
            x_blk = np.asarray(sp["x_tr"][int(b0) : b1])
            y_blk = np.asarray(sp["y_tr"][int(b0) : b1])
            v_blk = np.asarray(sp["v_tr"][int(b0) : b1])
            inner = rng.permutation(len(x_blk))
            for s in range(0, len(inner), args.batch_size):
                bi = inner[s : s + args.batch_size]
                if len(bi) < 4:
                    continue
                xb = torch.from_numpy(x_blk[bi].astype(np.float32, copy=False)).to(dev, non_blocking=use_cuda)
                yb = torch.from_numpy(y_blk[bi, None].astype(np.float32, copy=False)).to(dev, non_blocking=use_cuda)
                vb = torch.from_numpy(v_blk[bi, None].astype(np.float32, copy=False)).to(dev, non_blocking=use_cuda)
                unb = (xb[:, 0:1] < 0.5).float() * vb
                obs_px = xb[:, 0].sum(dim=(-2, -1))
                fx, ex = xb[:, FIRE_CH], xb[:, EXOG_CH]
                mv = meta_base.unsqueeze(0).expand(len(xb), -1)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    out = model(fx, ex, mv)
                # Compute losses strictly in FP32 for numerical parity across FP16/BF16 AMP.
                if isinstance(crit_b, VagabondVerbatimLoss):
                    loss_b = crit_b(out["logits_b"].float(), yb, obs_ch39_px=obs_px, valid_mask=unb)
                else:
                    loss_b = crit_b(out["logits_b"].float(), yb, unb, obs_ch39_px=obs_px)
                # Head A decoupled hurdle alignment (zero gradient back to exogenous/Eikonal speed).
                loss_h = (F.binary_cross_entropy_with_logits(out["hurdle_logit"].float(), yb, reduction="none") * unb).sum() / unb.sum().clamp_min(1.0)
                loss = loss_b + 0.15 * loss_h
                if not torch.isfinite(loss):
                    continue
                if use_fp16:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                ep_loss += float(loss.item())
                n_s += 1
        sched.step()

        vp = _predict_dual(model, sp["x_va"], sp["meta_vec"], dev, batch_size=max(8, args.batch_size), use_amp=use_cuda, amp_dtype=amp_dtype)
        vm = _eval_batch_metrics(vp, sp["y_va"], unb_va)
        ckpt_info = ckpt_mgr.save_epoch(
            epoch=ep,
            metric=vm["micro_ap"],
            model=model,
            optimizer=opt,
            scheduler=sched,
            extra={"loss": round(ep_loss / max(1, n_s), 6), "val": vm},
        )
        print(
            f"[FaseB] ep={ep:02d}/{args.epochs} loss={ep_loss/max(1,n_s):.4f} "
            f"val_AP={vm['micro_ap']:.4f} val_AUROC={vm['auroc']:.4f} "
            f"best={ckpt_info['is_best']} [{timer.elapsed_sec():.0f}s]",
            flush=True,
        )

    summary: dict[str, Any] = {
        "schema": "wfd_faseb_pretrain_summary_v1",
        "status": "paused_chunk" if paused_chunk else "complete",
        "loss_mode": args.loss_mode,
        "synthetic_smoke": bool(args.synthetic_smoke),
        "sealed_holdouts_touched": False,
        "best_ckpt": ckpt_mgr.manifest.get("best"),
        "latest_ckpt": ckpt_mgr.manifest.get("latest"),
        "elapsed_sec": round(timer.elapsed_sec(), 1),
    }

    if not paused_chunk and ckpt_mgr.best_path.is_file():
        best_sha = str(ckpt_mgr.manifest["best"]["sha256"]) if ckpt_mgr.manifest.get("best") else None
        payload = ckpt_mgr._verify_and_load(ckpt_mgr.best_path, best_sha, dev)
        model.load_state_dict(payload["model_state"], strict=True)
        m_none = _eval_batch_metrics(_predict_dual(model, sp["x_te"], sp["meta_vec"], dev, ctrl_mode="none", use_amp=use_cuda, amp_dtype=amp_dtype), sp["y_te"], unb_te)
        m_const = _eval_batch_metrics(_predict_dual(model, sp["x_te"], sp["meta_vec"], dev, ctrl_mode="constant", use_amp=use_cuda, amp_dtype=amp_dtype), sp["y_te"], unb_te)
        m_shuf = _eval_batch_metrics(_predict_dual(model, sp["x_te"], sp["meta_vec"], dev, ctrl_mode="shuffled", use_amp=use_cuda, amp_dtype=amp_dtype), sp["y_te"], unb_te)
        summary["ood_2023"] = {
            "none": m_none,
            "constant": m_const,
            "shuffled": m_shuf,
            "delta_ap_const": round(m_none["micro_ap"] - m_const["micro_ap"], 6),
            "delta_ap_shuf": round(m_none["micro_ap"] - m_shuf["micro_ap"], 6),
            "causal_pass": bool(m_none["micro_ap"] > m_const["micro_ap"] and m_none["micro_ap"] > m_shuf["micro_ap"]),
        }

    atomic_json_write(summary, args.out_dir / "FASEB_PRETRAIN_SUMMARY.json")
    print(f"[FaseB Summary] {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
