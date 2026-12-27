"""Fixed PyroStack 8-year real-wildfire OOD benchmark & foundation pretraining runner.

Trains on strictly disjoint clean CONUS years `2012-2017 + 2022` (35,033 pairs,
with LF2020 static fuels strictly ZEROED in 2012-2017 and explicit `fuel_causal_mask`)
and evaluates strictly OOD on `2023` (5,475 pairs, 263 fires) with paired `none / constant / shuffled`
causal controls.

Fixes ALL 3 bugs diagnosed in `wfd-pyrostack-2022-2023-bench` (Dec 27, 2026):
1. Masks `-9968/-9840/-10000` ERA5/LANDFIRE nodata sentinels STRICTLY BEFORE train-only stats.
2. Fits prior-centered Platt STRICTLY on unburned valid pixels (`farea_prev < 0.5`) with guarded
   slope `a in [0.6, 3.0]` and reports BOTH raw-threshold and Platt metrics so AR never collapses.
3. Passes raw physical `wind_xy` and NON-NEGATIVE `slope_xy` to `RandersHurdleNBNet` (PDE).

Zero sealed holdouts touched (`WSTS 2018-2021`, `GOFER 2021`, `PT-FireSprd 2024`, `ABoVE/AK`).
"""

from __future__ import annotations

import gc
import json
import math
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wildfire_front.ml.pyrostack_clean_loader import (  # noqa: E402
    NUM_OUT_CHANNELS,
    apply_masked_channel_stats,
    extract_raw_physics_vectors,
    sanitize_pyrostack_array,
)

TRAIN_YEARS = ("2012", "2013", "2014", "2015", "2016", "2017", "2022")
TEST_YEAR = "2023"
PHYS_CH = tuple(range(4, 25))  # exclude fire state (0..3) and fuel_causal_mask (25)


def eval_probs(probs: np.ndarray, y: np.ndarray, mask: np.ndarray, tau: float = 0.5) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    m = mask > 0.5
    pf = np.clip(probs[m].astype(np.float64), 1e-6, 1.0 - 1e-6)
    yf = y[m].astype(np.float64)
    ap = float(average_precision_score(yf, pf)) if yf.sum() > 0 else 0.0
    auroc = float(roc_auc_score(yf, pf)) if (0 < yf.sum() < yf.size) else 0.5
    brier = float(np.mean((pf - yf) ** 2))
    pr = pf >= tau
    tp = float((pr & (yf > 0.5)).sum())
    pa = float(pr.sum())
    pos = float(yf.sum())
    return {
        "micro_ap": round(ap, 6),
        "auroc": round(auroc, 6),
        "brier": round(brier, 6),
        "f1": round((2.0 * tp) / max(1.0, pa + pos), 6),
        "iou": round(tp / max(1.0, pa + pos - tp), 6),
        "ar": round(pa / max(1.0, pos), 4),
        "tau": round(float(tau), 4),
    }


def fit_unburned_platt_and_tau(
    val_logits: np.ndarray,
    val_y: np.ndarray,
    val_unburned_mask: np.ndarray,
) -> tuple[float, float, float, float]:
    """Fit guarded prior-centered Platt strictly on unburned valid pixels; also return raw F1-AR tau."""
    from scipy.optimize import minimize

    m = val_unburned_mask > 0.5
    z = np.clip(val_logits[m].astype(np.float64), -35.0, 35.0)
    y = (val_y[m] > 0.5).astype(np.float64)
    pi = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    p_raw_arr = 1.0 / (1.0 + np.exp(-z))
    p_raw = float(np.clip(p_raw_arr.mean(), 1e-6, 1.0 - 1e-6))
    b0 = float(np.clip(math.log(pi / (1.0 - pi)) - math.log(p_raw / (1.0 - p_raw)), -8.0, 2.0))

    # Guard slope a >= 0.6 so calibration cannot crush tail logits below decision thresholds.
    def obj(ab: np.ndarray) -> float:
        a, b = float(ab[0]), float(ab[1])
        zz = np.clip(a * z + b, -40.0, 40.0)
        nll = np.maximum(zz, 0.0) - zz * y + np.log1p(np.exp(-np.abs(zz)))
        return float(nll.mean() + 2e-3 * ((a - 1.0) ** 2 + (b - b0) ** 2))

    res = minimize(obj, np.array([1.0, b0]), bounds=[(0.6, 3.0), (-8.0, 4.0)], method="L-BFGS-B")
    a_s, b_s = float(res.x[0]), float(res.x[1])
    p_cal = 1.0 / (1.0 + np.exp(-np.clip(a_s * z + b_s, -35.0, 35.0)))

    def _pick_tau(p_vec: np.ndarray) -> float:
        # Target F1 inside balanced area-ratio band [0.80, 1.30] using empirical quantiles + fine grid.
        pos = float(y.sum())
        qs = np.quantile(p_vec, np.linspace(0.96, 0.999, 32)) if p_vec.size > 100 else np.linspace(0.02, 0.6, 30)
        grid = np.unique(np.concatenate([np.linspace(0.01, 0.50, 50), qs]))
        best_f1, best_t = -1.0, float(np.quantile(p_vec, max(0.5, 1.0 - pi)))
        for t in grid:
            pr = p_vec >= t
            pa = float(pr.sum())
            ar = pa / max(1.0, pos)
            if 0.80 <= ar <= 1.30:
                tp = float((pr & (y > 0.5)).sum())
                f1 = (2.0 * tp) / max(1.0, pa + pos)
                if f1 > best_f1:
                    best_f1, best_t = f1, float(t)
        return best_t

    return a_s, b_s, _pick_tau(p_cal), _pick_tau(p_raw_arr)


def apply_ctrl(x: np.ndarray, mode: str, seed: int = 1337) -> np.ndarray:
    if mode == "none":
        return x
    out = x.copy()
    if mode == "constant":
        out[:, PHYS_CH] = out[:, PHYS_CH].mean(axis=(0, 2, 3), keepdims=True)
    elif mode == "shuffled":
        perm = np.random.default_rng(seed).permutation(len(out))
        out[:, PHYS_CH] = out[perm][:, PHYS_CH]
    return out


def make_timm_unet(backbone: str, in_ch: int = NUM_OUT_CHANNELS):
    import timm
    import torch
    from torch import nn
    from torch.nn import functional as F

    class TimmUNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = timm.create_model(
                backbone, pretrained=True, features_only=True, in_chans=in_ch, out_indices=(0, 1, 2, 3)
            )
            with torch.no_grad():
                feats = self.enc(torch.zeros(1, in_ch, 64, 64))
                chs = [f.shape[1] for f in feats]

            def dec(ci: int, co: int) -> nn.Sequential:
                return nn.Sequential(
                    nn.Conv2d(ci, co, 3, padding=1, bias=False),
                    nn.GroupNorm(min(8, co), co),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(co, co, 3, padding=1, bias=False),
                    nn.GroupNorm(min(8, co), co),
                    nn.SiLU(inplace=True),
                )

            self.d3 = dec(chs[3] + chs[2], 128)
            self.d2 = dec(128 + chs[1], 64)
            self.d1 = dec(64 + chs[0], 48)
            self.skip0 = dec(in_ch, 32)
            self.d0 = dec(48 + 32, 32)
            self.head = nn.Conv2d(32, 1, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            f0, f1, f2, f3 = self.enc(x)
            # CAFormer / MetaFormer timm features_only can emit NHWC — normalize to NCHW cleanly.
            def _nchw(t: torch.Tensor, c_exp: int) -> torch.Tensor:
                if t.ndim == 4 and t.shape[1] != c_exp and t.shape[-1] == c_exp:
                    return t.permute(0, 3, 1, 2).contiguous()
                return t
            f0, f1, f2, f3 = (_nchw(t, c) for t, c in zip((f0, f1, f2, f3), [f0.shape[1], f1.shape[1], f2.shape[1], f3.shape[1]], strict=True))
            g = self.d3(torch.cat([F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], 1))
            g = self.d2(torch.cat([F.interpolate(g, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], 1))
            g = self.d1(torch.cat([F.interpolate(g, size=f0.shape[-2:], mode="bilinear", align_corners=False), f0], 1))
            g = self.d0(torch.cat([F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False), self.skip0(x)], 1))
            return self.head(g)

    return TimmUNet()


def train_unet(
    name: str,
    backbone: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    v_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    v_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    v_te: np.ndarray,
    dev: Any,
    out_root: Path,
    *,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 3e-4,
    use_vagabond: bool = True,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    import torch
    from torch.nn import functional as F

    from wildfire_front.ml.track2_loss_vagabond import VagabondAsymLogitPartLoss
    from wildfire_front.ml.wsts_utae_ar_physics import ModelEMA

    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    model = make_timm_unet(backbone, in_ch=x_tr.shape[1]).to(dev)
    eval_m = make_timm_unet(backbone, in_ch=x_tr.shape[1]).to(dev)
    ema = ModelEMA(model, decay=0.992)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    crit_vag = VagabondAsymLogitPartLoss(pos_weight=10.0, tsdf_weight=0.0).to(dev)
    pos_w = torch.tensor(10.0, device=dev)
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8
    rng = np.random.default_rng(42)
    best_ap = -1.0
    best_p = out_root / f"{name}_best.pt"
    unb_va = (x_va[:, 0] < 0.5) & (v_va > 0.5)
    unb_te = (x_te[:, 0] < 0.5) & (v_te > 0.5)

    def _pred_logits(m: Any, x_arr: np.ndarray) -> np.ndarray:
        m.eval()
        out = np.zeros((len(x_arr), x_arr.shape[2], x_arr.shape[3]), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(x_arr), 96):
                xb = torch.from_numpy(np.asarray(x_arr[s : s + 96], dtype=np.float32)).to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out[s : s + 96] = m(xb)[:, 0].float().cpu().numpy()
        return out

    patience = 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(x_tr))
        ep_l, n_s = 0.0, 0
        for s in range(0, len(perm), batch_size):
            bi = perm[s : s + batch_size]
            if len(bi) < 8:
                continue
            xb = torch.from_numpy(np.asarray(x_tr[bi], dtype=np.float32)).to(dev)
            yb = torch.from_numpy(np.asarray(y_tr[bi, None], dtype=np.float32)).to(dev)
            vb = torch.from_numpy(np.asarray(v_tr[bi, None], dtype=np.float32)).to(dev)
            unb = (xb[:, 0:1] < 0.5).float() * vb
            obs_px = xb[:, 0].sum(dim=(-2, -1))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lg = model(xb)
            if use_vagabond:
                loss = crit_vag(lg, yb, unb, obs_ch39_px=obs_px)
            else:
                bce = F.binary_cross_entropy_with_logits(lg.float(), yb, reduction="none", pos_weight=pos_w)
                loss = (bce * unb).sum() / unb.sum().clamp_min(1.0)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
            ep_l += float(loss.item())
            n_s += 1
        sched.step()
        eval_m.load_state_dict(ema.shadow, strict=True)
        vz = _pred_logits(eval_m, x_va)
        vp = 1.0 / (1.0 + np.exp(-np.clip(vz, -35.0, 35.0)))
        vm = eval_probs(vp, y_va, unb_va, tau=0.5)
        print(f"[{name}] ep={ep:02d}/{epochs} loss={ep_l/max(1,n_s):.4f} val_AP={vm['micro_ap']:.4f} val_AUROC={vm['auroc']:.4f} [{time.perf_counter()-t0:.0f}s]", flush=True)
        if vm["micro_ap"] > best_ap:
            best_ap = vm["micro_ap"]
            torch.save(eval_m.state_dict(), str(best_p))
            patience = 0
        else:
            patience += 1
            if patience >= 4 and ep >= 7:
                print(f"[{name}] early stop at ep={ep} (best_val_AP={best_ap:.4f})", flush=True)
                break

    eval_m.load_state_dict(torch.load(str(best_p), map_location=dev, weights_only=True))
    val_z = _pred_logits(eval_m, x_va)
    a_s, b_s, tau_cal, tau_raw = fit_unburned_platt_and_tau(val_z, y_va, unb_va)

    def _run_ctrl(m_eval: Any, mode: str) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
        tz = _pred_logits(m_eval, apply_ctrl(x_te, mode, seed=1337))
        tp_cal = 1.0 / (1.0 + np.exp(-np.clip(a_s * tz + b_s, -35.0, 35.0)))
        tp_raw = 1.0 / (1.0 + np.exp(-np.clip(tz, -35.0, 35.0)))
        return eval_probs(tp_cal, y_te, unb_te, tau=tau_cal), eval_probs(tp_raw, y_te, unb_te, tau=tau_raw), tz

    m_none, r_none, tz_none = _run_ctrl(eval_m, "none")
    m_const, _, _ = _run_ctrl(eval_m, "constant")
    m_shuf, _, _ = _run_ctrl(eval_m, "shuffled")
    rep = {
        "name": name,
        "backbone": backbone,
        "loss": "vagabond_asym_logit_part" if use_vagabond else "bce_pw10",
        "best_val_ap": round(best_ap, 6),
        "platt": {"a": round(a_s, 4), "b": round(b_s, 4), "tau_cal": round(tau_cal, 4), "tau_raw": round(tau_raw, 4)},
        "test_none_platt": m_none,
        "test_none_raw_tau": r_none,
        "test_constant_platt": m_const,
        "test_shuffled_platt": m_shuf,
        "delta_ap_const": round(m_none["micro_ap"] - m_const["micro_ap"], 6),
        "delta_ap_shuf": round(m_none["micro_ap"] - m_shuf["micro_ap"], 6),
        "causal_pass": bool(m_none["micro_ap"] > m_const["micro_ap"] and m_none["micro_ap"] > m_shuf["micro_ap"]),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"[{name} OOD 2023 DONE] {json.dumps(rep, indent=2)}", flush=True)
    del model, eval_m, ema, opt, sched
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return rep, val_z, tz_none


def train_rh_nbnet_clean(
    x_tr: np.ndarray,
    w_tr: np.ndarray,
    s_tr: np.ndarray,
    y_tr: np.ndarray,
    v_tr: np.ndarray,
    x_va: np.ndarray,
    w_va: np.ndarray,
    s_va: np.ndarray,
    y_va: np.ndarray,
    v_va: np.ndarray,
    x_te: np.ndarray,
    w_te: np.ndarray,
    s_te: np.ndarray,
    y_te: np.ndarray,
    v_te: np.ndarray,
    dev: Any,
    out_root: Path,
    *,
    epochs: int = 12,
    batch_size: int = 48,
    lr: float = 1e-3,
) -> dict[str, Any]:
    import torch

    from wildfire_front.ml.hourly_randers_hurdle import (
        DecoupledRandersHurdleLoss,
        RandersHurdleNBNet,
        RHNBNetSpec,
    )
    from wildfire_front.ml.wsts_utae_ar_physics import ModelEMA

    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    spec = RHNBNetSpec(
        in_channels=x_tr.shape[1],
        base_channels=32,
        horizons=(12.0,),
        tsdf_tau=3.0,
        eikonal_iters=28,
        eikonal_dx=1.0,
        eikonal_t_max=16.0,
        covariate_dropout=0.20,
        physics_feature_channels=PHYS_CH,
    )
    model = RandersHurdleNBNet(spec).to(dev)
    eval_m = RandersHurdleNBNet(spec).to(dev)
    ema = ModelEMA(model, decay=0.992)
    crit = DecoupledRandersHurdleLoss(w_upwind=0.06, hurdle_pos_weight=1.2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    rng = np.random.default_rng(42)
    best_ap = -1.0
    best_p = out_root / "pyro8_rh_nbnet_best.pt"
    unb_va = (x_va[:, 0] < 0.5) & (v_va > 0.5)
    unb_te = (x_te[:, 0] < 0.5) & (v_te > 0.5)

    def _pred_prob(m: Any, xa: np.ndarray, wa: np.ndarray, sa: np.ndarray, va: np.ndarray, ctrl: str) -> np.ndarray:
        m.eval()
        out = np.zeros((len(xa), xa.shape[2], xa.shape[3]), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(xa), 64):
                xb = torch.from_numpy(np.asarray(xa[s : s + 64], dtype=np.float32)).to(dev)
                wb = torch.from_numpy(np.asarray(wa[s : s + 64], dtype=np.float32)).to(dev)
                sb = torch.from_numpy(np.asarray(sa[s : s + 64], dtype=np.float32)).to(dev)
                vb = torch.from_numpy(np.asarray(va[s : s + 64, None], dtype=np.float32)).to(dev)
                cur = (xb[:, 0:1] > 0.5).float()
                cand = (1.0 - cur) * vb
                if ctrl == "constant":
                    wb = wb.mean(dim=(0, 2, 3), keepdim=True).expand_as(wb)
                    sb = sb.mean(dim=(0, 2, 3), keepdim=True).expand_as(sb)
                elif ctrl == "shuffled":
                    p_loc = torch.randperm(wb.shape[0], device=dev)
                    wb, sb = wb[p_loc], sb[p_loc]
                o = m(xb, cur, cand, wind_xy=wb, slope_xy=sb, control_seed=1337 + s, control_mode_override=ctrl)
                out[s : s + 64] = o["marginal_prob"][:, 0].cpu().numpy()
        return out

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(x_tr))
        ep_l, n_s = 0.0, 0
        for s in range(0, len(perm), batch_size):
            bi = perm[s : s + batch_size]
            if len(bi) < 8:
                continue
            xb = torch.from_numpy(np.asarray(x_tr[bi], dtype=np.float32)).to(dev)
            wb = torch.from_numpy(np.asarray(w_tr[bi], dtype=np.float32)).to(dev)
            sb = torch.from_numpy(np.asarray(s_tr[bi], dtype=np.float32)).to(dev)
            yb = torch.from_numpy(np.asarray(y_tr[bi, None], dtype=np.float32)).to(dev)
            vb = torch.from_numpy(np.asarray(v_tr[bi, None], dtype=np.float32)).to(dev)
            cur = (xb[:, 0:1] > 0.5).float()
            cand = (1.0 - cur) * vb
            opt.zero_grad(set_to_none=True)
            o = model(xb, cur, cand, wind_xy=wb, slope_xy=sb, control_seed=ep * 1000 + s)
            loss = crit(o, yb, cand, wind_xy=wb, slope_xy=sb)["total"]
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
            ep_l += float(loss.item())
            n_s += 1
        sched.step()
        eval_m.load_state_dict(ema.shadow, strict=True)
        vm = eval_probs(_pred_prob(eval_m, x_va, w_va, s_va, v_va, "none"), y_va, unb_va, tau=0.35)
        print(f"[rh_nbnet_clean] ep={ep:02d}/{epochs} loss={ep_l/max(1,n_s):.4f} val_AP={vm['micro_ap']:.4f} val_AUROC={vm['auroc']:.4f} val_IoU={vm['iou']:.4f} [{time.perf_counter()-t0:.0f}s]", flush=True)
        if vm["micro_ap"] > best_ap:
            best_ap = vm["micro_ap"]
            torch.save(eval_m.state_dict(), str(best_p))

    eval_m.load_state_dict(torch.load(str(best_p), map_location=dev, weights_only=True))
    vp = _pred_prob(eval_m, x_va, w_va, s_va, v_va, "none")
    best_t, best_f1 = 0.35, -1.0
    for t in np.linspace(0.05, 0.70, 66):
        m = eval_probs(vp, y_va, unb_va, tau=float(t))
        if m["f1"] > best_f1 and 0.75 <= m["ar"] <= 1.35:
            best_f1, best_t = m["f1"], float(t)
    m_none = eval_probs(_pred_prob(eval_m, x_te, w_te, s_te, v_te, "none"), y_te, unb_te, tau=best_t)
    m_const = eval_probs(_pred_prob(eval_m, x_te, w_te, s_te, v_te, "constant"), y_te, unb_te, tau=best_t)
    m_shuf = eval_probs(_pred_prob(eval_m, x_te, w_te, s_te, v_te, "shuffled"), y_te, unb_te, tau=best_t)
    rep = {
        "name": "pyro8_rh_nbnet_clean",
        "best_val_ap": round(best_ap, 6),
        "tau": round(best_t, 4),
        "test_none": m_none,
        "test_constant": m_const,
        "test_shuffled": m_shuf,
        "delta_ap_const": round(m_none["micro_ap"] - m_const["micro_ap"], 6),
        "delta_ap_shuf": round(m_none["micro_ap"] - m_shuf["micro_ap"], 6),
        "causal_pass": bool(m_none["micro_ap"] > m_const["micro_ap"] and m_none["micro_ap"] > m_shuf["micro_ap"]),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"[rh_nbnet_clean OOD 2023 DONE] {json.dumps(rep, indent=2)}", flush=True)
    del model, eval_m, ema, opt, sched
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return rep


def load_clean_8yr_split(data_dir: Path, cache_dir: Path | None = None) -> dict[str, Any]:
    """Stream all 8 clean years with <2.5 GB peak host RAM using exact online stats + float16 memmap."""
    c_dir = (cache_dir or (data_dir / "_mmap_cache")).resolve()
    c_dir.mkdir(parents=True, exist_ok=True)
    # Remove unused imports check: we compute exact float64 masked mean/std streaming year-by-year.
    yr_paths = {yr: sorted(data_dir.rglob(f"pyrostack_{yr}_clean_64.npz"))[0] for yr in (*TRAIN_YEARS, TEST_YEAR)}

    # Fixed holdout of 1,200 pairs from 2022 (causal-fuel year) for val/calibration.
    d22_meta = np.load(yr_paths["2022"], mmap_mode="r")
    n_22 = int(d22_meta["X"].shape[0])
    h_px, w_px = int(d22_meta["X"].shape[2]), int(d22_meta["X"].shape[3])
    rng = np.random.default_rng(20261227)
    perm22 = rng.permutation(n_22)
    va_mask_22 = np.zeros(n_22, dtype=bool)
    va_mask_22[perm22[:1200]] = True
    tr_mask_22 = ~va_mask_22
    del d22_meta

    # Pass 1: exact online float64 train-only masked stats + total train count (1 year in RAM at a time).
    sum_x = np.zeros(25, dtype=np.float64)
    sum_x2 = np.zeros(25, dtype=np.float64)
    cnt_x = np.zeros(25, dtype=np.int64)
    yr_counts: dict[str, int] = {}
    n_tr_total = 0
    for yr in TRAIN_YEARS:
        d = np.load(yr_paths[yr])
        xc, vm = sanitize_pyrostack_array(d["X"], year=yr, append_fuel_mask=False)
        if yr == "2022":
            xc, vm = xc[tr_mask_22], vm[tr_mask_22]
        yr_counts[yr] = int(len(xc))
        n_tr_total += yr_counts[yr]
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
            m_val = sum_x[c] / cnt_x[c]
            var_val = max(0.0, (sum_x2[c] / cnt_x[c]) - m_val * m_val)
            mu[c] = float(m_val)
            sd[c] = max(1e-3, float(math.sqrt(var_val)))
    print(f"[PyroStack 8yr CLEAN] online stats done: n_tr={n_tr_total}, n_va=1200", flush=True)

    # Pass 2: stream normalized float16 inputs + raw physical wind/slope directly into disk memmaps.
    x_tr_mm = np.memmap(c_dir / "x_tr.mmap", dtype=np.float16, mode="w+", shape=(n_tr_total, NUM_OUT_CHANNELS, h_px, w_px))
    w_tr_mm = np.memmap(c_dir / "w_tr.mmap", dtype=np.float16, mode="w+", shape=(n_tr_total, 2, h_px, w_px))
    s_tr_mm = np.memmap(c_dir / "s_tr.mmap", dtype=np.float16, mode="w+", shape=(n_tr_total, 2, h_px, w_px))
    y_tr = np.zeros((n_tr_total, h_px, w_px), dtype=np.uint8)
    v_tr = np.zeros((n_tr_total, h_px, w_px), dtype=np.uint8)

    x_va = np.zeros((1200, NUM_OUT_CHANNELS, h_px, w_px), dtype=np.float16)
    w_va = np.zeros((1200, 2, h_px, w_px), dtype=np.float16)
    s_va = np.zeros((1200, 2, h_px, w_px), dtype=np.float16)
    y_va = np.zeros((1200, h_px, w_px), dtype=np.uint8)
    v_va = np.zeros((1200, h_px, w_px), dtype=np.uint8)

    off = 0
    for yr in TRAIN_YEARS:
        d = np.load(yr_paths[yr])
        xc, vm = sanitize_pyrostack_array(d["X"], year=yr, append_fuel_mask=True)
        wx, sx = extract_raw_physics_vectors(xc)
        xc = apply_masked_channel_stats(xc, vm, mu, sd)
        y_arr = (d["Y"] > 0.5).astype(np.uint8)
        v_arr = (d["V"] > 0.5).astype(np.uint8)
        if yr == "2022":
            x_va[:] = xc[va_mask_22].astype(np.float16)
            w_va[:] = wx[va_mask_22].astype(np.float16)
            s_va[:] = sx[va_mask_22].astype(np.float16)
            y_va[:] = y_arr[va_mask_22]
            v_va[:] = v_arr[va_mask_22]
            xc, wx, sx, y_arr, v_arr = xc[tr_mask_22], wx[tr_mask_22], sx[tr_mask_22], y_arr[tr_mask_22], v_arr[tr_mask_22]
        n_y = len(xc)
        x_tr_mm[off : off + n_y] = xc.astype(np.float16)
        w_tr_mm[off : off + n_y] = wx.astype(np.float16)
        s_tr_mm[off : off + n_y] = sx.astype(np.float16)
        y_tr[off : off + n_y] = y_arr
        v_tr[off : off + n_y] = v_arr
        off += n_y
        del d, xc, vm, wx, sx, y_arr, v_arr
        gc.collect()
    x_tr_mm.flush()
    w_tr_mm.flush()
    s_tr_mm.flush()

    d23 = np.load(yr_paths[TEST_YEAR])
    xc23, vm23 = sanitize_pyrostack_array(d23["X"], year=TEST_YEAR, append_fuel_mask=True)
    w_te, s_te = extract_raw_physics_vectors(xc23)
    x_te = apply_masked_channel_stats(xc23, vm23, mu, sd).astype(np.float16)
    y_te = (d23["Y"] > 0.5).astype(np.uint8)
    v_te = (d23["V"] > 0.5).astype(np.uint8)
    w_te, s_te = w_te.astype(np.float16), s_te.astype(np.float16)
    del d23, xc23, vm23
    gc.collect()

    return {
        "x_tr": x_tr_mm, "y_tr": y_tr, "v_tr": v_tr, "w_tr": w_tr_mm, "s_tr": s_tr_mm,
        "x_va": x_va, "y_va": y_va, "v_va": v_va, "w_va": w_va, "s_va": s_va,
        "x_te": x_te, "y_te": y_te, "v_te": v_te, "w_te": w_te, "s_te": s_te,
        "norm_means": mu, "norm_stds": sd,
    }


def main() -> int:
    import torch

    t0 = time.perf_counter()
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir() and any(kaggle_in.rglob("pyrostack_*_clean_64.npz")):
        data_dir = kaggle_in
    else:
        data_dir = ROOT / "data/external/pyrostack_20434804/clean_packs"
    out_root = (
        Path("/kaggle/working/pyrostack_8yr_clean_out")
        if Path("/kaggle/working").is_dir() and kaggle_in.is_dir() and any(kaggle_in.rglob("pyrostack_*_clean_64.npz"))
        else ROOT / "outputs/pyrostack_8yr_clean"
    )
    out_root.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "wildfire_front").exists() and Path("/tmp/WildfireFrontDynamics").exists():
        sys.path.insert(0, "/tmp/WildfireFrontDynamics")

    for pkg in ("timm", "scipy", "scikit-learn"):
        try:
            __import__("sklearn" if pkg == "scikit-learn" else pkg)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PyroStack 8yr CLEAN] device={torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}", flush=True)
    sp = load_clean_8yr_split(data_dir, cache_dir=out_root / "_mmap_cache")
    print(f"[PyroStack 8yr CLEAN] tr={len(sp['x_tr'])} va={len(sp['x_va'])} te_2023={len(sp['x_te'])} ch={sp['x_tr'].shape[1]}", flush=True)

    r_ct, vz_ct, tz_ct = train_unet(
        "pyro8_convnext_tiny", "convnext_tiny",
        sp["x_tr"], sp["y_tr"], sp["v_tr"], sp["x_va"], sp["y_va"], sp["v_va"], sp["x_te"], sp["y_te"], sp["v_te"],
        dev, out_root, epochs=12, batch_size=64, lr=3e-4, use_vagabond=True,
    )
    r_ca, vz_ca, tz_ca = train_unet(
        "pyro8_caformer_s18", "caformer_s18.sail_in22k_ft_in1k",
        sp["x_tr"], sp["y_tr"], sp["v_tr"], sp["x_va"], sp["y_va"], sp["v_va"], sp["x_te"], sp["y_te"], sp["v_te"],
        dev, out_root, epochs=12, batch_size=48, lr=2.5e-4, use_vagabond=True,
    )
    r_rn, vz_rn, tz_rn = train_unet(
        "pyro8_resnet34d", "resnet34d",
        sp["x_tr"], sp["y_tr"], sp["v_tr"], sp["x_va"], sp["y_va"], sp["v_va"], sp["x_te"], sp["y_te"], sp["v_te"],
        dev, out_root, epochs=12, batch_size=96, lr=5e-4, use_vagabond=True,
    )
    r_rh = train_rh_nbnet_clean(
        sp["x_tr"], sp["w_tr"], sp["s_tr"], sp["y_tr"], sp["v_tr"],
        sp["x_va"], sp["w_va"], sp["s_va"], sp["y_va"], sp["v_va"],
        sp["x_te"], sp["w_te"], sp["s_te"], sp["y_te"], sp["v_te"],
        dev, out_root, epochs=10, batch_size=64, lr=1e-3,
    )

    unb_va = (sp["x_va"][:, 0] < 0.5) & (sp["v_va"] > 0.5)
    unb_te = (sp["x_te"][:, 0] < 0.5) & (sp["v_te"] > 0.5)
    vz_ens = (vz_ct + vz_ca + vz_rn) / 3.0
    tz_ens = (tz_ct + tz_ca + tz_rn) / 3.0
    a_e, b_e, tc_e, tr_e = fit_unburned_platt_and_tau(vz_ens, sp["y_va"], unb_va)
    m_ens_platt = eval_probs(1.0 / (1.0 + np.exp(-np.clip(a_e * tz_ens + b_e, -35.0, 35.0))), sp["y_te"], unb_te, tau=tc_e)
    m_ens_raw = eval_probs(1.0 / (1.0 + np.exp(-np.clip(tz_ens, -35.0, 35.0))), sp["y_te"], unb_te, tau=tr_e)

    summary = {
        "schema": "wfd_pyrostack_8yr_clean_bench_v2",
        "dataset_kind": "real_wildfires_conus_2012_2017_2022_to_2023_ood",
        "sentinel_masked_before_stats": True,
        "fuel_causal_mask_ch25": True,
        "loss": "vagabond_asym_logit_part (neural) + decoupled_randers_hurdle (pde)",
        "sealed_holdouts_touched": False,
        "n_train": int(len(sp["x_tr"])),
        "n_val_2022": int(len(sp["x_va"])),
        "n_test_2023": int(len(sp["x_te"])),
        "models": {"convnext_tiny": r_ct, "caformer_s18": r_ca, "resnet34d": r_rn, "rh_nbnet_clean": r_rh},
        "ensemble_3bb_platt": m_ens_platt,
        "ensemble_3bb_raw_tau": m_ens_raw,
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_root / "PYROSTACK_8YR_CLEAN_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    bundle = out_root.parent / "pyrostack_8yr_clean_bundle.tar.gz"
    with tarfile.open(bundle, "w:gz") as tf:
        for p in sorted(out_root.iterdir()):
            if p.name == "_mmap_cache":
                continue
            tf.add(p, arcname=p.name)
    print(f"[BUNDLE READY] {bundle} ({bundle.stat().st_size/1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
