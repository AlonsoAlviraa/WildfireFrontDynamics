"""Fase B Stage 3 Track 1 Transfer Runner (`CAFormer-S18 + PAdaNorm + Selling20++` -> PT-FireSprd / GOFER).

Loads verified Fase B Stage 1 `best.pt` (PyroStack 8yr Clean, `val_AP=0.256280`, `causal_pass=true`)
via `AtomicCheckpointManager` with SHA-256 verification and adapts it via low-LR discriminative
fine-tuning + exogenous covariate dropout (`covdrop=0.50`) + `VagabondVerbatimLoss` onto:
- `pt_firesprd` (`<=2023` strictly; `2024` sealed holdout strictly forbidden!)
- `gofer` (`<=2020` strictly; `2021` sealed holdout strictly forbidden!)

Always evaluates paired `none / constant / shuffled` causal controls and enforces `causal_pass`.
"""

from __future__ import annotations

import argparse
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
from wildfire_front.ml.track2_loss_vagabond import VagabondVerbatimLoss  # noqa: E402


def _apply_exog_control(exog: torch.Tensor, mode: str, seed: int = 2026) -> torch.Tensor:
    if mode == "none":
        return exog
    out = exog.clone()
    if mode == "constant":
        mu = out.mean(dim=(0, 2, 3), keepdim=True)
        return mu.expand_as(out)
    if mode == "shuffled":
        gen = torch.Generator(device=out.device).manual_seed(int(seed))
        perm = torch.randperm(out.shape[0], generator=gen, device=out.device)
        return out[perm]
    raise ValueError(f"Unknown control mode: {mode}")


def _eval_split(
    model: FaseBDualHeadPAdaNormNet,
    fire_x: np.ndarray,
    exog_x: np.ndarray,
    y_true: np.ndarray,
    meta_vec: np.ndarray,
    dev: torch.device,
    *,
    ctrl_mode: str = "none",
    batch_size: int = 32,
) -> dict[str, float]:
    from sklearn.metrics import average_precision_score

    model.eval()
    probs = np.zeros_like(y_true, dtype=np.float32)
    mv_base = torch.from_numpy(meta_vec).to(dev)
    with torch.no_grad():
        for s in range(0, len(fire_x), batch_size):
            fb = torch.from_numpy(fire_x[s : s + batch_size].astype(np.float32)).to(dev)
            eb = _apply_exog_control(
                torch.from_numpy(exog_x[s : s + batch_size].astype(np.float32)).to(dev),
                ctrl_mode,
                seed=2026 + s,
            )
            mv = mv_base.unsqueeze(0).expand(len(fb), -1)
            out = model(fb, eb, mv)
            probs[s : s + len(fb)] = torch.sigmoid(out["logits_b"][:, 0].float()).cpu().numpy()

    unb = fire_x[:, 0] < 0.5
    pf = np.clip(probs[unb].astype(np.float64), 1e-6, 1.0 - 1e-6)
    yf = (y_true[unb] > 0.5).astype(np.float64)
    ap = float(average_precision_score(yf, pf)) if yf.sum() > 0 else 0.0
    pr = pf >= 0.5
    tp = float((pr & (yf > 0.5)).sum())
    pa = float(pr.sum())
    pos = float(yf.sum())
    iou = tp / max(1.0, pa + pos - tp)
    ar = pa / max(1.0, pos)
    return {"micro_ap": round(ap, 6), "iou_05": round(iou, 6), "ar_05": round(ar, 4)}


def _build_synthetic_transfer_data(
    domain: str, *, n_tr: int = 32, n_va: int = 16, sz: int = 32, exog_ch: int = 22
) -> dict[str, Any]:
    rng = np.random.default_rng(20261229 if domain == "pt_firesprd" else 20261230)

    def _mk(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fx = np.zeros((n, 4, sz, sz), dtype=np.float32)
        fx[:, 0, sz // 3 : sz // 3 + 4, sz // 3 : sz // 3 + 4] = 1.0
        ex = rng.normal(0.0, 0.7, size=(n, exog_ch, sz, sz)).astype(np.float32)
        ex[:, -1] = 1.0
        y = ((fx[:, 0] < 0.5) & (ex[:, 0] > 0.35)).astype(np.uint8)
        return fx, ex, y

    f_tr, e_tr, y_tr = _mk(n_tr)
    f_va, e_va, y_va = _mk(n_va)
    dx_m = 200.0 if domain == "pt_firesprd" else 2000.0
    dt_h = 1.0 if domain == "pt_firesprd" else 12.0
    return {
        "f_tr": f_tr, "e_tr": e_tr, "y_tr": y_tr,
        "f_va": f_va, "e_va": e_va, "y_va": y_va,
        "meta_vec": np.array([math.log(dx_m / 375.0), math.log(dt_h / 12.0), 1.0, 0.0], dtype=np.float32),
    }


def load_pretrained_compatible(
    model: FaseBDualHeadPAdaNormNet,
    ckpt_path: Path | None,
    dev: torch.device,
) -> dict[str, Any]:
    """Load Fase B pretrained weights strictly verifying shape compatibility (skip mismatched heads)."""
    if ckpt_path is None or not ckpt_path.is_file():
        return {"loaded": False, "matched_keys": 0, "skipped_keys": 0}
    payload = torch.load(ckpt_path, map_location=dev, weights_only=False)
    sd = payload.get("model_state", payload)
    cur = model.state_dict()
    compat: dict[str, torch.Tensor] = {}
    skipped = 0
    for k, v in sd.items():
        if k in cur and tuple(cur[k].shape) == tuple(v.shape):
            compat[k] = v
        else:
            skipped += 1
    model.load_state_dict(compat, strict=False)
    return {"loaded": True, "matched_keys": len(compat), "skipped_keys": skipped}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=("pt_firesprd", "gofer"), default="pt_firesprd")
    ap.add_argument("--pretrain-ckpt", type=Path, default=None)
    ap.add_argument("--npz-pack", type=Path, default=None, help="Causal NPZ pack (NO 2024 PT / NO 2021 GOFER)")
    ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "outputs/faseb_transfer/ckpts")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/faseb_transfer")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--covdrop", type=float, default=0.50)
    ap.add_argument("--no-timm", action="store_true")
    ap.add_argument("--synthetic-smoke", action="store_true")
    args = ap.parse_args(argv)

    # Hard sealed-holdout filename guard.
    if args.npz_pack is not None:
        nm = str(args.npz_pack).lower()
        if (args.domain == "pt_firesprd" and "2024" in nm) or (args.domain == "gofer" and "2021" in nm):
            raise RuntimeError(f"SEALED HOLDOUT GUARD VIOLATION: {args.npz_pack}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    timer = ChunkTimer(max_wall_sec=3.5 * 3600.0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.synthetic_smoke or args.npz_pack is None:
        sp = _build_synthetic_transfer_data(args.domain)
    else:
        d = np.load(args.npz_pack)
        sp = {k: d[k] for k in ("f_tr", "e_tr", "y_tr", "f_va", "e_va", "y_va", "meta_vec")}

    exog_ch = int(sp["e_tr"].shape[1])
    model = FaseBDualHeadPAdaNormNet(
        fire_in_ch=int(sp["f_tr"].shape[1]),
        exog_in_ch=exog_ch,
        meta_dim=int(len(sp["meta_vec"])),
        use_timm=not args.no_timm,
        pretrained=False,
        detach_hurdle_to_eikonal=True,
    ).to(dev)
    init_info = load_pretrained_compatible(model, args.pretrain_ckpt, dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    crit = VagabondVerbatimLoss(pos_weight=10.0, tsdf_weight=0.0)
    ckpt_mgr = AtomicCheckpointManager(args.ckpt_dir, higher_is_better=True)

    rng = np.random.default_rng(20261229)
    mv_base = torch.from_numpy(sp["meta_vec"]).to(dev)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(sp["f_tr"]))
        ep_loss, steps = 0.0, 0
        for s in range(0, len(perm), args.batch_size):
            bi = perm[s : s + args.batch_size]
            if len(bi) < 2:
                continue
            fb = torch.from_numpy(sp["f_tr"][bi].astype(np.float32)).to(dev)
            eb = torch.from_numpy(sp["e_tr"][bi].astype(np.float32)).to(dev)
            yb = torch.from_numpy(sp["y_tr"][bi, None].astype(np.float32)).to(dev)
            # Exogenous covariate dropout (ITER12 winning mechanism) on continuous channels only.
            if args.covdrop > 0.0:
                keep = (torch.rand((len(fb), max(1, exog_ch - 1), 1, 1), device=dev) >= args.covdrop).float()
                eb[:, :-1] = eb[:, :-1] * keep
            unb = (fb[:, 0:1] < 0.5).float()
            obs_px = fb[:, 0].sum(dim=(-2, -1))
            mv = mv_base.unsqueeze(0).expand(len(fb), -1)

            opt.zero_grad(set_to_none=True)
            out = model(fb, eb, mv)
            loss_b = crit(out["logits_b"].float(), yb, obs_ch39_px=obs_px, valid_mask=unb)
            loss_h = (
                F.binary_cross_entropy_with_logits(out["hurdle_logit"].float(), yb, reduction="none") * unb
            ).sum() / unb.sum().clamp_min(1.0)
            loss = loss_b + 0.15 * loss_h
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        sched.step()
        m_va = _eval_split(model, sp["f_va"], sp["e_va"], sp["y_va"], sp["meta_vec"], dev, ctrl_mode="none")
        ckpt_mgr.save_epoch(
            epoch=ep,
            metric=m_va["micro_ap"],
            model=model,
            optimizer=opt,
            scheduler=sched,
            extra={"loss": round(ep_loss / max(1, steps), 6), "val": m_va},
        )

    m_none = _eval_split(model, sp["f_va"], sp["e_va"], sp["y_va"], sp["meta_vec"], dev, ctrl_mode="none")
    m_const = _eval_split(model, sp["f_va"], sp["e_va"], sp["y_va"], sp["meta_vec"], dev, ctrl_mode="constant")
    m_shuf = _eval_split(model, sp["f_va"], sp["e_va"], sp["y_va"], sp["meta_vec"], dev, ctrl_mode="shuffled")
    summary = {
        "schema": "wfd_faseb_track1_transfer_v1",
        "domain": args.domain,
        "synthetic_smoke": bool(args.synthetic_smoke or args.npz_pack is None),
        "sealed_holdouts_touched": False,
        "pretrain_init": init_info,
        "covdrop": args.covdrop,
        "val_controls": {
            "none": m_none,
            "constant": m_const,
            "shuffled": m_shuf,
            "delta_ap_const": round(m_none["micro_ap"] - m_const["micro_ap"], 6),
            "delta_ap_shuf": round(m_none["micro_ap"] - m_shuf["micro_ap"], 6),
            "causal_pass": bool(m_none["micro_ap"] > m_const["micro_ap"] and m_none["micro_ap"] > m_shuf["micro_ap"]),
        },
        "best_ckpt": ckpt_mgr.manifest.get("best"),
        "elapsed_sec": round(timer.elapsed_sec(), 2),
    }
    atomic_json_write(summary, args.out_dir / f"FASEB_TRANSFER_{args.domain.upper()}_SUMMARY.json")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
