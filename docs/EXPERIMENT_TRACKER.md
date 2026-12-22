# Experiment Tracker — WildfireFrontDynamics

> **Rule:** Update after every Kaggle kernel completes.

---

## Current Production Baseline

| Version | Date | IoU@0.5 | Δ vs copy (full) | Δ vs dilated (changed) | best_epoch | Status |
|---------|------|---------|------------------|------------------------|------------|--------|
| v14 | 2026-07-10 | 0.239* | -0.55* | — | 8 | Superseded |
| v21 | 2026-07-14 | **0.226** | **+0.076** | +0.041 | 6 | **PRODUCTION** |

\* v14 on original 619-patch test; cross-protocol on 979 patches: IoU **0.227**, Δ **+0.077**.

**Manifest:** `models/production/manifest.json`  
**Inference:** `wildfire_front/ml/spread_predictor.py`  
**Audit:** `docs/PRODUCTION_READINESS_AUDIT.md`

**Overnight mega v1:** ERROR — preprocess path mismatch (0 patches).  
**Overnight mega v2:** COMPLETE but still 0 patches (root-cause: silent empty preprocess; fail-fast added in `kaggle_common`).

**Observatorio packs (2026-07-15):** Tobarra + Cardoso + Hellín en `outputs/observatorio/` — gates A1/A2/A5 PASS (scorecard).

**Priority stack (2026-07-15, `ebdc9a0`):** Dual product `ndws_v21`+`clm_v28` shipped (`docs/PRODUCTO_DUAL.md`). Anchors tooling → O1 PARTIAL / O5 NO_GO (only Tobarra confirmed). Hausdorff official BLOCKED; temporal proxy 5 IF.

### v26_physics15: Features rail — NO PROMOTE vs v21
- **Kernel:** `alonsoalviraaaa/wildfire-front-training-v26-physics15` COMPLETE
- **Single change:** `schema=physics15` (physics14 + wind_upslope)
- **Test IoU:** **0.221** | copy **0.150** | **Δ +0.071** | best_epoch **23** | n=979
- **vs v21:** IoU −0.005, Δ −0.005 — does **not** beat production
- **G1:** FAIL (need IoU≥0.25 and Δ≥+0.09)
- **Verdict:** **NO_PROMOTE**; next rail = temporal T=2 (`v27`)

### v27_temporal_t2: Temporal rail — RUNNING (S1)
- **Kernel:** `alonsoalviraaaa/wildfire-front-training-v27-temporal-t2`
- **Single change:** `sequence_length=2` on legacy17 residual+delta any_fire
- **Eval script:** `python scripts/archive/eval_kaggle_v27_verdict.py` → `docs/archive/V27_TEMPORAL_VERDICT.json` (archived G1)
- **Loop 1M:** `docs/LOOP_1M_MEJORA_CONTINUA.md` (S1 D0 started 2026-07-16)

### Loop 1M — S1 inventory
- **IF inventory:** `docs/IF_INVENTORY_S1.json` — 5 packs, 3 missing (ACOM2, Brazatortas, Polán)
- **Retuerta:** QA flag area ~4209 ha — `docs/RETUERTA_QA_FLAG.md` (exclude from O1)
- **Scorecard mes:** `python scripts/finalize_loop_1m_scorecard.py`

---

## Experiment Log

### Feature methodology foundation (2026-07-15)
- **Docs:** `ML_FEATURE_METHODOLOGY.md`, `ML_TRANSFER_PROTOCOL.md`, `ML_LOOP_RAILS.md`
- **Schema:** `physics14` in `feature_schema.py` (tmin/tmax + drought/FFMC)
- **CLM holdout v1:** `artifacts/clm_ndws_patches/holdout_v1/` (event split 70/15/15)
- **G2 v21 on CLM test:** IoU 0.798, copy 0.642, **Δ +0.157 → GO** (protocol `clm_holdout_test_seed42_v1`)
- **Signal analysis:** `outputs/ml_eval/feature_signal_report.json` (CLM train sample)

### v28_clm_ft: Transfer rail — BEST CLM result so far
- **Script:** `scripts/run_clm_finetune_v28.py` (local CPU, 12 ep early-stop @6)
- **Single change:** fine-tune v21 on CLM `holdout_v1/train`; eval **test**
- **Test IoU:** **0.838** | copy **0.642** | **Δ +0.196**
- **Zero-shot v21 same test:** IoU 0.798 | **Δ +0.157**
- **Beats zero-shot:** yes (+0.039 Δ, +0.040 IoU)
- **G2:** PASS | **Verdict:** promote as **CLM specialist weights** (not NDWS production)

### v25_physics14: Features rail — NO PROMOTE vs v21
- **Kernel:** `alonsoalviraaaa/wildfire-front-training-v25-physics14` COMPLETE
- **Single change:** `--schema physics14` (tmin/tmax + drought/FFMC), residual+delta, any_fire
- **IoU full:** 0.224 | **Δ full:** +0.074 | copy 0.150 | best_epoch 18 | test 979
- **vs v21:** IoU −0.002, Δ −0.002 — does **not** beat production
- **G1:** FAIL | **Verdict:** physics14 alone is not the leap; try interactions / temporal / keep v21

### v24: clean12 + changed train / any_fire eval — MARGINAL vs v21, NO M1
- **Kernel:** `alonsoalviraaaa/wildfire-front-training-v24` COMPLETE
- **Change:** hybrid data — train `changed` + val/test `any_fire`; schema clean12; residual+delta; change_loss_weight=8
- **IoU full:** **0.230** | **Δ full:** **+0.080** | **Δ changed:** +0.072
- **copy:** 0.150 | **best_epoch:** 18 | train 11964 / test 979
- **vs v21:** IoU +0.004, Δ +0.004 (slightly better)
- **M1 gate (IoU≥0.25, Δ≥0.09):** **FAIL** (not a leap)
- **Verdict:** Optional experimental checkpoint; **keep v21 production**. No promote.

### v23_clean12: Clean 12-channel schema — NO PROMOTE
- **Kernel:** `alonsoalviraaaa/wildfire-front-training-v23-clean12` (v2)
- **Parent:** v21 | **Change:** `--schema clean12` (elevation, wind sin/cos, no constant channels); **no CLM merge** (17ch mismatch)
- **IoU full:** 0.215 | **Δ full:** +0.065 | **Δ changed:** **+0.074**
- **copy:** 0.150 | **best_epoch:** 20 | train 12000 (NDWS only)
- **vs v21:** IoU −0.011, Δ full −0.011, Δ changed **+0.033**
- **Verdict:** Keep **v21** production. clean12 improves changed-pixels but not full-grid IoU; do not promote.

### v22: Changed-Only Filter — NEUTRAL (better Δ changed)
- **Kernel:** `alonsoalviraaaa/wildfire-front-training-v22`
- **Parent:** v21 | **Change:** `--filter-mode changed`
- **IoU full:** 0.225 | **Δ full:** +0.075 | **Δ changed:** +0.081 (vs v21 +0.041)
- **Val peak IoU:** 0.255 (epoch 38) — test did not beat v21
- **Verdict:** Keep v21 production; v22 feeds overnight EMA/long experiments

### v21: Delta Target + Residual — PRODUCTION
- **Kernel:** `alonsoalviraaaa/wildfire-front-training-v21`
- **Parent:** v20
- **Change:** `--target-mode delta` (only variable vs v20)
- **IoU full @0.5:** 0.226 | **copy:** 0.150 | **Δ full:** +0.076
- **Δ vs dilated copy (changed):** +0.041 | legacy naive: +0.214
- **Early-stop:** `improvement_vs_copy_iou`
- **Verdict:** First model beating copy on full grid with honest protocol

### v20: Residual + Changed-Weighted — FAILED
- **IoU full:** 0.050 | **Δ full:** -0.100
- **Verdict:** Residual alone did not recover IoU; over-predicts (precision ~5%)

### v19: Changed-Weighted — DIAGNOSTIC ONLY
- **IoU full:** 0.052 | legacy Δ changed: +0.877 (metric was tautological)
- **Verdict:** Led to metrics fix; not production

### v14: U-Net Small — SUPERSEDED
- **IoU:** 0.239 on original test; still strong on cross-protocol (0.227)
- **Verdict:** Valid baseline until v21; keep for ablations

---

## Metric Definitions (v2 — honest)

| Metric | Meaning |
|--------|---------|
| `improvement_vs_copy_iou` | Model IoU − naive copy IoU (full grid) — **primary** |
| `improvement_vs_copy_iou_changed` | Model − **dilated** copy on changed pixels |
| `legacy_improvement_vs_naive_copy_iou_changed` | Inflated; equals `model_iou_changed` when naive copy changed = 0 |

---

## Failed Hypotheses (do not retry)

| Hypothesis | Evidence |
|------------|----------|
| changed_weighted alone fixes full IoU | v19/v20 IoU ~0.05 |
| residual without delta target | v20 failed |
| Tier-1 +0.87 = breakthrough | copy_changed always 0 |

---

## Accepted Hypotheses

| Hypothesis | Evidence |
|------------|----------|
| Delta target + residual beats copy (full) | v21 Δ +0.076 |
| Cross-protocol eval required | v14≈v21 only when aligned |
| Dilated-copy baseline for changed pixels | `ndws_metrics.py` fix |

### v29_lofo_tobarra: Transfer LOFO — GO
- Held-out: Tobarra patches (n=300); train Cardoso+Estrella ACOM1/2
- Test IoU **0.494** | copy **0.328** | **Δ +0.165**
- Verdict: **GO_TRANSFER_LOFO** (industrial G2+)

### v30 batch (2026-07-17) — CLM transfer only (G1 NDWS killed)
Protocol: `clm_holdout_test_seed42_v1` (test=CARDOSO, n=200). Baseline **clm_v28** IoU **0.838** Δ **+0.196**.

| Exp | Single change | IoU | Δ copy | Growth IoU | Verdict |
|-----|---------------|-----|--------|------------|---------|
| **v30 ensemble honest** | soft-vote v28 + LOFO-CARDOSO | **0.868** | **+0.226** | 0.886 | **GO_PROMOTE** → `clm_ensemble_v30` |
| **v30_ema** | `ema_decay=0.999` FT | **0.846** | **+0.204** | 0.991 | **GO_PROMOTE** (runner-up) |
| v30_growth_es | early-stop `model_iou_growth` | 0.798 | +0.156 | 0.999 | **NO_PROMOTE** |
| LOFO4-only ensemble | mean of 4 LOFO | 0.806 | +0.165 | ~1.0 | **NO_PROMOTE** |
| leaky LOFO+v28 | includes train-on-Cardoso folds | 0.85–0.88 | +0.21–0.24 | high | **REJECTED_LEAKAGE** |

**Scorecard:** `docs/V30_ML_SCORECARD.json` · **Ensemble verdict:** `docs/V30_ENSEMBLE_VERDICT.json`  
**Scripts:** `scripts/eval_clm_ensemble.py`, `scripts/run_clm_v30_experiments.py`, `wildfire_front/ml/clm_eval.py`  
**Product:** `models/clm_ensemble/manifest.json` + catalog `clm_ensemble_v30`

### v31 metric push (2026-07-17)
Protocol: same holdout test (CARDOSO). Champion v30 pair equal IoU **0.8683** Δ **+0.2265**.

| Exp | Single change | Test IoU | Δ | Verdict |
|-----|---------------|----------|---|--------|
| weighted pair | mix w on VAL | 0.8683 | +0.2265 | NO (equal already best) |
| threshold | thr on VAL | 0.8579 | +0.216 | NO |
| **triple weighted** | v28+EMA+LOFO mix 0.4/0.3/0.3 | **0.8702** | **+0.2284** | **GO_SOFT → product** |
| continue FT v28 | lr=1e-4 from v28 | 0.788 | +0.146 | NO_PROMOTE |

**Scorecard:** `docs/V31_ML_SCORECARD.json` · **Script:** `scripts/run_clm_v31_metric_push.py`

### ML loop 3-way (2026-07-17) — continuous iteration
Script: `python scripts/run_ml_loop_3way.py --rounds N`  
Tracks (cycle each round):

1. **multi_if** — FT multi-fire LOFO-CARDOSO train  
2. **source_mix** — per-source soft-vote mix (LOFO tests → Cardoso recipe)  
3. **multi_obj** — early-stop `multi_full_growth*` = fullΔ + λ·growth IoU  

| Round | multi_if holdout IoU | source_mix Cardoso Δ | multi_obj holdout IoU | Promote? |
|-------|----------------------|----------------------|------------------------|----------|
| 1 | 0.799 (v21 init) | Δ 0.228 (mix 0.4/0.3/0.3) | 0.788 | No |
| 2 | 0.802 (v28 init) | Δ 0.225 (mix 0.4/0.4/0.2) | 0.823 (λ=0.25) | No |

**Champion after round 4 (honest):** `r4_v28_plus_multi_if` IoU **0.8709** Δ **+0.2291**  
= soft-vote **v28 + multi_if** (0.5/0.5); multi_if trained on LOFO-CARDOSO train only.  

**Champion after round 8 (honest, promoted):** `source_mix_transfer_non_cardoso`  
IoU **0.8952** Δ **+0.2534** · mix ≈ **0.30 / 0.27 / 0.43** (v28 + EMA + multi_if)  
Mix = average of best mixes on **non-Cardoso** LOFO folds; multi_if snapshotted.  
Product was **`clm_ensemble_v33`**.

**Champion v34 (honest, promoted — CLOSED):** `source_mix_val_temp_calibrated`  
IoU **0.8963** Δ **+0.2545** · growth **0.9071**  
mix **0.28 / 0.32 / 0.40** · temperatures **0.7 / 0.7 / 1.3** (v28, EMA, multi_if)  
Selection on holdout **VAL only** (no Cardoso). Gain vs v33: IoU/Δ **+0.0010**, growth **+0.018**.  
Product: `models/clm_ensemble/manifest.json` version **`clm_ensemble_v34`**.

**Loop close-out:** 3-way infinite loop stopped after **30 rounds** at plateau (temps reaffirm champion; multi_if / multi_obj no GO). Status `STOPPED_PLATEAU`.

**Leakage rejected:**
- `source_mix_cardoso_recipe` IoU 0.888 — LOFO CARDOSO/test ≡ holdout test.
- **Tobarra/LA as 4th member** IoU ~0.90 — LOFO trains **include Cardoso**; not eligible for holdout GO.

**Loop upgrades (landed):**
- Growth-prob **cache** for mix×threshold/temp sweeps.
- multi_if: rotate init + EMA + clw/pw; freeze-protected members.
- Production inference supports `member_temperatures` (logit / T).
- Scorecard save never demotes a stronger external champion.

Scorecard: `docs/ML_LOOP_3WAY_SCORECARD.json`

### O3 temporal Tobarra
- Strict band 2/3 GO; late ratio 0.478; wide band 3/3

### v27_temporal_t2: COMPLETE — NO_PROMOTE
- Test IoU **0.2253** | Δ **+0.0755** | best_epoch 30 | flat vs v21 (0.2256/+0.076)
- G1: FAIL | next: v27b T=3 last temporal shot then KILL if fail



## 2026-12-06 Audit & Collection Sync

- **WSTS Kaggle `imagenet_lr01` collected (`imagenet_lr01-uz9obf13`):** `best_validation_ap = 0.41517247017143694` @ `best_step = 15000`, `test_evaluated = false`, `checkpoint_sha256 = def5e7185801f3a6928a307fd71d9f6ee7975deb17231e72667dd2b078d1f38d`. Worse by `-0.0269259` than parent (`0.4420984000355214`) -> **REJECTED**.
- **Hourly Track 1 baseline retained:** `dormant6_1h_val_v1` (`0.096221 / 0.103221 / 0.114498` +1/+2/+3 h VAL IoU) remains leader ahead of `ListNet` (`0.069924 / 0.097600 / 0.108421` TRAIN IoU). Differentiable joint U-Net roadmap + Colab notebooks ready (`colab/01_hourly_joint_train_val.ipynb`).
- **Audited local Iberian datasets:** `La Estrella (2024450280)` (15 valid progression KMZ), `Polan (2025450463)` (6 KMZ), and `PT-FireSprd v2.0` (`L2`: 1,584 intervals with `duration_p > 0`, median `1.50 h`; 2024 sealed) documented in `docs/AUDIT_LA_ESTRELLA_POLAN_PT_V2_2026-12-06.md`.
- **Google Colab training kit & validation:** Added `colab/00_preflight_subscription_and_env.ipynb`, `colab/01_hourly_joint_train_val.ipynb`, `colab/02_wsts_fold0_and_12fold_audited.ipynb`, and `tests/test_colab_notebooks.py`.

---

## 2026-12-08 Kaggle k1/k2 Harvest, Track 3 DUDES Breakthrough & k3/k4 Launch

### Track 1 `k1` (`alonsoalvira/wfd-k1-track-1-v6-enriched-25ch`, `K1_EXIT=0`, `4.24h`, `test_evaluated=false`)
Artifacts: `outputs/kaggle/k1_track1_v6_enriched_25ch/track1_v6_enriched/TRACK1_V6_ENRICHED_SUMMARY.json` and `*/REPORT_*.json`. Baseline `dormant6_1h_val_v1`: `0.096221 / 0.103221 / 0.114498` (+1/+2/+3h VAL IoU).

| Run | Mode / Seed | Best Ep | 1-View VAL Mean IoU | 4-View TTA +1/+2/+3h IoU (Mean) | Outcome |
|---|---|---|---|---|---|
| `rh_nbnet_none_s42` | `none` / 42 | 16 | `0.114685` | `0.109132 / 0.122796 / 0.116949` (`0.116292`) | **PASS 3/3** vs `dormant6`; `beats_dormant6_all_horizons=true` |
| `rh_nbnet_none_s1337` | `none` / 1337 | 13 | `0.117071` | `0.105828 / 0.120136 / 0.125340` (`0.117101`) | **PASS 3/3** vs `dormant6`; `beats_dormant6_all_horizons=true` |
| `firegraph_none_s42` | `none` / 42 | 10 | `0.060302` | `0.050287 / 0.062146 / 0.061386` (`0.057940`) | **REJECTED** (`beats_dormant6_all_horizons=false`) |
| `rh_nbnet_constant_s42` | `constant` / 42 | 17 | `0.107289` (`beats_dormant6=false`) | `0.110605 / 0.122676 / 0.128827` (`0.120703`) | 1-view degrades below `none`; rises only with 4-view TTA |
| `rh_nbnet_shuffled_s42` | `shuffled` / 42 | 20 | `0.139700` | `0.139467 / 0.145983 / 0.150767` (`0.145406`) | **Control anomaly diagnosed** (see root cause below) |

- **Verified Root Cause of `shuffled > constant > none`:** Verified across `wildfire_front/ml/hourly_randers_hurdle.py`, `physics_controls.py`, training curves, and checkpoint weight norms (`best_rh_nbnet_*.pt`):
  1. `none_s42` (`ep20 train_loss=1.8466`) and `constant_s42` (`1.8227`) fit the 17 TRAIN fires tighter than `shuffled_s42` (`1.8629`), yet `shuffled_s42` generalizes higher on the 5 unseen VAL fires (`dormant_accuracy=[0.91, 0.92, 0.92]` vs `[0.88, 0.83, 0.84]` for `none_s42`).
  2. During both training (`B=16`) and VAL evaluation (`B<=8`), `shuffled` applies 4 independent batch permutations across enriched channels `11..24` + `wind_xy` + `slope_xy` + `wh12`, acting as stochastic inter-fire covariate regularization: `wh12` hurdle weight RMS drops (`0.0457` vs `0.0582`/`0.0611` in `none`), `vel_prior_scale` halves (`0.0971` vs `0.1663`/`0.1387`), and capacity shifts to base geometry channels `0..10` (`stem_rms=0.0556` vs `0.0489`/`0.0496`).
  3. **Rule:** No causal 25ch covariate benefit is claimed yet; Track 1 `v7` will compare `11ch`-only vs `25ch + covariate dropout` plus inference-only frozen-model controls. GOFER `2021` TEST remains **sealed** (`test_evaluated=false`).

### Track 2 `v2` HF Backbones & Track 3 `FCER+DUDES` (`k2`: `alonsoalvira/wfd-k2-track-2-v2-hf-backbones-f0`, `K2_EXIT=0`, `6.07h`, `test_evaluated=false`)
Artifacts: `outputs/kaggle/k2_track2_v2_hf_backbones_f0/K2_FOLD0_HF_SUMMARY.json` and `k2_fold0_hf/track3_fcer_dudes/TRACK3_FCER_DUDES_REPORT.json`.

- **Track 2 Fold-0 VAL (`val_year=2020`, vs frozen `E1` ref `0.496135` AP):**
  - `convnextv2_tiny.fcmae_ft_in22k_in1k`: `final_tta_val_ap=0.464209` (`F1=0.522032`, `IoU=0.353209`, `area_ratio=0.980187`, `best_epoch=12`, `clears_freeze_gate=true`).
  - `convnext_small.fb_in22k_ft_in1k`: `final_tta_val_ap=0.457512` (`F1=0.515527`, `IoU=0.347280`, `area_ratio=0.920175`, `best_epoch=12`, `clears_freeze_gate=true`).
  - `v2_ensemble_val` (`logit_mean`, `197` events): `micro_average_precision=0.471007` — confirms frozen **E1** (`0.496135` AP) stays champion.
- **Track 3 `FCER + DUDES` (legacy `k2` unaligned masks, superseded by `iter5_track3_matched_omega` `121/80` matched-mask):**
  - `teacher_ensemble_fcer`: `brier=0.042883`, `nll=0.161159`, `ece=0.009608`, `error_auroc=0.739918`, `error_auprc=0.155114`.
  - `student_calibrated`: `brier=0.042140` (`delta=+0.000744`), `nll=0.154150`, `ece=0.006054`, `error_auroc=0.868084`, `error_auprc=0.261217`, `breaks_legacy_0699_floor=true`. *(125/82 pre-match count replaced by `121/80` strictly matched masks on `2026-12-15`.)*

### Queued Kaggle Follow-ups (`k3` & `k4`) — Harvested 2026-12-13
- **`k3` (`alonsoalvira/wfd-k3-track2-v2-ablation-dudes-f0`, `COMPLETE`, `16,589s` / `4.61h`, `test_evaluated=false`, Fold-0 VAL `val_year=2020`):**
  Artifacts: `outputs/kaggle/k3_track2_v2_ablation_dudes_f0/K3_FOLD0_ABLATION_DUDES_SUMMARY.json` and `k3_fold0_ablation/track3_fcer_dudes/TRACK3_FCER_DUDES_REPORT.json`.
  - `resnet34d` (`rollout=1`): `final_tta_val_ap=0.467888` (`F1=0.519985`, `IoU=0.351338`, `area_ratio=1.030482`, `best_epoch=12`, `best_source=raw`, `clears_freeze_gate=true`).
  - `convnext_tiny_rollout2` (`rollout=2`): `final_tta_val_ap=0.477692` (`F1=0.528341`, `IoU=0.359011`, `area_ratio=1.020004`, `best_epoch=12`, `best_source=ema`, `clears_freeze_gate=true`; lower than `run4 convnext_tiny` `rollout=1` at `0.484841`).
  - `v2_ensemble_val` (`logit_mean`, `197` events): `micro_average_precision=0.488011` (`event_macro_ap=0.241124`, `F1=0.530871`, `IoU=0.361351`, `area_ratio=0.950086`) — frozen **E1** (`0.496135` AP) stays champion.
  - **Track 3 `FCER+DUDES` (`k3` historical unmatched baseline, superseded by `iter5_track3_matched_omega`):** `temp=1.208279`, `teacher_ensemble_fcer` (`brier=0.042205`), `student_calibrated` (`brier=0.044514`, `ece=0.006817`, `error_auroc=0.856625`). *Note: legacy `k2`/`k3` Track 3 used raw unaligned masks (`911k` vs `969k` px); see `2026-12-15` Matched-Mask `121/80` results below.*
- **`k4` (`alonsoalvira/wfd-k4-track2-12fold-e1-worker`, `COMPLETE`, `28,945s` / `8.04h`, Official Frozen 12-Fold `E1` `TARGET_FOLDS=[11]`, `train=[2020,2021]`, `val=2019`, `test_year=2018`):**
  Artifacts: `outputs/kaggle/k4_track2_12fold_e1_worker/track2_12fold_e1/fold_11/` (mirrored to `outputs/track2_12fold_e1/fold_11/`).
  - **Ensemble `E1` (`logit_mean`, `TTA=4`):** VAL AP `0.308705` -> **TEST AP `0.488357`** (`2018`, `F1=0.521157`, `IoU=0.352409`, `area_ratio=1.185131`, `event_macro_ap=0.255199` across `172` events). *(All 12 folds subsequently completed; see `12/12` table below.)*

---

## 2026-12-14 Overnight Harvest, Bug Fixes & Next-10h Campaign

### Track 2 Official Frozen 12-Fold `E1` (`11/12` on Disk after `k4` Fold 0 Harvest)
Artifacts: `outputs/kaggle/k4_fold0/`, mirrored reports in `outputs/track2_12fold_e1/fold_00/`, and 11-fold summary in `outputs/track2_12fold_e1/CAMPAIGN_12FOLD_SUMMARY_partial_disk.json` (`CAMPAIGN_12FOLD_SUMMARY.json` stays reserved for `12/12`).
- **`k4` Fold 0 (`train=[2018, 2019]`, `val=2020`, `test_year=2021`):**
  - `convnext_tiny`: `VAL AP = 0.481005` (`best_epoch=12` EMA, `area_ratio=1.014098`) -> **TEST AP `0.594334`** (`F1=0.588144`, `IoU=0.416575`, `area_ratio=1.278749`).
  - `resnet18`: `VAL AP = 0.469164` (`best_epoch=12` raw, `area_ratio=1.010478`) -> **TEST AP `0.584994`** (`F1=0.585804`, `IoU=0.414231`, `area_ratio=1.207636`).
  - **Ensemble `E1` (`logit_mean`, `TTA=4`):** `VAL AP = 0.487932` (`temp=1.014319`, `thr=0.844561`, `val_f1=0.534176`, `area_ratio=0.990093`) -> **TEST AP `0.604141`** (`F1=0.595799`, `IoU=0.424297`, `area_ratio=1.210584`, `event_macro_ap=0.337165` across `156` events).
- **11-Fold Partial `E1` Summary (`folds [0..9, 11]`, missing `[10]`):**
  - **Ensemble `E1` `mean_ap = 0.489630`** (`std_ap = 0.100038`, `mean_f1 = 0.513428`, `mean_iou = 0.348102`, `mean_area_ratio = 1.033252`).
  - **Per-test-year mean AP:** `2018 = 0.485716`, `2019 = 0.316525`, `2020 = 0.493792`, `2021 = 0.604784`.
  - **Single models (11/12):** `convnext_tiny = 0.481768`, `resnet18 = 0.467275`. (`beats_industry_0475=false` / `beats_sota_0478=false` strictly held until `Fold 10` finishes `12/12`).

### Track 3 `FCER + DUDES v2.1` Historical Unmatched-Mask Distillation (`ITER1_TRACK3_SUMMARY.json`, Superseded by `iter5_track3_matched_omega`)
*Superseded on `2026-12-15` by the matched-mask `121/80` evaluation below (`0.063113` Brier, `0.014027` ECE, `0.825055` AUROC over identical `628,849 px`) after discovering raw `ITER1` evaluated teacher (`911,064 px`) and student (`968,701 px`) over unaligned masks.*

### Track 1 `k5` `v7` Ablation & `HJ-NBNet v1 -> v2` (`outputs/kaggle/k5_track1_v7_ablation/track1_v7_ablation/TRACK1_V7_ABLATION_SUMMARY.json`, `test_evaluated=false`)
- `rh_nbnet_11ch_geom_s42`: `0.104614 / 0.102164 / 0.090117` (`mean=0.098965`, `best_epoch=4`, `beats_dormant6_all_horizons=false`).
- `rh_nbnet_11ch_geom_s1337`: `0.102814 / 0.113884 / 0.117584` (`mean=0.111428`, `best_epoch=17`, `beats_dormant6_all_horizons=true`).
- `rh_nbnet_25ch_covdrop035_s42`: `0.129718 / 0.132630 / 0.129176` (`mean=0.130508` 4v-TTA, `best_epoch=20`); single-view `none` (`0.123905`) beats `shuffled` (`0.110393`).
- **`rh_nbnet_25ch_covdrop050_s42` (winner):** `0.140221 / 0.144319 / 0.139823` (**`mean=0.141455`** 4v-TTA, `best_epoch=20`); single-view `none` (`0.135013`) beats `shuffled` (`0.118744`, delta `+0.015827 / +0.010140 / +0.022839`).
- `rh_nbnet_25ch_covdrop050_s1337`: `0.131277 / 0.140745 / 0.144499` (`mean=0.138841` 4v-TTA, `best_epoch=18`); single-view `none` (`0.134655`) beats `shuffled` (`0.132149`, delta `+0.002959 / +0.000770 / +0.003790`).
- **`HJ-NBNet v1 -> v2` (`af9870c`):** `HJ v1` (`covdrop=0.35`, Colab `L4`, `hj_v1_ep1_10_diagnostic.txt`) peaked at `ep=5` (`0.049579 / 0.055942 / 0.059997`) -> `ep=10` (`0.037640 / 0.051704 / 0.051719`) due to vanishing Eikonal gradients (`0.0354` vs `1.356`). Replaced in `af9870c` with smooth `tau*tanh` TSDF + $O(2)$-invariant `|drift|` coupling (`init_speed=2.0`, `max_speed=6.0`, `cfl=0.48`, `max_substeps=16`).

### Code Fixes & Track 2 `v2 -> v2.1` Progression (`a4840a9`, `74f4ef6`, `a6490bf`)
1. **`sincos_pairs_to_xy_vector` NaN gradient fix (`a4840a9`):** Replaced `sqrt(0.0)` with gradient-safe double-where in `wildfire_front/ml/physics_controls.py`, eliminating `0 * inf = NaN` backwards poisoning through `reliability_gate` in `bf16`, plus non-finite loss/grad guards in `scripts/train_track2_v2_smallfire.py`.
2. **Track 2 `v2` Tversky+3x negative ablation & `v2.1` upgrade (`74f4ef6`):** With finite gradients verified (`fold0_val2020_v2` `L4` train loss `0.3859 -> 0.1454`), `Focal + 0.35*Tversky` (`max_weight=3.0`) reached `val_ap=0.424616` at `ep=12` (below `E1` `convnext_tiny` `0.484841`). Upgraded to `v2.1` (`--loss-mode bce_tsdf`, `bce_pos_weight=10.0`, `tsdf_weight=0.02`, mild `[0.75, 1.5]` pre-step `ch 39` weights, E1 `attention_heads=16, full_res_env_channels=24`).
3. **PT-FireSprd Linux manifest path fix (`a6490bf`):** Normalized Windows backslashes (`DATASET.json`) in `scripts/train_track1_pt_iberia.py`.

## 2026-12-15 Official 12/12 E1 Closure, Matched Track 3, Track 1 Fixes & EU Gate 2B

### Track 2 Official Frozen 12-Fold `E1` Complete (`12/12`)
Artifacts: `outputs/track2_12fold_e1/CAMPAIGN_12FOLD_SUMMARY.json` and `outputs/track2_12fold_e1/fold_00..11/` (all 3 frozen SHA-256 contracts verified intact). Full fold table in [`docs/BENCHMARKS.md`](BENCHMARKS.md).
- **`k4` Fold 10 Complete (`train=[2020, 2021]`, `val=2018`, `test_year=2019`):**
  - `convnext_tiny`: `VAL AP = 0.499320` -> **TEST AP `0.323600`**.
  - `resnet18`: `VAL AP = 0.478622` -> **TEST AP `0.280902`**.
  - **Ensemble `E1`:** `VAL AP = 0.500609` -> **TEST AP `0.320579`** (`F1=0.401074`, `IoU=0.250840`, `area_ratio=0.830691` across `74` events).
- **12-Fold Official `E1` Summary (`num_completed=12`, `missing_folds=[]`):**
  - **Ensemble `E1`:** **`mean_ap = 0.475542`** (`std_ap = 0.107141`, **`beats_industry_0475=true`**, `beats_sota_0478=false`), **`mean_f1 = 0.504065`**, **`mean_iou = 0.339997`**, **`mean_area_ratio = 1.016372`**.
  - **Per-test-year mean AP:** `2018 = 0.485716`, `2019 = 0.317876`, `2020 = 0.493792`, `2021 = 0.604784`.
  - **Single models (12/12):** `convnext_tiny = 0.468587`, `resnet18 = 0.451744`.
- **Track 2 Dev / Retired Items:** `alonsoalvira/wfd-k7-track2-iter5-fixed` (`v2.2` Hann/Platt Fold-0 `test_evaluated=false`) `RUNNING` on Kaggle T4. `0 GPU-h V2-A0` without full validation logit dumps is retired.

### Track 3 Matched-Mask `FCER+DUDES` & `Omega_band` (`outputs/colab_cli/iter5_track3_matched_omega/TRACK3_FCER_DUDES_REPORT.json`, `split_disjoint=true`, `121` Train / `80` Eval `2020` Events)
Supersedes raw unaligned-mask `ITER1` (`911k` vs `969k` px) by evaluating teacher and student on identical spatial boundary masks (`temp=1.396742`):
- **`matched_teacher_fcer` (`628,849 px`):** Student OOF Brier `0.063113` (vs Teacher `0.062091`, delta `-0.001022`), ECE `0.014027`, **`error_auroc = 0.825055`**.
- **`matched_gt_fixed_band_r6` (`569,604 px`):** Student OOF Brier `0.068888` (Teacher `0.067843`), ECE `0.021940` (< Teacher `0.022682`), `error_auroc = 0.781440`.
- **`matched_union_fcer` (`695,650 px`, `ASD=7.53 px`):** Student OOF Brier `0.057579` (Teacher `0.056457`), ECE `0.013264`, `error_auroc = 0.834191`.
- **`omega_band_card_calibration` (`1,292` samples / `80` events):** `oof_card_brier = 0.059511`, `oof_card_ece = 0.040976`, `oof_min_confidence = 0.032240`, **`oof_abstain_fraction_045 = 0.427245`** (`breaks_045_abstain_gate=true`, `breaks_legacy_0699_floor=true`).

### Track 1 Causal Control Closure (`k5`, `k6`, `ae3896a` `iter6_t1_fixed`) & `PT-FireSprd v2.0` (`2024` Sealed)
- **Retired (`KILL`):** `FireGraphNet` (`0.057940`), `RH-NBNet covdrop=0.60` (`s1337 = 0.104808`), and **`HJ-NBNet v2` GOFER (`k6`: `K6_HJ_NBNET_V2_SUMMARY.json`)** (`s42` 1v `0.067444` < `constant 0.071019`; `s1337` TTA `0.054801` < `constant 0.061672`).
- **`k5` 3-Seed `covdrop=0.50` Base (`TRACK1_V7_ABLATION_SUMMARY.json`):** `s42 = 0.141455`, `s1337 = 0.138841`, `s2026 = 0.139399` (`s2026` 4v-TTA `none 0.1394 > constant 0.1364 > shuffled 0.1338`).
- **Phase 5 (`iter6_t1_fixed`, `ae3896a` fixes, Colab `T4_HM`):**
  - **GOFER (`20 ep`):** `rh_fixed_compass8` `0.137479` (`s42`) / `0.136367` (`s1337`); vectorized `Selling20` (`rh_fixed_selling20`) `0.129048` (`s42`, TTA `constant - none` shrank to `+0.000845`, `none > shuffled +0.007938`) / `0.126858` (`s1337`), all beating `dormant6`.
  - **`PT-FireSprd v2.0` (`200 m / 2x`, `9` VAL incidents / `26` pairs):** **`pt_rh_nbnet_fixed_none`** reaches **`pooled=0.193783`**, **`incident_mean=0.205283`**, `area_ratio=2.485x`, and **passes causal controls (`none 0.2053 > shuffled 0.1884 > constant 0.1831`)**; **`pt_hj_nbnet_fixed_none`** completes 20 epochs reaching **`pooled=0.250229`**, **`incident_mean=0.238935`** (`pair=0.235834`, `area_ratio=2.104x`, `vs_gfs_learned_sweep_delta=-0.057606`) with **causal controls passing (`none 0.2502 > const 0.2352 > shuf 0.2232` pooled; `0.2389 > 0.2298 > 0.2256` inc-mean)**.

### European Open Datasets (`Zenodo 18200075` & `21978709`) & Gate 2A/2B (`outputs/gate2/pt_medeu_dedup_v1.json`)
- Staged `FireSpread_MedEU` (`103` fires `2017–2023`, `0` in `2024`) + `ZAFM-DW 2026` (`10 m` Scott & Burgan 40 with `Gate 2A` `>=7d` pre-ignition masking) -> **`154` dev records deduplicated into `145` unique clusters (`0` sealed `>=2024`)**. Retired `GO_TRANSFER_LOFO`.

---

## 2026-12-22 Official 12/12 `E2-Fast` SOTA Closure (`0.491540` AP), `ITER8`/`ITER9` & Workbench Red-Team Synthesis

### Track 2 Official 12-Fold `E2-Fast` Complete (`12/12`, `beats_sota_0478=true`)
Artifacts: `outputs/track2_12fold_e2/CAMPAIGN_12FOLD_E2_SUMMARY.json` and `outputs/track2_12fold_e2/fold_{00..11}/ensemble/FOLD_{00..11}_E2_ENSEMBLE_TEST_REPORT.json` (`12/12` `test_evaluated=true`, `missing_folds=[]`, all 3 frozen `E1` SHA-256 files untouched). Full table in [`docs/BENCHMARKS.md`](BENCHMARKS.md).
- **Mean Test AP:** **`0.491540`** (`std=0.101081`) vs. frozen `E1` `0.475542` (**`+0.015998` AP**, **`12/12` folds beat `E1`**) and vs. published 12-fold LOYO ceiling `0.478` (**`+0.013540` AP**).
- **Per-test-year mean AP:** `2018=0.500890` (`+0.015174`), **`2019=0.342598` (`+0.024722`, `F03 +0.028571`!)**, `2020=0.510041` (`+0.016249`), `2021=0.612633` (`+0.007849`).
- **F1 / IoU / AR:** `GlobalPlatt F1=0.513016`, `IoU=0.347403`, `mean AR=1.105051` (`5/12` in `[0.85, 1.15]`); `SizePlatt F1=0.511542`, `IoU=0.345919`, `mean AR=1.130547` (`5/12` in `[0.85, 1.15]`).

### Track 3 `ITER9` Leak-Free `FCER+DUDES` & Nested Event-Level CRC (`Colab T4`, `test_evaluated=false`)
Fixes `y_arr[i].any()` leakage in `has_band` and replaces card-level CRC with strictly nested event-grouped CRC (`n_ev=64.0`) in [`wildfire_front/ml/fcer_dudes.py`](../wildfire_front/ml/fcer_dudes.py). Supersedes legacy `ITER8` card metrics:
- `rich48_hybrid_s42`: `Brier=0.060594` (Teacher `0.062091`), **`AUROC=0.853814`**, `ECE=0.013903`, `omega_r008_brier=0.048688`, `abstain@0.45=40.09%`, CRC `α=0.10` **`98.45%` accepted (`event_risk=0.042454<=0.10`)**.
- `rich64_totent_s1337`: `Brier=0.060594`, `ECE=0.013681`, `AUROC=0.851730`, **`omega_r008_brier=0.047374`**, `omega_r008_ece=0.032332`, CRC `α=0.10` **`98.61%` accepted (`event_risk=0.043165<=0.10`)**.
- `rich48_totent_s42`: `Brier=0.060979`, `AUROC=0.848751`, `omega_r008_brier=0.049027`, CRC `α=0.10` **`98.84%` accepted (`event_risk=0.043621<=0.10`)**.

### Track 1 `ITER8` Receipts & `ITER9` Surgical Fixes (`2021`/`2024` Sealed)
- `ITER8 PT-FireSprd` (`outputs/colab_cli/iter8_pt_iberia_sota/ITER8_PT_SUMMARY.json` & `_v2`): `pt_decoupled_selling_s2026 = 0.293904` (vs `gfs_learned_sweep = 0.296541`), `ens_3seed_v1_fixedcal = 0.282500` (`AR=1.471x`, `causal_pass=true`); `pt_hj_selling` killed (`0.220138`, `causal_pass=false`). Honest caveat: `ZAFM-DW 2026` has post-ignition vintage on `2015–2019` fires.
- `ITER8 GOFER` (`outputs/colab_cli/iter8_gofer_sota/ITER8_GOFER_SUMMARY.json`): `gofer_rh_wgate_s2026 = 0.145737` (`beats_dormant6=true`), `ens_3seed = 0.141260` (trails `const=0.141846` by `-0.000586` due to `h1` `65–134` `zero_active` origins).
- **Applied `ITER9` fixes (running live on Colab `wfd_iter9`):** detached `p_active` from pooled active Tversky, `covdrop=0.05`, `+0.0` vel pad, selective `cov_proj` z-norm, unified `hurdle_gate_sharpness`, `gaps[-1]`, and `PT_PHYSICS_CHANNELS 11..22`. Full Workbench mega-wave synthesis in [`docs/WORKBENCH_MEGA_WAVE_SYNTHESIS_2026-12-22.md`](WORKBENCH_MEGA_WAVE_SYNTHESIS_2026-12-22.md).

