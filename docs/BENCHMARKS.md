# Verified Benchmarks & Experimental Receipts (December 22, 2026)

This document consolidates the verified empirical results across all **WildfireFrontDynamics** research and operational tracks. Every number is traced directly to checked-in reports and frozen artifact hashes.

> **Evaluation & Claim Boundaries**
> - **Real GPU metrics** vs. **synthetic solver/calibration verification** vs. **pending live runs** are strictly separated.
> - **Sealed holdouts untouched (`test_evaluated=false`):** `GOFER 2021`, `PT-FireSprd 2024`, `RCDA`, `ABoVE`, and `WSTS Fold-0 2021` during dev selection.
> - **Frozen Track 2 `E1` contracts untouched:** SHA-256 checksums for [`config/wsts_frozen_12fold_recipe_v1.json`](../config/wsts_frozen_12fold_recipe_v1.json) (`3e488b3e...`), [`scripts/train_track2_wsts_utae_ar.py`](../scripts/train_track2_wsts_utae_ar.py) (`77bc80aa...`), and [`scripts/eval_track2_12fold_ensemble.py`](../scripts/eval_track2_12fold_ensemble.py) (`07811559...`).
> - **Operational discipline:** `Ops ROS != ML IoU`; `GO_Q = partial`; `GO_MES+ = false`; `not tactical dispatch`.

---

## 1. Track 2 — Daily Spread (`WildfireSpreadTS` 43ch, Official 12-Fold LOYO)

### 1.1 Official `E2-Fast` Ensemble (`12 / 12` Folds Complete — Beats `0.478` Published Ceiling!)

`E2-Fast` (`config/wsts_e2_12fold_recipe_v1.json`) is a 2-member logit-mean ensemble (`convnext_tiny` + `resnet34d`, `bce_tsdf` loss, `tile_overlap` Hann blending, leak-free validation-fitted Platt calibration). Every single one of the **`12 / 12` official LOYO folds beats frozen `E1`** (`outputs/track2_12fold_e2/CAMPAIGN_12FOLD_E2_SUMMARY.json`, `num_completed = 12`, `missing_folds = []`, all `12/12` `test_evaluated = true`).

| Metric (`CAMPAIGN_12FOLD_E2_SUMMARY.json`) | **`E2-Fast` (12-Fold Mean)** | Frozen `E1` (12-Fold Mean) | Delta (`E2 - E1`) | Published 12-Fold LOYO Bar |
|---|---:|---:|---:|---|
| **Pooled Micro Test AP** | **`0.491540`** (`std 0.101081`) | `0.475542` (`std 0.107141`) | **`+0.015998`** | **`beats_sota_0478 = true`** (`+0.013540` vs `0.478` Veg / `UTAE-AR`; `+0.016540` vs `0.475` All) |
| **Test F1 (`GlobalPlatt` / `SizePlatt`)** | **`0.513016`** / `0.511542` | `0.504065` | **`+0.008951`** | — |
| **Test IoU (`GlobalPlatt` / `SizePlatt`)** | **`0.347403`** / `0.345919` | `0.339997` | **`+0.007406`** | — |
| **Area Ratio (`GlobalPlatt` / `SizePlatt`)** | `1.105051` / `1.130547` | `1.016372` | `+0.088679` | `5 / 12` folds inside `[0.85, 1.15]` (both GP & SP) |

**Per-Test-Year Mean AP (`E2-Fast` vs. Frozen `E1`):**
- **`2018` (`3` folds):** **`0.500890`** vs. `0.485716` (`+0.015174`)
- **`2019` (`3` folds, hard drought/small-fire year):** **`0.342598`** vs. `0.317876` (**`+0.024722`**)
- **`2020` (`3` folds):** **`0.510041`** vs. `0.493792` (`+0.016249`)
- **`2021` (`3` folds):** **`0.612633`** vs. `0.604784` (`+0.007849`)

#### Official `E2-Fast` vs. `E1` Fold-by-Fold Test Receipts (`Folds 0..11`)

| Fold | Test Year | **`E2-Fast` AP** | `E1` AP | `Δ AP` | `E2` GP F1 | `E2` GP IoU | `E2` GP AR | `E2` SP F1 | `E2` SP IoU | `E2` SP AR | `E1` AR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `2021` | **`0.610546`** | `0.604141` | `+0.006405` | `0.599336` | `0.427894` | `1.1299` | `0.591733` | `0.420185` | `1.2180` | `1.2106` |
| `1` | `2020` | **`0.500612`** | `0.489586` | `+0.011026` | `0.526192` | `0.357029` | `0.9232` | `0.521557` | `0.352775` | `0.8601` | `0.8234` |
| `2` | `2021` | **`0.621330`** | `0.613145` | `+0.008185` | `0.580604` | `0.409050` | `1.5111` | `0.578036` | `0.406505` | `1.5360` | `1.4092` |
| `3` | `2019` | **`0.342221`** | `0.313650` | **`+0.028571`** | `0.405429` | `0.254256` | `0.6998` | `0.412759` | `0.260048` | `0.7732` | `0.5967` |
| `4` | `2020` | **`0.523579`** | `0.502025` | `+0.021554` | `0.527067` | `0.357835` | `1.2947` | `0.525968` | `0.356823` | `1.3112` | `1.1858` |
| `5` | `2019` | **`0.340397`** | `0.319400` | `+0.020997` | `0.412839` | `0.260112` | `0.8428` | `0.412349` | `0.259723` | `0.8824` | `0.9360` |
| `6` | `2021` | **`0.606022`** | `0.597066` | `+0.008956` | `0.585452` | `0.413880` | `1.3665` | `0.585473` | `0.413901` | `1.3435` | `1.2550` |
| `7` | `2018` | **`0.496999`** | `0.482515` | `+0.014484` | `0.525258` | `0.356169` | `0.9345` | `0.526515` | `0.357326` | `0.9659` | `0.8492` |
| `8` | `2020` | **`0.505932`** | `0.489765` | `+0.016167` | `0.526063` | `0.356910` | `1.0360` | `0.523782` | `0.354813` | `1.0325` | `0.8160` |
| `9` | `2018` | **`0.495304`** | `0.486275` | `+0.009029` | `0.521009` | `0.352273` | `1.2800` | `0.518131` | `0.349647` | `1.3204` | `1.0988` |
| `10` | `2019` | **`0.345177`** | `0.320580` | `+0.024597` | `0.420969` | `0.266600` | `0.8964` | `0.419213` | `0.265193` | `0.9189` | `0.8307` |
| `11` | `2018` | **`0.510368`** | `0.488357` | `+0.022011` | `0.525974` | `0.356828` | `1.3459` | `0.522988` | `0.354085` | `1.4046` | `1.1851` |

*Audit context (`docs/WORKBENCH_MEGA_WAVE_SYNTHESIS_2026-12-22.md`): Verified published 12-fold LOYO ceiling is `0.475 ± 0.091` All (`Lahrichi et al., 2025`), `0.478 ± 0.085` Veg, and `0.478 ± 0.074` (`UTAE-AR` `3.16M`, `Guillen et al., 2026`). Non-comparable 2026 headlines (Fold-0-only `AR=4.24–4.82x`, `128x128` center crops, or `"Fire Continues"` subsets) are excluded from apples-to-apples rankings. Note: cross-year `AR` overshoot on `F02/F04/F06/F09/F11` is diagnosed to `Platt l2_reg * b^2` shrinking `b` toward `0` instead of `-ln(10)` and is the #1 target for post-hoc `E3` calibration.*

### 1.2 Frozen `E1` Ensemble (`12 / 12` Folds Complete)

`E1` is a 2-member logit-mean ensemble (`convnext_tiny` + `resnet18`, ImageNet-pretrained backbones, LTAE temporal attention with 16 heads, ConvGRU 1-step rollout `w=0.35`, reliability gating, BCE+TSDF loss over 43 directional physics/fire channels, 4-view D4 TTA, temperature & threshold fitted strictly on each fold's validation year).

| Metric (`CAMPAIGN_12FOLD_SUMMARY.json`) | `E1` Ensemble (12-Fold Mean) | `convnext_tiny` (12-Fold Mean) | `resnet18` (12-Fold Mean) |
|---|---:|---:|---:|
| **Pooled Micro Test AP** | **`0.475542`** (`std 0.107141`) | `0.468587` (`std 0.106957`) | `0.451744` (`std 0.109471`) |
| **Test F1** | **`0.504065`** | `0.498990` | `0.489976` |
| **Test IoU** | **`0.339997`** | `0.335325` | `0.327380` |
| **Area Ratio** (`pred / obs`) | **`1.016372`** | `1.025134` | `1.034156` |
| **Beats `0.475` Industry Reference** | **`true`** | `false` | `false` |
| **Beats `0.478` Literature Target** | `false` (gap `-0.002458`) | `false` | `false` |

**Per-Test-Year Mean AP (`E1` Ensemble):**
- **`2018` (`3` folds):** `0.485716`
- **`2019` (`3` folds):** `0.317876` (low-signal drought/small-fire regime; small-fire AP `<500 px` averages ~`0.08`)
- **`2020` (`3` folds):** `0.493792`
- **`2021` (`3` folds):** `0.604784`

![Track 2 12-Fold WSTS Dec 15 Results](assets/figures/fig_wsts_12fold_dec15.png)

#### Fold-by-Fold Test Receipts (`Folds 0..11`)

| Fold | Train Years | Val Year | Test Year | `E1` Val AP | `E1` Test AP | `E1` Test F1 | `E1` Test IoU | Area Ratio | `convnext_tiny` Test AP | `resnet18` Test AP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `2018, 2019` | `2020` | `2021` | `0.487932` | `0.604141` | `0.595799` | `0.424297` | `1.2106` | `0.594334` | `0.584994` |
| `1` | `2018, 2019` | `2021` | `2020` | `0.608218` | `0.489586` | `0.516745` | `0.348386` | `0.8234` | `0.482569` | `0.473646` |
| `2` | `2018, 2020` | `2019` | `2021` | `0.321460` | `0.613145` | `0.586941` | `0.415369` | `1.4092` | `0.607004` | `0.589602` |
| `3` | `2018, 2020` | `2021` | `2019` | `0.605243` | `0.313650` | `0.368355` | `0.225757` | `0.5967` | `0.302672` | `0.277169` |
| `4` | `2018, 2021` | `2019` | `2020` | `0.322694` | `0.502025` | `0.523996` | `0.355010` | `1.1858` | `0.493658` | `0.492576` |
| `5` | `2018, 2021` | `2020` | `2019` | `0.499550` | `0.319400` | `0.405816` | `0.254561` | `0.9360` | `0.308444` | `0.304731` |
| `6` | `2019, 2020` | `2018` | `2021` | `0.482731` | `0.597066` | `0.589787` | `0.418225` | `1.2550` | `0.592271` | `0.554475` |
| `7` | `2019, 2020` | `2021` | `2018` | `0.600357` | `0.482515` | `0.510190` | `0.342453` | `0.8492` | `0.481084` | `0.450570` |
| `8` | `2019, 2021` | `2018` | `2020` | `0.489188` | `0.489765` | `0.509703` | `0.342015` | `0.8160` | `0.484064` | `0.471553` |
| `9` | `2019, 2021` | `2020` | `2018` | `0.490681` | `0.486275` | `0.519219` | `0.350639` | `1.0988` | `0.480119` | `0.470247` |
| `10` | `2020, 2021` | `2018` | `2019` | `0.500609` | `0.320580` | `0.401074` | `0.250840` | `0.8307` | `0.323600` | `0.280902` |
| `11` | `2020, 2021` | `2019` | `2018` | `0.308705` | `0.488357` | `0.521157` | `0.352409` | `1.1851` | `0.473225` | `0.470460` |

*Note: Fold 0 pre-campaign dev selection on VAL `2020` reached `0.496135` AP; `CAMPAIGN_12FOLD_SUMMARY.json` records `0.487932` VAL / `0.604141` TEST for the frozen `k4` Fold 0 run.*

### 1.2 Fold-0 Selection, Causal Physics Controls & Dev Ablations (`VAL 2020`, `test_evaluated=false`)

- **Causal attribution (`config/wsts_frozen_12fold_recipe_v1.json`):**
  - **Part A (1-view inference sensitivity on `convnext_tiny`):** `none = 0.477602`, `constant = 0.474029` (`-0.003574`), `shuffled = 0.477489` (`-0.000113`).
  - **Part B (retrained from scratch on `resnet18`, 4-view TTA):** real physics `0.476715` (`area_ratio 1.1105`) drops under **`constant = 0.472823` (`-0.003893`, `area_ratio 0.9301`)** and **`shuffled = 0.469296` (`-0.007419`, `area_ratio 0.9006`)**.
- **Track 2 `v2` Dev Ablations (Fold-0 VAL `2020`):**
  - `k2` HF backbones: `convnextv2_tiny = 0.464209`, `convnext_small = 0.457512`, `v2_ensemble = 0.471007`.
  - `k3` rollout/backbone ablation: `resnet34d = 0.467888`, `convnext_tiny_rollout2 = 0.477692`, `v2_ensemble = 0.488011`.
  - **Active live run:** `alonsoalvira/wfd-k7-track2-iter5-fixed` (`RUNNING` on Kaggle T4 — tests Hann boundary tiling blend + `v2.1` Fold-0 calibration without touching sealed `2021` TEST).

---

## 2. Track 1 — Sub-Daily Physics-ML (`Selling20` / `GOFER` / `PT-FireSprd v2.0`)

### 2.1 Synthetic PDE & Implicit-Adjoint Verification Only (Not Trained Wildfire Metrics)

From evolutionary synthesis (`track1_alphaevolve_anisotropic_solver.md`, pure-PyTorch CPU/GPU sandbox):
- **`Selling20` (`prog-bizarre-quail`) vs. 8-neighbor Eikonal baseline:**
  - Authoritative synthetic verifier score: `40.92627` -> **`177.51369`** (`+333.74%`, all hard gates pass).
  - High-anisotropy (`>=16:1`) active-plume cone relative L2 error: `2.1936` -> **`0.0661`** (**`33.2x` reduction**).
  - Extreme **`80:1`** mean cone L2 error: `3.7497` -> **`0.0549`** (**`68.3x`**; `116.1x` at `80:1`, `63 deg`).
  - **Implicit adjoint vs. float64 finite differences:** cosine **`1.0000000000`**, relative error `7.77e-09` (`G`), `4.43e-09` (`b`), `4.71e-08` (end-to-end `raw_params`).
  - **Memory profile (`B=16, 128x128`):** **`719.2 MB`** peak (`O(B*H*W)` linear scaling).

### 2.2 Real GPU `GOFER` Hourly VAL (`+1h / +2h / +3h`, `2021` Sealed, `test_evaluated=false`)

- **Deterministic & Uncalibrated Physics Baselines:**
  - `dormant6_1h_val_v1`: `+1h = 0.096221`, `+2h = 0.103221`, `+3h = 0.114498` VAL growth IoU (vs. velocity baseline `0.056199 / 0.050670 / 0.052548`; `-12.4% / -25.5% / -13.2%` boundary MAE reduction across `712` origins).
  - Uncalibrated `ELMFIRE` (`primary_fmc90`, `30 m`, dormant August Complex origin): **`+72.63 ha (+1h)`, `+146.07 ha (+2h)`, `+229.14 ha (+3h)`** false predicted growth (`91.0 / 178.5 / 267.6 m` boundary MAE).
- **Neural-Physics GPU Benchmarks on `GOFER` VAL:**

| Run / Experiment | Source Artifact | `+1h` / `+2h` / `+3h` IoU | Mean VAL IoU | Causal Controls (`none` vs `constant` / `shuffled`) | Verdict |
|---|---|---|---:|---|---|
| `RH-NBNet 25ch covdrop=0.50` (`s42`, 4v-TTA) | `TRACK1_V7_ABLATION_SUMMARY.json` | `0.1402 / 0.1443 / 0.1398` | **`0.141455`** | 1v `none 0.1350 > shuf 0.1187` (`+0.0163`), `const 1v 0.1387` | Active Base |
| `RH-NBNet 25ch covdrop=0.50` (`s1337`, 4v-TTA) | `TRACK1_V7_ABLATION_SUMMARY.json` | `0.1313 / 0.1407 / 0.1445` | **`0.138841`** | 1v `none 0.1347 > shuf 0.1321` (`+0.0025`), `const 1v 0.1407` | Active Base |
| `RH-NBNet 25ch covdrop=0.50` (`s2026`, 4v-TTA) | `TRACK1_V7_ABLATION_SUMMARY.json` | `0.1259 / 0.1459 / 0.1464` | **`0.139399`** | TTA `none 0.1394 > const 0.1364 > shuf 0.1338` | All Controls Pass |
| `RH-NBNet 25ch covdrop=0.60` (`s1337`, 4v-TTA) | `ITER2_T1_V72_SUMMARY.json` | `0.1012 / 0.1065 / 0.1067` | `0.104808` | Controls inverted + fails `dormant6` | **KILLED** |
| `HJ-NBNet v2` (`k6`, `s42` 1v / `s1337` TTA) | `K6_HJ_NBNET_V2_SUMMARY.json` | — | `0.067444` / `0.054801` | Loses to `constant` (`0.0710` / `0.0617`) and `shuffled` | **KILLED** |
| `rh_fixed_compass8` (`s42` / `s1337`, Phase 5) | `iter6_t1_fixed` snapshot (`20 ep`) | `s42: 0.1307 / 0.1383 / 0.1435` | `0.137479` / `0.136367` | `beats_dormant6=true`; `none > shuf` (`+0.0052` TTA on `s42`) | Fixed Baseline |
| `rh_fixed_selling20` (`s42` / `s1337`, Phase 5) | `iter6_t1_fixed` snapshot (`20 ep`) | `s42: 0.1200 / 0.1335 / 0.1336` | `0.129048` / `0.126858` | `beats_dormant6=true`; `const - none` gap shrunk to `+0.000845` TTA on `s42`, `none > shuf` (`+0.0079` TTA) | Verified Fixed |

### 2.3 Real GPU Iberian Transfer (`PT-FireSprd v2.0`, `9` VAL Incidents / `26` Pairs, `2024` Sealed)

| Experiment | Resolution & Fix State | Pooled Growth IoU | Incident-Mean Growth IoU | Area Ratio | Causal Ordering (`none` vs `shuffled` vs `constant`) |
|---|---|---:|---:|---:|---|
| `pt_rh_nbnet_none` (`ITER4`) | Pre-fix | `0.191309` | `0.177135` | `3.284x` | **FAILED** (`shuffled 0.1966 > none`) |
| `pt_hj_nbnet_none` (`ITER4`) | Pre-fix | `0.204183` | `0.184449` | `2.566x` | Underperforms sweep (`-0.1121`) |
| **`pt_rh_nbnet_fixed_none`** (Phase 5) | Post-`ae3896a` (`200 m / 2x` area balance) | **`0.193783`** | **`0.205283`** (`pair 0.205826`) | **`2.485x`** | **PASSED (`none 0.2053 > shuf 0.1884 > const 0.1831`)** |
| **`pt_hj_nbnet_fixed_none`** (Phase 5) | Post-`ae3896a` (`200 m / 2x` + smooth tanh HJ) | **`0.250229`** | **`0.238935`** (`pair 0.235834`) | **`2.104x`** | **PASSED (`none 0.2502 > const 0.2352 > shuf 0.2232` pooled; `none 0.2389 > shuf 0.2298 > const 0.2256` inc-mean)** |

---

## 3. Track 3 — Boundary Uncertainty (`FCER+DUDES` & `Omega_band` Decision Card Calibration)

Trained and evaluated on event-disjoint `WSTS 2020` splits (`121` train events / `80` eval events, `split_disjoint=true`, `test_evaluated=false`, `temp=1.396742`) in `outputs/colab_cli/iter5_track3_matched_omega/TRACK3_FCER_DUDES_REPORT.json`:

### 3.1 Matched-Mask Distillation Evaluation (Correcting Legacy Mask Drift)

| Evaluation Band | Pixel Count | Student OOF Brier | Teacher OOF Brier | Student OOF ECE | Error AUROC |
|---|---:|---:|---:|---:|---:|
| **`matched_teacher_fcer`** | `628,849 px` | `0.063113` | `0.062091` (`delta -0.001022`) | **`0.014027`** | **`0.825055`** |
| **`matched_gt_fixed_band_r6`** | `569,604 px` | `0.068888` | `0.067843` (`delta -0.001045`) | **`0.021940`** (< Teacher `0.022682`) | `0.781440` |
| **`matched_union_fcer`** (`ASD 7.53 px`) | `695,650 px` | `0.057579` | `0.056457` (`delta -0.001122`) | `0.013264` | `0.834191` |

*Note: Supersedes earlier unmatched-mask `ITER1` (`911,064` teacher vs. `968,701` student px), which produced a mask-size artifact ahead of the teacher (`matched_teacher_fcer` Brier `0.063113` vs. `0.062091` is the corrected apples-to-apples metric). Both regimes decisively break the `0.6990` legacy baseline AUROC floor (`breaks_legacy_0699_floor=true`).*

### 3.2 Card-Level `Omega_band` L2-Platt Calibration (`GO / HOLD / ABSTAIN`)

- **Calibration features:** `[mean_u, q95_u, is_empty_band]` over `1,292` frame predictions (`80` held-out events, `positive_rate = 0.6006` at Brier cutoff `0.08`).
- **OOF Brier:** **`0.059511`** · **OOF ECE:** **`0.040976`**
- **Confidence range:** `min = 0.032240`, `p10 = 0.091592`, `max = 0.995057`
- **Abstention @ `0.45`:** **`42.72%`** (`oof_abstain_fraction_045 = 0.427245`, `breaks_045_abstain_gate=true`)

### 3.3 `ITER9` Leak-Free `FCER+DUDES` & Nested Event-Level CRC (`Colab Tesla T4`, `test_evaluated=false`)

Following the Dec 22 Red-Team Audit (`docs/WORKBENCH_MEGA_WAVE_SYNTHESIS_2026-12-22.md`), [`wildfire_front/ml/fcer_dudes.py`](../wildfire_front/ml/fcer_dudes.py) was patched to eliminate the `has_band` ground-truth leak (`y_arr[i].any()` removed; strictly observable `m_i.any() and (p_arr[i] >= 0.5).any()`) and enforce strictly nested inner-`GroupKFold` event-level Conformal Risk Control (`crc_granularity = "event_grouped_nested_oof"`, `mean_train_events = 64.0`). Legacy `ITER8` card-level `omega_r008` / `CRC` numbers are superseded by these verified leak-free results (`n_matched_pixels = 628,849 px`):

| Run (`ITER9`, Leak-Free) | Matched Brier (Teacher `0.062091`) | Matched ECE | Matched AUROC (Teacher `0.837275`*) | `omega_r008` Brier | `omega_r008` ECE | `omega_r008` Abstain @ `0.45` | Nested Event CRC `α=0.10` Accepted (`event_risk`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`rich48_hybrid_s42`** | **`0.060594`** | `0.013903` | **`0.853814`** | `0.048688` | `0.036433` | **`40.09%`** (`pos 63.08%`) | **`98.45%`** (`0.042454 <= 0.10`, brier `0.052237`) |
| **`rich64_totent_s1337`** | **`0.060594`** | **`0.013681`** | `0.851730` | **`0.047374`** | **`0.032332`** | `40.17%` (`pos 62.77%`) | **`98.61%`** (`0.043165 <= 0.10`, brier `0.052635`) |
| **`rich48_totent_s42`** | `0.060979` | `0.014476` | `0.848751` | `0.049027` | `0.035763` | **`40.09%`** (`pos 63.08%`) | **`98.84%`** (`0.043621 <= 0.10`, brier `0.053118`) |

*\*Note: `rich48_hybrid_s42` logs `teacher_matched_auroc = 0.789680` reflecting the teacher's hybrid/MI target vs. `0.837275` total entropy on `totent` runs.*

---

## 4. Operational CLM Thermal Front, Dual CEMS Architecture & Open EU Corpus

| Domain | Metric / Receipt | Source Artifact |
|---|---|---|
| **Tobarra LWIR Front** | Primary ROS **`5.71 m/min`** vs. INFOCAM **`7.0 m/min`** (`ratio = 0.82`, Grade A, `39.0 ha`, `35` frames) | [`docs/COMPARE_CLM_VS_OPEN_SCORECARD.json`](../docs/COMPARE_CLM_VS_OPEN_SCORECARD.json), `data/infocam_anchors.json` |
| **La Estrella (`2024450280`)** | `15` KMZ timeline (`23.2 ha -> 2,683 ha peak -> 2,524 ha`); fail-closed **`ABSTAIN`** on `575 min` overnight gap (`+1,068.7 ha`) & `-215.1 ha` remap | `outputs/geacam_estrella_polan/BRIEFING.json` |
| **CLM Thermal LOFO** | **`4 / 4` folds positive** vs. persistence copy baseline (**mean delta `+0.2671` IoU**: Cardoso `0.7978`, La Estrella ACOM1 `0.7832`, ACOM2 `0.6932`, Tobarra `0.4938`) | [`docs/CLM_LOFO_ALL_FOLDS_REPORT.json`](../docs/CLM_LOFO_ALL_FOLDS_REPORT.json) |
| **CLM Lab Product (`clm_ensemble_v34`)** | Catalog holdout IoU **`0.8963`** (`+0.2545` vs. copy, provenance-only); Honest `U1 TEST` (`n=200`): mean IoU **`0.8569`**, selective@80 **`0.9034`**, patch ECE `0.1528` | [`docs/ML_PRODUCT_GO_STATUS.json`](../docs/ML_PRODUCT_GO_STATUS.json) |
| **Dual Scorecard** | **Dual Ops + Open CEMS = `95.0 / 100`** vs. ML-only `39.0 / 100` (wins `5 / 6` weighted axes; `4` Copernicus EMS packs up to `29,000 ha`) | [`docs/COMPARE_CLM_VS_OPEN_SCORECARD.json`](../docs/COMPARE_CLM_VS_OPEN_SCORECARD.json) |
| **European Deduplication (Gate 2B)** | `51` dev `PT-FireSprd` + `103` `FireSpread_MedEU` (`Zenodo 18200075`) + `ZAFM-DW 2026` (`Zenodo 21978709`, Gate 2A) -> **`145` unique clusters**, **`0` sealed records (`>=2024`)**, `8` cross-dataset/multi-record complexes | `outputs/gate2/pt_medeu_dedup_v1.json` |

![Dual Scorecard and Iberian Corpus](assets/figures/fig_dual_scorecard_cems.png)
