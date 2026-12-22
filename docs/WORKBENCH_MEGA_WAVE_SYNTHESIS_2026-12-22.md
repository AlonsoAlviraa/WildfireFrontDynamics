# Co-Scientist Workbench Dec 22 Mega-Wave Synthesis & Red-Team Audit

**Status:** Sanitized technical synthesis of the 7-front Google Co-Scientist Workbench (`Gemini 4 Neon`) campaign launched on **December 22, 2026**, strictly separating **(a) real GPU training receipts**, **(b) synthetic / verifier checks**, and **(c) projections / hypotheses**.  
**Governance:** Zero edits to SHA-256 frozen Track 2 `E1` files (`config/wsts_frozen_12fold_recipe_v1.json`, `scripts/train_track2_wsts_utae_ar.py`, `scripts/eval_track2_12fold_ensemble.py`). Sealed holdouts (`GOFER 2021`, `PT-FireSprd 2024`, `RCDA`, `ABoVE`, dev `WSTS Fold-0 2021`) untouched. Operational rails unchanged (`Ops ROS != ML IoU`, `GO_Q = partial`, `GO_MES+ = false`, `FREEZE_ML_AND_REQUEST_DATA`, non-tactical decision support).

---

## 1. Status of All 7 Parallel Workbench Fronts (as of 19:15 CET, Dec 22, 2026)

| Front | Workflow | Folder / Key Artifact | Status |
|---:|---|---|---|
| 1 | `/AlphaEvolve` (Track 2 E2 Calibration) | `track2_e2_calibration_evolve/` (`exp-true-sturgeon`, `prog-spry-snail`) | **COMPLETE** (`101/101`, `0` failures, `105.9 min`) |
| 2 | `/AlphaEvolve` (Track 1 `Selling20++` + Hurdle) | `track1_selling20pp_zero_collapse_hurdle/` | **RUNNING** (`200` max programs approved `19:14 CET`) |
| 3 | `/Data Science Analysis` (Forensics) | `forensic_audit_2026_12_22/WFD_FORENSIC_DSA_REPORT_2026-12-22.md` | **COMPLETE** |
| 4 | `/Hypothesis Generation` (`cosci/run-4`) | `cosci/run-4/` (`2,260` sources in `knowledge.md`) | **RUNNING** (tournament + 3 refinement rounds approved `19:14 CET`) |
| 5 | `/Literature Review` (2023–2026) | `literature_review_wildfire_front_dynamics_2023_2026.md` (`616`-work corpus + arXiv full-text) | **COMPLETE** (verified 12-fold LOYO global leaderboard!) |
| 6 | `/Result Reproduction` (Red-Team Audit) | `wfd_dec22_repro_audit/DEC22_REPRO_REDTEAM_AUDIT.md` | **COMPLETE** (critical real bugs caught & verified!) |
| 7 | `/Dataset Search` (Open 2020–2026) | `open_datasets_2026/wfd_open_datasets_2026_report.md` | **COMPLETE** (`25` new open datasets ranked by ROI/GB) |

---

## 2. Critical Red-Team Bugs Caught (Front 6 — Executable Verifier Proofs)

1. **FIXED IMMEDIATELY — Track 3 `wildfire_front/ml/fcer_dudes.py` (`omega_band` target leak & nested event-level CRC):**
   - **Bug 1 (`has_band` ground-truth leak):** Line 699 previously computed `has_band = bool(m_i.any()) and (bool(y_arr[i].any()) or bool((p_arr[i] >= 0.5).any()))`, leaking ground truth into card features/strata (pure-noise card Brier `0.0004` vs `0.2500` chance). **Fixed locally** to strictly observable `bool(m_i.any()) and bool((p_arr[i] >= 0.5).any())` and locked with `test_omega_band_has_no_target_leakage_and_nested_event_crc`.
   - **Bug 2 (CRC cross-fold leak & card-level `n`):** The CRC loop reused global `oof_conf[tr_idx]` and used correlated card count (`n ≈ 832`) instead of independent event count (`n_ev = 64`), causing `38.4%` exceedance of `alpha = 0.10` in 500 MC trials. **Fixed locally** using strictly nested inner `GroupKFold` confidence predictions and monotone bounded event-level risk `L_e(tau) = mean_{i in e}(brier_i * 1[conf_i >= tau])` with `n_ev_tr`.
   - **Implication for historical `ITER8` reports:** Pixel-level matched-mask `FCER+DUDES` distillation metrics (`Brier 0.060399` vs Teacher `0.062091`, `AUROC 0.852069–0.852350`, `ECE 0.013540`) remain **unaffected** (note audit caveat: `rich48_hybrid_s42` logged `teacher_matched_auroc = 0.789680` MI vs `0.837275` total entropy). Legacy `ITER8` `omega_r008` / `CRC 98.45%` card numbers are **explicitly superseded** until re-evaluated with the fixed leak-free card calibrator.

2. **Queued Surgical Fixes (Track 1 `PT-FireSprd` & `GOFER` — Verified Root Causes, Pending Next GPU Wave):**
   - `scripts/train_track1_pt_iberia.py`: `dt_prev_h = float(gaps[0])` mis-scales velocity `8.0x` on unequal gaps; `_mask_to_tsdf` mixes `500 m` spatial units with Eikonal hours; in-sample TRAIN threshold drives VAL `AR = 1.471–2.146x`; `ZAFMFuelSampler` masks only `cur_2x > 0` (leaving future growth exposed to post-ignition scars — **replace with strictly pre-fire `Dynamic World V1` `y_fire - 1`** and include fuel channels in `PT_PHYSICS_CHANNELS`).
   - `wildfire_front/ml/decoupled_selling_hurdle.py`: `cov_proj` z-norm zeroes uniform GFS channels `11..15` (`max = 4.44e-15`); `hurdle_gate_sharpness` train (`2.5x`) vs infer (`6.0x`) jump `0.1753`.
   - `wildfire_front/ml/hourly_randers_hurdle.py` & `scripts/train_track1_rh_nbnet.py`: pooled marginal Focal-Tversky reverses gradient sign on weak `1–5 px` active fires (`dL_marg/dh > 0`, pushing them dormant!), compounded by `covariate_dropout = 0.25` and `+3.0` velocity-channel padding.
   - `physics_eikonal_selling20`: 1-px `F = 0` barrier tunneling (`T_behind = 0.3354 h` vs `Compass8 = 48.0 h`) — target of active AlphaEvolve #2 (`track1_selling20pp_zero_collapse_hurdle`).

3. **Verified Track 2 `E2-Fast` Integrity & Calibration Findings (Fronts 3 & 6):**
   - **`T2-1a PASS` (Real GPU):** Zero TEST leakage, `3/3` SHA-256 frozen `E1` match, Hann tile blending `max_exact_err = 0.0`, `8/8` completed folds beat `E1` (`+0.015400` mean AP).
   - **Calibration overshoot root cause (`wsts_smallfire_v2.py`):** `Platt l2_reg * b^2` shrinks `b` toward `0` instead of `-ln(pos_weight) = -2.30` (driving `F04`/`F11` `AR = 1.295x/1.346x`), `SizePlatt` shrinks `(a, b, tau)` independently instead of refitting `tau_k`, and `scene_stride` skews VAL base rate `0.350x` (`-1.0626` logit bias shift).
   - **Clamping `F06` back to `AR <= 1.15` (forensic sensitivity):** recovers `+0.0079 to +0.0109` F1, flipping its `-0.0043` deficit into a win over `E1`.

---

## 3. Synthetic Verification Result — AlphaEvolve #1 (`exp-true-sturgeon`, NOT Real GPU)

- **Composite cross-year synthetic score:** `0.446027 -> 0.565964 (+26.89%)` over `101/101` evaluations (`prog-spry-snail`, #30; `0` failures; all causality & reward-hacking checks `PASS`).
- **Synthetic LOYO `AR` in `[0.85, 1.15]`:** `3/12 -> 10/12` (both batch and causal streaming); `|log(AR)|` reduced `-75.5%` (`0.3836 -> 0.0939`).
- **Trade-off caveat:** `prog-spry-snail` slightly dipped synthetic micro-F1 (`0.4980 -> 0.4844`) and Tile2D (`0.6544 -> 0.6429`), whereas Rank 3 (`prog-competent-beaver`, #77, `0.535265`) improved micro-F1 (`0.5085`) & IoU (`0.3501`) with `10/12` streaming AR in-band.
- **Strictly separated:** Must be validated on real GPU Track 2 `E2-Fast` logits (post-hoc, zero test labels, `E1` untouched) in the next wave (`E3`).

---

## 4. Top Open Datasets Identified for Next Wave (Front 7 — Strictly Filtered `<2024`, Excl. `2021` Where Sealed)

1. **`WSTS Per-Day Reliability Annotations`** (WACV 2027, `10.5281/zenodo.23876108`, `17.25 MB`, CC BY 4.0) — flags `1,732` unreliable empty fire-days & `804` interior gaps for **training-only** loss masking.
2. **`Portuguese LFMC`** (`10.5281/zenodo.13886872`, `57.42 MB`, CC BY 4.0) — `2.5 km` 8-day live fuel moisture over PT-FireSprd (`<2024`).
3. **`Dynamic World V1 (10 m)`** (`[t_ign - 365d, t_ign - 1d]`) — strictly causal replacement for post-ignition `ZAFM-DW 2026`.
4. **`Copernicus CERRA 5.5 km`** (`10.24381/cds.622a565a` + `38b394e6`) & **`DWD ICON-DREAM-EU 6.5 km`** — high-res EU wind reanalysis (`<=2023-12-31`).
5. **`USFS NIROPS Western US Aerial IR`** (`10.17632/95rj5d379g.2`, `12,705` airborne IR perimeters; keep `2020, 2022, 2023`), **`FEDS-MTBS`** (`10.5281/zenodo.20187963`, `648 MB`), **`NOAA HRRR 3 km Zarr`**, **`GOES-16/18 ABI-L2`**.
- **Newly blocklisted for leakage:** `ZAFM-DW 2026` (`10.5281/zenodo.18788338`), Iberian Fuel Models catalog `0003090679` (embeds 2018–2026 EFFIS), and `LANDFIRE 2024`.

---

## 5. Verified 2023–2026 Global Leaderboard Audit (Front 5 — Literature Review)

- **Verified published full-scene 12-fold LOYO WildfireSpreadTS ceiling:**
  - `UTAE(Res18)` **All features** (`Lahrichi et al., 2025`): `0.475 ± 0.091 AP` -> WFD frozen `E1` (`0.475542`) **already beats it**.
  - `UTAE(Res18)` Vegetation (`Lahrichi et al., 2025`): `0.478 ± 0.085 AP`.
  - `UTAE-AR` (`3.16M` params, `Guillen et al., 2026, Table S11`): `0.478 ± 0.074 AP` (strong on `2019`: `0.362 AP` vs `E1 0.3179`).
- **Non-comparable 2026 headlines flagged:**
  - `Gopakumar & Pannozzo (2026)`: `0.562` Veg / `0.529` All on Fold 0 (`2021`) alone with catastrophic **`AR = 4.24–4.82x`** (vs WFD `E2-Fast` Fold 0: **`0.610546 AP`, `AR = 1.1299`**).
  - `Funk (2026)` `0.50 ± 0.08`: `128x128` center crops only. `Yang et al. (2026)` `0.527 ± 0.274`: `"Fire Continues"` subset only. `Luo et al. (2026)` / `Meco et al. (2026)` `F1 0.591–0.600`: no AP or verified 12-fold LOYO.
- **EO Foundation Models pruned:** Heavy frozen backbones (`Prithvi-EO-2.0`, `AlphaEarth` `11.1%` exact F1, `Clay`, `DINOv3`) fail to transfer burn-scar representations to causal next-day spread.
- **Track 1 cross-scene reference:** Differentiable Randers-Finsler Eikonal (`Gahtan et al., 2026`): cross-scene `IoU@50 = 0.295` (`rho = 0.766`), matching WFD `PT-FireSprd` single-seed `0.293904`.

---

## 6. Next-Wave `E3` Roadmap (Projections, `<150 GPU-h`, Not Yet Executed)

- **P0 (`0 GPU-h`):** Prior-centered Platt (`b0 = -ln(pos_weight)`), label-free cross-year background-gauge + hybrid EM/EMQM calibration (`12/12` AR `[0.85, 1.15]`, projected `+0.0044–0.0060` mean F1).
- **P1 (`~72–96 GPU-h`):** Pair `E2-Fast` (`2020–2021` dominance) with a compact **`3.16M` `UTAE-AR` branch** (targeting `2019` drought/small-fire regime `0.362 AP`), `ShearFuse` (`267k` params), or 3-family diversity (`convnextv2_tiny` + `caformer_s18`/`swin_tiny` + `resnet34d`), plus `PAdaNorm`-style PDE surrogate conditioning (`arXiv:2610.14687`) explored for Track 1.
- **P2 (`~12–18 GPU-h`):** Mild AP surrogate (`Smooth-AP` / `Rank-and-Sort`, `w=0.10–0.20`) + `WSTS` training-only reliability masking.
- **P3 (`~15–20 GPU-h`):** Causal 2-step rollout + wind-slope dot-product (gated on retrained `constant`/`shuffled` controls).
