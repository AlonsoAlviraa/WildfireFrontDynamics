# Co-Scientist `cosci/run-3/` Synthesis & Empirical Cross-Audit (2026-12-16)

**Status:** Post-execution sanitized synthesis of the Google Co-Scientist Workbench campaign `cosci/run-3/` (`constructive-prickly-cassowary`, 2,016 literature sources, 47 ideas explored, 15 high-potential), paired with direct Dec 15–16 empirical GPU results on Colab Pro+ L4 (`test_evaluated = false` across all dev runs; frozen `E1` SHA-256 contract intact).  
**Framing & Governance:** Independent, non-commercial open-science wildfire front forecasting & fail-closed decision-support system. Operational policy rails unchanged (`Ops ROS != ML IoU`, `GO_Q = partial`, `GO_MES+ = false`, `FREEZE_ML_AND_REQUEST_DATA`).

---

## 1. Key Analytical & Mathematical Findings Established in `cosci/run-3/`

1. **Track 3 Proper-Scoring & Linear-Programming Lower Bound (`Omega_band`):**
   - From `ITER5` statistics (`oof_abstain_fraction_045 = 0.427245`, `oof_card_brier = 0.059511`, `oof_card_ece = 0.040976`), Co-Scientist linear-programming bounds prove that the true fraction of cards exceeding `card_brier > 0.08` in the `1,292`-card (`80`-event) evaluation pool is at least `~24.1%–24.5%` under general multi-bin distributions (`35.83%` bimodal).
   - **Empirical GPU confirmation (Stage 1, Colab L4 `outputs/colab_cli/iter8_track3_sota/ITER8_TRACK3_SUMMARY.json`):** Retaining dual epistemic/aleatoric distillation (`rich48_hybrid_s42` & `rich64_totent_s1337`) **decisively outperformed** the 4-member ensemble teacher across all 3 matched masks (`matched_teacher_fcer` 628,849 px: student Brier `0.060399` vs teacher `0.062091`; `fcer_error_auroc` `0.852350` vs teacher `0.837275`; `fcer_ece` `0.013540`), while `omega_r008_abstain_045` remained `41.18%` (`pos_rate = 61.22%`, confirming the LP bound!) and **event-grouped Conformal Risk Control (`alpha=0.10`)** achieved **`98.45%` card acceptance** (`1.55%` abstention, accepted mean Brier `0.057703 <= 0.10`) without compromising risk bounds.
   - **Pitfall avoided:** Dropped vacuous `n_cal = 32` Empirical-Bernstein bounds (`7 ln(2/delta)/(3(n-1)) > 0.10` forces 100% abstention).

2. **Track 1 (`Iberia 200 m` & `GOFER 2 km`) Coordinate-Free Randers Mechanics & Causal Vintage Audit:**
   - Symbolic/numerical audits verified that coordinate-free Randers metrics ($D = (I_2 - e e^\top)/b_{\min}^2$, $b_0 = a_{\text{maj}} e$) prevent `atan2(0, 0)`, $L_B \to 1^+$, and semi-axis inversion singularities, whereas soft-mask multi-substep re-initialization ($T_{\text{init}} = T_{\max}(1 - m)^2$) induces self-ignition across zero-speed (`F = 0`) barriers (`m^(3) = 0.997–1.000`).
   - **Causal Fuel-Vintage Audit (Honest Limitation Noted):** Co-Scientist flagged that `ZAFM-DW 2026` incorporates `2018–2020` `FirEUrisk` / `2026` composites, violating strict `fuel_vintage_year < fire_year` on earlier `2015–2019` `PT-FireSprd` fires. Pre-fire `Dynamic World V1` (`y_fire - 1`, `2015-06-27+`) / `CORINE` is documented as the clean causal replacement for future European pipelines.
   - **Empirical GPU confirmation (Stages 2–3):** On `PT-FireSprd` VAL (2024 sealed), `DecoupledSellingHurdleNBNet` + full-scene `calibrate_pt_threshold_on_train` (fixing the crop/padding bug) lifted `ens_3seed_v1_fixedcal` to `0.282500` incident-mean IoU (`AR = 1.471x`, `+0.0367` over `constant`, `+0.0128` over `shuffled`), with `pt_decoupled_selling_s2026` peaking at `0.293904` (vs `gfs_learned_sweep = 0.296541`), while `pt_ds_v2_s1337` showed `+0.0854` IoU gain over `constant`. On `GOFER 2 km` VAL (`2021` sealed), `gofer_rh_wgate_s2026` reached a new single-seed peak `0.145737` `tta_none_mean_iou` (`beats_dormant6 = true`), while `constant` retained a tiny `+0.000586` edge over the 3-seed ensemble (`0.141846` vs `0.141260`) due to `6–7` un-collapsed weak active origins on `+1/+2h`.

3. **Track 2 (`WSTS` 43ch) Cross-Year Ranking vs. Calibration Separation:**
   - Co-Scientist established mathematically that single-frame uniform additive logit offsets leave within-frame AP invariant (`AP diff = 0`), whereas coupling BCE with `gamma_AR` shifts intercepts toward `logit(tau)` and degrades probability calibration.
   - Separating `bce_tsdf` + `Rollout-2` multi-backbone training (`E2` Track 2) from `VAL`-fitted Size-Stratified Empirical-Bayes Simplex Blending & Affine Platt + `SM-EF1` directly targets both intra-frame `2019` / `< 500 px` discrimination and cross-fold `area_ratio [0.85, 1.15]` stability without touching frozen `E1` SHA-256 artifacts.

4. **Gate 2B (`FOREST-2` & Open-Commercial STAC) Leakage & Sensor Hygiene:**
   - Enforce `25 km / 120 d` densified polygon-interval exclusion manifests (`TEST` splits sealed), keep pre-`2026-12-31` `FOREST-2` (`200 m` Level-2 LST) AO submissions decoupled (`~9`-week TPM latency), use `GRD` backscatter rather than assuming public AWS `Sentinel-1` COGs carry `SLC` phase, and exclude discontinued archives (`Umbra` halted Aug 2025, `Capella` July 2025, `Satellogic` 2022) in favor of active `ICEYE`, `Vantor`, and `Wyvern` scenes audited strictly by sensor physics.

---

## 2. Strictly Separated Evidence Ledger

- **Empirically Verified on GPU (`test_evaluated = false`):** Track 3 SOTA (`rich48_hybrid_s42` Brier `0.060399`, `AUROC 0.852069`, `ECE 0.013870`, CRC `98.45%` accepted), PT-FireSprd Stage 2B (`ens_3seed_v1_fixedcal` `0.282500`, `s2026` `0.293904`), GOFER Stage 3 (`s2026` `0.145737`, ensemble `0.141260`, `constant` paradox explicitly logged).
- **Analytical / Theoretical (`cosci/run-3/`, Non-GPU):** LP poor-card bounds (`>= 24.1%–24.5%`), coordinate-free Randers metric singularity proof, barrier self-ignition simulation (`m^(3) -> 0.997–1.000`), and `p4m` / Conformal Arbitrage / Rank-and-Sort prospective extensions.
