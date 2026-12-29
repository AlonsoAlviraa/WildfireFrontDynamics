# CURRENT_STATE — WildfireFrontDynamics

> **SSOT for release flags** (`scripts/check_release_flags.py`)  
> **As of:** 2026-08-13 (1M S1–S4 eng half · H1 slot **not_booked** · fusion ON · GO_Q partial · CLI #51 · docs #53 · SPA fusion chip #52)  
> **Companion stamp:** `docs/ML_PRODUCT_GO_STATUS.json`  
> **Bottlenecks:** `docs/BOTTLENECKS_B1_B6_STATUS.md`  
> **Anchors SSOT:** `docs/DATA_ANCHOR_SSOT.md` + `data/infocam_anchors.json`  
> **1M plan (13 ago–12 sep):** `docs/PLAN_1M_GO_LATAM_2026-08-13.md` · GO total `docs/GO_TOTAL_STATUS.json`  
> **30d plan (A/B surface):** `docs/PLAN_30D_AGENTES_A_B_2026-08-12.md`  
> **Mes2 PR3:** `docs/PLAN_MES2_PR3_AGENTES_A_B.md` · handoff `docs/HANDOFF_MES2_PR3_HUMANOS_2026-08-12.md`  
> **Mes 3 (12 sep–11 oct):** `docs/PLAN_MES3_AGENTES_A_B_2026-09-12.md` · handoff `docs/HANDOFF_MES3_HUMANOS_2026-09-12.md`  
> **ML leap:** `docs/PLAN_ML_LEAP_2026-08-12.md` · D0 `docs/ML_LEAP_REQUEST_DATA.md` · E1 `docs/ML_LEAP_EVAL_ONESHOT.md` · E1b `docs/ML_LEAP_SELECTIVE_FNR.md` · claims `docs/CLAIM_BOARD_ML_LEAP_2026-08-12.md`  
> **LATAM+AU campaign:** `docs/PLAN_ML_DATA_LATAM_AU_2026-08-13.md` · status `docs/data_campaigns/LATAM_AU_CAMPAIGN_STATUS.md`  

> **Product:** decision support for wildfires — **not** tactical dispatch.

## One-line truth

**GO_MES true · GO_Q partial (H1 third-party acta) · ml_product_go true (lab) · field_ops ML fusion ON (cap 0.20 / abstain 0.45) · FREEZE_ML_AND_REQUEST_DATA · Tobarra KEEP KILL · sealed LOFO pitch ~0.79 · catalog 0.8963 provenance only · Hellín pending_external · SPA Live Ops on main (#19) · Mes2 eng shipped (#31/#32/#34/#35/#38) · CLI/front #43 · V&V UI #45 · SPA fusion chip #52 · CLI honesty #51 · docs SSOT #53 · Mes3 plan filed.**

## Gates

| Gate | Value |
|------|--------|
| **GO_MES** | **true** |
| **ml_product_go** | **true** |
| **field_ops ML fusion** | **ON** |
| **GO_Q** | **partial** |
| **GO_MES+** | **false** |

### Gate notes (aligned to stamp + B1–B6)

| Gate | Note |
|------|------|
| GO_MES | Mínimo mes (B2 aligned). Stamp `GO_MES=true`. |
| ml_product_go | Lab product only (`clm_ensemble_v34`). **≠** field fusion. |
| field_ops ML fusion | **ON** (human promote 2026-08-13). Live ML may enter Decision Card under `field_ops` (max weight 0.20, abstain_below 0.45). **≠** despacho táctico. GO_Q sigue partial. |
| GO_Q | Stack eng-ready; stays **partial** until third-party demo + signed acta (`record_h1_demo_complete.py`). Never invent GO_Q true from PENDING draft. |
| GO_MES+ | Still open: 2nd grade A ops (B4) / O2 nacional (B5) / H1 demo. |

## Rails (non-negotiable)

- **field_ops ML fusion ON** — `field_ops_allow_ml_live_in_fusion=true` (human 2026-08-13). Still **not** tactical dispatch; ABSTAIN/HOLD remain features; IoU ≠ ROS.
- **FREEZE_ML_AND_REQUEST_DATA** — Tobarra KEEP reopen = **false** (B6 process KILL). No thrash retrain; pitch sealed LOFO ~0.79; request data instead.
- **GO_Q = partial** until real third-party demo + signed acta. Eng prep (`prepare_h1_demo_session.py`) may set `eng_session_ready=true` while `go_q_met=false`.
- **Hellín / 2nd grade A** — only `tobarra_20240802` is `confirmed` in `data/infocam_anchors.json`. Hellín stays `pending_external` until cite + human promote (`docs/DATA_ANCHOR_SSOT.md`).
- Catalog holdout IoU **0.8963** is **provenance only** — not live fire certainty, not ROS, not tactical speed.
- Decision Card may **ABSTAIN** / **HOLD**; that is a feature.
- IoU is not ROS / Vp.

## Eng status (not gates)

| Item | State |
|------|--------|
| SPA Live Ops on clean main | **Shipped** (#19) — supersedes #10 (do not revive secret-bearing base) |
| Operator hub H1 cheatsheet | **Shipped** (#18); B3 smoke/rails (#22) |
| Agent A / Agent B 30d plan | **Shipped** docs (#20) |
| Agent B W1 honesty rails | **Shipped** (#21) — GO_Q/GO_MES+/FREEZE + Hellín checklist |
| Mes2 PR1-A uncertainty bar | **Shipped** (#32) — no-ROS copy |
| Mes2 PR1-B decision-log + ACK sidecar | **Shipped** (#31) — `decision_log.py` allowlisted work_dir |
| Mes2 PR2-A decision-log UI + ACK | **Shipped** (#35) — SPA wire to real sidecar |
| Mes2 PR2-B V&V scorecard stub | **Shipped** (#34) — `vv_sidecar` eng_stub, no field claims |
| Mes2 PR3-A H1 / split-conf polish | **Shipped** (#38) |
| Mes2 PR3-B sector ROS eng + tests | **Shipped** (#39 merged 2026-08-13) — `sector_ros_eng_default` (physics/quartile; **not** field-validated ROS / not tactical) |
| 1M plan eng half (S1–S4) | **In progress / eng snapshot** — `PLAN_1M_GO_LATAM_2026-08-13.md` · exec `PLAN_1M_EXECUTION_STATUS.json` · H1 `h1_slot=not_booked` |
| H1 calendar slot | **not_booked** (human Alonso) — eng pack ready; no invented tercero |
| Mes 3 plan (humanos A/B) | **Filed** — `PLAN_MES3_AGENTES_A_B_2026-09-12.md` (no gate flips) |
| Mes3 W1-A V&V UI read | **Shipped** — SPA `vv-scorecard` read-only #34; empty honest; no field scores |
| field_ops ML live fusion | **ON** — human promote 2026-08-13 (catalog + stamp; ≠ despacho; GO_Q partial) |
| ML leap program | **Filed** — `PLAN_ML_LEAP_2026-08-12.md` (FREEZE intact; no v35) |
| ML leap D0 REQUEST_DATA | **Shipped** docs (#42) — P0/P1/P2 + Hellín H1–H7; no promote |
| ML leap E1 eval oneshot | **Doc shipped** (#42) — frozen cal TEST path; SKIP ≠ green |
| ML leap E1b selective/FNR | **Filed** — `ML_LEAP_SELECTIVE_FNR.md` (method; @50/@90 not run; no L6) |
| IF weakness / candidate board | **Shipped** — `docs/WEAKNESS_BOARD.md` (R1–R6 / H1–H7 fail-closed; measured on-disk counts; no Vp/ha invention; no FREEZE lift / no KEEP reopen) |
| Weakness-board SPA (read-only) | **Shipped** on main — `data-marker="weakness-board"`; missing JSON → honest empty; 2ª ancla hidden unless JSON `grade_a_ops_anchors>=2` **and** two confirmed cited fires. No open PR #48. |
| Hellín/Cardoso outreach templates | **Filed, not sent** — `docs/data_campaigns/HELLIN_CARDOSO_OUTREACH/` (`sent=false`, owner=human) |
| no-cite = no-promote | **Hardened** — `scripts/refuse_promote_without_cite.py`; H1=0 / null vp/ha/source cannot confirm; `--attempt-promote --fire-id hellin_2024` exits 1 |
| H1 dry-run | **≠ acta** — `scripts/dry_run_h1.py` pins `go_q_met=false` · `not_third_party_acta=true` · `not_signed_acta=true` |
| Human leftovers (GAP) | Hellín cite · Cardoso Vp/ha · R4 cession · H1 demo+acta — owner=human; do not invent |

## Bottlenecks snapshot (B1–B6)

| ID | Estado | Residual |
|----|--------|----------|
| **B1** H1 demo+acta | ENG READY / HUMAN OPEN | Agendar tercero + acta firmada |
| **B2** Docs/flags | MITIGADO when this file + stamp PASS `check_release_flags` | Keep SSOT aligned; GO_Q partial + GO_MES+ false + FREEZE rails enforced |
| **B3** Repo noise | MITIGADO | `.gitignore` AI/data caches |
| **B4** 2nd grade A | OPEN | Datos 2º IF / scorecards; Hellín not promoted |
| **B5** O2 nacional | OPEN / BLOCKED | FOI/partner; no flag invention |
| **B6** Tobarra LOFO | CLOSED process (KILL) | FREEZE + REQUEST_DATA |

## Explicit non-claims

- Not tactical dispatch / not “apagamos incendios con IA”
- field_ops ML fusion **ON** ≠ GO_Q complete ≠ despacho táctico
- Not GO_Q complete without demo+acta tercero
- Not GO_MES+ without 2nd grade A + O2 path honesty + H1
- Not Tobarra KEEP reopen without new data/signal
- Not ROS / Vp from catalog IoU
- Not Hellín confirmed Vp/ha without cite + Alonso promote
- Not merge of `fix/b2-b3-flags-noise*` / PR #10 secret-bearing base
- Not PR3-B field-validated ROS / GO_Q (sector ROS is **default eng** only)
- Not PR3-A/B remaining items as complete beyond what this table lists

## Verify (B)

```bash
python scripts/check_release_flags.py
# expect: status=PASS exit=0
pytest tests/test_check_release_flags.py tests/test_data_anchor_honesty.py tests/test_cli_operator.py tests/test_cli_usage_errors.py -q
```


## 2026-12-06 Audit & Post-Sept7 Honesty Addendum

- **GitHub & higiene (`2026-12-06`):** cerradas las `101` PRs apiladas `codex/*` (archivo preservado en tag `archive/codex-wfigs-2026-08`), mergeadas PRs `#157` y `#55`, cerrada `#158`, habilitada protección de `main` y alertas Dependabot, y desindexados los `12` archivos privados locales de Tobarra heredados (reubicados bajo `data/real_if/private/`).
- **Recogida Kaggle `imagenet_lr01`:** `alonsoalviraaaa/wsts-audited-radial-imagenet-lr01-fold0-v2` (`uz9obf13`) completó en **`0.415172` VAL AP** (`0.41517247017143694`) @ paso `15000`, **`-0.026926`** respecto al padre RGB-mean (`0.442098` @ `15000`), `test_evaluated=false`, **RECHAZADO**.
- **Tracking horario (`ListNet` vs `dormant6_1h_val`):** `HOURLY_LISTNET_RANKER_20260929.md` (`0.069924 / 0.097600 / 0.108421` TRAIN IoU) sigue por detrás de `dormant6_1h_val_v1` (`0.096221 / 0.103221 / 0.114498` VAL IoU) por conteos factorizados congelados (`603 / 276 / 71` ceros). Nuevo plan Colab + notebooks en [`colab/`](../colab/README.md) y [`docs/COLAB_TRAINING_PLAN_2026-12-06.md`](COLAB_TRAINING_PLAN_2026-12-06.md).
- **Datos abiertos & correos:** CyL `AIP/4082/2026` entregó solo polígono estático EFFIS; CONAF Carta `413/2026` redirigió a `ide.minagri.gob.cl` estático (`lab_ok_conaf=false`); `PT-FireSprd v2.0` (`1.584` intervalos L2 `duration_p > 0`, `2024` sellado), `La Estrella` (`15` KMZ) y `Polán` (`6` KMZ) auditados para Track 1. Token local `~/.gmail-mcp/credentials.json` expiró el `2026-09-29` (`400 invalid_grant`); escaneo live Oct–Dic 2026 pendiente de re-autorización humana OAuth en [`GMAIL_REAUTH_RUNBOOK_2026-12-06.md`](GMAIL_REAUTH_RUNBOOK_2026-12-06.md).
- **Límites vigentes intactos:** `GO_Q` sigue `partial` (sin acta de tercero real), `GO_MES+` sigue `false`, `sold_as_industry_0475` sigue `false`, conjuntos `TEST` sellados intactos.

## 2026-12-15 Official Campaign Closure, Causal Fixes & Public Benchmarks Addendum

- **Track 2 (`WildfireSpreadTS` 43ch, Official Frozen 12-Fold `E1` Complete `12/12`):** Recogidos los 12 folds completos (`CAMPAIGN_12FOLD_SUMMARY.json`): **`E1` alcanza `0.475542` mean Test AP** (`std_ap=0.107141`, **`beats_industry_0475=true`**, `beats_sota_0478=false`, `mean_f1=0.504065`, `mean_iou=0.339997`, `mean_area_ratio=1.016372`; `per_test_year_mean_ap`: `2018=0.485716`, `2019=0.317876`, `2020=0.493792`, `2021=0.604784`; `Fold 10` = `0.320580` TEST AP / `0.500609` VAL AP; `Fold 11` = `0.488357` TEST AP). Los 3 contratos SHA-256 congelados siguen intactos. En desarrollo (`Fold 0 VAL`, `test_evaluated=false`), `k2` (`0.471007`) y `k3` (`0.488011`) no superan al campeón **E1** (`0.496135`); `wfd-k7-track2-iter5-fixed` sigue en ejecución en Kaggle (`v2.2` Hann/Platt `Fold 0` sin tocar `2021`). Hipótesis legacy descartadas: `0 GPU-h V2-A0` sin artefactos de logits completos en disco y `FireGraphNet` (`0.057940`).
- **Track 1 (`GOFER` 2 km + `Selling20` + `PT-FireSprd v2.0` 200 m):**
  - Verificación sintética PDE: `Selling20` (`prog-bizarre-quail`) reduce error L2 de cono `>=16:1` en `33.2x` (`68.3x` a `80:1`, coseno adjunto `1.0000000000`) — estrictamente verificación numérica sintética, separada de entrenamiento real en GPU.
  - GPU `GOFER` VAL (`2021` sellado): `RH-NBNet 25ch covdrop=0.50` (`0.1388–0.1415` TTA en 3 seeds) permanece base activa (`s2026` TTA `none 0.1394 > constant 0.1364 > shuffled 0.1338`). Descartados (`KILL`): `HJ-NBNet v2` (`k6`: `0.067444` 1v / `0.054801` TTA, controles invertidos) y `covdrop=0.60` (`s1337`: `0.104808`). En Fase 5 (`iter6_t1_fixed`, Colab), `rh_fixed_compass8` (`0.1375` / `0.1364` TTA) y `rh_fixed_selling20` (`0.1290` / `0.1269` TTA) baten a `dormant6` con colapso reducido.
  - GPU `PT-FireSprd v2.0` (`2024` sellado, `9` inc / `26` pares VAL): tras los arreglos `200 m / 2x` de balance de área (`ae3896a`), `pt_rh_nbnet_fixed_none` sube a **`0.205283` incident-mean IoU** (`pooled=0.193783`, `area_ratio=2.485x`, pasa controles causales `none 0.2053 > shuffled 0.1884 > constant 0.1831`), y **`pt_hj_nbnet_fixed_none` completa 20 épocas alcanzando `pooled=0.250229`, `incident_mean=0.238935` (`area_ratio=2.104x`) con controles causales aprobados (`none 0.2502 > constant 0.2352 > shuffled 0.2232` pooled; `0.2389 > 0.2298 > 0.2256` inc-mean)**.
- **Track 3 (`FCER+DUDES` Matched-Mask & `Omega_band`, `121` train / `80` eval `2020`, `split_disjoint=true`, `test_evaluated=false`):** Evaluado sobre máscaras idénticas (`iter5_track3_matched_omega/TRACK3_FCER_DUDES_REPORT.json`), corrigiendo el desajuste previo de máscara (`125/82` y tamaño distinto teacher/student): sobre `matched_teacher_fcer` (`628,849 px`), Student OOF `Brier=0.063113` (vs Teacher `0.062091`), `ECE=0.014027`, **`error_auroc=0.825055`** (rompe suelo `0.6990`); calibración de carta `Omega_band` L2-Platt (`1,292` muestras): `oof_card_brier=0.059511`, `oof_card_ece=0.040976`, **`oof_abstain_fraction_045=0.427245`**.
- **Datos Abiertos Europeos & Deduplicación Gate 2B:** Descargados y auditados `FireSpread_MedEU` (Zenodo `18200075`, `103` incendios `2017–2023`) y `ZAFM-DW 2026` (Zenodo `21978709`, `10 m` Scott & Burgan 40 con enmascarado pre-ignición `Gate 2A`); `outputs/gate2/pt_medeu_dedup_v1.json` consolida `154` registros en **`145` clústeres únicos (`0` sellados `>=2024`)**. Todos los rails siguen intactos (`GO_MES=true`, `ml_product_go=true`, `field_ops ML fusion ON`, `GO_Q=partial`, `GO_MES+=false`, `tobarra_keep_reopen=false`, `FREEZE_ML_AND_REQUEST_DATA`, conjuntos `TEST` sellados intactos; retirado `GO_TRANSFER_LOFO`). Publicado en [`docs/BENCHMARKS.md`](BENCHMARKS.md) y [`docs/paper/wfd_breakthrough_2026_dec15_public.pdf`](paper/wfd_breakthrough_2026_dec15_public.pdf).

## 2026-12-22 Official 12/12 `E2-Fast` SOTA Breakthrough, Leak-Free `ITER9` Track 3 & Workbench Mega-Wave Addendum

- **Track 2 (`WildfireSpreadTS` 43ch, Official 12-Fold `E2-Fast` COMPLETE `12/12` — `beats_sota_0478=true`!):** Descargados y verificados los `12/12` folds (`outputs/track2_12fold_e2/CAMPAIGN_12FOLD_E2_SUMMARY.json`, `missing_folds=[]`, `12/12` `test_evaluated=true`). **`E2-Fast` (`convnext_tiny` + `resnet34d`, `bce_tsdf`, Hann tile overlap) alcanza `0.491540` mean Test AP (`std=0.101081`)**, superando al congelado `E1` (`0.475542`) en **`12/12` folds (`+0.015998` AP)** y al techo publicado verificado (`0.478` `Lahrichi 2025` / `UTAE-AR` `Guillen 2026`) en **`+0.013540` AP** (`per_test_year`: `2018=0.500890`, **`2019=0.342598` `+0.024722`**, `2020=0.510041`, `2021=0.612633`; `GP F1=0.513016`, `GP IoU=0.347403`, `SP IoU=0.345919`, `5/12` en `AR [0.85, 1.15]`). Los 3 contratos SHA-256 congelados de `E1` siguen intactos (`git diff` vacío).
- **Track 3 (`FCER+DUDES` `ITER9` Leak-Free, `Colab T4`, `test_evaluated=false`, `n_matched=628,849 px`, `n_ev=64`):** Corregida en [`wildfire_front/ml/fcer_dudes.py`](../wildfire_front/ml/fcer_dudes.py) la fuga de `y_arr[i].any()` dentro de `has_band` y reemplazado el CRC por **CRC anidado estrictamente por evento (`event_grouped_nested_oof`)** con test anti-fuga (`5/5` verdes en `tests/test_fcer_dudes.py`). En GPU real: **`rich48_hybrid_s42`** `Brier=0.060594` (vs Teacher `0.062091`), **`AUROC=0.853814`**, `omega_r008_brier=0.048688`, `abstain@0.45=40.09%`, CRC `α=0.10` **`98.45%` aceptadas (`event_risk=0.042454<=0.10`)**; **`rich64_totent_s1337`** `Brier=0.060594`, `ECE=0.013681`, **`omega_r008_brier=0.047374`**, `omega_r008_ece=0.032332`, CRC **`98.61%` (`event_risk=0.043165`)**; **`rich48_totent_s42`** CRC **`98.84%`**.
- **Track 1 (`ITER8` & Fixes `ITER9` en curso en Colab `wfd_iter9`):** En `ITER8` (`2021`/`2024` sellados), `PT-FireSprd` `pt_decoupled_selling_s2026` alcanzó `0.293904` (vs `gfs_learned_sweep=0.296541`, caveat honesto de vintage post-ignición `ZAFM-DW 2026`) y `GOFER` `gofer_rh_wgate_s2026` `0.145737`. Fixes quirúrgicos aplicados (`p_active.detach()`, z-norm selectivo en `cov_proj`, `hurdle_gate_sharpness` unificado, `gaps[-1]`, `PT_PHYSICS_CHANNELS 11..22`).
- **Co-Scientist Workbench Mega-Wave (sintetizada en [`docs/WORKBENCH_MEGA_WAVE_SYNTHESIS_2026-12-22.md`](WORKBENCH_MEGA_WAVE_SYNTHESIS_2026-12-22.md)):** `AlphaEvolve #1` completo (`+26.89%` sintético, `3/12 -> 10/12` AR en-banda), `Forensic Analysis` completo, `Red-Team Audit` completo, `Open Dataset Search` completo (`25` datasets), `Literature Review` completo (`616` obras verificando `0.478` como techo publicado 12-fold LOYO), mientras `AlphaEvolve #2` y `cosci/run-4` (`2,260` fuentes) siguen activos. Todos los rails de gobernanza siguen intactos (`GO_MES=true`, `ml_product_go=true`, `field_ops ML fusion ON`, `GO_Q=partial`, `GO_MES+=false`, `tobarra_keep_reopen=false`, `FREEZE_ML_AND_REQUEST_DATA`, `not tactical dispatch`).

## 2026-12-29 Unified Release Package, `vagabond_verbatim` Solo Record, `PyroStack 8yr Clean` & Debt Cleanup Addendum

- **(a) Entrenamientos reales en GPU verificados (sin contaminar splits sellados ni tocar los 3 archivos congelados de `E1`):**
  - **Track 2 `E3-vagabond-v2` (`Fold-0 VAL 2020`, `NO 2021`, Kaggle):** [`E3_VAGABOND_V2_F0_SUMMARY.json`](../outputs/track2_e3_vagabond_v2_f0_dev/track2_e3_vagabond_v2_f0_dev/E3_VAGABOND_V2_F0_SUMMARY.json) — `CAFormer-S18` con pérdida verbatim `vagabond_verbatim` alcanza **`0.500667` AP en solitario** (superando al ensamble completo `E2-Fast 0.499716` con `AR_raw@0.5=0.9720`, `ECE=0.000315`); `ResNet34d` (`vagabond_asym`) sube a **`0.488927` (`+0.0271`)**; ensamble v1 (`CAFormer+CT`) = **`0.507813`**, ensamble v2 (`CAFormer-verb+R34d`) = **`0.507556`** (`micro_F1=0.527734`). En marcha: `alonsoalviraaaa/wfd-e3-vag-verb-f10-gate` (`TEST 2019`), `alonsoalviraaaa/wfd-e3-vagabond-v3-f0-dev` (`VAL 2020`), y worker Colab `wfd_t2_e3_w2` (`scripts/run_track2_e3_12fold_colab.py`, `folds 4..7`, receta [`config/wsts_e3_12fold_recipe_v1.json`](../config/wsts_e3_12fold_recipe_v1.json)).
  - **Fase B / `PyroStack 8yr Clean v2` (`40,508` pares reales CONUS, OOD estricto `2023`):** [`PYROSTACK_8YR_CLEAN_SUMMARY.json`](../outputs/pyrostack_8yr_clean_v2/pyrostack_8yr_clean_out/PYROSTACK_8YR_CLEAN_SUMMARY.json) — ensamble 3-bb **`AP=0.189258`, `AUROC=0.940715`, `Brier=0.006305`, `F1=0.270166`, `IoU=0.156181`, `AR=0.9679`**, `4/4` modelos (`ConvNeXt-Tiny`, `CAFormer-S18`, `ResNet34d`, `RH-NBNet`) con `causal_pass=true` (matiz honesto en `RH-NBNet`: `const F1=0.1994 > none F1=0.1894` por `const AR=1.6835`).
  - **Fase B Stage 1 (`CAFormer-S18 + one-way PAdaNorm + Selling20++`, Colab `wfd_faseb_v2`):** [`FASEB_PRETRAIN_SUMMARY.json`](../outputs/faseb_pretrain_v2/FASEB_PRETRAIN_SUMMARY.json) — completado en `43.5 min` (`~1.86 CU`) tras optimización por bloques + AMP `fp16` (`fb89a43`): `best_ckpt` `ep=08` **`val_AP=0.256280`** (récord `VAL 2022`, `sha256: ebbc1365...`, respaldado en `alonsoalvira/wfd-faseb-ckpts-v1`), OOD `2023` **`AP=0.164338`, `AUROC=0.927602`, `ΔAP_const=+0.089876`, `causal_pass=true`**. Runner de transferencia a Track 1 (`PT-FireSprd <=2023` / `GOFER <=2020`) añadido en `scripts/finetune_faseb_track1_transfer.py`.
  - **Track 3 Smooth Invariant CRC (`VAL 2020`, `201` eventos, `991,071 px` FCER, `0 CU`):** [`TRACK3_CRC_SMOOTH_OOF_SUMMARY.json`](../outputs/track3_crc_smooth/TRACK3_CRC_SMOOTH_OOF_SUMMARY.json) — sin rama discreta `if n_ev >= 45:`: reduce FCER Brier `0.075116 → 0.070378`, `ECE 0.065694 → 0.008251`, worst-quartile Brier `0.109892 → 0.107414`, y CRC tie-safe `@α=0.054` logra **`1.99%` abstención (`197/201` retenidos, Brier retenido `0.05348 <= 0.054`)**.
- **(b) Sintético / Verificador (Google Labs):** 5/5 hilos de dic 28 cosechados en `docs/workbench_sync_2026_12_28/`; `vagabond_verbatim` validado y promovido a GPU real (`0.500667` solo).
- **(c) Saneamiento de deuda técnica y manifiesto de entrega:** `0` errores de Ruff en `wildfire_front/` y `scripts/` (68 → 0), eliminadas copias locales del dataset en blocklist `ZAFM-DW 2026` y `1.26 GB` de tarballs obsoletos en `scratch/`, y añadido manifiesto SHA-256 verificable en [`config/release_manifest_2026_12.json`](../config/release_manifest_2026_12.json) + `scripts/verify_release_bundle.py`. Todos los rails permanecen intactos (`GO_MES=true`, `ml_product_go=true`, `field_ops ML fusion ON`, `GO_Q=partial`, `GO_MES+=false`, `not tactical dispatch`, `Ops ROS != ML IoU`).
