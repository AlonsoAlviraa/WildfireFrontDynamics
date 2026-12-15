# WildfireFrontDynamics — Open EU Staging & Private Data / Compute Access Pack (14 Dec 2026)

> **Data Governance:** Strict zero-PII public summary; zero reassignment or exposure of sealed holdout splits (`GOFER 2021`, `PT-FireSprd 2024`, `RCDA`, `ABoVE`, `WSTS 2021`).  
> **Technical Brief Reference:** [`wfd_breakthrough_2026_dec15_public.pdf`](../paper/wfd_breakthrough_2026_dec15_public.pdf)

---

## 1. Open European Datasets Staged & Audited (Phase 2)

| Dataset | Source / Record | Verified On-Disk Assets | Key Technical Audit Notes |
|---|---|---|---|
| **FireSpread_MedEU** | Zenodo `18200075` (`FireSpread_MedEU.zip`, `2,751,019` B) | `FireSpread_MedEU.shp` (`649` polygons, `103` unique `EFFIS_id` fires, `2017–2023`, `EPSG:3035`) | `0` events in `2024`. Integrated into Gate 2B deduplication. |
| **ZAFM-DW 2026** | Zenodo `21978709` (`High-Resolution Fuel Map Dataset for Southern Mediterranean Europe`) | `PRT_3035_ZAFM_DYNAMIC_WORLD_2026.tif` (`87,039,108` B), `ESP_3035_ZAFM_DYNAMIC_WORLD_2026.tif` (`454,673,965` B), `zafm_legend.csv`, `DW_to_FirEUrisk_correspondence.csv`, `rasters_footprints.json`, `HOWTO_NODATA.txt`, `README.md` | **Scott & Burgan 40 (`UInt16`, `10 m`, `EPSG:3035`):** classes `0, 91–98, 102–183`. Dynamic World V1 mode spans `2026-01-01`–`2026-07-31`; **all historical ingestion enforces Gate 2A** (`gate2_mask_preignition_fuels.py`) with `int32` read + `>= 7`-day pre-ignition masking. |
| **Gate 2B Deduplication (`PT` + `MedEU`)** | `outputs/gate2/pt_medeu_dedup_v1.json` | `154` records (`51` dev `PT-FireSprd` `<=2023` + `103` `FireSpread_MedEU`) -> **`145` unique clusters**, **`0` sealed exposures** (`sealed_year_min=2024`, `sealed_records=0`), **`8` multi-record complexes** | Detects cross-dataset duplicate **`Aljezur_19062020` (`PT`) == `medeu_26363` (`MedEU`, cluster `18`)** plus complexes `Gois+PedrogaoGrande` (`5`), `Serta` (`9`), `Fundao+Penamacor` (`42`), and `4` `MedEU` complexes (`15983+16908`, `19151+41562`, `41898+42521`, `52003+52025+52073`). |

---

## 2. Target External Data & Compute Access Requests

### 2A. ESA Third Party Missions (TPM 2026 — OroraTech / Constellr TIR, Cut-off 31 Dec 2026)
- **Target Portal:** ESA TPM (`OroraTech FOREST-2/3` & `Constellr` HiVE LWIR).
- **Defensible Scientific Framing:**
  - The primary transfer bottleneck in Iberian / European daily and sub-daily tracking is the **small-fire regime (`< 500 px`) and irregular revisit intervals (`1h–24h`)**: while `WSTS E1` reaches `0.475542` 12-fold mean AP overall, `< 500 px` incidents remain ~`0.08–0.11` AP due to sparse observation cadence.
  - Historical **high-spatial-resolution TIR / LWIR (`~3.7–30 m`)** archives over verified Mediterranean/Iberian events (`<= 2025`) enable calibration of the sub-hourly thermal envelope and testing whether `FCER+DUDES` (`Omega_band` + `0.45` abstention) cuts false alarms without tactical dispatch claims (`Ops ROS != ML IoU`, `not tactical dispatch`).

### 2B. EuroHPC JU Development Access Call (`MareNostrum5 ACC`, Cut-off `01/01/2027 10:00 CET`)
- **Application Track:** `EHPC-DEV-2027D01` (`MareNostrum5 ACC`, `3,500` node-hours, 4 DDP ranks).
- **Eligibility Requirement:** Requires an academic `Principal Investigator` with a European institutional research contract covering the allocation plus `>= 3` months (`15` months total from submission).

### 2C. Regional Fire Agencies & Reanalysis Targets (Spain / Portugal / EU)
| Agency / Source | Contact Channel | Technical Request |
|---|---|---|
| **MITECO — EGIF / CCINIF** | Official EGIF desk | Harmonized historical EGIF metadata + ACO/UMAP series (`<= 2025`) linking ignition times and key spread checkpoints. |
| **CLM — GEACAM / INFOCAM** | Regional operations desk | Extension of **Cardoso (GU)** progression and non-redistributable research confirmation (`R4`); 15-min non-tactical briefing review for COA/UNAP. |
| **CyL — CDF / INFOCAL** | Regional forest fire center | Re-issuance of expired `AIP/4082/2026` (Benuza) download or multi-hour isochrone series (**Yeres / Molezuelas de la Carballeda**). |
| **Junta de Andalucía — INFOCA** | REDIAM / INFOCA | Intermediate acoustic/airborne (ACO-EPAIF) multi-hour perimeters beyond final scars. |
| **Bombers GRAF (Catalonia)** | Technical unit | 1–2 wind-driven fire or prescribed-burn progression briefs with georeferenced timestamps. |
| **Univ. de León (`DRACONES / FIREXT-AI`) & CESEFOR Soria** | Research groups | Joint evaluation on fire-front spread, Copernicus EMS, and calibrated `FCER+DUDES` uncertainty. |
| **Copernicus CDS — `CERRA 5.5 km` & `PyroStack` (`Zenodo 20434804`)** | CDS API / Zenodo | Hourly `5.5 km` wind/moisture reanalysis across historical `PT-FireSprd` (`2015–2023`, `2024` sealed) replacing coarse `25 km` GFS priors. |
