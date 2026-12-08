# Colab Training Kit — WildfireFrontDynamics

Notebooks ejecutables y auditables para entrenar en **Google Colab AI Ultra (`1.373,4 CCUs`, `20 TB Drive`, ejecución en segundo plano hasta 24 h)** respetando el sellado de splits, controles de física constante (`OpenReview Sep 2026`), política de licencias `MIT / CC BY 4.0` y trazabilidad SHA-256 del repositorio.

## Archivos

| Notebook | Propósito | GPU recomendada | CCUs est. | TEST / Licencia protegidos |
|---|---|---|---|---|
| `00_preflight_subscription_and_env.ipynb` | Detecta GPU/VRAM/CUDA/disco, verifica montaje de Google Drive, valida `KAGGLE_*` en Colab Secrets y calcula presupuesto de CCUs. | CPU / T4 | ~1 | N/A |
| `01_hourly_joint_train_val.ipynb` | Baseline U-Net conjunto diferenciable +1/+2/+3 h en GOFER (17 TRAIN / 5 VAL). | L4 (24 GB) | ~5 | 6 incendios GOFER 2021 y PT 2024 **sellados** |
| `02_wsts_fold0_and_12fold_audited.ipynb` | Baseline Fold-0 VAL (`imagenet_bce` / `smp_temp`) y puerta bloqueada para 12-fold. | L4 / A100 | ~10 | 2021 excluido en Fold-0; `RECIPE_FROZEN=False` |
| `03_datasets_drive_20tb_staging.ipynb` | Staging verificado en Drive 20 TB (`PyroStack` safe years, `GOFER -> /content/data/hourly_v1`, `PT-FireSprd v2.0`, `ZAFM 10m`, `PT LFMC`, `WSTS_v2` HTTP-range selectivo y Kaggle Fold-0) + `dataset_leakage_firewall_v1.json`. | CPU High-RAM / T4 | ~5–10 | `ALLOW_NON_COMMERCIAL=False` (`DailyWildfireCAN` aislado en `research_nc_only/`); `156.21 GB WSTS_v2.zip` protegido |
| `04_track1_rh_nbnet_hourly.ipynb` | **Track 1 Breakthrough:** `RH-NBNet` (Eikonal Randers-Finsler diferenciable + Soft Hurdle end-to-end) + `FireGraphNet` + pretrain `PyroStack` + controles `constant`/`shuffled`. | L4 → A100-80GB | ~50–75 | 6 GOFER 2021 TEST y PT 2024 **sellados**; meta > `0.0962 / 0.1032 / 0.1145` |
| `05_track2_wsts_utae_ar_12fold.ipynb` | **Track 2 Breakthrough:** `PhysicsGatedUTAEAR` (Stems por modalidad + `RelativeLTAE2d` + `ConvGRU AR` + `WCAB/SCAB` + `Shearlet` + `D4 TTA` + calibración de área) + controles `constant`/`shuffled` → puerta 12-fold en A100-80GB. | L4 (Fold-0) → A100-80GB (12-fold) | ~140–195 | 2021 **excluido** en Fold-0; `RECIPE_FROZEN=False` hasta superar `0.455217` AP + controles |
| `06_track3_fcer_dudes_calibration.ipynb` | **Track 3 UQ:** Evaluación en banda frontera `FCER` ($1\times\text{ASD}$) + destilación 1-paso `DUDES` + contrato SHA-256 `wfd_calibration_fit_contract_v1`. | L4 | ~20–30 | Solo VAL por evento; rompe el suelo histórico `0.6990` |
| `07_track2_12fold_e1_campaign_24h.ipynb` | **Track 2 Oficial 12-Fold (`E1`):** Runner 1-click shardable (`FOLDS = [0..11]`, `[0..5]`, `[6..11]`, `[8..11]`) con Zenodo oficial + verificación SHA-256 congelada y agregador multi-shard. | L4 / A100 | ~33–70 | Hashes SHA-256 congelados verificados antes de ejecutar |
| `08_track1_v6_enriched_25ch_hourly_24h.ipynb` | **Track 1 v6 Enriched 25ch:** `RH-NBNet` + `FireGraphNet` (HRRR+SRTM+LANDFIRE) + controles `constant`/`shuffled` + 2ª semilla desde `alonsoalvira/wfd-gofer-enriched-trainval-v1`. | L4 / T4 | ~4–8 | 6 GOFER 2021 TEST y PT 2024 **sellados** (`test_evaluated=False`) |
| `09_track2_v2_hf_backbones_and_track3_dudes_24h.ipynb` | **Track 2 v2 HuggingFace Backbones + Track 3:** `convnextv2_tiny`, `convnext_small`, `resnet34d`, `rollout=2` en Fold-0 VAL (`2020`) + destilación DUDES. | L4 / T4 | ~15–25 | Año **2021 estrictamente prohibido** (`assert_no_2021`) |

## Setup rápido en Google Colab AI Ultra

1. Genera los enlaces directos a GitHub o usa `google-colab-cli` (Linux/macOS/WSL) con:
   ```bash
   python scripts/colab_cli_helper.py
   ```
2. Abre primero `03_datasets_drive_20tb_staging.ipynb` → *Entorno de ejecución → GPU L4 / High-RAM* (recuerda aceptar una vez el modal de Términos de Servicio de Colab si aparece).
3. En **Secrets (🔑)** de Colab añade `KAGGLE_USERNAME` y `KAGGLE_KEY` para descargar el archivo comprimido único `alonsoalviraaaa/wfd-wsts-fold0-trainval-hdf5-v1` (fallback `alonsoalvira/...`, y en Fase 2B `grokalonso/wfd-wsts-allfold-hdf5-v1`) al cache de Drive y extraerlo al disco NVMe `/content/data`.
4. **Regla de oro I/O:** Nunca entrenes leyendo HDF5 ni 2,400+ NPZs sueltos desde Drive FUSE; `03` empaqueta `hourly_v1.tar` y conserva `wsts_fold0` como ZIP único en Drive, mientras `04..05` los extraen a `/content/data` (NVMe) y persisten solo checkpoints, recibos JSON y resúmenes VAL en `/content/drive/MyDrive/WildfireFrontDynamics_runs/`.
