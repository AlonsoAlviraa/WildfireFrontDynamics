# Next 24h Ready-to-Run Execution Runbook (Google Colab & Kaggle)

Branch: `feat/colab-physics-ml-breakthrough-202612`

## 1. Live Background Baseline Already Running (Do Not Interrupt)

- **Colab L4 Active Session (`04_track1_rh_nbnet_hourly.ipynb` keepalive monitor):** running detached `/tmp/run_track2_12fold_e1.sh` for Track 2 Frozen 12-Fold LOYO `E1` (`convnext_tiny + resnet18`, `logit_mean`, `TTA=4`, `43ch`).
- **Observed Fold 0 (`test_year=2021`, 3,337 samples):** `ensemble_e1 = 0.602850` AP (`convnext_tiny = 0.597250`, `resnet18 = 0.583302`) — saved in `outputs/track2_12fold_e1/CAMPAIGN_12FOLD_SUMMARY.json`.
- **Currently running:** Fold 1 (`test_year=2020`). Since L4 averages ~`2h 07m`/fold (~`25–26h` for all 12 folds) against Colab Pro+'s ~`24h` VM lifetime limit, tail folds (`[10, 11]` or `[8..11]`) can be offloaded anytime using **Colab `07`** (shardable) or **Kaggle `k4`**.

---

## 2. Google Colab 1-Click Suite (Notebooks `07`–`09`)

Generate/print all direct Colab links anytime with:

```bash
python scripts/colab_cli_helper.py
```

| Notebook | Purpose | Recommended GPU | Est. Runtime | Sealed-Test / Lock Guard | Direct Colab URL |
|---|---|---|---|---|---|
| `colab/07_track2_12fold_e1_campaign_24h.ipynb` | Frozen 12-Fold `E1` Campaign (Zenodo direct + FP16 mmap + shard merger) | **A100** or **L4** (sharded) | ~1h/fold (A100) / ~2h 07m/fold (L4) | Hard SHA-256 verification on frozen recipe & scripts | `https://colab.research.google.com/github/AlonsoAlviraa/WildfireFrontDynamics/blob/feat/colab-physics-ml-breakthrough-202612/colab/07_track2_12fold_e1_campaign_24h.ipynb` |
| `colab/08_track1_v6_enriched_25ch_hourly_24h.ipynb` | Track 1 v6 Enriched 25ch `RH-NBNet` (`none`/`constant`/`shuffled` + seed 1337 + `FireGraph`) | **L4** or **T4** | ~1.5h (L4) / ~2.5h (T4) | `assert_hourly_split_sealed` (GOFER 2021 TEST + PT 2024 sealed) | `https://colab.research.google.com/github/AlonsoAlviraa/WildfireFrontDynamics/blob/feat/colab-physics-ml-breakthrough-202612/colab/08_track1_v6_enriched_25ch_hourly_24h.ipynb` |
| `colab/09_track2_v2_hf_backbones_and_track3_dudes_24h.ipynb` | Track 2 v2 Fold-0 VAL (`convnextv2_tiny`, `convnext_small`, `resnet34d`, `rollout=2`) + Track 3 DUDES | **L4** or **A100** | ~3.5–4.5h (L4) | `assert_no_2021` (2018–2020 only, `test_evaluated=False`) | `https://colab.research.google.com/github/AlonsoAlviraa/WildfireFrontDynamics/blob/feat/colab-physics-ml-breakthrough-202612/colab/09_track2_v2_hf_backbones_and_track3_dudes_24h.ipynb` |

---

## 3. Kaggle T4 Ready-to-Push Suite (`kaggle_job/next24h/`)

Private prerequisite dataset already uploaded to Kaggle: `alonsoalvira/wfd-gofer-enriched-trainval-v1` (25ch GOFER TRAIN+VAL tarball, zero 2021 TEST fires).

Note for Windows CLI: `kaggle 2.2.3` expects `-p .` from inside the job folder rather than a relative slash path. `kaggle_job/next24h/push_all_24h_kaggle.ps1` handles this automatically (dry-run by default; pass `-Execute` to submit).

| Job ID | Bundle Dir | Dataset Source | GPU / Est. Time | Outcome / Artifact | Push Command |
|---|---|---|---|---|---|
| `k1` | `kaggle_job/next24h/k1_track1_v6_enriched_25ch` | `alonsoalvira/wfd-gofer-enriched-trainval-v1` | T4 / ~2–2.5h | Track 1 v6 `TRACK1_V6_ENRICHED_SUMMARY.json` + bundle | `Push-Location kaggle_job/next24h/k1_track1_v6_enriched_25ch; kaggle kernels push -p .; Pop-Location` |
| `k2` | `kaggle_job/next24h/k2_track2_v2_hf_backbones_fold0` | `alonsoalvira/wfd-wsts-fold0-trainval-hdf5-v1` | T4 / ~6.5h | Sealed Fold-0 `convnextv2_tiny` + `convnext_small` + DUDES (`K2_FOLD0_HF_SUMMARY.json`) | `Push-Location kaggle_job/next24h/k2_track2_v2_hf_backbones_fold0; kaggle kernels push -p .; Pop-Location` |
| `k3` | `kaggle_job/next24h/k3_track2_v2_ablation_dudes_fold0` | `alonsoalvira/wfd-wsts-fold0-trainval-hdf5-v1` | T4 / ~4.5h | Sealed Fold-0 `resnet34d` + `convnext_tiny rollout=2` + DUDES (`K3_FOLD0_ABLATION_DUDES_SUMMARY.json`) | `Push-Location kaggle_job/next24h/k3_track2_v2_ablation_dudes_fold0; kaggle kernels push -p .; Pop-Location` |
| `k4` | `kaggle_job/next24h/k4_track2_12fold_e1_fold_worker` | `alonsoalvira/wfd-wsts-fold0-trainval-hdf5-v1` | T4 / ~4.5–5.5h/fold | Sharded 12-Fold `E1` worker (`TARGET_FOLDS=[11]` or `10,11`) | `Push-Location kaggle_job/next24h/k4_track2_12fold_e1_fold_worker; kaggle kernels push -p .; Pop-Location` |

PowerShell launcher examples:

```powershell
# Preview exact commands (dry run):
.\kaggle_job\next24h\push_all_24h_kaggle.ps1

# Push Track 1 v6 only:
.\kaggle_job\next24h\push_all_24h_kaggle.ps1 -Job k1 -Execute

# Push all 4 jobs (ensure within your concurrent Kaggle GPU quota):
.\kaggle_job\next24h\push_all_24h_kaggle.ps1 -Job all -Execute
```

---

## 4. Sharding & Merging Multi-VM Track 2 12-Fold Reports

If your main Colab L4 session stops after e.g. Fold 9 or Fold 10 near the 24h VM ceiling, run the remaining folds (`[10, 11]`, `[11]`, etc.) on either **Kaggle `k4`** or **Colab `07`** with `FOLDS = [10, 11]`, place all downloaded `fold_*/` report folders (or `*_bundle.tar.gz` archives) under one directory, and run:

```bash
python scripts/eval_track2_12fold_ensemble.py --aggregate-root outputs/track2_12fold_e1 --out-json outputs/track2_12fold_e1/CAMPAIGN_12FOLD_SUMMARY.json
```
