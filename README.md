# WildfireFrontDynamics

[![CI](https://github.com/AlonsoAlviraa/WildfireFrontDynamics/actions/workflows/ci.yml/badge.svg)](https://github.com/AlonsoAlviraa/WildfireFrontDynamics/actions/workflows/ci.yml)
[![CodeQL](https://github.com/AlonsoAlviraa/WildfireFrontDynamics/actions/workflows/codeql.yml/badge.svg)](https://github.com/AlonsoAlviraa/WildfireFrontDynamics/actions/workflows/codeql.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Public Technical Brief (Dec 15, 2026):** [`wfd_breakthrough_2026_dec15_public.pdf`](https://github.com/AlonsoAlviraa/WildfireFrontDynamics/releases/download/v2026.12.15-research-brief/wfd_breakthrough_2026_dec15_public.pdf) · **Paper Sources & Build:** [`docs/paper/README.md`](docs/paper/README.md) · **Full Benchmark Receipts:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · **Citation:** [`CITATION.cff`](CITATION.cff)

**WildfireFrontDynamics** is a research and fail-closed decision-support codebase for active wildfire front localization, multi-scale spread modeling (hourly Randers–Finsler Eikonal physics-ML and daily spatiotemporal U-TAE ensembles), calibrated boundary uncertainty (`FCER+DUDES` / `Omega_band`), and auditable **`GO / HOLD / ABSTAIN`** incident cards.

---

## Verified Benchmarks & Empirical Receipts (December 15, 2026)

| Track | Architecture & Protocol | Verified Empirical Receipt | Boundary / Causal Controls |
|---|---|---|---|
| **Track 2 · Daily Spread** (`WildfireSpreadTS` 43ch) | `PhysicsGatedUTAEAR` **`E1`** (`convnext_tiny` + `resnet18`, LTAE, ConvGRU rollout, BCE+TSDF) | **`12 / 12` official LOYO folds complete: `0.475542` mean Test AP** (`std 0.1071`, `0.6048` on `2021`, F1 `0.5041`, IoU `0.3400`, area ratio `1.0164`; **beats `0.475` reference**) | Frozen 3-file SHA-256 contract; retrained causal controls drop `-0.00389` (constant) / `-0.00742` (shuffled) |
| **Track 1 · Sub-Daily Physics-ML** (`GOFER` 2 km & `PT-FireSprd v2.0` 200 m) | **`RH-NBNet 25ch`** (`covdrop=0.50`) + vectorized pure-PyTorch **`Selling20`** 20-simplex Randers–Finsler Eikonal + **`HJ-NBNet`** (`PT 200 m`) | **Synthetic PDE check:** `33.2x` lower `>=16:1` cone L2 error (`68.3x` at `80:1`, `1.0000000000` adjoint cosine). **Real GPU `GOFER` VAL:** `0.1388–0.1415` 4v-TTA IoU across 3 seeds. **Real GPU `PT-FireSprd v2.0` (`200 m` fixed):** `pt_hj_nbnet_fixed_none` **`0.2502` pooled / `0.2389` incident-mean IoU (`2.104x` area ratio)** and `pt_rh_nbnet_fixed_none` `0.2053` inc-mean IoU | `HJ-NBNet v2` GOFER (`k6`) & `covdrop=0.60` killed; both fixed `PT` models pass all causal controls (`HJ none 0.2502 > const 0.2352 > shuf 0.2232` pooled); `2021`/`2024` TEST sealed |
| **Track 3 · Boundary Uncertainty** (`FCER+DUDES` + `Omega_band`) | Event-disjoint distillation (`121` train / `80` eval `2020` events) + L2-Platt Card Calibration | **Matched `teacher_fcer` (`628,849 px`):** `0.825055` error AUROC, `0.014027` ECE, `0.063113` Brier (Teacher `0.062091`); **Card `Omega_band` (`1,292` frames):** OOF Brier `0.059511`, ECE `0.040976`, **`42.72%` abstention @ `0.45`** | Identical spatial evaluation masks across teacher/student; breaks `0.6990` legacy floor & `0.45` abstention gate |
| **Dual Operational + European Corpus** | Drone LWIR ROS + Copernicus EMS + `clm_ensemble_v34` + `FireSpread_MedEU` / `ZAFM-DW 2026` | **Tobarra LWIR ROS:** `5.71 m/min` vs `7.0 m/min` INFOCAM (`ratio 0.82`, Grade A); **CLM LOFO:** `4/4` positive (`+0.2671` mean IoU delta); **Dual Scorecard:** **`95.0 / 100`** vs `39.0 / 100` ML-only; **Gate 2B:** **`145` deduplicated EU clusters** (`0` sealed `>=2024`) | `Ops ROS != ML IoU`; `GO_Q = partial`; `GO_MES+ = false`; **not tactical dispatch** |

*See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for fold-by-fold tables, single-model ablations, mask-matched Track 3 breakdowns, and artifact SHAs.*

---

## Visual Summary

![Track 2 12-Fold WSTS Evaluation](docs/assets/figures/fig_wsts_12fold_dec15.png)

![Hourly GOFER Growth IoU and Uncalibrated ELMFIRE False Alarms](docs/assets/figures/fig_hourly_gofer_elmfire.png)

![Dual Operational Scorecard and Iberian Corpus Scale](docs/assets/figures/fig_dual_scorecard_cems.png)

---

## Four-Pillar System Architecture

```text
WildfireFrontDynamics
├── 1. Operational Thermal Front (incident_runtime_v1)
│      Real-time / dropbox GeoTIFF + LWIR perimeter ingestion, geometric ROS
│      (Tobarra Grade-A 5.71 m/min), uncalibrated-gap ABSTAIN (La Estrella 15-KMZ)
├── 2. Sub-Daily & Daily Physics-ML (wildfire_front/ml/)
│      • Track 1: RH-NBNet, vectorized Selling20 Randers-Finsler Eikonal + implicit adjoint
│      • Track 2: Frozen E1 PhysicsGatedUTAEAR (convnext_tiny + resnet18, LTAE, ConvGRU)
│      • Iberia: PT-FireSprd v2.0 + Gate 2A ZAFM-DW pre-ignition masking + Gate 2B EU dedup
├── 3. Boundary Uncertainty & Decision Card (fcer_dudes.py, policy engine)
│      FCER+DUDES error distillation -> Omega_band L2-Platt calibration -> GO / HOLD / ABSTAIN
└── 4. Open CEMS & Governance Rails
       Copernicus EMS multi-temporal packs (EMSR578/581/583/632 up to ~5,320 ha; 29,000 ha La Mierla),
       Commander SPA, HTTP Decide API, and automated SSOT flag enforcement (check_release_flags.py)
```

---

## Governance, Integrity & Claim Boundaries

> [!IMPORTANT]
> **Strict Engineering & Scientific Safeguards**
> - **Fail-Closed Decisioning:** `ABSTAIN` explicitly refuses to issue guidance when inputs are stale, missing, or uncertain (`abstain_below = 0.45` under strict `Omega_band` gating). Decision cards are *never* tactical dispatch orders.
> - **Metric Separation:** `Ops ROS` (e.g., Tobarra LWIR `5.71 m/min` vs `7.0 m/min` operational anchor) is distinct from spatial `ML IoU` (`clm_ensemble_v34` U1 Test mean IoU `0.8569`, catalog holdout `0.8963` provenance-only) and WSTS daily `AP` (`0.475542`).
> - **Sealed Holdouts & Frozen SHAs:** `GOFER 2021`, `PT-FireSprd 2024`, `RCDA`, `ABoVE`, and dev `WSTS Fold-0 2021` remain untouched (`test_evaluated=false`). Frozen Track 2 `E1` SHA-256 receipts (`config/wsts_frozen_12fold_recipe_v1.json`, `scripts/train_track2_wsts_utae_ar.py`, `scripts/eval_track2_12fold_ensemble.py`) are verified in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).
> - **Honesty Notices:** The checked-in [`docs/RELIABILITY_GATE_REPORT.json`](docs/RELIABILITY_GATE_REPORT.json) is a neutralized CI fixture (`suite_only=true`, `field_unlock=false`), not a field reliability certificate. Current human-gated operational flags: `GO_MES=true`, `ml_product_go=true`, `field_ops ML fusion=ON`, `GO_Q=partial`, `GO_MES+=false`.

---

## Quickstart & CLI Usage

### Installation

```bash
# Full ML, visualization, and test stack (matches CI)
python -m pip install -e ".[ml,viz,dev]"

# Core geospatial CLI & decision-service stack only (without PyTorch/ML extras)
python -m pip install -e ".[dev]"
```

*(Optional local weights/fixtures installer for dual demos: `python scripts/install_dual_weights.py`)*

### Core CLI & Decision API

```bash
# 1. Synthetic ground-truth demo
wildfire-front demo --output outputs/demo

# 2. Fail-closed Decision Card CLI (empty input -> ABSTAIN)
python -m wildfire_front decide
python -m wildfire_front decide --use-ml-v34 --open-pack outputs/open_if/emsr578 --require-ops-for-go

# 3. Local Decision REST API (POST /v1/decide)
python -m wildfire_front serve-decide --port 8765

# 4. Incident drop-folder runtime (pre-flight / single pass / watch)
wildfire-front incident doctor --inbox path/to/drops --masks path/to/masks
wildfire-front incident update --inbox path/to/drops --work-dir outputs/incidents/IF1 --force
wildfire-front incident status --work-dir outputs/incidents/IF1 --json

# 5. Interactive Commander Hub / Portal
python scripts/show_all.py
```

---

## Verification, Tests & Release Gates

Run the same deterministic lint, static type checks, SSOT governance check, and test suite enforced in CI:

```bash
# Governance & SSOT release-flag audit
python scripts/check_release_flags.py

# Lint & formatting (CI CLI scope)
ruff check wildfire_front/cli.py wildfire_front/cli_*.py tests/test_cli*.py
ruff format --check wildfire_front/cli_incident.py wildfire_front/cli_report.py tests/test_cli*.py

# Static typing (CI CLI scope)
mypy wildfire_front/cli.py wildfire_front/cli_incident.py wildfire_front/cli_operator.py wildfire_front/cli_report.py --ignore-missing-imports

# Test suite with coverage threshold
pytest --cov=wildfire_front --cov-fail-under=62 -q
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), and [`RULES.md`](RULES.md) for contributor guidelines and frozen-contract invariants.

---

## Citation

If you use this codebase, evaluation harness, or the December 2026 technical brief, please cite it using [`CITATION.cff`](CITATION.cff):

```bibtex
@techreport{alvira2026wildfirefrontdynamics,
  author      = {Alvira Ballano, Alonso},
  title       = {WildfireFrontDynamics Technical Brief (15 Dec 2026)},
  year        = {2026},
  month       = {December},
  url         = {https://github.com/AlonsoAlviraa/WildfireFrontDynamics/releases/download/v2026.12.15-research-brief/wfd_breakthrough_2026_dec15_public.pdf}
}
```

## License

MIT — see [LICENSE](LICENSE).
