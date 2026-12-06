# Auditoría Completa, Remediación Técnica y Plan Colab — WildfireFrontDynamics

**Fecha de auditoría:** `2026-12-06`  
**Rama de trabajo histórica:** `wip/latam-au-campaign` · **Rama principal limpia:** `main`  
**Documentos compañeros:** [`CURRENT_STATE.md`](CURRENT_STATE.md) · [`BOTTLENECKS_B1_B6_STATUS.md`](BOTTLENECKS_B1_B6_STATUS.md) · [`COLAB_TRAINING_PLAN_2026-12-06.md`](COLAB_TRAINING_PLAN_2026-12-06.md) · [`AUDIT_LA_ESTRELLA_POLAN_PT_V2_2026-12-06.md`](AUDIT_LA_ESTRELLA_POLAN_PT_V2_2026-12-06.md) · [`GMAIL_REAUTH_RUNBOOK_2026-12-06.md`](GMAIL_REAUTH_RUNBOOK_2026-12-06.md)

---

## 1. Semáforos de Producto (Inmutables en Ingeniería)

| Gate | Estado verificado | Condición real para cambiarlo |
|---|---|---|
| `GO_MES` | `true` | Producto mínimo de ingeniería y packs base listos. |
| `ml_product_go` | `true` | Lab / superficie ML disponible (`sold_as_industry_0475=false`). |
| `field_ops ML fusion` | `ON` | Regla de fusión de campo habilitada en superficie actual. |
| `GO_Q` | `partial` | Solo pasa a `complete` con demo externa ejecutada y acta firmada real (**nunca** inventar en código). |
| `GO_MES+` | `false` | Requiere criterios operativos completos (`tercero` + validación externa). |
| `lab_ok_conaf` | `false` | Requiere cesión explícita / perimetrales horarios útiles de CONAF. |

---

## 2. Estado de GitHub (Antes -> Después de la Remediación `2026-12-06`)

| Indicador en `AlonsoAlviraa/WildfireFrontDynamics` | Auditoría inicial (`2026-12-06`) | Estado remediado (`2026-12-06`) |
|---|---|---|
| PRs abiertas totales | **104** (`101` apiladas `codex/*`, `#157`, `#158`, `#55`) | **0** (`101 codex/*` cerradas, `#157` + `#55` mergeadas, `#158` cerrada) |
| Preservación de historial `codex/*` | Ramas remotas sueltas sin etiqueta archivo | Etiqueta anotada **`archive/codex-wfigs-2026-08`** (`881b3eb0ea79421dfa55a005a016afb47cf7ea16`) empujada a `origin` y ramas `codex/*` podadas |
| Borrado automático al mergear (`deleteBranchOnMerge`) | Desactivado (`false`) | Activado (`true`) |
| Alertas de vulnerabilidades Dependabot | Desactivadas (`403`) | Activadas (`PUT .../vulnerability-alerts`) |
| Protección de rama `main` | Sin protección (`404`) | Activada para dev individual (`Lint & Type-check`, `Tests (Python 3.11)`, `Weakness board smoke`, sin force-push/borrado) |
| Higiene de datos privados en Git | `data/real_if/pablo_geacam_20260730_tobarra/` aún en `main` (`#157` Draft) e indexado en `wip` | Mergeada `#157` en `main`, desindexados `12` archivos en `wip/latam-au-campaign` y añadida exclusión en `.gitignore` (copia local respaldada en `data/real_if/private/`) |

---

## 3. Deuda Técnica, Bugs Críticos y Entorno Local Verificados

1. **Escala y acoplamiento estructural:**
   - Inventario de código observado: `wildfire_front/` (`234` `.py`), `scripts/` (`1.179` `.py`), `tests/` (`632` `.py`), `docs/` (`305` `.md`), `config/` (`86` `.json`).
   - Módulos monolíticos identificados para refactor futuro incremental: `app_spa_html.py` (`3.602` líneas), `rcda_sealed.py` (`2.072`), `latam_au.py` (`1.971`), `ops_perimeter.py` (`1.372`), `wsts_local_transfer.py` (`1.289`), `cli.py` (`1.277`), `pipeline.py` (`1.135`).
2. **Doble entorno Python en Windows:**
   - `.venv\Scripts\python.exe` dispone de `ruff` y `mypy`, pero **carece de `torch` y `pyshp`**.
   - El Python 3.11 de sistema (`C:\Users\Mariano\AppData\Local\Programs\Python\Python311\python.exe`) dispone de `torch 2.13.0+cpu`, `pytest 8.4.2` y `pyshp`, pero **sin GPU NVIDIA local** (`NO_LOCAL_NVIDIA_GPU`).
3. **Bugs reales y lint/tipado corregidos hoy:**
   - `wildfire_front/ml/wsts_smp_temp_model.py`: error `F821 LTAE2d` indefinido resuelto mediante carga perezosa `_load_paper_ltae()` dentro de `WSTSSMPTempNet.__init__` (verificado con `test_wsts_smp_temp_model.py` + `test_stage_wsts_audited_smp_temp_v2.py`).
   - `wildfire_front/ml/wfigs_domain_adapt.py`: corregidos `8` cierres de bucle `B023` en `_loss_config_for_epoch` (verificado con `test_wfigs_domain_adapt.py`, `30/30`).
   - `scripts/check_cems_commercial_rehost.py`: eliminada rama muerta `if args.json or True:` (`SIM222`, verificado con `test_latam_au_residual_backlog.py`).
   - `wildfire_front/product/plain_language.py`: registrado comando `jornadas / soria` en `FEATURES` para cerrar la brecha detectada por `test_plain_language_app.py`.
   - **`mypy` en alcance CI:** los `70` errores preexistentes quedaron a `0` (`Success: no issues found in 4 source files`).
   - **Triage de tests (`outputs/hourly_v1/FULL_TESTS_TRIAGE.json`):** diferenciados los tests con contratos obsoletos frente a los tests acoplados a artefactos offloaded en `kaggle_job/_push_*` o `outputs/` gitignored (marcador `requires_kaggle_stage` en `pyproject.toml`).

---

## 4. Últimos Entrenamientos y Auditorías ML

### 4.1 Track 1 (Prioridad 1) — Predicción Horaria `+1 / +2 / +3 h`
- **Mejor retenido en VAL (`HOURLY_DORMANT6_1H_VAL_20260919.md`):**
  - Growth IoU VAL: **`0.096221 / 0.103221 / 0.114498`** (+1/+2/+3 h)
  - Delta vs velocidad simple: **`+0.040021 / +0.052551 / +0.061951`** (PASS / PASS / PASS)
  - Reducción error de contorno: **`12.413% / 25.546% / 13.226%`** (TEST GOFER 2021 cerrado)
- **Último intento (`HOURLY_LISTNET_RANKER_20260929.md`):**
  - TRAIN IoU: **`0.069924 / 0.097600 / 0.108421`**, Δ vs velocidad: `+0.017524 / +0.040585 / +0.053385` -> **FAIL / FAIL / FAIL** frente a la puerta `0.1 / 0.1`.
  - Causa raíz: los conteos factorizados congelados generan **`0` área predicha en `603 / 276 / 71` orígenes TRAIN** (afectando a `42 / 27 / 9` incendios en crecimiento).
- **Remediación lista en Colab:** modelo conjunto diferenciable `HourlyJointUNet` (`Focal + Soft Tversky + AreaL1`) en [`colab/01_hourly_joint_train_val.ipynb`](../colab/01_hourly_joint_train_val.ipynb).

### 4.2 Track 2 — WSTS Diario Fold-0 & Recogida Kaggle `imagenet_lr01`
- **Padre auditado Fold-0 VAL:** `imagenet` RGB-mean (`lr=0.001`) = **`0.442098` AP** (`0.4420984000355214`) @ paso `15000`.
- **Experimento recogido hoy (`imagenet_lr01`, `alonsoalviraaaa/wsts-audited-radial-imagenet-lr01-fold0-v2`, `uz9obf13`):**
  - **`best_validation_ap = 0.41517247017143694`** @ **`best_step = 15000`**
  - Delta vs padre: **`-0.0269259`** -> **RECHAZADO**
  - Integridad verificada: `checkpoint_numerics_reverified=true` (`124` tensores, `15654350` parámetros), `checkpoint_sha256=def5e718...`, `test_evaluated=false`.
- **Pendientes listos para Colab:** `imagenet_bce` (`pos_weight=10`) y `WSTSSMPTempNet` en [`colab/02_wsts_fold0_and_12fold_audited.ipynb`](../colab/02_wsts_fold0_and_12fold_audited.ipynb) (Fase 2B 12-fold bloqueada por código hasta superar `0.455217`).

### 4.3 Track 3 — Calibrador `clm_ensemble` y Datasets Locales Listos
- **Calibrador (`models/clm_ensemble/uncertainty_calibration_v1.json`):** piso matemático **`0.69902519 > 0.45`** (`abstain_below`), procedente del holdout Cardoso reutilizado; pendiente recalibración agrupada por evento (`MEGA_AUDITORIA_ML_2026-09-07.md`).
- **Datasets ibéricos listos (auditados en [`AUDIT_LA_ESTRELLA_POLAN_PT_V2_2026-12-06.md`](AUDIT_LA_ESTRELLA_POLAN_PT_V2_2026-12-06.md)):**
  - `La Estrella (2024450280)`: **15 KMZ** válidas de progresión (`2024-08-06` 23,21->1.614,27 ha y `08-07`).
  - `Polán (2025450463)`: **6 KMZ** (`2025-09-13`->`09-14`).
  - `PT-FireSprd v2.0`: `155` incendios (`3.118` polígonos L2 EPSG:32629, **1.584** con `duration_p > 0`, mediana **`1,50 h`**; `2024` sellado).

---

## 5. Estado de Correos, Instituciones y Concursos

### 5.1 Solicitudes de datos y correos verificados hasta `2026-09-29`
- **Bloqueo live Oct–Dic 2026:** `~/.gmail-mcp/credentials.json` caducó el **`2026-09-29`** (`400 invalid_grant`, modo Testing 7 días). Procedimiento de renovación en [`GMAIL_REAUTH_RUNBOOK_2026-12-06.md`](GMAIL_REAUTH_RUNBOOK_2026-12-06.md).
- **Castilla y León (`AIP/4082/2026`):** resuelta **ESTIMADA** (`2026-09-21`, aceptada `2026-09-28`), pero entregó únicamente el polígono estático EFFIS de Benuza (`26.056,43 ha`, sin perimetrales intermedios/ROS; plazos de recurso vencidos el `2026-10-29` y `2026-11-29`).
- **CONAF Chile (`AR003T0011849`):** respondida el `2026-08-20` (Carta N° 413/2026) redirigiendo al SHP estático `>=200 ha` en IDE Minagri (`lab_ok_conaf=false`).
- **ANEPC Portugal:** respondida el `2026-08-24` -> paquete `PT-FireSprd v2.0` integrado localmente.
- **Otros frentes:** Extremadura/RAI entregó `3` packs; REDIAM enlaces `2008–2025`; Chipre negativa el `2026-09-10`; CECOFOR Murcia rebotó (`4.4.1`); Aragón (Maribel Ureta) y Firelogue/Fraunhofer con siguientes pasos humanos abiertos.

### 5.2 Concursos, eventos y ayudas (`docs/funding/`)
- **II Jornadas de IA Responsable (Soria, Stand 12, 22–23 Sep 2026):** seleccionado CTO (`1a086b55aaae4db5`, 09/09), kit demo operativo; **`outputs/jornadas_ia_2026/CONTACTOS.csv` sigue vacío**.
- **Mini Beca Mihura 2026:** concedida el `16/08` (`$100` suscripción + llamada).
- **Hackathon Relator (`hackathon/relator/` — *All Things Agentic*):** fuera de `main` (en `wip`/rama archivada); URL Cloud Run devolviendo `HTTP 404` y `gcloud run services list` en `europe-west1` devolvió `0` servicios activos.
- **Matriz de ayudas (`docs/funding/10_MATRIZ_AYUDAS.md` y `12_REGISTRO_CONTACTOS.md`):** sin envíos registrados (`0` propuestas enviadas; pendiente SL/PIC/EU Login para convocatorias europeas/nacionales).

---

## 6. Infraestructura y Plan de Entrenamiento en Google Colab

- Diagnóstico detallado de suscripciones (`Free`, `Colab Pro 100 CCU`, `Google AI Pro 200 CCU`, `Colab Pro+ 600 CCU`, `Google AI Ultra 2.000 CCU`) y presupuestos L4 vs A100 documentados en [`COLAB_TRAINING_PLAN_2026-12-06.md`](COLAB_TRAINING_PLAN_2026-12-06.md).
- Notebooks validados sintácticamente y con guardias TEST sellados en [`colab/`](../colab/README.md):
  - `00_preflight_subscription_and_env.ipynb`
  - `01_hourly_joint_train_val.ipynb`
  - `02_wsts_fold0_and_12fold_audited.ipynb`
