# Plan de Entrenamiento en Google Colab y Análisis de Suscripción — WildfireFrontDynamics

**Fecha:** 2026-12-06  
**Prioridad activa (`config/TRAINING_PRIORITY.json`):** `hourly_prediction` (+1/+2/+3 h) como Track 1; WSTS 12-fold como Track 2; recalibración por evento como Track 3.  
**Reglas innegociables:** `TEST` sellados intactos (`GOFER` 6 incendios 2021, `PT-FireSprd` 41 incendios 2024, `WSTS` 2021 fuera de receta congelada, `WFIGS` prospectivo); un cambio por experimento; checkpoints siempre a Google Drive con SHA-256.

---

## 1. Análisis de Infraestructura y Suscripción Disponible

### 1.1 Inventario verificado hoy en esta máquina / cuentas

| Recurso | Estado real verificado (`2026-12-06`) | Uso recomendado |
|---|---|---|
| **PC local** | Sin GPU NVIDIA (`NO_LOCAL_NVIDIA_GPU`). Python 3.11 de sistema tiene `torch 2.13.0+cpu` + `pytest 8.4.2`; `.venv` no tiene `torch`. | Solo tests, auditorías, preparación de datos y evaluación ligera CPU. **No entrenar aquí.** |
| **Kaggle (2 cuentas en `.env`)** | `KAGGLE_USERNAME` + `KAGGLE_GPU_USERNAME` con cuota gratuita T4/P100. Todos los datasets pesados **ya están subidos** (`wfd-wsts-fold0-trainval-hdf5-v1`, `wfd-wsts-allfold-hdf5-v1`, `wfd-rcda-net-zip-v1`, `wfd-firebench-caldor-v1`). | Descarga directa vía API hacia Colab (evita subir 70 GB desde PC) + offload de baselines/ablaciones T4 gratuitas. |
| **Google Cloud (`gcloud`)** | Cuenta principal con facturación activa (`01A882-11F46A-3150E9` abierta, proyectos `gen-lang-client-0860023752`, `project-89d8567f-49f2-48bc-a00`); cuenta secundaria sin billing. | Solo respaldo Spot GPU si algún run >24 h requiriera VM persistente; **no consumir** mientras haya CCUs de Colab. |
| **Google Colab / Google AI** | Google **no expone por CLI ni API local** el saldo exacto de Compute Units (CCUs) de tu cuenta consumidor: el Notebook [`00_preflight_subscription_and_env.ipynb`](../colab/00_preflight_subscription_and_env.ipynb) lo verifica en vivo y debes mirar el panel *Resources / View resources* en Colab. | **Motor principal de entrenamiento GPU (L4 / A100)** con persistencia en Google Drive. |

### 1.2 Qué ofrece cada nivel de suscripción Google Colab / Google AI (referencia 2026)

| Plan | Coste ref. | CCUs / mes | Horas aprox. por GPU con la cuota mensual | Ejecución en segundo plano (24 h) | Encaje con WildfireFrontDynamics |
|---|---:|---:|---|---|---|
| **Colab Free** | $0 | 0 (dinámico) | T4 limitada con desconexiones por inactividad | No | Solo preflight, notebooks de inspección o pruebas cortas (<1 h). |
| **Colab Pro** | $9.99/mes | **100 CCU** | ~90–95 h **T4** · ~60–65 h **L4** · ~15–19 h **A100-40GB** · ~11–15 h **A100-80GB** | No (requiere pestaña activa / keep-alive) | Cubre perfectamente **Track 1 completo (Fases 1A+1B)** + **Track 2 Fase 2A (Fold-0)** + **Track 3**, y deja margen. |
| **Google AI Pro** (Google One) | Incluido en Google AI Pro | **200 CCU** | ~180 h **T4** · ~120–130 h **L4** · ~30–38 h **A100-40GB** | Según tier/rollout en la cuenta | **Mejor equilibrio coste/potencia**: cubre Track 1 + Track 2 Fold-0 **y** una campaña completa **WSTS 12-fold en L4 (~35–40 CCU)** en el mismo mes. |
| **Colab Pro+** | $49.99/mes | **600 CCU** | ~540 h **T4** · ~360 h **L4** · ~95–110 h **A100-40GB** | **Sí (hasta 24 h)** | Ideal si lanzas sweeps largos sin vigilancia en navegador + 12 folds WSTS en A100 sin trocear. |
| **Google AI Ultra** | Tier Ultra | **2.000 CCU** | ~1.250 h **L4** · ~320–380 h **A100-40GB** · ~100–110 h **H100** | **Sí (hasta 24 h)** | Sobra capacidad para campañas multi-semilla en horario, WSTS 12-fold en A100 y RCDA/WFIGS en paralelo. |

> [!NOTE]
> **Reglas críticas de consumo de CCUs:**
> 1. Los CCUs mensuales o Pay-As-You-Go caducan a los **90 días** desde su emisión; las suscripciones promocionales/carrier de Google AI Pro a veces excluyen CCUs (compruébalo en *Colab → Resources*).
> 2. **Elige NVIDIA L4 (24 GB VRAM, ~1,5–1,7 CCU/h) como GPU por defecto** para todo desarrollo y validación: tiene VRAM de sobra para ResNet-18/U-Net/ConvNeXt-Tiny en batch 8–16 con AMP (`torch.float16`/`bfloat16`) y da **~4× más horas por CCU que A100-40GB** y **~12× más que H100**.
> 3. **Reserva A100-40GB (~5,3–6,5 CCU/h)** solo para la ejecución final congelada de 12 folds WSTS o backbones espacio-temporales pesados. **Evita H100** (~18–20 CCU/h) para redes <50M parámetros: están limitadas por I/O de disco y desperdician cuota.

---

## 2. Estado de Partida de los Modelos (a 2026-12-06)

1. **Track 1 — Horario (+1/+2/+3 h, PRIORIDAD 1):**
   - Mejor candidato actual en VAL: `dormant6_1h_val_v1` (2026-09-19, **PASS/PASS/PASS** vs baselines simples: IoU `0.0962 / 0.1032 / 0.1145`, Δ `+0.0400 / +0.0526 / +0.0620`, contorno `-12.4% / -25.5% / -13.2%`).
   - Último experimento (`ListNet` 2026-09-29): **FAIL/FAIL/FAIL** (`0.0699 / 0.0976 / 0.1084`) vs puerta `+0.1 IoU-delta`. Motivo raíz: **los conteos factorizados congelados dejan 0 área predicha en `603 / 276 / 71` orígenes TRAIN** (incluyendo `42 / 27 / 9` incendios que sí crecen).
   - Oportunidad nueva verificada hoy: `PT-FireSprd v2.0 L2` tiene **1.584** polígonos con `duration_p > 0` (mediana `1,50 h`) y `ros_p > 0` (`1.580`), más **La Estrella (15 KMZ)** y **Polán (6 KMZ)** listos para evaluación horaria independiente.
2. **Track 2 — WSTS Diario (`0.475 / 0.478` benchmark):**
   - Mejor VAL auditado en Fold-0: `imagenet` RGB-mean (`lr=0.001`) = **`0.442098` AP** @ paso 15.000 (persistencia = `0.194108`).
   - Resultado recogido hoy (`imagenet_lr01`, `lr=0.01`): **`0.415172` AP** @ paso 15.000 (`-0.026926` respecto al padre → **RECHAZADO**).
   - Siguientes pasos preparados y sin correr: `imagenet_bce` (`pos_weight=10`) y `SMPTempModel` (`Unet-Res18 + LTAE`, cuyo bug `F821 LTAE2d` queda corregido hoy).
3. **Track 3 — Calibración CLM / `field_ops`:**
   - El calibrador instalado (`models/clm_ensemble/uncertainty_calibration_v1.json`) tiene cota inferior matemática **0.6990 > 0.45** (`abstain_below`). Debe recalibrarse con splits agrupados por incendio.

---

## 3. Roadmap de Entrenamiento en Google Colab

### Track 1 (Prioridad 1) — Modelo Horario End-to-End (+1/+2/+3 h)
- **Notebook:** [`colab/01_hourly_joint_train_val.ipynb`](../colab/01_hourly_joint_train_val.ipynb)
- **Fase 1A — Superar el cuello de conteos congelados en GOFER (Colab L4, ~1,5–2 h, ~3 CCU):**
  - **Cambio aislado:** sustituir la cascada `occurrence × conteo congelado × ranker` por una **red neuronal conjunta diferenciable** (U-Net ResNet-18 / ConvNeXt-Tiny ligero con condicionamiento temporal `+1/+2/+3 h` y rama auxiliar de área/hurdle continua, sin congelar ceros de área) entrenada con `Focal + Tversky + AreaL1` en los 17 incendios TRAIN de GOFER y evaluada solo en los 5 incendios VAL (6 TEST sellados).
  - **Puerta VAL:** superar a `dormant6_1h_val_v1` (`0.0962 / 0.1032 / 0.1145`) y comprobar reducción del fallo en orígenes que reactivan tras horas quietas.
- **Fase 1B — PT-FireSprd v2.0 + evaluación independiente La Estrella/Polán (Colab L4, ~2–3 h, ~4–5 CCU):**
  - Entrenar/adaptar con los **1.584 intervalos L2** pre-2023 de `PT-FireSprd v2.0` (2023+Odemira en VAL; **41 incendios 2024 sellados**), aprovechando `qc >= 3`, pendiente/orientación UTM 29N y meteorología causal GFS/ERA5.
  - Evaluar **zero-shot (nunca entrenar en ellos)** sobre los 12 pasos diurnos de **La Estrella (2024-08-06)** y **Polán (2025-09-13)** midiendo IoU de crecimiento y MAE de frente en metros.

### Track 2 (Prioridad 2) — WSTS Fold-0 VAL → Campaña 12-Fold
- **Notebook:** [`colab/02_wsts_fold0_and_12fold_audited.ipynb`](../colab/02_wsts_fold0_and_12fold_audited.ipynb)
- **Fase 2A — Validación Fold-0 (Colab L4, ~1,5–2 h por experimento ≈ 3 CCU c/u):**
  - Descargar `alonsoalviraaaa/wfd-wsts-fold0-trainval-hdf5-v1` (solo 2018/2019/2020; 2021 prohibido aquí) a `/content/data` (NVMe local rápido, nunca entrenar leyendo HDF5 desde Drive).
  - Ejecutar con el código auditado (`model.train()` restaurado tras cada eval, recarga de `best_val.pt`):
    1. `imagenet_bce` (`pos_weight=10` sobre padre `0.442098`).
    2. `SMPTempModel` (`WSTSSMPTempNet` ya reparado sin `F821`).
  - **Puerta de congelación:** solo si alguno supera `0.455217` (y muestra margen competitivo hacia `0.475`), congelar **una única receta** con hash SHA-256.
- **Fase 2B — Campaña Oficial 12-Fold (Gated; Colab L4 ~30–40 CCU o A100 ~60–75 CCU):**
  - Descargar `alonsoalvira/wfd-wsts-allfold-hdf5-v1` tras comprobar `RECIPE_FROZEN == True` + SHA-256.
  - Ejecutar los 12 folds secuencialmente en bloques reanudables guardando `best_val.pt`, `TEST_REPORT.json` (solo evaluado una vez al final tras recargar `best_val.pt`) y recibos SHA-256 en Google Drive tras cada fold.

### Track 3 (Prioridad 3) — Recalibración Agrupada por Incendio
- **Hardware:** Colab T4 o L4 (<1 h, <1,5 CCU).
- Reemplazar el calibrador histórico (`0.6990` piso) ajustando regresión logística + Platt con validación cruzada agrupada por `event_id` y verificando cobertura vs FNR a `abstain_below = 0.45`.

---

## 4. Presupuesto Total Estimado por Suscripción

| Escenario | Track 1 (Horario 1A+1B) | Track 2 (Fold-0: BCE + SMPTemp) | Track 2B (12-Fold si pasa puerta) | Track 3 (Calibración) | Total CCUs |
|---|---:|---:|---:|---:|---:|
| **Ruta eficiente (L4)** | ~7–8 CCU | ~6 CCU | ~32–40 CCU | ~1 CCU | **~46–55 CCU** |
| **Ruta rápida (A100)** | ~18–22 CCU | ~14–18 CCU | ~65–80 CCU | ~2 CCU | **~99–122 CCU** |

- Con **Colab Pro (100 CCU/mes)** o **Google AI Pro (200 CCU/mes)** en **L4**, tienes cuota de sobra para **toda la ruta completa en 1 ciclo mensual** manteniendo ~45–145 CCUs de reserva para iteraciones adicionales del Track 1.
- **Regla anti-desperdicio:** mantener los datos pesados en NVMe efímero de Colab (`/content/`) durante las épocas y sincronizar a Google Drive (`/content/drive/MyDrive/WildfireFrontDynamics_runs/`) únicamente `best_val.pt`, métricas JSON y logs cada época o cada 2.000 pasos.
