# Colab Training Kit — WildfireFrontDynamics

Notebooks ejecutables y auditables para entrenar en **Google Colab (T4 / L4 / A100)** respetando el sellado de splits y la trazabilidad SHA-256 del repositorio.

## Archivos

| Notebook | Propósito | GPU recomendada | TEST protegido |
|---|---|---|---|
| `00_preflight_subscription_and_env.ipynb` | Detecta GPU/VRAM/CUDA/disco, verifica montaje de Google Drive, valida `KAGGLE_*` en Colab Secrets y calcula presupuesto de CCUs según tu plan. | Cualquiera (CPU/T4/L4) | N/A |
| `01_hourly_joint_train_val.ipynb` | **Track 1 (Prioridad 1):** entrenamiento conjunto diferenciable +1/+2/+3 h en GOFER (17 TRAIN / 5 VAL) para superar el cuello de conteos congelados (603 ceros en `ListNet`), con checkpoints por época a Drive. | **L4 (24 GB)** | 6 incendios GOFER 2021 y PT 2024 **nunca descargados/abiertos** |
| `02_wsts_fold0_and_12fold_audited.ipynb` | **Track 2:** Fold-0 VAL (`imagenet_bce` o `WSTSSMPTempNet` ya corregido) usando `wfd-wsts-fold0-trainval-hdf5-v1`, restauración estricta de `model.train()` y puerta bloqueada para 12-fold oficial (`RECIPE_FROZEN=True`). | **L4** (Fold-0) · **L4/A100** (12-fold) | 2021 **excluido** en Fold-0; 12-fold exige receta congelada SHA-256 |

## Setup en 3 minutos dentro de Google Colab

1. Abre el notebook desde GitHub o súbelo a Colab → *Entorno de ejecución → Cambiar tipo de entorno de ejecución → L4 GPU*.
2. En el panel izquierdo de Colab (**Secrets / 🔑**), crea las variables:
   - `KAGGLE_USERNAME` y `KAGGLE_KEY` (o `KAGGLE_GPU_USERNAME` / `KAGGLE_GPU_API_TOKEN` para los slugs privados de `alonsoalviraaaa`).
3. Ejecuta primero `00_preflight_subscription_and_env.ipynb` y anota tu saldo visible de Compute Units en *Colab → Resources*.
4. **No entrenes leyendo HDF5 desde Google Drive** (latencia alta = quema de CCUs en espera de disco): descarga siempre los datasets en `/content/data` y guarda únicamente checkpoints, recibos JSON y logs en `/content/drive/MyDrive/WildfireFrontDynamics_runs/`.
