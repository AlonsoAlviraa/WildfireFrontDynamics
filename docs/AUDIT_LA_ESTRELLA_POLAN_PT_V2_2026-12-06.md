# Auditoría de Datasets Listos en Disco: La Estrella / Polán (GEACAM) y PT-FireSprd v2.0

**Fecha:** 2026-12-06  
**Alcance:** inspección verificable en disco (sin entrenar nuevos modelos, sin abrir los 41 incendios 2024 de PT-FireSprd TEST, sin redistribuir ficheros privados GEACAM ni inventar Vp/ha).

---

## 1. Resumen Ejecutivo

| Dataset | Origen / Derechos | Volumen verificado en disco | Qué ya se hizo | Qué hueco/valor real tiene para B4 y Horario +1/+2/+3 h |
|---|---|---|---|---|
| **La Estrella (`2024450280`)** | GEACAM (entrega 2026-08-21, **sin permiso de redistribución ni exhibición pública**) | **15 KMZ de progresión** (2024-08-06 12:50 → 2024-08-07 14:25) + 1 mosaico KMZ + 21 JPG + `20240806_BoletinUNAP.pdf` | Demo visual local (`presentation.py`, no ML) | **12 pasos consecutivos en 8 h 25 min** el 2024-08-06 (12:50→21:15). Útil como **evaluación independiente horaria** (zero-shot) tras auditar sesgo UNAP. |
| **Polán (`2025450463`)** | GEACAM (entrega 2026-08-21, **sin permiso de redistribución ni exhibición pública**) | **6 KMZ de progresión** (2025-09-13 20:00 → 2025-09-14 07:49) + 3 mapas JPG + 7 fotos JPG + `20250913_BoletinUNAP.pdf` | Marcado `NO_USE` en inventario LWIR anterior (por <3 frames térmicos); no evaluado como serie vectorial horaria | Serie nocturna de 11 h 49 min con 6 cortes (3 sin campo `Sup_ha` HTML → calcular área en UTM). Solo apto como caso secundario auxiliar, no para entrenar. |
| **PT-FireSprd v2.0** | Zenodo `10.5281/zenodo.16279793` (**CC-BY-4.0**, 2015–2024) | **251,8 MB ZIP** (`SHA-256 b346cfc...`, 1.503 miembros), **155 incendios**, **3.118 polígonos L2** (**1.584** con `duration_p > 0`, mediana **1,50 h**), **465 runs L3** | Ingesta parcial `hourly_pt_irregular_v1` (383 orígenes: 886 TRAIN / 26 VAL; solo **445** pares usados en budget regressor y **2–3 grupos** exactos a +1/+2/+3 h) | **Principal mina sin explotar para el track horario**: `L2` aporta **1.584** intervalos fechados en EPSG:32629 con `ros_p > 0` (1.580) y `qc` 1..5, frente a los 445 pares del experimento CPU anterior. Los **41 incendios 2024** siguen cerrados como TEST. |

---

## 2. Auditoría Detallada — La Estrella y Polán (GEACAM 2026-08-21)

Fuente verificada: `data/real_if/pablo_geacam_20260821_estrella_polan/inventory.json` y parsing directo con `wildfire_front.ops_perimeter.parse_ops_perimeter` sobre los KMZ en `data/real_if/raw_dropbox/20260821_geacam_estrella_polan/extracted/`.

### 2.1 La Estrella (`2024450280`, 6–7 agosto 2024)
- **Perímetros válidos parseados:** **15 KMZ** (`MOSAICO_2024-08-07_18-32-50.kmz` excluido correctamente por ser `GroundOverlay`, no perímetro).
- **Línea temporal local (`filename_YYYYMMDD_HHMM_local`, hora local española CEST):**
  1. **Tramo diurno denso (2024-08-06, 12 cortes en 8 h 25 min):**
     - `12:50` (23,21 ha) → `13:03` (46,77 ha) → `13:33` (103,31 ha) → `13:50` (170,79 ha) → `14:15` (214,66 ha) → `15:00` (339,22 ha) → `16:00` (352,36 ha) → `17:00` (492,45 ha) → `18:45` (692,51 ha) → `19:15` (758,93 ha) → `20:50` (1.377,18 ha) → `21:15` (1.614,27 ha).
  2. **Salto nocturno y cierre (2024-08-07):**
     - `06:50` (**2.682,97 ha**, hueco nocturno de 9 h 35 min) → `09:45` (2.467,90 ha) → `14:25` (2.523,99 ha).
- **Incidencias / límites detectados:**
  - **Encogimiento por remapeo (`area_shrink`):** entre `06:50` (2.682,97 ha) y `09:45` (2.467,90 ha) la superficie declarada baja **-215,07 ha**; no es retroceso del fuego, sino revisión cartográfica.
  - **Dependencia de fuente:** `inventory.json` declara `vp_source = "UNAP_estimated_thermal_and_georeferenced_pins"` y `raw_redistribution_allowed = false`. Antes de llamarlo *2ª ancla Grade A (B4)* o usarlo como referencia independiente, hay que cruzarlo contra `20240806_BoletinUNAP.pdf` y obtener cita/permiso escrito.
  - **Distinción con `la_estrella_acom1_2024` / `acom2`:** esos packs anteriores son stacks de imágenes LWIR en `artifacts/aligned_spatial_v1/`, distintos de esta serie vectorial de 15 KMZ.

### 2.2 Polán (`2025450463`, 13–14 septiembre 2025)
- **Perímetros válidos parseados:** **6 KMZ**.
- **Línea temporal local (`filename_YYYYMMDD_HHMM_local`):**
  - `2025-09-13 20:00` (`sup_ha=None`, 37 vértices)
  - `2025-09-13 21:13` (`sup_ha=None`, 67 vértices)
  - `2025-09-13 22:55` (175,54 ha, 65 vértices)
  - `2025-09-14 04:10` (308,55 ha, 84 vértices — hueco de 5 h 15 min)
  - `2025-09-14 06:30` (323,58 ha, 86 vértices)
  - `2025-09-14 07:49` (`sup_ha=None`, 123 vértices — `PERIMETRO FI ASEGURADO`)
- **Incidencias / límites detectados:**
  - **3 de 6 KMZ carecen de atributo HTML `Sup_ha`**: el cálculo de hectáreas debe hacerse siempre mediante proyección UTM (`EPSG:32630`) sobre la geometría cerrada y verificando polígonos simples.
  - Mantiene estado `NO_USE` en la línea LWIR (porque esa etiqueta medía <3 frames térmicos alineados); como serie **vectorial** es utilizable únicamente para diagnóstico visual/evaluación horaria auxiliar tras extraer `20250913_BoletinUNAP.pdf`.

---

## 3. Auditoría Detallada — PT-FireSprd v2.0 (`ZENODO_PT-FireSprd_v2.0.zip`)

Fuente verificada: `data/external/pt_firesprd_v2/ZENODO_PT-FireSprd_v2.0.zip` (`251.835.010 bytes`, `287,17 MB` descomprimidos, **CC-BY-4.0**, `doi:10.5281/zenodo.16279793`).

- **Estructura comprobada del ZIP (1.503 miembros, 225 `.shp`):**
  - `L1_FireProgressions/`: **223 shapefiles** (en GCS WGS84) cubriendo los **155 incendios** (2015–2024).
  - `L2_FireBehavior/PT-FireProg_v2.0_L2.shp`: **3.118 polígonos** en **WGS 84 / UTM zone 29N (EPSG:32629)** correspondientes a **155 incendios únicos** (`fname` / `fid`).
  - `L3_Simplied_FireBehavior/PT-FireProg_v2.0_L3.shp`: **465 tramos homogéneos** (`burn_perio`) en **EPSG:32629**.
- **Distribución anual en L2 (`3.118` registros):**
  - `2015`: 20 · `2016`: 262 · `2017`: 1.372 · `2018`: 88 · `2019`: 190 · `2020`: 237 · `2021`: 70 · `2022`: 245 · `2023`: 209 · `2024`: 425 (cerrado como TEST).
- **Calidad y fuentes en L2:**
  - `qc` (1 a 5): `1`: 129 · `2`: 258 · `3`: **1.304** · `4`: **1.164** · `5`: 263 (87,6% tiene `qc >= 3`).
  - `type`: `'p'` (progresión): **2.674**, `'z'` (ignición/zona): 443, `'P'`: 1.
  - `source`: predominan `'rep'` (1.120), `'sat'` (960), `'airb'` (432), `'fops'` (152), `'airb,fops'` (84), `'fserv'` (79).
- **Cadencia horaria real en L2 (clave para nuestro objetivo `+1/+2/+3 h`):**
  - Registros con `duration_p > 0`: **1.584**.
  - Cuantiles de `duration_p`: mínimo **0,17 h**, P25 **1,00 h**, mediana **1,50 h**, P75 **4,50 h**, máximo **21,00 h**.
  - Registros con `ros_p > 0` medido: **1.580**.
- **Por qué desbloquea el cuello horario en Colab:**
  1. Frente a GOFER (500 m reconstruido satelital con miles de píxeles estáticos que ahogan a los modelos en 0 área predicha), `PT-FireSprd v2.0 L2` tiene **1.584 intervalos reales con mediana 1,50 h** y múltiples fuentes aéreas/operativas (`airb`, `fops`, `fserv`).
  2. La pasada CPU `hourly_pt_irregular_v1` solo aprovechó 445 pares para el regresor global y dejó fuera los años/campos completos de `L2` y el reentrenamiento neuronal conjunto en GPU.
  3. **Reglas de integridad obligatorias:** mantener `2024` (41 carpetas / 425 registros L2) **sellado como TEST**, verificar huso horario WEST/UTC en `sdate`/`edate` antes de cruzar con ERA5/GFS, y agrupar por incidente/día para evitar fugas entre subcarpetas del mismo fuego.
