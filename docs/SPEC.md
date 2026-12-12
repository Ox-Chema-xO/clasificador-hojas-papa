# SPEC — Especificación técnica

> Fuente de verdad del código. Si el código y este documento no coinciden, se corrige uno de los dos **a propósito** y se avisa en el issue correspondiente.
> Estado: **borrador vivo**. Conteos y licencias confirmados al descargar (issue #2, `results/data_sources.json`).

## 1. Datos

### 1.1 Fuentes

| Id | Dataset | Uso | Carpetas de papa | Imágenes | Licencia | Descarga |
|---|---|---|---|---|---|---|
| `pv` | PlantVillage (Hughes y Salathé, 2015; Mohanty et al., 2016), `raw/color`, 256×256 | Entrenamiento, validación y prueba (laboratorio) | `Potato___Early_blight`, `Potato___Late_blight`, `Potato___healthy` | 1000 / 1000 / 152 fotos = **250 / 250 / 38 hojas** (4 fotos por hoja) | CC BY-SA 3.0 (`README_HF.md` del repo) | GitHub `spMohanty/PlantVillage-Dataset`, sparse checkout |
| `pv_seg` | PlantVillage, `raw/segmented` (sin fondo) | Solo E6 (extra) | ídem | ídem | ídem | ídem |
| `pd` | PlantDoc (Singh et al., 2020) | **Solo prueba** (campo). Nunca se entrena con él. | `Potato leaf early blight`, `Potato leaf late blight` (no hay hoja sana) | 117 / 105 (train + test del repo) | CC BY 4.0 (`LICENSE.txt`) | GitHub `pratikkayal/PlantDoc-Dataset`, carpetas `train/` y `test/` (se usan ambas) |

Etiquetas internas (`config.CLASSES`, en este orden fijo):

```
0 early_blight  ← Potato___Early_blight | Potato leaf early blight
1 late_blight   ← Potato___Late_blight  | Potato leaf late blight
2 healthy       ← Potato___healthy      | (no existe en PlantDoc)
```

**Ojo con PlantDoc:** aunque su README habla de "Cropped-PlantDoc", el repo contiene las ~2 600 **fotos completas** de internet (de 500×333 a 3071×2016), con fondo y a veces varias hojas. Se redimensionan completas a cuadrado: es una prueba de campo exigente, y así se declara.

La descarga es idempotente: si los datos ya existen, no se descarga nada. Por defecto se guardan en `<repo>/data/` (cambiable con la variable de entorno `PAPA_DATA`).

### 1.2 Índice

`data.build_index()` devuelve un DataFrame con `path, label (int), label_name, source ('pv'|'pd'), leaf_id (str, solo PV), phash (hex), phash8 (8 hex: original + 7 rotaciones/volteos)`.

### 1.3 Deduplicación y particiones (sin fuga)

1. **Grupo = hoja física.** PlantVillage tiene **4 fotos de cada hoja** (`leaf_grouping/filtered_leafmaps/<clase>.csv`: nombre original → `Leaf #`; el nombre original es el sufijo tras `___` en el archivo de `raw/color`). Particionar por foto filtraría la misma hoja a train y test; por eso se particiona por hoja.
2. **pHash solo como diagnóstico en PV** (`imagehash.phash`, 64 bits, invariante a las 8 rotaciones y volteos, distancia de Hamming ≤ `PHASH_MAX_DIST` = 4): detecta **1 de 3 228** pares de la misma hoja y une **13 pares de hojas distintas** (revisados a mano: falsos positivos). No sirve para agrupar aquí; el mapa oficial sí.
3. **PlantDoc depurado** (pHash, mismo criterio): se excluyen las fotos que también estén en PV (0); de los duplicados internos con la misma etiqueta se conserva una (−4); los duplicados con **etiquetas opuestas** (la misma foto como temprano y como tardío: 7 pares) se descartan todos (−14). Quedan **204** fotos (108 temprano, 96 tardío).
4. Partición de PV 70/15/15 **por hojas**, estratificada por clase, con `SPLIT_SEED = 42`: hojas train/val/test = 175/38/37 (temprano), 175/38/37 (tardío), 27/6/5 (sana). La clase sana tiene muy pocas hojas en val y test: su F1 será ruidosa, y se declara.
5. Resultado: `results/splits.csv` (`path` relativa a `DATA_DIR`, `label, label_name, source, leaf_id, group, split ∈ {train, val, test, field}`) y `results/data_report.json` (todas las cifras de esta sección). **Se suben al repo.** Ningún otro código vuelve a particionar.
6. Hay un `assert` que verifica que ninguna hoja aparezca en dos particiones.

### 1.4 Carga

`data.load_arrays(df, size) -> (X uint8 [N,size,size,3], y int64 [N])`: RGB, redimensionado con PIL bilinear. Todo cabe en RAM (2 150 × 224² × 3 ≈ 320 MB).

## 2. Experimentos

Particiones fijas (`splits.csv`). **Semillas de modelo `SEEDS = [0, 1, 2]`**: cada experimento se corre 3 veces y la semilla solo cambia la inicialización y el orden de los lotes. Se selecciona con `val` y se reporta en `test` (laboratorio) y `field` (PlantDoc).

| Id | Etapa | Modelo | Entrada | Detalle |
|---|---|---|---|---|
| E0 | Sesgo | Regresión logística | 8 píxeles del borde (4 esquinas + 4 puntos medios de los lados) = 24 valores, imagen 256×256 | Réplica de Noyan (2022). Si supera claramente el azar (33 %), el fondo delata la clase |
| E1a | Línea base | Regresión logística | Píxeles 32×32×3 aplanados y estandarizados (escalador ajustado solo con train) | `max_iter=2000`, `class_weight='balanced'`; C elegido con val entre {0.01, 0.1, 1} (también en E0). Su optimizador es determinista: las 3 semillas dan el mismo resultado (desv. 0) |
| E1b | Línea base | Random forest | ídem | 300 árboles, `class_weight='balanced'` |
| E2 | MLP | MLP (Keras) | 64×64 | Flatten → Dense 512 ReLU → Dropout 0.3 → Dense 128 ReLU → Dropout 0.3 → softmax 3. **lr = 1e-4, hasta 50 épocas** (elegido con val: con 1e-3 la val_loss oscilaba) |
| E3 | CNN propia | CNN desde cero | 128×128 | 4 bloques [Conv3×3 → BN → ReLU → MaxPool], 32-64-128-128 filtros → GAP → Dropout 0.4 → softmax 3. BatchNorm con `momentum=0.9`: con el 0.99 por defecto, tras 2 épocas (96 pasos) el modelo predecía una sola clase en val porque las medias móviles aún no se estabilizaban |
| E4 | Augmentation | E3 + augmentation | 128×128 | RandomFlip("horizontal_and_vertical"), RandomRotation(0.2), RandomZoom(0.15), RandomContrast(0.2), RandomBrightness(0.2) |
| E5 | Transfer learning | MobileNetV2 (ImageNet) + augmentation | 224×224 | Fase 1: base congelada, GAP → Dropout 0.3 → softmax, lr 1e-3. Fase 2: descongelar las últimas 30 capas (las BatchNorm se quedan congeladas → modo inferencia), lr 1e-5. La base se construye con `input_tensor` (no anidada) para que Grad-CAM acceda a `out_relu` |
| E6* | Extra | Igual que E5 | PV **segmentado** | ¿Quitar el fondo al entrenar mejora en campo? |

**Contrato de entrada de los modelos Keras:** reciben `float32` en **[0, 255]**, sin preprocesar, con forma `(size, size, 3)`. Cada modelo hace su propio preprocesamiento dentro (Rescaling 1/255, o `[-1, 1]` en MobileNetV2) y su augmentation (solo activa en entrenamiento). Así `train`, `gradcam` y `demo` tratan igual a todos los modelos.

Entrenamiento (E2–E6): Adam, `sparse_categorical_crossentropy`, batch 32, `class_weight` balanceado, `EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)`. Máximo de épocas: E2 50, E3/E4 30, E5/E6 10 + 10. Con `QUICK`: 2 épocas y 1 semilla.

Augmentation: voltear y rotar **sí** se permite, porque una hoja no tiene una orientación canónica.

Semillas: `utils.set_seed(seed)` fija `random`, `numpy` y el backend de Keras (`keras.utils.set_random_seed`). No se activa `enable_op_determinism` porque es lento; en GPU puede quedar una variación no determinista pequeña, que se declara.

## 3. Métricas (`metrics.py`)

`evaluate(y_true, y_pred, labels) -> dict` con `accuracy, macro_f1, macro_f1_2c, f1_<clase>, recall_<clase>, precision_<clase>, pct_pred_healthy`.

- **Laboratorio (`test`):** `labels=[0, 1, 2]`.
- **Campo (`field`):** `labels=[0, 1]`. El modelo sigue prediciendo 3 clases; si dice "sana" ante una hoja enferma, es un falso negativo de su clase. Las métricas de "sana" quedan en NaN.
- `macro_f1_2c`: macro-F1 solo de {temprano, tardío}, calculada igual en todas las particiones.
- `pct_pred_healthy`: fracción de hojas enfermas predichas como sanas (el error más grave en agronomía).
- **Caída** = `macro_f1_2c(test) − macro_f1_2c(field)`, **por semilla**, y luego media ± desviación.

## 4. Tabla de experimentos: `results/experiments/<exp_id>.csv`

**Un CSV por experimento** (A y B nunca escriben el mismo archivo → sin conflictos de git). Una fila por (semilla, partición), en modo append, con `experiments.log_result(row)`; rechaza columnas desconocidas. Columnas (`experiments.COLUMNS`):

```
timestamp, exp_id, etapa, modelo, input_size, augment, seed, split,
accuracy, macro_f1, macro_f1_2c, f1_*, recall_*, precision_* (por clase),
pct_pred_healthy, n_params, train_time_s, epochs_run, quick, notas
```

- `load_results()`: junta todos los CSV, excluye `quick` y, si un (exp, semilla, partición) se corrió varias veces, se queda con la última.
- `summary()`: media y desviación por `exp_id, split` + número de semillas.
- `results_table()`: **la tabla del informe**: F1 de prueba (3 y 2 clases), F1 de campo, caída y enfermas → sana, en formato "media ± desv.".

## 5. Figuras (`results/figures/`)

| Archivo | Contenido | Issue |
|---|---|---|
| `01_clases.png` | Distribución de clases por partición y fuente | #3 |
| `02_ejemplos.png` | 4 ejemplos por clase, laboratorio frente a campo | #3 |
| `03_f1_por_etapa.png` | Macro-F1 por experimento (test frente a field) con barras de error | #9 |
| `04_confusion_<exp>.png` | Matrices de confusión del mejor modelo, test y field | #9 |
| `05_gradcam_<exp>.png` | Grad-CAM: aciertos y errores × laboratorio y campo | #8 |
| `06_errores.png` | Galería de errores en campo, con predicción y confianza | #9 |

Con `PAPA_QUICK=1` las figuras 03 a 06 se guardan con el sufijo `_quick` (ignorado por git), igual que los CSV y los modelos de las corridas rápidas.

## 6. Interfaces entre módulos (contrato)

```python
# config.py (A)
CLASSES, CLASS_TO_IDX, CLASS_NAMES_ES, CLASS_COLORS, FIELD_LABELS, PV_FOLDERS, PD_FOLDERS
SEEDS, ACTIVE_SEEDS, SPLIT_SEED, SPLIT_FRACTIONS, PHASH_MAX_DIST, QUICK
PROJECT_ROOT, DATA_DIR, RESULTS_DIR, FIG_DIR, MODELS_DIR, SPLITS_CSV, EXPERIMENTS_DIR

# utils.py (A)
set_seed(seed: int) -> None
ensure_dirs() -> None

# data.py (A)
download_all() -> None
build_index() -> pd.DataFrame
make_splits(df) -> tuple[pd.DataFrame, dict]   # escribe results/splits.csv y data_report.json
load_splits() -> pd.DataFrame
load_arrays(df, size: int) -> tuple[np.ndarray, np.ndarray]

# metrics.py (A)
evaluate(y_true, y_pred, labels) -> dict

# experiments.py (A)
log_result(row: dict) -> None            # → results/experiments/<exp_id>.csv
load_results(include_quick=False) -> pd.DataFrame
summary() -> pd.DataFrame
results_table() -> pd.DataFrame

# baselines.py (A)
border_pixels(X) -> np.ndarray           # [N, 24]
run_baselines(splits, seeds) -> None     # E0, E1a, E1b

# data.py (cont.)
to_segmented(df) -> pd.DataFrame          # misma partición con las fotos sin fondo (E6)

# models.py (A)
# build_mobilenet: base construida con input_tensor (capas en el mismo grafo);
# sus BatchNorm siempre congeladas → modo inferencia (Chollet, 2021, cap. 8).
GRADCAM_LAYER = {"cnn": "relu_4", "mobilenet": "out_relu"}   # última capa conv
build_mlp(input_size: int) -> keras.Model
build_cnn(input_size: int, augment: bool) -> keras.Model
build_mobilenet(input_size: int = 224, augment: bool = True) -> tuple[keras.Model, keras.Model]  # (modelo, base)
describe(model, base=None) -> DataFrame   # capa, tipo, salida, parámetros, entrenables; con base, MobileNetV2 en una fila

# train.py (A) — E2–E6 ya registrados
ExpConfig(builder, input_size, etapa, modelo, augment=False, epochs=30, lr=1e-3,
          finetune_epochs=0, finetune_lr=1e-5, finetune_layers=30, segmented=False, notas="")
#   builder: () -> modelo, o () -> (modelo, base) si finetune_epochs > 0
EXPERIMENTS: dict[str, ExpConfig]       # agregar un experimento = una entrada aquí
run_experiment(exp_id: str, splits, seeds=None) -> None
#   por semilla: clear_session → set_seed → construir → fit (EarlyStopping con val,
#   class_weight balanceado) → [fase 2: descongela las últimas capas salvo BatchNorm]
#   → evalúa val/test/field → log_result. Guarda:
#     results/models/<exp>_s<seed>.keras       (no va a git)
#     results/predictions/<exp>_s<seed>.csv    path, split, y_true, y_pred, prob_<clase>
#     results/histories/<exp>_s<seed>.json     curvas de entrenamiento
#   Uso: python -m papa.train <exp_id>

# gradcam.py (B)
gradcam(model, img: np.ndarray, layer_name: str | None = None, class_idx: int | None = None) -> np.ndarray  # [H, W] en [0, 1]
#   layer_name=None → última capa convolucional (last_conv_layer); class_idx=None → clase predicha
overlay(img, cam, alpha=0.45) -> np.ndarray
plot_gradcam_grid(model, splits, exp_id, per_cell=4) -> Figure   # 05_gradcam_<exp>.png; ejemplos sorteados con SPLIT_SEED
last_conv_layer(model) -> str
load_model(exp_id, seed=0) -> keras.Model        # results/models/<exp>_s<seed>.keras (Release modelos-v1)

# analysis.py (B)
best_seed(exp_id) -> int                         # semilla con mayor macro-F1 en val
load_predictions(exp_id, seed=None) -> DataFrame
plot_f1_by_stage() -> Figure                     # 03_f1_por_etapa.png
plot_confusions(exp_id) -> Figure                # 04_confusion_<exp>.png (mejor semilla según val)
error_patterns(exp_id) -> DataFrame              # qué clase se confunde con cuál, por partición
plot_error_gallery(exp_id, n=12, cols=4) -> Figure   # 06_errores.png: los n errores más seguros en campo

# demo.py (B)
load_photo(image_path, size) -> np.ndarray       # corrige la orientación EXIF de fotos de celular
predict_and_explain(model, image_path) -> tuple[str, np.ndarray, np.ndarray]  # (clase, probs, overlay)
show(model, image_path) -> Figure                # foto + Grad-CAM + probabilidades
```

## 7. Notebook `notebooks/proyecto_papa.ipynb` (B, issue #11)

Es delgado: solo llama a `papa.*`. Se edita `notebooks/proyecto_papa.py` (jupytext percent) y se genera el `.ipynb`.

0. Configuración: `QUICK`, clonar el repo, `pip install -e .`, **`sys.path.insert(0, "/content/clasificador-hojas-papa/src")`** (sin esto `import papa` falla hasta reiniciar el kernel: la instalación editable usa un `.pth` que Python solo lee al iniciar), mostrar la GPU.
1. Planteamiento T, E, P.
2. Datos: descarga, dedupe, particiones, figuras 01–02.
3. Línea base y sesgo: E0, E1a, E1b.
4. MLP: E2.
5. CNN propia: E3.
6. Augmentation y transfer learning: E4, E5 (y E6).
7. Tabla de experimentos y figura 03.
8. Análisis de errores: figuras 04 y 06.
9. Interpretación: Grad-CAM (05) y sesgos.
10. Demo.
11. Conclusiones, limitaciones, referencias y declaración de uso de IA.

En Colab **no se reinstala TensorFlow**: `pip install -e .` solo agrega las dependencias livianas. Probado (11-12-2026) con Colab: Python 3.13, TF 2.21, Keras 3.15, sklearn 1.6.1, pandas 2.2.3, numpy 2.4.6: `splits.csv` sale idéntico y las pruebas pasan.

Las corridas con `PAPA_QUICK=1` escriben en `results/experiments/<exp>_quick.csv` (ignorado por git) y nunca se mezclan con las reales; `results_table(quick=True)` las muestra.

## 8. Criterios de aceptación

- **Planteamiento y datos:** T, E y P explícitos; `splits.csv` sin solapes (assert); dedupe y exclusión entre datasets reportadas; fuentes citadas.
- **Método:** E0 → E5 en orden; cada paso justificado en una línea.
- **Evaluación:** línea base, macro-F1 y F1 por clase, 3 semillas (media ± desv.), caída laboratorio → campo, matrices de confusión, galería de errores.
- **Interpretación:** Grad-CAM interpretado (¿lesión o fondo?), E0 discutido; límites declarados (2 clases en campo, origen de las imágenes).
- **Reproducibilidad:** Colab limpio → "Ejecutar todo" sin errores, con `QUICK=False`, en menos de ~45 min en una T4.

## 9. Referencias (APA 7)

- Chollet, F. (2021). *Deep learning with Python* (2.ª ed.). Manning.
- Hughes, D. P. y Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv. https://arxiv.org/abs/1511.08060
- Mitchell, T. M. (1997). *Machine learning*. McGraw-Hill.
- Mohanty, S. P., Hughes, D. P. y Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science, 7*, 1419. https://doi.org/10.3389/fpls.2016.01419
- Noyan, M. A. (2022). *Uncovering bias in the PlantVillage dataset*. arXiv. https://arxiv.org/abs/2206.04374
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A. y Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. En *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 4510–4520).
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D. y Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. En *IEEE International Conference on Computer Vision (ICCV)* (pp. 618–626).
- Shorten, C. y Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data, 6*, 60.
- Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S. y Batra, N. (2020). PlantDoc: A dataset for visual plant disease detection. En *Proceedings of the 7th ACM IKDD CoDS and 25th COMAD* (pp. 249–253). https://doi.org/10.1145/3371158.3371196
