# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Clasificador de enfermedades en hojas de papa: del laboratorio al campo
#
# Proyecto académico de visión artificial. Este cuaderno es **delgado**: solo llama a funciones del
# paquete `papa` (`src/papa/`). La especificación completa está en `docs/SPEC.md`.
#
# Cómo usarlo en Colab: *Ejecutar todo*. La GPU (T4) solo es necesaria si reentrenas (`ENTRENAR = True`).
# Dos interruptores en la sección 0:
#
# - `ENTRENAR = False` (por defecto): **no reentrena**. Usa los resultados oficiales del repositorio
#   (`results/experiments/*.csv`) y los modelos entrenados del Release `modelos-v1`. Es rápido y las cifras
#   coinciden con las figuras y el informe.
# - `ENTRENAR = True`: reentrena todo desde cero (3 semillas con `QUICK = False`; con `QUICK = True`, solo una
#   prueba rápida de 2 épocas y 1 semilla).

# %% [markdown]
# ## 0. Configuración

# %%
ENTRENAR = False  # False: usa los CSV del repo y los modelos del Release (rápido, cifras oficiales). True: reentrena todo
QUICK = False     # solo con ENTRENAR = True: True = prueba rápida (2 épocas, 1 semilla)

import os, sys

os.environ["PAPA_QUICK"] = "1" if QUICK else "0"  # antes de importar papa: se lee al importar

# !git clone -q https://github.com/Ox-Chema-xO/clasificador-hojas-papa.git
# %cd /content/clasificador-hojas-papa
# !pip install -q -e .
# La instalación editable usa un .pth que Python solo lee al iniciar: sin esta línea
# `import papa` falla en este mismo kernel.
sys.path.insert(0, "/content/clasificador-hojas-papa/src")

import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
# Sin reentrenar no hace falta GPU (solo Grad-CAM y la demo, que corren bien en CPU); para entrenar sí.
assert gpus or not ENTRENAR, "Activa la GPU: Entorno de ejecución → Cambiar tipo de entorno → GPU (T4)"
print("GPU:", gpus[0].name if gpus else "no disponible (no hace falta con ENTRENAR = False)")

from papa import analysis, baselines, config, data, demo, experiments, gradcam, train

# `papa.config` lee PAPA_QUICK al importarse y Python no lo reimporta en la misma sesión:
# si cambiaste QUICK después de una corrida, hay que reiniciar para que surta efecto.
assert config.QUICK == QUICK, (
    f"QUICK={QUICK}, pero papa quedó en modo {'rápido' if config.QUICK else 'final'}. "
    "Entorno de ejecución → Reiniciar sesión, y Ejecutar todo.")
# Sin reentrenar se leen los CSV del repo, que son de la corrida final: no existen versiones `_quick`.
assert ENTRENAR or not QUICK, "Con ENTRENAR = False hay que usar QUICK = False."
print("Modo:", "usa los resultados y modelos del repo (sin reentrenar)" if not ENTRENAR
      else "reentrena: " + ("RÁPIDO (2 épocas, 1 semilla)" if QUICK else "FINAL (3 semillas)"))

if not ENTRENAR and not (config.MODELS_DIR / "E5_s2.keras").exists():
    import urllib.request, zipfile
    zip_path = config.PROJECT_ROOT / "modelos-v1.zip"
    urllib.request.urlretrieve(
        "https://github.com/Ox-Chema-xO/clasificador-hojas-papa/releases/download/modelos-v1/modelos-v1.zip", zip_path)
    with zipfile.ZipFile(zip_path) as z:  # solo los .keras esperados, en results/models/
        z.extractall(config.PROJECT_ROOT, members=[m for m in z.namelist()
                                                    if m.startswith("results/models/") and m.endswith(".keras")])
    zip_path.unlink()

# %% [markdown]
# ## 1. Planteamiento (Mitchell, 1997)
#
# - **Tarea (T):** clasificar una imagen de hoja de papa en {tizón temprano, tizón tardío, sana}.
# - **Experiencia (E):** PlantVillage-papa, particionado 70/15/15 **por hoja física** (sin fuga);
#   PlantDoc-papa se usa **solo como prueba externa** (campo), nunca para entrenar ni para elegir nada.
# - **Medida (P):** macro-F1 y F1 por clase en laboratorio y en campo, la caída entre ambos y la
#   media ± desviación sobre 3 semillas. La *accuracy* sola no basta porque las clases están desbalanceadas.
#
# La pregunta no es «¿qué tan alto llega el F1 en laboratorio?», sino **¿cuánto se pierde al pasar al campo y por qué?**

# %% [markdown]
# ## 2. Datos
#
# Se descargan PlantVillage y PlantDoc (solo papa), se arma el índice y se crea `results/splits.csv`.
# La partición es determinista (`SPLIT_SEED = 42`): sale idéntica en cualquier máquina.
# Las figuras 01 y 02 muestran las clases por partición y ejemplos de laboratorio frente a campo.

# %%
print(data.download_all().to_string(index=False))
splits, report = data.make_splits(data.build_index())
data.plot_class_distribution(splits)
data.plot_examples(splits);

# %% [markdown]
# ## 3. Línea base y sesgo: E0, E1a, E1b
#
# *(Las secciones 3 a 6 solo entrenan si `ENTRENAR = True`; si no, sus resultados ya están en `results/experiments/`.)*
#
# - **E0** usa solo 8 píxeles del borde de la imagen (réplica de Noyan, 2022). Si supera el azar (33 %),
#   el **fondo** delata la clase y el dataset tiene sesgo.
# - **E1a / E1b** son regresión logística y random forest sobre píxeles: la línea base a superar.

# %%
if ENTRENAR:
    baselines.run_baselines(splits, config.ACTIVE_SEEDS)

# %% [markdown]
# ## 4. MLP: E2
#
# Un perceptrón multicapa sobre los píxeles aplanados (64×64). No usa la estructura espacial de la imagen.

# %%
if ENTRENAR:
    train.run_experiment("E2", splits)

# %% [markdown]
# ## 5. CNN propia: E3
#
# Cuatro bloques convolucionales desde cero (128×128). Las convoluciones sí aprovechan la estructura espacial.

# %%
if ENTRENAR:
    train.run_experiment("E3", splits)

# %% [markdown]
# ## 6. Augmentation y transfer learning: E4, E5 (y E6)
#
# - **E4:** E3 + augmentation (voltear, rotar, zoom, contraste, brillo): una hoja no tiene orientación canónica.
# - **E5:** MobileNetV2 preentrenada en ImageNet (Sandler et al., 2018): primero se entrena la cabeza y luego se ajustan las últimas capas.
# - **E6 (extra):** igual que E5 pero entrenada con hojas **sin fondo**: ¿mejora en campo si no puede usar el fondo?

# %%
if ENTRENAR:
    for exp in ("E4", "E5", "E6"):
        train.run_experiment(exp, splits)

# %% [markdown]
# ### Arquitecturas: capas y parámetros
#
# Cada tabla sale del mismo registro con el que se entrena (`train.EXPERIMENTS`): es exactamente la red de los resultados, y no entrena nada (corre igual con `ENTRENAR = False`).
#
# - **Salida**: forma del tensor que sale de la capa (`lote` = tamaño del lote).
# - **Entrenables**: lo que ajusta el optimizador. En BatchNorm se entrenan 2 de sus 4 parámetros por canal (escala y desplazamiento); la media y la varianza móviles no.
# - En MobileNetV2, sus 153 capas preentrenadas se resumen en una fila. E6 tiene la misma arquitectura que E5: solo cambian las fotos de entrenamiento (sin fondo).
# - E0 y E1 no son redes: 75 parámetros (E0), 9 219 (E1a) y un bosque de 59 166 nodos (E1b).

# %%
import keras
from papa import models

n = lambda x: f"{x:,}".replace(",", " ")     # 2261827 → "2 261 827"
for exp in ("E2", "E3", "E4", "E5"):
    keras.backend.clear_session()             # nombres de capa sin sufijos (_1, _2…)
    built = train.EXPERIMENTS[exp].builder()
    model, base = built if isinstance(built, tuple) else (built, None)
    tabla = models.describe(model, base)
    print(f"\n{exp} · {train.EXPERIMENTS[exp].modelo}: {n(model.count_params())} parámetros, "
          f"{n(tabla['entrenables'].sum())} entrenables")
    display(tabla)

# E5/E6, fase 2 (fine-tuning): se descongelan las últimas 30 capas de la base, salvo BatchNorm.
train._unfreeze_top(base, train.EXPERIMENTS["E5"].finetune_layers)
print(f"\nE5/E6 en la fase 2: {n(models.describe(model, base)['entrenables'].sum())} entrenables")

# %% [markdown]
# ## 7. Tabla de experimentos y figura 03
#
# Todos los números salen de `results/experiments/*.csv` (un archivo por experimento). La **caída** es
# macro-F1(prueba) − macro-F1(campo), calculada por semilla y luego promediada, en 2 clases porque
# PlantDoc no tiene hojas sanas.
#
# Las cifras oficiales son las de `results/experiments/*.csv`. Si se reentrena (`ENTRENAR = True`), E2 a E4 y E6
# varían unas centésimas porque la GPU no es determinista, y E1b cambia con la versión de scikit-learn
# (1.10 en local frente a 1.6.1 en Colab). Las conclusiones no cambian.

# %%
experiments.results_table(quick=config.QUICK)

# %%
analysis.plot_f1_by_stage();

# %% [markdown]
# ## 8. Análisis de errores: figuras 04 y 06
#
# El «mejor modelo» se elige **con validación** (nunca con prueba ni campo) entre los modelos de imágenes
# completas E3, E4 y E5. E6 queda fuera porque su validación usa fotos sin fondo y no es comparable.

# %%
val = experiments.load_results(config.QUICK).query("split == 'val' and exp_id in ['E3', 'E4', 'E5']")
BEST = val.groupby("exp_id")["macro_f1"].mean().idxmax()
print("Mejor modelo según validación:", BEST)

analysis.plot_confusions(BEST)
analysis.error_patterns(BEST).round(3)

# %%
analysis.plot_error_gallery(BEST);

# %% [markdown]
# ## 9. Interpretación: Grad-CAM y sesgos
#
# Grad-CAM (Selvaraju et al., 2017) marca en rojo las zonas que más empujan al modelo hacia su predicción.
# Se compara la CNN propia (E3) con MobileNetV2 (E5). Cada celda muestra 4 imágenes **sorteadas** con
# semilla fija (no escogidas a mano) y con la semilla del modelo elegida con validación.

# %%
for exp in ("E3", "E5"):
    gradcam.plot_gradcam_grid(gradcam.load_model(exp, analysis.best_seed(exp)), splits, exp)

# %% [markdown]
# **Lectura de los mapas** *(escrita con los modelos entrenados de la corrida final; revisar si cambian)*
#
# - **E3 (CNN propia):** en laboratorio el calor cae sobre el **contorno de la hoja y el fondo** (bordes y
#   esquinas) más que sobre las manchas. Es coherente con E0, donde 8 píxeles del borde ya dan F1 = 0,74 con
#   3 clases (el azar es 0,33): el modelo aprende en parte el fondo de PlantVillage.
# - **E5 (MobileNetV2):** en laboratorio el calor se concentra en la **hoja y sus lesiones**; en campo suele
#   seguir hojas con manchas, pero con fondo cargado y varias hojas se dispersa por el follaje. Además se
#   equivoca con mucha confianza: en el 66 % de sus errores en campo supera el 90 %.
# - **Laboratorio frente a campo:** el cambio de dominio (fondo, luz, varias hojas) explica buena parte de
#   la caída. Es una lectura cualitativa de 4 imágenes por celda, no una medición.

# %% [markdown]
# ## 10. Demo: predicción y Grad-CAM de una foto
#
# Sube una foto (por ejemplo, tomada con el celular). Se usa el mejor modelo elegido con validación.

# %%
model = gradcam.load_model(BEST, analysis.best_seed(BEST))
try:
    from google.colab import files
    photo = next(iter(files.upload()))
except ImportError:
    photo = None  # fuera de Colab: poner aquí la ruta de una foto
if photo:
    demo.show(model, photo);

# %% [markdown]
# ## 11. Conclusiones, limitaciones y referencias
#
# **Conclusiones** (tabla de la sección 7, 3 semillas; F1 macro de 2 clases)
#
# - **Todos los modelos pierden rendimiento al pasar a campo:** la caída va de 0,37 a 0,52. En campo, E2, E3 y E4
#   (0,36 a 0,44) quedan por debajo del azar de 2 clases (0,5).
# - **El fondo de PlantVillage delata la clase:** E0, con 8 píxeles del borde, ya da F1 = 0,74 con 3 clases, y el
#   Grad-CAM de E3 se apoya en el contorno y el fondo.
# - **El transfer learning (E5) es el mejor con fotos completas:** 0,985 en prueba y 0,532 en campo (caída 0,453),
#   pero en campo apenas supera el azar.
# - **Quitar el fondo al entrenar (E6) ayuda en campo:** 0,595 y una caída menor (0,388), aunque sigue cerca del azar.
# - **El error más grave** (enferma → «sana») es raro en E5 y E6 (≈ 0 %), pero frecuente en E3 (36 %) y E4 (16 %).
# - La augmentation (E4 frente a E3) mejora poco: 0,898 → 0,940 en prueba y 0,399 → 0,436 en campo.
#
# **Limitaciones**
#
# - En campo solo hay 2 clases: PlantDoc no tiene hojas sanas, así que el F1 de «sana» solo existe en laboratorio.
# - La clase «sana» tiene muy pocas hojas en validación y prueba: su F1 es ruidoso.
# - PlantDoc son fotos completas de internet con fondo y varias hojas, y sus etiquetas pueden tener ruido.
# - Grad-CAM es una explicación cualitativa y aproximada, no una prueba de causalidad.
#
# **Declaración de uso de IA:** *(completar por el equipo)*
#
# **Referencias**
#
# - Chollet, F. (2021). *Deep learning with Python* (2.ª ed.). Manning.
# - Hughes, D. P. y Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv. https://arxiv.org/abs/1511.08060
# - Mitchell, T. M. (1997). *Machine learning*. McGraw-Hill.
# - Mohanty, S. P., Hughes, D. P. y Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science, 7*, 1419. https://doi.org/10.3389/fpls.2016.01419
# - Noyan, M. A. (2022). *Uncovering bias in the PlantVillage dataset*. arXiv. https://arxiv.org/abs/2206.04374
# - Sandler, M., Howard, A., Zhu, M., Zhmoginov, A. y Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. En *IEEE/CVF CVPR* (pp. 4510–4520).
# - Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D. y Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. En *IEEE ICCV* (pp. 618–626).
# - Shorten, C. y Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data, 6*, 60.
# - Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S. y Batra, N. (2020). PlantDoc: A dataset for visual plant disease detection. En *Proceedings of the 7th ACM IKDD CoDS and 25th COMAD* (pp. 249–253). https://doi.org/10.1145/3371158.3371196
# - Datos: PlantVillage (CC BY-SA 3.0) y PlantDoc (CC BY 4.0).
