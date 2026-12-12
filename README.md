# Clasificador de enfermedades en hojas de papa: del laboratorio al campo

Proyecto académico de visión artificial. Se entrenan clasificadores de hojas de papa (**tizón temprano**, **tizón tardío**, **sana**) con fotos de laboratorio (PlantVillage) y se mide cuánto empeoran con fotos de campo (PlantDoc). Grad-CAM y un experimento de "solo fondo" ayudan a explicar por qué.

> Estado: experimentos E0 a E6, análisis de errores, Grad-CAM, demo y notebook listos. Pendiente del equipo: la declaración de uso de IA.

## Planteamiento

- **Tarea (T):** clasificar una imagen de hoja de papa en {tizón temprano, tizón tardío, sana}.
- **Experiencia (E):** PlantVillage-papa, particionado 70/15/15 sin fuga (los casi-duplicados se agrupan); PlantDoc-papa solo como prueba externa.
- **Medida (P):** macro-F1 y F1 por clase en laboratorio y en campo, la caída entre ambos y media ± desviación sobre 3 semillas.

## Experimentos

| Id | Modelo |
|---|---|
| E0 | Regresión logística con 8 píxeles del fondo (prueba de sesgo) |
| E1 | Regresión logística y random forest sobre píxeles |
| E2 | MLP |
| E3 | CNN propia |
| E4 | CNN propia + augmentation |
| E5 | MobileNetV2 con transfer learning |
| E6 | MobileNetV2 con imágenes sin fondo (extra) |

El detalle está en [docs/SPEC.md](docs/SPEC.md).

## Uso

Local (requiere [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/Ox-Chema-xO/clasificador-hojas-papa.git
cd clasificador-hojas-papa
uv sync --extra local
```

Colab: [abrir el notebook](https://colab.research.google.com/github/Ox-Chema-xO/clasificador-hojas-papa/blob/main/notebooks/proyecto_papa.ipynb), activar la GPU (T4) y *Ejecutar todo*. Con `QUICK = True` prueba el flujo en pocos minutos; con `QUICK = False` es la corrida final (3 semillas). Si cambias `QUICK` después de una corrida, reinicia la sesión.

## Estructura

```
src/papa/     código (datos, modelos, entrenamiento, evaluación, Grad-CAM)
scripts/      descarga de datos
notebooks/    cuaderno reproducible
results/      particiones, tabla de experimentos y figuras
docs/         especificación técnica
```

## Datos y licencias

- PlantVillage: Hughes y Salathé (2015); Mohanty et al. (2016), CC BY-SA 3.0.
- PlantDoc: Singh et al. (2020), CC BY 4.0.

Los datos no se incluyen en el repositorio: se descargan con `scripts/download_data.sh` (el commit exacto de cada fuente queda en `results/data_sources.json`).
