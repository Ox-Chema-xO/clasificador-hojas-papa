"""Constantes y rutas compartidas por todo el proyecto (docs/SPEC.md §6).

Todo valor que deba ser igual en todos los experimentos (clases, semillas,
particiones) vive aquí y solo aquí.
"""

import os
from pathlib import Path

# --- Rutas -----------------------------------------------------------------
# src/papa/config.py → parents[2] es la raíz del repo. Requiere la instalación
# editable (`uv sync` / `pip install -e .`) para que apunte al repo y no a site-packages.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("PAPA_DATA", PROJECT_ROOT / "data"))
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"
SPLITS_CSV = RESULTS_DIR / "splits.csv"
# Un CSV por experimento (E0.csv, E3.csv…): A y B corren experimentos distintos
# y así nunca editan el mismo archivo (sin conflictos de git).
EXPERIMENTS_DIR = RESULTS_DIR / "experiments"
DATA_SOURCES_JSON = RESULTS_DIR / "data_sources.json"

# --- Fuentes de datos ----------------------------------------------------------
PV_REPO = "https://github.com/spMohanty/PlantVillage-Dataset"
PD_REPO = "https://github.com/pratikkayal/PlantDoc-Dataset"
PV_DIR = DATA_DIR / "plantvillage"
PD_DIR = DATA_DIR / "plantdoc"
IMG_EXTS = {".jpg", ".jpeg", ".png"}

# --- Clases ----------------------------------------------------------------
# El orden define los índices de las etiquetas: no cambiarlo.
CLASSES = ["early_blight", "late_blight", "healthy"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}

# PlantDoc no tiene hojas sanas: en campo solo se evalúan estas etiquetas.
FIELD_LABELS = [CLASS_TO_IDX["early_blight"], CLASS_TO_IDX["late_blight"]]

# Nombres para figuras e informe, y un color fijo por clase (paleta categórica
# validada para daltonismo). Toda figura usa estos mismos colores.
CLASS_NAMES_ES = {"early_blight": "Tizón temprano", "late_blight": "Tizón tardío", "healthy": "Sana"}
CLASS_COLORS = {"early_blight": "#257de0", "late_blight": "#f47230", "healthy": "#00b894"}

# Carpeta original de cada dataset → nombre interno.
PV_FOLDERS = {
    "Potato___Early_blight": "early_blight",
    "Potato___Late_blight": "late_blight",
    "Potato___healthy": "healthy",
}
PD_FOLDERS = {
    "Potato leaf early blight": "early_blight",
    "Potato leaf late blight": "late_blight",
}

# --- Reproducibilidad --------------------------------------------------------
# Modo rápido para probar el flujo completo en minutos: PAPA_QUICK=1.
QUICK = os.environ.get("PAPA_QUICK", "0") == "1"

SPLIT_SEED = 42           # fija la partición; nunca se cambia
SEEDS = [0, 1, 2]         # varían solo la inicialización y el orden de los lotes
ACTIVE_SEEDS = SEEDS[:1] if QUICK else SEEDS
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

# Distancia de Hamming máxima entre pHash (64 bits) para considerar dos
# imágenes casi-duplicadas y mantenerlas en la misma partición.
PHASH_MAX_DIST = 4
