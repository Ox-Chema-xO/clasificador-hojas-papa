"""Utilidades generales: semillas y carpetas de salida."""

import random

import numpy as np

from papa import config


def set_seed(seed: int) -> None:
    """Fija las semillas de random, numpy y, si está instalado, Keras.

    Keras se importa aquí dentro para que los módulos sin redes (datos, línea
    base) funcionen sin TensorFlow.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import keras
    except ImportError:
        return
    # Fija también random y numpy, y el generador del backend (TensorFlow).
    keras.utils.set_random_seed(seed)


def ensure_dirs() -> None:
    """Crea las carpetas de salida si no existen."""
    for path in (config.DATA_DIR, config.FIG_DIR, config.MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)
