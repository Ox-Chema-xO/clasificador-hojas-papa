"""Línea base clásica y prueba de sesgo de fondo: E0, E1a, E1b (docs/SPEC.md §2).

Uso: `python -m papa.baselines`
"""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from papa import config, data, experiments
from papa.metrics import evaluate
from papa.utils import set_seed

# sklearn ≥ 1.10 renombra C → alpha (= 1/C), pero Colab trae una versión anterior
# sin `alpha`: se mantiene C, que funciona en ambas, y se silencia solo ese aviso.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

SPLITS = ["train", "val", "test", "field"]
LR_C_GRID = [0.01, 0.1, 1.0]   # regularización de la regresión logística, elegida con val


def border_pixels(X: np.ndarray) -> np.ndarray:
    """8 píxeles del borde (4 esquinas y 4 puntos medios de los lados) → [N, 24].

    Réplica de Noyan (2022): si un clasificador acierta mirando solo el fondo,
    el dataset tiene un sesgo que un modelo grande también puede aprovechar.
    """
    h, w = X.shape[1] - 1, X.shape[2] - 1
    rows = [0, 0, h, h, 0, h, h // 2, h // 2]
    cols = [0, w, 0, w, w // 2, w // 2, 0, w]
    return X[:, rows, cols, :].reshape(len(X), -1).astype(np.float32)


def _border_features(df: pd.DataFrame, size: int = 256, chunk: int = 256) -> np.ndarray:
    """Píxeles del borde a la resolución original de PlantVillage, por bloques
    para no cargar todas las imágenes de 256×256 en memoria a la vez."""
    parts = [border_pixels(data.load_arrays(df.iloc[i:i + chunk], size)[0])
             for i in range(0, len(df), chunk)]
    return np.concatenate(parts)


def _pixel_features(df: pd.DataFrame, size: int = 32) -> np.ndarray:
    X, _ = data.load_arrays(df, size)
    return X.reshape(len(X), -1).astype(np.float32)


def _lr(C: float, seed: int):
    # El escalado va dentro del pipeline: se ajusta solo con train.
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=C, max_iter=2000, class_weight="balanced", random_state=seed))


def _rf(seed: int):
    n_trees = 50 if config.QUICK else 300
    return RandomForestClassifier(n_estimators=n_trees, class_weight="balanced",
                                  n_jobs=-1, random_state=seed)


def _n_params(model) -> int:
    est = model[-1] if hasattr(model, "steps") else model
    if hasattr(est, "coef_"):
        return int(est.coef_.size + est.intercept_.size)
    return int(sum(t.tree_.node_count for t in est.estimators_))  # nodos del bosque


def _fit_and_log(exp_id: str, etapa: str, modelo: str, input_size: int, make_model,
                 feats: dict, labels: dict, seeds: list[int], grid: list | None = None) -> None:
    """Entrena por semilla, elige el hiperparámetro con val y registra val/test/field."""
    for seed in seeds:
        set_seed(seed)
        start = time.perf_counter()
        if grid:
            # Selección con validación (nunca con test ni con campo).
            candidates = [(c, make_model(c, seed).fit(feats["train"], labels["train"])) for c in grid]
            scores = [evaluate(labels["val"], m.predict(feats["val"]), labels=[0, 1, 2])["macro_f1"]
                      for _, m in candidates]
            chosen, model = candidates[int(np.argmax(scores))]
            notas = f"C={chosen} (elegido con val entre {grid})"
        else:
            model = make_model(seed).fit(feats["train"], labels["train"])
            notas = ""
        train_time = time.perf_counter() - start

        for split in ("val", "test", "field"):
            split_labels = config.FIELD_LABELS if split == "field" else [0, 1, 2]
            metrics = evaluate(labels[split], model.predict(feats[split]), labels=split_labels)
            experiments.log_result({
                "exp_id": exp_id, "etapa": etapa, "modelo": modelo, "input_size": input_size,
                "augment": False, "seed": seed, "split": split, **metrics,
                "n_params": _n_params(model), "train_time_s": round(train_time, 2), "notas": notas,
            })


def run_baselines(splits: pd.DataFrame, seeds: list[int]) -> None:
    """E0 (sesgo de fondo), E1a (regresión logística) y E1b (random forest)."""
    parts = {s: splits[splits["split"] == s] for s in SPLITS}
    labels = {s: df["label"].to_numpy() for s, df in parts.items()}

    border = {s: _border_features(df) for s, df in parts.items()}
    _fit_and_log("E0", "Sesgo", "Regresión logística (8 píxeles del borde)", 256,
                 _lr, border, labels, seeds, grid=LR_C_GRID)

    pixels = {s: _pixel_features(df) for s, df in parts.items()}
    _fit_and_log("E1a", "Línea base", "Regresión logística (píxeles)", 32,
                 _lr, pixels, labels, seeds, grid=LR_C_GRID)
    _fit_and_log("E1b", "Línea base", "Random forest (píxeles)", 32,
                 _rf, pixels, labels, seeds)


if __name__ == "__main__":
    run_baselines(data.load_splits(), config.ACTIVE_SEEDS)
    pd.set_option("display.width", 200)
    print(experiments.results_table(include_quick=config.QUICK))
