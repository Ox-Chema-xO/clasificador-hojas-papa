"""Métricas de evaluación (docs/SPEC.md §3)."""

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

from papa import config

HEALTHY = config.CLASS_TO_IDX["healthy"]


def evaluate(y_true, y_pred, labels) -> dict:
    """Métricas de una partición.

    `labels` son las clases presentes en la partición: [0, 1, 2] en
    laboratorio y [0, 1] en campo. El modelo puede predecir cualquiera de las 3
    clases: si dice "sana" ante una hoja enferma, cuenta como error de esa clase
    (falso negativo), aunque "sana" no esté en `labels`.

    Las métricas de una clase ausente en `labels` quedan en NaN (no existen,
    no son 0).
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)

    out = {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(np.mean(f1)),
        # Macro-F1 solo de las dos enfermedades: se calcula igual en test y en
        # campo, así la caída laboratorio → campo compara las mismas clases.
        "macro_f1_2c": float(f1_score(y_true, y_pred, labels=config.FIELD_LABELS,
                                      average="macro", zero_division=0)),
    }
    for idx, name in enumerate(config.CLASSES):
        k = labels.index(idx) if idx in labels else None
        out[f"f1_{name}"] = float(f1[k]) if k is not None else np.nan
        out[f"recall_{name}"] = float(recall[k]) if k is not None else np.nan
        out[f"precision_{name}"] = float(precision[k]) if k is not None else np.nan

    # El error más grave para un agricultor: una hoja enferma declarada sana.
    sick = y_true != HEALTHY
    out["pct_pred_healthy"] = float(np.mean(y_pred[sick] == HEALTHY)) if sick.any() else np.nan
    return out
