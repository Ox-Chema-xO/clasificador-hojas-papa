"""Análisis de errores y figuras de resultados 03, 04 y 06 (docs/SPEC.md §5).

Todo sale de `results/experiments/*.csv` y `results/predictions/*.csv`: aquí no
se vuelve a entrenar ni a evaluar nada.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from papa import config, data, experiments

_TEXT, _MUTED, _GRID = "#191919", "#666666", "#e6e6e6"
# Un color por partición (no por clase: las clases ya tienen el suyo en config).
_SPLIT_COLORS = {"test": "#4c6fbf", "field": "#d98a2b"}
PREDICTIONS_DIR = config.RESULTS_DIR / "predictions"
# PAPA_QUICK=1: se leen las corridas rápidas y las figuras llevan este sufijo,
# para no pisar las reales (igual que train.py y experiments.py).
_QUICK = "_quick" if config.QUICK else ""


def _style(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(_MUTED)
    ax.tick_params(colors=_MUTED, length=0)
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, name: str) -> None:
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / name.replace(".png", f"{_QUICK}.png"), bbox_inches="tight")


def best_seed(exp_id: str) -> int:
    """Semilla con mayor macro-F1 en **val**: se elige con val, nunca con test ni campo."""
    df = experiments.load_results(config.QUICK)
    val = df[(df["exp_id"] == exp_id) & (df["split"] == "val")]
    if val.empty:
        raise ValueError(f"No hay resultados de validación de {exp_id}.")
    return int(val.loc[val["macro_f1"].idxmax(), "seed"])


def load_predictions(exp_id: str, seed: int | None = None) -> pd.DataFrame:
    """Predicciones por imagen (path, split, y_true, y_pred, prob_*) de la mejor semilla."""
    seed = best_seed(exp_id) if seed is None else seed
    return pd.read_csv(PREDICTIONS_DIR / f"{exp_id}_s{seed}{_QUICK}.csv")


# --- Figura 03 -----------------------------------------------------------------

def plot_f1_by_stage() -> plt.Figure:
    """Figura 03: macro-F1 de 2 clases por experimento, prueba frente a campo.

    Se usa la macro-F1 de 2 clases (temprano y tardío) porque es la única que
    se calcula igual en las dos particiones. Las barras de error son la
    desviación entre semillas.
    """
    df = experiments.load_results(config.QUICK)
    df = df[df["split"].isin(["test", "field"])]
    stats = df.groupby(["exp_id", "split"])["macro_f1_2c"].agg(["mean", "std"]).fillna(0)
    exps = list(stats.index.get_level_values("exp_id").unique())

    fig, ax = plt.subplots(figsize=(max(7, len(exps) * 1.05), 4.4), dpi=150)
    width = 0.36
    for k, (split, label) in enumerate([("test", "Prueba (laboratorio)"), ("field", "Campo (PlantDoc)")]):
        mean = [stats.loc[(e, split), "mean"] for e in exps]
        std = [stats.loc[(e, split), "std"] for e in exps]
        x = np.arange(len(exps)) + (k - 0.5) * width
        ax.bar(x, mean, width=width - 0.03, yerr=std, capsize=3, color=_SPLIT_COLORS[split], label=label,
               error_kw={"ecolor": _TEXT, "linewidth": 1})
        for xi, m, sd in zip(x, mean, std):
            ax.text(xi, m + sd + 0.015, f"{m:.2f}", ha="center", va="bottom", fontsize=7, color=_TEXT)
    ax.axhline(0.5, color=_MUTED, linestyle="--", linewidth=0.8, label="Azar (2 clases)")
    ax.set_xticks(np.arange(len(exps)), exps, color=_TEXT)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Macro-F1 (temprano y tardío)", color=_MUTED)
    ax.set_title("Del laboratorio al campo: el rendimiento cae en todos los modelos",
                 loc="left", color=_TEXT, fontsize=11)
    _style(ax)
    ax.legend(frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0, -0.08), fontsize=9)
    fig.tight_layout()
    _save(fig, "03_f1_por_etapa.png")
    return fig


# --- Figura 04 -----------------------------------------------------------------

def plot_confusions(exp_id: str) -> plt.Figure:
    """Figura 04: matrices de confusión del mejor modelo en prueba y en campo.

    Las filas son la clase real y las columnas lo que predijo el modelo. En
    campo no existen hojas sanas, pero el modelo sí puede decir "sana": esa
    columna es el error más grave (enferma → sana).
    """
    pred = load_predictions(exp_id)
    names = [config.CLASS_NAMES_ES[c] for c in config.CLASSES]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), dpi=150)
    for ax, split, title in zip(axes, ("test", "field"), ("Prueba (laboratorio)", "Campo (PlantDoc)")):
        d = pred[pred["split"] == split]
        true_labels = [0, 1, 2] if split == "test" else config.FIELD_LABELS
        cm = confusion_matrix(d["y_true"], d["y_pred"], labels=[0, 1, 2])[true_labels]
        share = cm / cm.sum(axis=1, keepdims=True)           # color = fracción de cada clase real
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.55 else _TEXT)
        ax.set_xticks(range(3), names, fontsize=8, color=_TEXT)
        ax.set_yticks(range(len(true_labels)), [names[i] for i in true_labels], fontsize=8, color=_TEXT)
        ax.set_xlabel("Predicción", color=_MUTED, fontsize=8)
        ax.set_ylabel("Clase real", color=_MUTED, fontsize=8)
        ax.set_title(f"{title} · n={len(d)}", loc="left", fontsize=9, color=_TEXT)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle(f"Matrices de confusión de {exp_id} (semilla {best_seed(exp_id)}, elegida con val)",
                 x=0.02, ha="left", fontsize=10, color=_TEXT)
    fig.tight_layout()
    _save(fig, f"04_confusion_{exp_id}.png")
    return fig


def error_patterns(exp_id: str) -> pd.DataFrame:
    """Qué clase se confunde con cuál, en prueba y en campo (cifras para el resumen del issue #9).

    Una fila por (partición, clase real) con la fracción de hojas predichas en cada clase.
    """
    pred = load_predictions(exp_id)
    rows = []
    for split in ("test", "field"):
        d = pred[pred["split"] == split]
        for true in sorted(d["y_true"].unique()):
            of_class = d[d["y_true"] == true]
            rows.append({"split": split, "real": config.CLASSES[true], "n": len(of_class),
                         **{f"→ {c}": float((of_class["y_pred"] == i).mean()) for i, c in enumerate(config.CLASSES)}})
    return pd.DataFrame(rows)


# --- Figura 06 -----------------------------------------------------------------

def plot_error_gallery(exp_id: str, n: int = 12, cols: int = 4) -> plt.Figure:
    """Figura 06: errores en campo con la predicción y la confianza.

    Se muestran los `n` errores **más seguros** (mayor confianza en la clase
    equivocada), que son los más informativos. Es una selección, no una
    muestra al azar: así se declara en el título.
    """
    pred = load_predictions(exp_id)
    err = pred[(pred["split"] == "field") & (pred["y_true"] != pred["y_pred"])].copy()
    err["conf"] = err[[f"prob_{c}" for c in config.CLASSES]].max(axis=1)
    shown = err.sort_values("conf", ascending=False).head(n)

    size = 224
    X, _ = data.load_arrays(shown.assign(label=shown["y_true"]), size)
    rows = int(np.ceil(len(shown) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.5), dpi=150, squeeze=False)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
    for ax, img, (_, r) in zip(axes.ravel(), X, shown.iterrows()):
        ax.imshow(img)
        real, got = config.CLASS_NAMES_ES[config.CLASSES[r["y_true"]]], config.CLASS_NAMES_ES[config.CLASSES[r["y_pred"]]]
        ax.set_title(f"Real: {real}\nPredijo: {got} ({r['conf']:.0%})", fontsize=7, color=_TEXT, pad=3)
    fig.suptitle(f"Errores en campo de {exp_id}: los {len(shown)} más seguros de {len(err)} errores",
                 x=0.02, ha="left", fontsize=10, color=_TEXT)
    fig.tight_layout()
    _save(fig, "06_errores.png")
    return fig
