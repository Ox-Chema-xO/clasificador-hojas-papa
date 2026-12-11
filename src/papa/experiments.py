"""Tabla única de experimentos (docs/SPEC.md §4).

Cada experimento escribe su propio CSV en `results/experiments/<exp_id>.csv`
(una fila por semilla y partición). `summary()` y `results_table()` los juntan.
Ningún número del informe sale de otro lado.
"""

from datetime import datetime

import pandas as pd

from papa import config

COLUMNS = [
    "timestamp", "exp_id", "etapa", "modelo", "input_size", "augment", "seed", "split",
    "accuracy", "macro_f1", "macro_f1_2c",
    *[f"{m}_{c}" for m in ("f1", "recall", "precision") for c in config.CLASSES],
    "pct_pred_healthy", "n_params", "train_time_s", "epochs_run", "quick", "notas",
]
METRICS = ["accuracy", "macro_f1", "macro_f1_2c", *[f"f1_{c}" for c in config.CLASSES], "pct_pred_healthy"]
_KEY = ["exp_id", "seed", "split"]


def log_result(row: dict) -> None:
    """Agrega una fila al CSV de su experimento.

    Rechaza columnas desconocidas: un error de tipeo en una métrica fallaría en
    silencio y dejaría la columna vacía.
    """
    unknown = set(row) - set(COLUMNS)
    if unknown:
        raise KeyError(f"Columnas desconocidas: {sorted(unknown)}")
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "quick": config.QUICK, **row}

    # Las corridas rápidas van a <exp>_quick.csv (ignorado por git): nunca se
    # mezclan con los resultados reales.
    suffix = "_quick" if row["quick"] else ""
    path = config.EXPERIMENTS_DIR / f"{row['exp_id']}{suffix}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(
        path, mode="a", header=not path.exists(), index=False)


def load_results(quick: bool = False) -> pd.DataFrame:
    """Filas de las corridas reales (o solo de las rápidas, con `quick=True`).

    Si un (experimento, semilla, partición) se corrió varias veces, vale la
    última corrida.
    """
    files = [f for f in sorted(config.EXPERIMENTS_DIR.glob("*.csv"))
             if f.stem.endswith("_quick") == quick]
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # Orden estable: con timestamps iguales (mismo segundo) gana la fila escrita después.
    df = df.sort_values("timestamp", kind="stable")
    return df.drop_duplicates(_KEY, keep="last").reset_index(drop=True)


def summary(quick: bool = False) -> pd.DataFrame:
    """Media, desviación estándar y número de semillas por experimento y partición."""
    df = load_results(quick)
    out = df.groupby(["exp_id", "split"])[METRICS].agg(["mean", "std"])
    out[("n_seeds", "")] = df.groupby(["exp_id", "split"])["seed"].nunique()
    return out


def results_table(quick: bool = False) -> pd.DataFrame:
    """Tabla principal del informe: laboratorio frente a campo, por experimento.

    La caída se calcula por semilla (test − campo, en macro-F1 de 2 clases) y
    luego se promedia, para que su desviación refleje la variación real entre
    semillas. `quick=True` muestra solo las corridas de prueba.
    """
    df = load_results(quick)
    wide = df.pivot_table(index=["exp_id", "seed"], columns="split", values=["macro_f1", "macro_f1_2c", "pct_pred_healthy"])
    per_seed = pd.DataFrame({
        "F1 macro (prueba, 3 clases)": wide[("macro_f1", "test")],
        "F1 macro (prueba, 2 clases)": wide[("macro_f1_2c", "test")],
        "F1 macro (campo, 2 clases)": wide[("macro_f1_2c", "field")],
        "Caída": wide[("macro_f1_2c", "test")] - wide[("macro_f1_2c", "field")],
        "Enfermas → sana (campo)": wide[("pct_pred_healthy", "field")],
    })
    grouped = per_seed.groupby("exp_id")
    mean, std = grouped.mean(), grouped.std()
    table = pd.DataFrame({col: [_fmt(m, s) for m, s in zip(mean[col], std[col])]
                          for col in mean.columns}, index=mean.index)
    table["Semillas"] = grouped.size()
    return table


def _fmt(mean: float, std: float) -> str:
    """'0.912 ± 0.010'; con una sola semilla la desviación no existe y se omite."""
    return f"{mean:.3f}" if pd.isna(std) else f"{mean:.3f} ± {std:.3f}"
