"""Entrenamiento genérico de los experimentos Keras E2–E6 (docs/SPEC.md §2 y §6).

Agregar un experimento = escribir su builder en models.py y una entrada en
EXPERIMENTS. Uso: `python -m papa.train E2`
"""

import json
import sys
import time
from dataclasses import dataclass
from typing import Callable

import keras
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from papa import config, data, experiments, models
from papa.metrics import evaluate
from papa.utils import ensure_dirs, set_seed

PREDICTIONS_DIR = config.RESULTS_DIR / "predictions"
HISTORIES_DIR = config.RESULTS_DIR / "histories"


@dataclass
class ExpConfig:
    """Todo lo que define un experimento Keras."""
    builder: Callable                 # () -> modelo, o (modelo, base) si hay fine-tuning
    input_size: int
    etapa: str
    modelo: str
    augment: bool = False
    epochs: int = 30
    lr: float = 1e-3
    finetune_epochs: int = 0          # > 0: fase 2 con las últimas capas de la base descongeladas
    finetune_lr: float = 1e-5
    finetune_layers: int = 30
    segmented: bool = False           # E6: entrenar con PlantVillage sin fondo
    notas: str = ""                   # decisiones a reportar (p. ej., hiperparámetros elegidos con val)


EXPERIMENTS: dict[str, ExpConfig] = {
    # lr elegido con val: con 1e-3 la val_loss oscilaba (mejor 0.46–0.56) y con
    # 1e-4 baja a ~0.37; con 1e-4 sigue mejorando en la época 30 → hasta 50.
    "E2": ExpConfig(builder=lambda: models.build_mlp(64), input_size=64,
                    etapa="MLP", modelo="MLP (512-128)", lr=1e-4, epochs=50,
                    notas="lr=1e-4 elegido con val (1e-3 inestable)"),
    "E3": ExpConfig(builder=lambda: models.build_cnn(128, augment=False), input_size=128,
                    etapa="CNN propia", modelo="CNN 4 bloques"),
    "E4": ExpConfig(builder=lambda: models.build_cnn(128, augment=True), input_size=128,
                    etapa="Augmentation", modelo="CNN 4 bloques + augmentation", augment=True),
    # Fase 1 (10 épocas): solo la cabeza. Fase 2 (10): últimas 30 capas con lr bajo,
    # para ajustar sin destruir lo aprendido en ImageNet.
    "E5": ExpConfig(builder=lambda: models.build_mobilenet(224, augment=True), input_size=224,
                    etapa="Transfer learning", modelo="MobileNetV2 (ImageNet) + augmentation",
                    augment=True, epochs=10, finetune_epochs=10),
    # Extra (#12): igual que E5, pero entrenado con las hojas sin fondo.
    "E6": ExpConfig(builder=lambda: models.build_mobilenet(224, augment=True), input_size=224,
                    etapa="Sesgo de fondo", modelo="MobileNetV2 entrenada sin fondo",
                    augment=True, epochs=10, finetune_epochs=10, segmented=True),
}


def _load(splits: pd.DataFrame, cfg: ExpConfig) -> dict:
    """Arrays uint8 por partición. Campo siempre son las fotos reales de PlantDoc."""
    out = {}
    for split in ("train", "val", "test", "field"):
        df = splits[splits["split"] == split]
        if cfg.segmented and split != "field":
            df = data.to_segmented(df)
        out[split] = data.load_arrays(df, cfg.input_size)
    return out


def _fit(model, arrays: dict, epochs: int, lr: float, class_weight: dict) -> keras.callbacks.History:
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    # Early stopping con val (nunca con test ni con campo); se restauran los mejores pesos.
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    return model.fit(*arrays["train"], validation_data=arrays["val"], epochs=epochs,
                     batch_size=32, class_weight=class_weight, callbacks=[stop], verbose=2)


def _unfreeze_top(base: keras.Model, n_layers: int) -> None:
    """Descongela las últimas `n_layers` capas de la base, salvo BatchNorm.

    Las BatchNorm se dejan congeladas: con pocos datos, actualizar sus
    estadísticas destruye lo aprendido en ImageNet (Chollet, 2021, cap. 8).
    """
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False


def run_experiment(exp_id: str, splits: pd.DataFrame, seeds: list[int] | None = None) -> None:
    """Por semilla: construir → entrenar → evaluar val/test/field → registrar y guardar."""
    cfg = EXPERIMENTS[exp_id]
    seeds = seeds or config.ACTIVE_SEEDS
    ensure_dirs()
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORIES_DIR.mkdir(parents=True, exist_ok=True)

    arrays = _load(splits, cfg)
    y_train = arrays["train"][1]
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight = dict(enumerate(weights))   # compensa que "sana" tiene 7 veces menos fotos
    epochs = 2 if config.QUICK else cfg.epochs
    ft_epochs = (2 if config.QUICK else cfg.finetune_epochs) if cfg.finetune_epochs else 0

    for seed in seeds:
        keras.backend.clear_session()      # libera la memoria del modelo anterior
        set_seed(seed)
        built = cfg.builder()
        model, base = built if isinstance(built, tuple) else (built, None)

        start = time.perf_counter()
        history = _fit(model, arrays, epochs, cfg.lr, class_weight).history
        if ft_epochs:
            _unfreeze_top(base, cfg.finetune_layers)
            ft = _fit(model, arrays, ft_epochs, cfg.finetune_lr, class_weight).history
            history = {k: history[k] + ft[k] for k in history}
        train_time = time.perf_counter() - start

        rows = []
        for split in ("val", "test", "field"):
            X, y = arrays[split]
            probs = model.predict(X, batch_size=64, verbose=0)
            y_pred = probs.argmax(axis=1)
            split_labels = config.FIELD_LABELS if split == "field" else [0, 1, 2]
            experiments.log_result({
                "exp_id": exp_id, "etapa": cfg.etapa, "modelo": cfg.modelo,
                "input_size": cfg.input_size, "augment": cfg.augment, "seed": seed, "split": split,
                **evaluate(y, y_pred, labels=split_labels),
                "n_params": model.count_params(), "train_time_s": round(train_time, 1),
                "epochs_run": len(history["loss"]), "notas": cfg.notas,
            })
            paths = splits.loc[splits["split"] == split, "path"].to_numpy()
            rows.append(pd.DataFrame({"path": paths, "split": split, "y_true": y, "y_pred": y_pred,
                                      **{f"prob_{c}": probs[:, i] for i, c in enumerate(config.CLASSES)}}))

        # Predicciones por imagen (análisis de errores sin recargar el modelo) e historial.
        tag = f"{exp_id}_s{seed}" + ("_quick" if config.QUICK else "")
        pd.concat(rows).to_csv(PREDICTIONS_DIR / f"{tag}.csv", index=False)
        (HISTORIES_DIR / f"{tag}.json").write_text(json.dumps(history))
        model.save(config.MODELS_DIR / f"{tag}.keras")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXPERIMENTS:
        sys.exit(f"Uso: python -m papa.train <{'|'.join(EXPERIMENTS)}>")
    run_experiment(sys.argv[1], data.load_splits())
    pd.set_option("display.width", 200)
    print(experiments.results_table(quick=config.QUICK).to_string())
