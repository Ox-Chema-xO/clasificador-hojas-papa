"""Grad-CAM (Selvaraju et al., 2017) para los modelos Keras (docs/SPEC.md §5–6).

Idea: el mapa de calor dice qué zonas de la imagen empujan al modelo hacia su
predicción. Se pesa cada canal de la última capa convolucional por el promedio
de su gradiente respecto a la clase y se suman los canales.

Los modelos reciben float32 en [0, 255]: aquí se les pasa la imagen tal como
sale de `data.load_arrays` (SPEC §2).
"""

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from papa import config, data

_TEXT, _MUTED = "#191919", "#666666"
# Las corridas rápidas (PAPA_QUICK=1) guardan sus archivos con este sufijo (train.py).
_QUICK = "_quick" if config.QUICK else ""


def load_model(exp_id: str, seed: int = 0) -> keras.Model:
    """Carga results/models/<exp>_s<seed>.keras (bajar el Release `modelos-v1`)."""
    path = config.MODELS_DIR / f"{exp_id}_s{seed}{_QUICK}.keras"
    if not path.exists():
        raise FileNotFoundError(f"Falta {path}: descarga los modelos del Release modelos-v1 (ver README).")
    return keras.saving.load_model(path)


def last_conv_layer(model: keras.Model) -> str:
    """Nombre de la última capa convolucional (la última con salida 4D que no es pooling).

    Se excluye el pooling porque en la CNN propia `pool_4` viene justo después
    de `relu_4` y solo la achica; el mapa útil es el de `relu_4` (y `out_relu`
    en MobileNetV2).
    """
    for layer in reversed(model.layers):
        if len(layer.output.shape) == 4 and "pool" not in layer.name:
            return layer.name
    raise ValueError("El modelo no tiene capas convolucionales.")


def gradcam(model: keras.Model, img: np.ndarray, layer_name: str | None = None,
            class_idx: int | None = None) -> np.ndarray:
    """Mapa Grad-CAM [H, W] en [0, 1] de una imagen uint8/float en [0, 255].

    Explica la clase predicha, salvo que se pida otra con `class_idx`.
    Si `layer_name` es None se usa la última capa convolucional.
    """
    layer = model.get_layer(layer_name or last_conv_layer(model))
    # Se llama con una lista (no con un tensor suelto) para evitar el aviso de Keras 3.
    grad_model = keras.Model(model.inputs, [layer.output, model.output])
    x = tf.convert_to_tensor(img[None].astype("float32"))

    with tf.GradientTape() as tape:
        conv, probs = grad_model([x])
        if class_idx is None:
            class_idx = int(tf.argmax(probs[0]))
        score = probs[:, class_idx]
    grads = tape.gradient(score, conv)

    weights = tf.reduce_mean(grads, axis=(0, 1, 2))            # un peso por canal
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights, axis=-1)).numpy()
    if cam.max() > 0:                                           # mapa todo en cero: se deja en cero
        cam = cam / cam.max()
    h, w = img.shape[:2]
    return np.asarray(Image.fromarray(cam.astype("float32")).resize((w, h), Image.Resampling.BILINEAR))


def overlay(img: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Superpone el mapa (colormap 'jet') sobre la imagen; devuelve uint8 [H, W, 3]."""
    heat = plt.get_cmap("jet")(np.clip(cam, 0, 1))[..., :3] * 255
    return np.clip((1 - alpha) * img.astype("float32") + alpha * heat, 0, 255).astype("uint8")


def plot_gradcam_grid(model: keras.Model, splits: pd.DataFrame, exp_id: str, per_cell: int = 4) -> plt.Figure:
    """Figura 05: aciertos y errores × laboratorio (test) y campo, `per_cell` por celda.

    Los ejemplos se sortean con `SPLIT_SEED`, no se escogen a mano. Si una celda
    tiene menos casos que `per_cell` (p. ej., pocos errores en laboratorio),
    se muestran los que hay.
    """
    from papa import train      # import tardío: train importa keras y todo el entrenamiento

    cfg = train.EXPERIMENTS[exp_id]
    size = model.input_shape[1]
    rng = np.random.default_rng(config.SPLIT_SEED)
    rows = [("Laboratorio · aciertos", "test", True), ("Laboratorio · errores", "test", False),
            ("Campo · aciertos", "field", True), ("Campo · errores", "field", False)]

    # Una sola pasada por partición: predicciones de todo el conjunto.
    arrays = {}
    for split in ("test", "field"):
        df = splits[splits["split"] == split]
        if cfg.segmented and split != "field":      # E6 se evalúa en laboratorio con fotos sin fondo
            df = data.to_segmented(df)
        X, y = data.load_arrays(df, size)
        pred = model.predict(X, batch_size=64, verbose=0).argmax(axis=1)
        arrays[split] = (X, y, pred)

    fig, axes = plt.subplots(len(rows), per_cell, figsize=(per_cell * 2.1, len(rows) * 2.3), dpi=150)
    for r, (title, split, correct) in enumerate(rows):
        X, y, pred = arrays[split]
        idx = np.flatnonzero((y == pred) == correct)
        picked = rng.permutation(idx)[:per_cell]     # al azar: no se escogen los casos más bonitos
        for c in range(per_cell):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
            if c >= len(picked):
                if c == 0:
                    ax.text(0.5, 0.5, "Sin casos", ha="center", va="center", color=_MUTED, transform=ax.transAxes)
                continue
            i = picked[c]
            ax.imshow(overlay(X[i], gradcam(model, X[i], class_idx=int(pred[i]))))
            real, got = config.CLASSES[y[i]], config.CLASSES[pred[i]]
            ax.set_title(f"{config.CLASS_NAMES_ES[real]}" + ("" if correct else f" → {config.CLASS_NAMES_ES[got]}"),
                         fontsize=7, color=_TEXT, pad=2)
        axes[r, 0].set_ylabel(title, fontsize=8, color=_TEXT, rotation=90, labelpad=6)
    fig.suptitle(f"Grad-CAM de {exp_id}: ¿dónde mira el modelo? (rojo = más influencia)",
                 x=0.02, ha="left", fontsize=10, color=_TEXT)
    fig.tight_layout()
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"05_gradcam_{exp_id}{_QUICK}.png", bbox_inches="tight")
    return fig
