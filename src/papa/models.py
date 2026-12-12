"""Arquitecturas Keras (docs/SPEC.md §2).

Contrato: todo modelo recibe float32 en [0, 255] con forma (size, size, 3) y
devuelve probabilidades softmax de las 3 clases. El preprocesamiento y la
augmentation van dentro del modelo, así train, gradcam y demo tratan igual a
todos los modelos.
"""

import keras
import numpy as np
import pandas as pd
from keras import layers

from papa import config

N_CLASSES = len(config.CLASSES)

# Última capa convolucional de cada arquitectura: de ahí sale el mapa de Grad-CAM.
GRADCAM_LAYER = {"cnn": "relu_4", "mobilenet": "out_relu"}


def _augmentation() -> keras.Sequential:
    """Transformaciones aleatorias; Keras solo las aplica al entrenar.

    Voltear y rotar es válido porque una hoja no tiene orientación canónica.
    Actúan sobre [0, 255], antes del preprocesamiento de cada modelo.
    """
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.2),
        layers.RandomBrightness(0.2, value_range=(0, 255)),
    ], name="augmentation")


def build_mlp(input_size: int) -> keras.Model:
    """E2: perceptrón multicapa sobre los píxeles aplanados."""
    inputs = keras.Input((input_size, input_size, 3))
    x = layers.Rescaling(1 / 255)(inputs)
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(N_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mlp")



def build_cnn(input_size: int, augment: bool) -> keras.Model:
    """E3 (sin augmentation) y E4 (con): CNN propia de 4 bloques, desde cero.

    Cada bloque duplica (hasta 128) los filtros y reduce a la mitad la
    resolución: 128 → 8 px antes del promedio global.
    """
    inputs = keras.Input((input_size, input_size, 3))
    x = _augmentation()(inputs) if augment else inputs
    x = layers.Rescaling(1 / 255)(x)
    for i, filters in enumerate((32, 64, 128, 128), start=1):
        # Sin sesgo en la convolución: BatchNorm ya aporta su propio desplazamiento.
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv_{i}")(x)
        # momentum 0.9 (no 0.99): con 48 pasos por época, las medias móviles que
        # BatchNorm usa al evaluar tardarían cientos de pasos en estabilizarse.
        x = layers.BatchNormalization(momentum=0.9, name=f"bn_{i}")(x)
        x = layers.ReLU(name=f"relu_{i}")(x)
        x = layers.MaxPooling2D(name=f"pool_{i}")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(N_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="cnn_aug" if augment else "cnn")


def build_mobilenet(input_size: int = 224, augment: bool = True) -> tuple[keras.Model, keras.Model]:
    """E5/E6: MobileNetV2 preentrenada en ImageNet (Sandler et al., 2018).

    Devuelve (modelo, base). La base empieza congelada: en la fase 1 solo se
    entrena la cabeza; train.py la descongela parcialmente en la fase 2.

    Se construye con `input_tensor` en vez de anidar la base como un modelo
    dentro de otro: así sus capas quedan en el mismo grafo y Grad-CAM puede
    leer `out_relu` directamente.
    """
    inputs = keras.Input((input_size, input_size, 3))
    x = _augmentation()(inputs) if augment else inputs
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)     # MobileNetV2 espera [-1, 1]
    base = keras.applications.MobileNetV2(input_tensor=x, input_shape=(input_size, input_size, 3),
                                          include_top=False, weights="imagenet")
    # Congelada, y sus BatchNorm en modo inferencia (Keras lo hace al congelarlas).
    base.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(N_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mobilenetv2"), base


def _n_weights(weights) -> int:
    return int(sum(np.prod(w.shape) for w in weights))


def describe(model: keras.Model, base: keras.Model | None = None) -> pd.DataFrame:
    """Arquitectura en una tabla: capa, tipo, forma de salida y parámetros.

    Si se pasa `base` (MobileNetV2), sus 153 capas se resumen en una sola fila
    para que la tabla se pueda leer. La base incluye también la entrada, la
    augmentation y el Rescaling (se construyó con `input_tensor`): esas capas
    son nuestras y se muestran aparte.
    """
    ours = (keras.layers.InputLayer, keras.layers.Rescaling, keras.Sequential)
    folded = [l for l in base.layers if not isinstance(l, ours)] if base is not None else []
    folded_names = {l.name for l in folded}

    def row(name, kind, shape, group):
        return {"capa": name, "tipo": kind, "salida": str(tuple(shape)).replace("None", "lote"),
                "parámetros": _n_weights(sum((l.weights for l in group), [])),
                "entrenables": _n_weights(sum((l.trainable_weights for l in group), []))}

    rows = []
    for layer in model.layers:
        if layer.name in folded_names:
            if layer is folded[0]:
                rows.append(row(f"{base.name} ({len(folded)} capas)", "base preentrenada",
                                folded[-1].output.shape, folded))
            continue
        rows.append(row(layer.name, type(layer).__name__, layer.output.shape, [layer]))
    return pd.DataFrame(rows)
