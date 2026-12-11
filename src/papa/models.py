"""Arquitecturas Keras (docs/SPEC.md §2).

Contrato: todo modelo recibe float32 en [0, 255] con forma (size, size, 3) y
devuelve probabilidades softmax de las 3 clases. El preprocesamiento y la
augmentation van dentro del modelo, así train, gradcam y demo tratan igual a
todos los modelos.
"""

import keras
from keras import layers

from papa import config

N_CLASSES = len(config.CLASSES)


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


# build_cnn(input_size, augment) y build_mobilenet(input_size, augment): issue #7 (B).
