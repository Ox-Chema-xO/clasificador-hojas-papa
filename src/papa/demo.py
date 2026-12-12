"""Demo: predicción y Grad-CAM de una foto cualquiera (docs/SPEC.md §6, issue #10)."""

import keras
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from papa import config, gradcam

_TEXT, _MUTED = "#191919", "#666666"


def load_photo(image_path, size: int) -> np.ndarray:
    """Foto → uint8 [size, size, 3], igual que `data.load_arrays` (foto completa, bilinear).

    Una foto de celular trae la orientación en los metadatos EXIF: sin
    `exif_transpose` una foto vertical llegaría girada 90° (y la demo la
    mostraría así).
    """
    img = Image.open(image_path)
    img.draft("RGB", (size, size))          # las fotos de celular son grandes: se decodifican reducidas
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.asarray(img.resize((size, size), Image.Resampling.BILINEAR))


def predict_and_explain(model: keras.Model, image_path) -> tuple[str, np.ndarray, np.ndarray]:
    """(clase, probs, overlay): clase predicha, probabilidades de las 3 clases y Grad-CAM superpuesto.

    El Grad-CAM explica la clase predicha. `overlay` es uint8 [H, W, 3] del
    tamaño de entrada del modelo.
    """
    img = load_photo(image_path, model.input_shape[1])
    probs = model.predict(img[None], verbose=0)[0]
    top = int(probs.argmax())
    cam = gradcam.gradcam(model, img, class_idx=top)
    return config.CLASSES[top], probs, gradcam.overlay(img, cam)


def show(model: keras.Model, image_path) -> plt.Figure:
    """Muestra la foto, su Grad-CAM y las probabilidades (para la celda de la demo)."""
    clase, probs, over = predict_and_explain(model, image_path)
    img = load_photo(image_path, model.input_shape[1])

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(10, 3.4), dpi=120, gridspec_kw={"width_ratios": [1, 1, 1.2]})
    a.imshow(img); a.set_title("Foto", fontsize=10, color=_TEXT, loc="left")
    b.imshow(over); b.set_title("Grad-CAM (rojo = más influencia)", fontsize=10, color=_TEXT, loc="left")
    for ax in (a, b):
        ax.axis("off")
    names = [config.CLASS_NAMES_ES[k] for k in config.CLASSES]
    c.barh(names, probs, color=[config.CLASS_COLORS[k] for k in config.CLASSES])
    c.set_xlim(0, 1)
    c.invert_yaxis()
    for y, p in enumerate(probs):
        c.text(min(p + 0.02, 0.8), y, f"{p:.1%}", va="center", fontsize=9, color=_TEXT)
    c.spines[["top", "right"]].set_visible(False)
    c.tick_params(colors=_MUTED)
    c.set_title(f"Predicción: {config.CLASS_NAMES_ES[clase]}", fontsize=10, color=_TEXT, loc="left")
    fig.tight_layout()
    return fig
