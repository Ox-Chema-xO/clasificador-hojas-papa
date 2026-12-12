"""Pruebas de gradcam.py, demo.py y analysis.py (issues #8, #9, #10).

Usan modelos sin entrenar y fotos inventadas: comprueban formas, rangos y
contratos, no la calidad de las predicciones. Necesitan TensorFlow.
"""

import matplotlib
import numpy as np
import pytest
from PIL import Image

matplotlib.use("Agg")
pytest.importorskip("tensorflow")

from papa import analysis, config, demo, gradcam, models  # noqa: E402

SIZE = 64


@pytest.fixture(scope="module")
def cnn():
    return models.build_cnn(SIZE, augment=False)


@pytest.fixture
def img():
    return np.random.default_rng(0).integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)


def test_ultima_capa_convolucional_coincide_con_models(cnn):
    # El contrato de models.GRADCAM_LAYER: relu_4 en la CNN, no pool_4.
    assert gradcam.last_conv_layer(cnn) == models.GRADCAM_LAYER["cnn"]


def test_gradcam_forma_y_rango(cnn, img):
    cam = gradcam.gradcam(cnn, img)
    assert cam.shape == (SIZE, SIZE)
    assert cam.min() >= 0 and cam.max() <= 1


def test_gradcam_acepta_capa_explicita_y_clase(cnn, img):
    a = gradcam.gradcam(cnn, img, layer_name="relu_3")
    b = gradcam.gradcam(cnn, img, class_idx=2)
    assert a.shape == b.shape == (SIZE, SIZE)


def test_gradcam_no_modifica_la_imagen(cnn, img):
    antes = img.copy()
    gradcam.gradcam(cnn, img)
    assert np.array_equal(img, antes)


def test_overlay_devuelve_uint8_del_mismo_tamano(img):
    out = gradcam.overlay(img, np.linspace(0, 1, SIZE * SIZE).reshape(SIZE, SIZE))
    assert out.shape == img.shape and out.dtype == np.uint8


def test_load_photo_respeta_la_orientacion_exif(tmp_path):
    # Foto de celular en vertical: 40×80 guardada con EXIF "girar 90°" (orientación 6).
    arr = np.zeros((80, 40, 3), dtype=np.uint8)
    arr[:40] = 255                                   # mitad de arriba blanca
    path = tmp_path / "celular.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(arr).save(path, exif=exif)
    out = demo.load_photo(path, 32)
    assert out.shape == (32, 32, 3)
    # Con la rotación aplicada, lo blanco pasa de "arriba" a un costado.
    assert abs(float(out[:, :16].mean()) - float(out[:, 16:].mean())) > 100


def test_predict_and_explain(cnn, tmp_path):
    path = tmp_path / "hoja.png"
    Image.fromarray(np.random.default_rng(1).integers(0, 256, (90, 120, 3), dtype=np.uint8)).save(path)
    clase, probs, over = demo.predict_and_explain(cnn, path)
    assert clase in config.CLASSES
    assert probs.shape == (3,) and probs.sum() == pytest.approx(1, abs=1e-4)
    assert over.shape == (SIZE, SIZE, 3) and over.dtype == np.uint8


def test_mejor_semilla_se_elige_con_val():
    # Con los resultados del repo: la semilla elegida existe y sale de la partición val.
    assert analysis.best_seed("E5") in config.SEEDS
