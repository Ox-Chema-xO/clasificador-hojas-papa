"""Pruebas de models.describe: la tabla de arquitectura debe cuadrar con Keras."""

import pytest

pytest.importorskip("tensorflow")

from papa import models  # noqa: E402


@pytest.mark.parametrize("build", [lambda: models.build_mlp(64), lambda: models.build_cnn(128, augment=True)])
def test_describe_suma_lo_mismo_que_keras(build):
    model = build()
    tabla = models.describe(model)
    assert len(tabla) == len(model.layers)
    assert tabla["parámetros"].sum() == model.count_params()


def test_describe_batchnorm_entrena_solo_escala_y_desplazamiento():
    # 4 parámetros por canal; la media y la varianza móviles no se entrenan.
    tabla = models.describe(models.build_cnn(128, augment=False)).set_index("capa")
    assert tabla.loc["bn_1", "parámetros"] == 4 * 32
    assert tabla.loc["bn_1", "entrenables"] == 2 * 32
