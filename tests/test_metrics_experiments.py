"""Pruebas de metrics.py y experiments.py con predicciones inventadas (issue #4)."""

import math

import pytest

from papa import config, experiments
from papa.metrics import evaluate

E, L, H = 0, 1, 2  # tizón temprano, tizón tardío, sana


def test_prediccion_perfecta_en_laboratorio():
    m = evaluate([E, L, H, H], [E, L, H, H], labels=[E, L, H])
    assert m["accuracy"] == m["macro_f1"] == m["macro_f1_2c"] == 1.0
    assert m["pct_pred_healthy"] == 0.0


def test_campo_cuenta_sana_como_error():
    # Verdad: E E L L · Predicción: E H L E
    # Temprano: TP=1, FP=1 (la L predicha E), FN=1 (la E predicha H) → P=R=F1=1/2
    # Tardío:   TP=1, FP=0, FN=1                                    → P=1, R=1/2, F1=2/3
    m = evaluate([E, E, L, L], [E, H, L, E], labels=[E, L])
    assert m["accuracy"] == 0.5
    assert m["f1_early_blight"] == pytest.approx(0.5)
    assert m["f1_late_blight"] == pytest.approx(2 / 3)
    assert m["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert m["macro_f1_2c"] == m["macro_f1"]       # en campo son la misma métrica
    assert m["pct_pred_healthy"] == 0.25           # 1 de 4 hojas enfermas
    assert math.isnan(m["f1_healthy"])             # la clase no existe en campo


def test_macro_f1_2c_ignora_la_clase_sana():
    # Errar solo en hojas sanas no cambia la métrica de 2 clases.
    m = evaluate([E, L, H, H], [E, L, E, E], labels=[E, L, H])
    assert m["f1_healthy"] == 0.0
    assert m["macro_f1"] < 1.0
    # Temprano: TP=1, FP=2 → F1 = 2·(1/3·1)/(1/3+1) = 1/2 ; tardío: F1 = 1
    assert m["macro_f1_2c"] == pytest.approx(0.75)


@pytest.fixture
def tmp_experiments(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EXPERIMENTS_DIR", tmp_path)
    return tmp_path


def _log(exp, seed, split, f1, f1_2c, quick=False, healthy=0.0):
    experiments.log_result({"exp_id": exp, "seed": seed, "split": split, "macro_f1": f1,
                            "macro_f1_2c": f1_2c, "pct_pred_healthy": healthy, "quick": quick})


def test_tabla_resume_semillas_y_calcula_la_caida(tmp_experiments):
    for seed, (test, field) in enumerate([(0.9, 0.5), (0.8, 0.6), (1.0, 0.4)]):
        _log("E9", seed, "test", test, test)
        _log("E9", seed, "field", field, field, healthy=0.1)
    _log("E9", 0, "test", 0.1, 0.1, quick=True)      # las corridas rápidas no cuentan

    s = experiments.summary()
    assert s.loc[("E9", "test"), ("macro_f1", "mean")] == pytest.approx(0.9)
    assert s.loc[("E9", "test"), ("n_seeds", "")] == 3

    t = experiments.results_table()
    # Caída por semilla: 0.4, 0.2, 0.6 → media 0.4, desviación 0.2
    assert t.loc["E9", "Caída"] == "0.400 ± 0.200"
    assert t.loc["E9", "Semillas"] == 3


def test_la_ultima_corrida_reemplaza_a_la_anterior(tmp_experiments):
    _log("E9", 0, "test", 0.5, 0.5)
    _log("E9", 0, "test", 0.7, 0.7)
    assert experiments.load_results()["macro_f1"].tolist() == [0.7]


def test_rechaza_columnas_desconocidas(tmp_experiments):
    with pytest.raises(KeyError):
        experiments.log_result({"exp_id": "E9", "macro_f": 0.5})


def test_corridas_rapidas_van_aparte(tmp_experiments):
    _log("E9", 0, "test", 0.9, 0.9)
    _log("E9", 0, "test", 0.1, 0.1, quick=True)
    assert (tmp_experiments / "E9_quick.csv").exists()
    assert experiments.load_results()["macro_f1"].tolist() == [0.9]
    assert experiments.load_results(quick=True)["macro_f1"].tolist() == [0.1]
