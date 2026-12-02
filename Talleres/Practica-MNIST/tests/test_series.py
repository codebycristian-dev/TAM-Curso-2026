"""Tests de la pestaña de series: señal, tramos temporales y extrapolación.

La comparación que muestra la pestaña es determinista, así que acá se fijan los hechos:
los tramos no se mezclan, los armónicos recuperan la señal y el polinomio se dispara afuera.
"""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from series import backend

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 180


def test_la_senal_es_periodica_y_reproducible():
    """Misma semilla, misma señal; y un período después el valor se repite."""
    t, y = backend.señal("coseno", frecuencia=2.0, fs=1000.0, duracion=1.0)
    t_otra, y_otra = backend.señal("coseno", frecuencia=2.0, fs=1000.0, duracion=1.0)

    assert np.allclose(t, t_otra)
    assert np.allclose(y, y_otra)
    periodo = 1.0 / 2.0
    assert y[0] == pytest.approx(np.cos(2.0 * np.pi * 2.0 * 0.0), abs=1e-9)
    indice = int(round(periodo * 1000.0))
    assert y[indice] == pytest.approx(y[0], abs=1e-3)


def test_el_ruido_no_cambia_la_forma_pero_si_depende_de_la_semilla():
    _, limpia = backend.señal("seno", ruido=0.0, duracion=1.0)
    _, ruidosa = backend.señal("seno", ruido=0.1, duracion=1.0, semilla=7)
    _, otra = backend.señal("seno", ruido=0.1, duracion=1.0, semilla=8)

    assert np.abs(limpia - ruidosa).mean() < 0.15
    assert not np.allclose(ruidosa, otra)


def test_los_tramos_son_contiguos_y_estan_en_orden():
    """Primero entrenamiento, después prueba, después futuro: nunca mezclados."""
    tramos = backend.particion_temporal(1000)

    assert tramos.entrenamiento[0] == 0
    assert tramos.entrenamiento[-1] < tramos.prueba[0]
    assert tramos.prueba[-1] < tramos.futuro[0]
    assert tramos.futuro[-1] == 999
    assert len(tramos.entrenamiento) + len(tramos.prueba) + len(tramos.futuro) == 1000


def test_los_armonicos_recuperan_la_senal_y_extrapolan():
    """Con la base correcta, el error es el del ruido también fuera del rango entrenado."""
    t, y = backend.señal("coseno", frecuencia=2.0, fs=1000.0, duracion=4.0, ruido=0.05)
    tramos = backend.particion_temporal(len(t))

    coeficientes = backend.ajustar_armonicos(
        t[tramos.entrenamiento], y[tramos.entrenamiento], 2.0
    )

    assert coeficientes.amplitud == pytest.approx(1.0, abs=0.05)
    fuera = backend.metricas(y[tramos.futuro], backend.predecir_armonicos(coeficientes, t[tramos.futuro], 2.0))
    assert fuera["mae"] < 0.08, "los armónicos tienen que quedar cerca del ruido"


def test_el_polinomio_se_dispara_fuera_del_rango():
    """Sin noción de período, la extrapolación polinómica crece sin control."""
    t, y = backend.señal("coseno", frecuencia=2.0, fs=1000.0, duracion=4.0, ruido=0.05)
    tramos = backend.particion_temporal(len(t))

    coeficientes = backend.ajustar_polinomio(t[tramos.entrenamiento], y[tramos.entrenamiento], 5)
    error_futuro = backend.metricas(y[tramos.futuro], backend.predecir_polinomio(coeficientes, t[tramos.futuro]))

    assert error_futuro["mae"] > 1.0, "el polinomio no puede extrapolar una señal periódica"


def test_el_baseline_repite_el_ultimo_valor():
    y = np.array([0.0, 0.5, -0.3])

    prediccion = backend.predecir_baseline(y, 4)

    assert np.allclose(prediccion, -0.3)
    assert len(prediccion) == 4


def test_las_metricas_coinciden_con_el_calculo_a_mano():
    resultado = backend.metricas(np.array([1.0, 2.0]), np.array([1.0, 4.0]))

    assert resultado["mae"] == pytest.approx(1.0)
    assert resultado["mse"] == pytest.approx(2.0)
    assert resultado["max"] == pytest.approx(2.0)


def test_periodos_observados_cuenta_los_ciclos_del_tramo():
    assert backend.periodos_observados(2.0, 4.0, 0.7) == pytest.approx(5.6)


def test_tipo_de_senal_desconocido_es_un_error():
    with pytest.raises(ValueError):
        backend.señal("triangular")


def test_la_pestana_explica_el_corte_temporal_y_compara_modelos(trained_artifact):
    """La pestaña enseña por qué el corte es por tiempo y muestra los tres modelos."""
    app = AppTest.from_file(APP_FILE, default_timeout=TIMEOUT).run()

    assert not app.exception
    markdown = " ".join(block.value for block in app.markdown)
    caption = " ".join(block.value for block in app.caption)

    assert "Una señal, dos tramos y una pregunta" in markdown
    assert "los datos se cortan por tiempo" in markdown
    assert "la elección del espacio de características" in markdown
    assert "lo que viene después" in caption
    etiquetas = [metric.label for metric in app.metric]
    assert "MAE futuro armónicos" in etiquetas
    assert "Períodos en entrenamiento" in etiquetas
