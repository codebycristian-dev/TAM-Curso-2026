"""Tests de la pestaña de regresión: estimadores, piso del error y render.

El piso teórico es la parte que más importa: con ruido `σ`, el mejor MSE posible es `σ²`.
Si un ajuste baja de ahí en prueba, hay fuga de datos o suerte.
"""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from regresion import backend

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 180


def test_ajuste_cerrado_recupera_la_recta_sin_ruido():
    """Sin ruido, la solución cerrada devuelve los coeficientes exactos."""
    x, y = backend.datos_lineales(pendiente=3.0, ordenada=1.0, ruido=0.0, puntos=101)

    coeficientes = backend.ajuste_cerrado(x, y)

    assert coeficientes.pendiente == pytest.approx(3.0, abs=1e-8)
    assert coeficientes.ordenada == pytest.approx(1.0, abs=1e-8)


def test_error_no_baja_de_la_varianza_del_ruido():
    """Con σ = 2 el mejor MSE posible es 4; ningún estimador lo supera."""
    x, y = backend.datos_lineales(ruido=2.0, puntos=2000)

    error = backend.metricas(y, backend.predecir(backend.ajuste_cerrado(x, y), x))

    assert error["mse"] == pytest.approx(4.0, rel=0.15)


def test_ridge_encoge_la_pendiente_sin_mover_la_ordenada():
    """La penalización se aplica a la pendiente: el intercepto no se encoge."""
    x, y = backend.datos_lineales(ruido=2.0)

    libre = backend.ajuste_cerrado(x, y)
    encogida = backend.ajuste_ridge(x, y, lam=500.0)

    assert abs(encogida.pendiente) < abs(libre.pendiente)
    assert encogida.ordenada == pytest.approx(libre.ordenada, abs=1e-6)


def test_penalizacion_negativa_es_un_error():
    """Un λ negativo no es una regularización: es un error de uso."""
    x, y = backend.datos_lineales()

    with pytest.raises(ValueError):
        backend.ajuste_ridge(x, y, lam=-1.0)


def test_metricas_coinciden_con_el_calculo_a_mano():
    """MSE, MAE y R² sobre un caso que se puede verificar de cabeza."""
    y = np.array([1.0, 2.0, 3.0])
    prediccion = np.array([1.0, 2.0, 5.0])

    error = backend.metricas(y, prediccion)

    assert error["mse"] == pytest.approx(4.0 / 3.0)
    assert error["mae"] == pytest.approx(2.0 / 3.0)
    assert error["r2"] == pytest.approx(-1.0)  # SST = 2, SSE = 4


def test_datos_reproducibles_por_semilla():
    """La misma semilla da los mismos datos; otra semilla, otros."""
    primera_x, primera_y = backend.datos_lineales(semilla=7)
    segunda_x, segunda_y = backend.datos_lineales(semilla=7)
    otra_x, otra_y = backend.datos_lineales(semilla=8)

    assert np.allclose(primera_x, segunda_x)
    assert np.allclose(primera_y, segunda_y)
    assert not np.allclose(primera_y, otra_y)
    assert np.allclose(primera_x, otra_x), "el eje x no depende de la semilla"


def test_la_red_densa_llega_al_mismo_lugar_que_la_formula():
    """El descenso de gradiente y la solución cerrada buscan el mismo objetivo."""
    x, y = backend.datos_lineales(ruido=2.0, puntos=200)

    red = backend.entrenar_densa(x, y, epocas=600, semilla=42)
    cerrada = backend.ajuste_cerrado(x, y)

    # Adam arranca de pesos al azar y con `x` sin normalizar converge lento: con 600
    # épocas iguala a la fórmula, con 100 todavía está lejos. Eso también es una lección.
    assert red.pendiente == pytest.approx(cerrada.pendiente, abs=0.1)
    assert red.ordenada == pytest.approx(cerrada.ordenada, abs=0.3)


def test_la_pestana_explica_principio_y_mecanismo(trained_artifact):
    """La pestaña enseña qué minimiza y cómo se resuelve antes de mostrar gráficos."""
    app = AppTest.from_file(APP_FILE, default_timeout=TIMEOUT).run()

    assert not app.exception
    markdown = " ".join(block.value for block in app.markdown)

    assert "error cuadrático medio" in markdown
    assert "piso del costo es la varianza" in markdown
    assert "(X^T X)^{-1} X^T y" in markdown
    assert "descenso de gradiente" in markdown
    assert "Piso teórico σ²" in [metric.label for metric in app.metric]


def test_particion_no_solapa_y_cubre_todos_los_puntos():
    """Entrenamiento y prueba son disjuntos y juntos cubren el conjunto completo."""
    entrenamiento, prueba = backend.particion(100, semilla=42)

    assert len(set(entrenamiento) & set(prueba)) == 0
    assert sorted(np.concatenate([entrenamiento, prueba]).tolist()) == list(range(100))
    assert len(prueba) == 20


def test_particion_es_reproducible_y_depende_de_la_semilla():
    """La misma semilla da la misma partición; otra semilla, otra."""
    primera = backend.particion(200, semilla=7)
    segunda = backend.particion(200, semilla=7)
    otra = backend.particion(200, semilla=8)

    assert np.array_equal(primera[0], segunda[0])
    assert not np.array_equal(primera[1], otra[1])


def test_las_metricas_de_prueba_son_fuera_de_muestra():
    """El ajuste no puede ver los puntos de prueba: con ruido puro, el error lo refleja.

    Con pendiente 0 y solo ruido, un ajuste en-muestra achica el error de prueba por debajo
    de σ². Ajustando solo con entrenamiento, el MSE de prueba ronda σ² o lo supera.
    """
    x, y = backend.datos_lineales(pendiente=0.0, ordenada=0.0, ruido=1.0, puntos=400, semilla=3)
    entrenamiento, prueba = backend.particion(len(x), semilla=3)

    coeficientes = backend.ajuste_cerrado(x[entrenamiento], y[entrenamiento])
    error_prueba = backend.metricas(y[prueba], backend.predecir(coeficientes, x[prueba]))

    assert error_prueba["mse"] >= 0.75, "un MSE de prueba muy por debajo de σ² delata fuga"
