"""Tests de la pestaña de series: ventanas, corte cronológico y modelos.

La pestaña sigue la receta del cuaderno `scratchpad_General(2).ipynb`: serie sintética,
corte por tiempo, normalización con el entrenamiento, ventanas deslizantes y cuatro
arquitecturas comparadas. Cada pieza tiene su test.
"""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from series import backend

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 300


def test_la_serie_tiene_tendencia_ciclos_y_ruido_reproducible():
    serie = backend.serie_sintetica(2000)
    otra = backend.serie_sintetica(2000)
    sin_ruido = backend.serie_sintetica(2000, ruido=0.0)

    assert np.allclose(serie, otra), "misma semilla, misma serie"
    # Con 14400 muestras (dos veces el mínimo común múltiplo de 2400 y 450) los ciclos se
    # cancelan en la comparación de medias, y lo que queda es la tendencia pura.
    limpia = backend.serie_sintetica(14400, ruido=0.0)
    pendiente = (float(limpia[-7200:].mean()) - float(limpia[:7200].mean())) / 7200.0
    assert pendiente == pytest.approx(backend.TENDENCIA, rel=0.02), "la tendencia sube"
    assert serie.std() > sin_ruido.std(), "el ruido agrega dispersión"


def test_el_corte_es_cronologico_y_sin_solape():
    """70/15/15 por tiempo: los tres tramos son contiguos y no se mezclan."""
    particion = backend.dividir(backend.serie_sintetica(1000))

    assert len(particion.entrenamiento) == 700
    assert len(particion.validacion) == 150
    assert len(particion.prueba) == 150
    assert len(particion.entrenamiento) + len(particion.validacion) + len(particion.prueba) == 1000


def test_la_normalizacion_usa_solo_el_entrenamiento():
    """La media y el desvío salen del tramo de entrenamiento, no de toda la serie."""
    serie = backend.serie_sintetica(1000)

    particion = backend.dividir(serie)

    assert particion.media == pytest.approx(float(serie[:700].mean()))
    assert particion.desvio == pytest.approx(float(serie[:700].std()))
    assert abs(float(particion.entrenamiento.mean())) < 1e-9
    assert abs(float(particion.entrenamiento.std()) - 1.0) < 1e-9


def test_las_ventanas_no_filtran_el_futuro():
    """El objetivo empieza donde termina la entrada: no hay un solo paso compartido."""
    senal = np.arange(50, dtype=np.float32)

    X, Y = backend.crear_ventanas(senal, ventana=10, horizonte=5, paso=5)

    assert X.shape == (8, 10)
    assert Y.shape == (8, 5)
    assert np.allclose(X[0], senal[0:10])
    assert np.allclose(Y[0], senal[10:15]), "el objetivo arranca justo después de la ventana"
    assert np.allclose(X[1], senal[5:15]), "el paso solapa las ventanas"


def test_ventanas_invalidas_son_un_error():
    with pytest.raises(ValueError):
        backend.crear_ventanas(np.arange(20), ventana=0, horizonte=5)
    with pytest.raises(ValueError):
        backend.crear_ventanas(np.arange(10), ventana=8, horizonte=5)


def test_las_cuatro_arquitecturas_tienen_la_misma_forma_de_salida():
    """DNN, RNN, LSTM y GRU reciben la ventana y devuelven el horizonte completo."""
    for nombre in backend.NOMBRES:
        modelo = backend.construir_modelo(nombre, ventana=30, horizonte=7, unidades=8)

        assert modelo.output_shape == (None, 7), nombre
        entrada = np.zeros((3, 30)) if nombre == "DNN" else np.zeros((3, 30, 1))
        assert modelo.predict(entrada, verbose=0).shape == (3, 7)


def test_modelo_desconocido_es_un_error():
    with pytest.raises(ValueError):
        backend.construir_modelo("Transformer", ventana=10, horizonte=3)


def test_entrenar_y_evaluar_devuelve_metricas_finitas():
    """Un entrenamiento corto alcanza para comprobar el circuito completo."""
    particion = backend.dividir(backend.serie_sintetica(1200))
    X_train, Y_train = backend.crear_ventanas(particion.entrenamiento, 40, 8, 40)
    X_val, Y_val = backend.crear_ventanas(particion.validacion, 40, 8, 40)
    X_test, Y_test = backend.crear_ventanas(particion.prueba, 40, 8, 40)

    modelo = backend.construir_modelo("DNN", 40, 8, unidades=8)
    backend.entrenar(modelo, X_train, Y_train, X_val, Y_val, epocas=2)

    prediccion = backend.predecir(modelo, X_test)
    resultado = backend.metricas(Y_test, prediccion)

    assert prediccion.shape == Y_test.shape
    assert np.isfinite(list(resultado.values())).all()
    assert resultado["mae"] >= 0.0


def test_metricas_coinciden_con_el_calculo_a_mano():
    resultado = backend.metricas(np.array([1.0, 2.0]), np.array([1.0, 4.0]))

    assert resultado["mae"] == pytest.approx(1.0)
    assert resultado["mse"] == pytest.approx(2.0)
    assert resultado["max"] == pytest.approx(2.0)


def test_la_pestana_explica_la_receta_del_cuaderno(trained_artifact):
    """La pestaña cuenta el corte cronológico, la normalización y la ventana."""
    app = AppTest.from_file(APP_FILE, default_timeout=TIMEOUT).run()

    assert not app.exception
    markdown = " ".join(block.value for block in app.markdown)

    assert "Pronosticar es mirar el pasado" in markdown
    assert "Corte cronológico" in markdown
    assert "Normalización con las estadísticas del entrenamiento" in markdown
    assert "las cuatro arquitecturas" in markdown.lower()
    etiquetas = [metric.label for metric in app.metric]
    assert "Ventanas de prueba" in etiquetas
    assert "Mejor modelo" in etiquetas
