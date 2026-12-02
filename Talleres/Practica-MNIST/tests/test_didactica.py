"""Tests de la aritmética que muestran las pestañas explicativas.

Si la pestaña dice "nueve productos y una suma", acá se verifica. Si dice que softmax suma
1 o que el costo baja en cada paso, también.
"""

import numpy as np
import pytest

from tam_mnist import didactica


def test_convolucion_con_un_filtro_conocido():
    """Un filtro identidad sobre una diagonal devuelve el doble en la diagonal."""
    imagen = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    identidad = np.array([[1.0, 0.0], [0.0, 1.0]])

    respuesta = didactica.aplicar_kernel(imagen, identidad)

    assert respuesta.shape == (3, 3)
    assert np.allclose(np.diag(respuesta), 2.0)
    assert np.allclose(respuesta - np.diag(np.diag(respuesta)), 0.0)


def test_filtro_de_borde_responde_al_cambio_horizontal():
    """El filtro de borde vertical da cero en una columna constante y distinto de cero al saltar."""
    imagen = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    borde = np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])

    respuesta = didactica.aplicar_kernel(imagen, borde)

    assert respuesta.shape == (1, 1)
    assert respuesta[0, 0] == pytest.approx(-3.0)


def test_pooling_se_queda_con_el_maximo_de_cada_bloque():
    matriz = np.arange(16.0).reshape(4, 4)

    assert np.allclose(didactica.max_pool(matriz, 2), [[5.0, 7.0], [13.0, 15.0]])


def test_softmax_suma_uno_y_respeta_el_orden():
    probabilidades = didactica.softmax([2.0, 1.0, 0.0])

    assert probabilidades.sum() == pytest.approx(1.0)
    assert list(np.argsort(-probabilidades)) == [0, 1, 2]
    assert probabilidades[0] > probabilidades[1] > probabilidades[2]


def test_entropia_cruzada_castiga_la_incertidumbre():
    """0.9 de probabilidad cuesta 0.105; 0.01 cuesta 4.6. Es la cuenta del entrenamiento."""
    assert didactica.entropia_cruzada([0.9, 0.1], 0) == pytest.approx(0.105, abs=1e-3)
    assert didactica.entropia_cruzada([0.01, 0.99], 0) == pytest.approx(4.605, abs=1e-3)


def test_productos_del_parche_suman_lo_que_devuelve_la_convolucion():
    """La tabla de la pestaña y el mapa de respuesta son la misma cuenta."""
    rng = np.random.default_rng(0)
    parche = rng.random((3, 3))
    kernel = rng.normal(size=(3, 3))

    productos, suma = didactica.productos_del_parche(parche, kernel)

    assert len(productos) == 9
    assert suma == pytest.approx(parche.ravel() @ kernel.ravel())
    assert suma == pytest.approx(didactica.aplicar_kernel(parche, kernel)[0, 0])


def test_el_minimo_de_la_superficie_es_la_solucion_cerrada():
    """El fondo del mapa de costo cae donde la fórmula cerrada pone la recta."""
    x = np.linspace(-10, 10, 200)
    y = 3.0 * x + 1.0
    pendientes = np.linspace(1.0, 5.0, 81)
    ordenadas = np.linspace(-2.0, 4.0, 81)

    superficie = didactica.superficie_costo(x, y, pendientes, ordenadas)
    fila, columna = np.unravel_index(int(superficie.argmin()), superficie.shape)

    assert pendientes[fila] == pytest.approx(3.0, abs=0.06)
    assert ordenadas[columna] == pytest.approx(1.0, abs=0.08)


def test_el_descenso_de_gradiente_baja_el_costo_en_cada_paso():
    x = np.linspace(-10, 10, 200)
    y = 3.0 * x + 1.0

    camino = didactica.descenso_gradiente(x, y, pasos=300, tasa=0.01)
    costos = [costo for _, _, costo in camino]

    assert all(siguiente <= actual + 1e-9 for actual, siguiente in zip(costos, costos[1:]))
    assert camino[-1][2] == pytest.approx(0.0, abs=1e-3)
    assert camino[-1][0] == pytest.approx(3.0, abs=0.05)


def test_compartir_pesos_es_lo_que_ahorra_parametros():
    """La convolucional usa 320 pesos donde la densa necesitaría más de 20.000."""
    cuentas = didactica.comparticion_de_pesos()

    assert cuentas["convolucional"] == 32 * 3 * 3 + 32
    assert cuentas["densa_equivalente"] == 26 * 26 * 32
    assert cuentas["factor"] > 50


def test_neurona_densa_muestra_los_aportes_y_aplica_relu():
    pixeles = np.array([1.0, 0.5, 0.0, 0.0])
    pesos = np.array([4.0, -6.0, 1.0, 1.0])

    neurona = didactica.neurona_densa(pesos, 1.0, pixeles, cuantos=2)

    assert neurona.suma == pytest.approx(4.0 * 1.0 + -6.0 * 0.5 + 1.0)
    assert neurona.activacion == pytest.approx(2.0)
    assert [indice for indice, *_ in neurona.aportes] == [0, 1], "ordena por aporte absoluto"
