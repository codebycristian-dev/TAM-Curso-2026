"""Pestaña de series de tiempo basada en el cuaderno `scratchpad_General(2).ipynb`.

El cuaderno del curso (TAM, celdas 31-32) resuelve esto con ventanas deslizantes y cuatro
arquitecturas comparadas. La pestaña hace lo mismo, con los mismos pasos, y muestra dónde
está la decisión importante: el corte cronológico, la normalización con el entrenamiento y
la ventana que le da pasado al modelo.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from . import backend

EXPLICACION = r"""
### Pronosticar es mirar el pasado, no el futuro

El cuaderno del curso lo plantea así: se arma una serie sintética con **tendencia + un ciclo
lento + un ciclo rápido + ruido**, se corta **por tiempo** y se entrena un modelo que recibe
las últimas `w` muestras y devuelve las `p` siguientes.

$X_i = y_{i},\,\dots,\,y_{i+w-1}$  ·  $Y_i = y_{i+w},\,\dots,\,y_{i+w+p-1}$

**Tres decisiones sostienen todo el experimento.**

1. **Corte cronológico** (70 % entrenamiento, 15 % validación, 15 % prueba). Mezclar dejaría
   puntos de prueba entre los de entrenamiento y el error mediría interpolación, no pronóstico.
2. **Normalización con las estadísticas del entrenamiento**: `(y − μ_train) / σ_train`. Calcular
   la media con todos los datos es filtrar el futuro hacia el pasado.
3. **Ventanas**: el modelo ve una secuencia, no un instante. Eso es lo que le permite aprender
   la dinámica en vez de memorizar una curva.

**Las cuatro arquitecturas, con los mismos 64 unidades.** La densa (`DNN`) aplana la ventana:
no sabe que hay orden. `RNN`, `LSTM` y `GRU` la recorren paso a paso y llevan un estado, así
que pueden explotar la secuencia; la LSTM y la GRU agregan compuertas para no olvidar ni
saturarse.

**Qué mirar.** El error sobre el tramo de prueba (nunca visto) y la forma del pronóstico en
un horizonte completo. Un modelo que se queda en el promedio tiene MAE parecido al desvío de
la serie; uno que aprendió el ciclo se le acerca mucho más.
"""


@st.cache_resource(show_spinner="Entrenando los modelos elegidos…")
def _entrenar_todo(
    preset: str,
    ventana: int,
    horizonte: int,
    epocas: int,
    ruido: float,
    semilla: int,
    modelos: tuple[str, ...],
) -> dict:
    """Entrena cada arquitectura una sola vez por combinación de controles."""
    configuracion = backend.PRESETS[preset]
    serie = backend.serie_sintetica(configuracion["n"], ruido, semilla)
    particion = backend.dividir(serie)
    paso = configuracion["paso"]

    X_train, Y_train = backend.crear_ventanas(particion.entrenamiento, ventana, horizonte, paso)
    X_val, Y_val = backend.crear_ventanas(particion.validacion, ventana, horizonte, paso)
    X_test, Y_test = backend.crear_ventanas(particion.prueba, ventana, horizonte, paso)

    resultados = {}
    for nombre in modelos:
        modelo = backend.construir_modelo(nombre, ventana, horizonte)
        backend.entrenar(
            modelo,
            backend.preparar_entrada(nombre, X_train),
            Y_train,
            backend.preparar_entrada(nombre, X_val),
            Y_val,
            epocas=epocas,
            semilla=semilla,
        )
        prediccion = backend.predecir(modelo, backend.preparar_entrada(nombre, X_test))
        resultados[nombre] = {
            "modelo": modelo,
            "prediccion": prediccion,
            "metricas": backend.metricas(Y_test, prediccion),
            "parametros": int(modelo.count_params()),
        }
    return {
        "particion": particion,
        "Y_test": Y_test,
        "resultados": resultados,
        "forma_prueba": X_test.shape,
    }


def _controles() -> dict:
    primera = st.columns(4)
    with primera[0]:
        preset = st.selectbox("Recorte", tuple(backend.PRESETS), index=0, key="series_recorte")
        configuracion = backend.PRESETS[preset]
    with primera[1]:
        ventana = st.number_input(
            "Ventana w (muestras)",
            min_value=20,
            max_value=int(configuracion["n"] // 4),
            value=int(configuracion["ventana"]),
            step=10,
            key="series_ventana",
        )
    with primera[2]:
        horizonte = st.number_input(
            "Horizonte p (muestras)",
            min_value=4,
            max_value=300,
            value=int(configuracion["horizonte"]),
            step=4,
            key="series_horizonte",
        )
    with primera[3]:
        epocas = st.slider("Épocas", 2, 40, int(configuracion["epocas"]), step=2, key="series_epocas")

    segunda = st.columns([3, 1, 1])
    with segunda[0]:
        modelos = st.multiselect(
            "Arquitecturas a comparar",
            backend.NOMBRES,
            default=["DNN"],
            key="series_modelos",
            help="La densa tarda ~4 s; RNN/LSTM/GRU, ~5 s cada una.",
        )
    with segunda[1]:
        ruido = st.slider("Ruido", 0.0, 0.2, backend.RUIDO, step=0.005, format="%.3f", key="series_ruido")
    with segunda[2]:
        semilla = st.number_input("Semilla", min_value=0, value=backend.SEMILLA, step=1, key="series_semilla")

    return {
        "preset": preset,
        "ventana": int(ventana),
        "horizonte": int(horizonte),
        "epocas": int(epocas),
        "ruido": float(ruido),
        "semilla": int(semilla),
        "modelos": tuple(modelos),
    }


def _grafico_serie(particion, ventana: int) -> None:
    figura, eje = plt.subplots(figsize=(9, 2.8))
    desnormalizar = particion.desnormalizar
    eje.plot(desnormalizar(particion.entrenamiento), color="#1d4ed8", linewidth=0.8, label="entrenamiento")
    eje.plot(
        np.arange(len(particion.entrenamiento), len(particion.entrenamiento) + len(particion.validacion)),
        desnormalizar(particion.validacion),
        color="#f59e0b",
        linewidth=0.8,
        label="validación",
    )
    eje.plot(
        np.arange(
            len(particion.entrenamiento) + len(particion.validacion),
            len(particion.entrenamiento) + len(particion.validacion) + len(particion.prueba),
        ),
        desnormalizar(particion.prueba),
        color="#b91c1c",
        linewidth=0.8,
        label="prueba",
    )
    eje.set(xlabel="muestra", ylabel="valor", title="Serie completa y corte cronológico")
    eje.legend(fontsize=8)
    st.pyplot(figura)
    plt.close(figura)


def _grafico_horizonte(particion, resultados: dict, horizonte: int) -> None:
    """El primer horizonte del tramo de prueba: real contra cada pronóstico."""
    figura, eje = plt.subplots(figsize=(9, 3.4))
    real = particion.desnormalizar(resultados["Y_test"][0])
    eje.plot(real, color="#111827", linewidth=2.2, label="real")
    for nombre, datos in resultados["resultados"].items():
        eje.plot(
            particion.desnormalizar(datos["prediccion"][0]),
            linewidth=1.6,
            label=nombre,
        )
    eje.set(
        xlabel="muestra dentro del horizonte",
        ylabel="valor",
        title=f"Primer horizonte de prueba (p = {horizonte})",
    )
    eje.legend(fontsize=8)
    st.pyplot(figura)
    plt.close(figura)


def render_series_tab() -> None:
    """Dibuja la pestaña completa."""
    st.subheader("Series de tiempo: ventanas, corte cronológico y cuatro arquitecturas")
    st.markdown(EXPLICACION)
    st.divider()

    opciones = _controles()
    if not opciones["modelos"]:
        st.info("Elegí al menos una arquitectura para entrenar.")
        return

    try:
        todo = _entrenar_todo(
            opciones["preset"],
            opciones["ventana"],
            opciones["horizonte"],
            opciones["epocas"],
            opciones["ruido"],
            opciones["semilla"],
            opciones["modelos"],
        )
    except ValueError as error:
        st.error(str(error))
        return

    particion = todo["particion"]
    resultados = todo["resultados"]

    filas = [
        {
            "Modelo": nombre,
            "MAE prueba": datos["metricas"]["mae"],
            "MSE prueba": datos["metricas"]["mse"],
            "Peor error": datos["metricas"]["max"],
            "Parámetros": datos["parametros"],
        }
        for nombre, datos in resultados.items()
    ]
    mejor = min(filas, key=lambda fila: fila["MAE prueba"])

    columnas = st.columns(4)
    columnas[0].metric("Ventanas de prueba", f"{todo['forma_prueba'][0]}")
    columnas[1].metric("Mejor modelo", mejor["Modelo"], delta=f"MAE {mejor['MAE prueba']:.3f}", delta_color="off")
    columnas[2].metric("Ventana w", f"{opciones['ventana']} muestras")
    columnas[3].metric("Desvío de la serie", f"{particion.desvio:.3f}", delta="piso del error", delta_color="off")

    _grafico_serie(particion, opciones["ventana"])
    st.caption(
        "Azul: lo que el modelo ve. Amarillo: validación, para cortar el entrenamiento. "
        "Rojo: prueba, el tramo que nunca vio."
    )

    izquierda, derecha = st.columns([3, 2], gap="large")
    with izquierda:
        _grafico_horizonte(particion, todo, opciones["horizonte"])
    with derecha:
        figura, eje = plt.subplots(figsize=(5, 3.2))
        eje.bar(
            [fila["Modelo"] for fila in filas],
            [fila["MAE prueba"] for fila in filas],
            color="#15803d",
        )
        eje.axhline(particion.desvio, color="#b91c1c", linestyle=":", linewidth=1.2, label="desvío de la serie")
        eje.set(ylabel="MAE (normalizado)", title="Error en prueba")
        eje.legend(fontsize=8)
        st.pyplot(figura)
        plt.close(figura)

    st.dataframe(
        pd.DataFrame(filas).style.format(
            {"MAE prueba": "{:.3f}", "MSE prueba": "{:.3f}", "Peor error": "{:.3f}", "Parámetros": "{:,}"}
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Todo en unidades normalizadas: 1.0 equivale al desvío de la serie. Un modelo que "
        "solo aprende el promedio queda cerca de ese valor; aprender el ciclo lo baja mucho."
    )
