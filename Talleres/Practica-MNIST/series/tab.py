"""Pestaña de series de tiempo: la señal, los tramos y por qué la base importa.

El cuaderno de clase (`experimentos/scratchpad_4.ipynb`, "EJEMPLO COSENO") ajusta
`y = cos(2πft)` con una red densa sobre el tiempo y parte los datos al azar. Ese split mide
interpolación, no pronóstico: los puntos de prueba quedan entre los de entrenamiento, así que
el gráfico se ve bien aunque el modelo no sepa nada del futuro.

Acá el corte es por tiempo y la comparación es determinista: armónicos (la base correcta),
un polinomio en `t` (muchos parámetros, ninguna noción de período) y el baseline de repetir
el último valor. La red del cuaderno queda mencionada en el texto: sus números dependen del
azar del entrenamiento y con `t` crudo se queda cerca del promedio, que no es una buena
forma de enseñar qué está en juego.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from . import backend

EXPLICACION = r"""
### Una señal, dos tramos y una pregunta

Una senoide queda descrita por **tres números**: amplitud, frecuencia y fase.

$y(t) = A\,\sin(2\pi f t + \varphi)$  ·  período $T = 1/f$

La pregunta de una serie de tiempo no es "¿qué valor tiene en un punto que ya vi?", sino
**"¿qué valor tiene después del último dato?"**. Por eso los datos se cortan por tiempo:

* **entrenamiento**: el principio de la señal, lo único que el modelo puede ver;
* **prueba**: el tramo siguiente, para medir interpolación honesta;
* **futuro**: lo que viene después del último dato entrenado, la extrapolación de verdad.

**Las tres formas de aprenderla.**

* **Armónicos.** Si se le da la base correcta, `y ≈ a·sin(2πft) + b·cos(2πft) + c`, el
  problema es lineal y se resuelve con tres números por mínimos cuadrados. Extrapola porque
  la base ya oscila: sabe que la señal vuelve.
* **Polinomio en `t`.** Ajusta una curva con muchos parámetros y ninguna noción de período.
  Puede acercarse dentro del rango, pero afuera crece sin control: no hay nada en un
  polinomio que le diga que la señal se repite.
* **Baseline.** Repetir el último valor. No aprende nada y marca el piso: un modelo que no le
  gana no aporta.

La lección es la del Parcial 1: **la elección del espacio de características pesa más que el
optimizador**. Darle `sin` y `cos` convierte un problema difícil en una regresión lineal.
"""


def _controles() -> dict:
    primera = st.columns(5)
    with primera[0]:
        tipo = st.selectbox("Señal", ("coseno", "seno"))
    with primera[1]:
        frecuencia = st.slider("Frecuencia f (Hz)", 0.25, 5.0, 2.0, step=0.25)
    with primera[2]:
        fs = st.slider("Muestreo fs (Hz)", 100, 1000, 1000, step=100)
    with primera[3]:
        ruido = st.slider("Ruido σ", 0.0, 0.5, 0.05, step=0.01)
    with primera[4]:
        grado = st.slider("Grado del polinomio", 1, 11, 5, step=1)
    return {
        "tipo": tipo,
        "frecuencia": frecuencia,
        "fs": fs,
        "ruido": ruido,
        "grado": grado,
    }


def render_series_tab() -> None:
    """Dibuja la pestaña completa."""
    st.subheader("Series de tiempo: pronosticar es extrapolar")
    st.markdown(EXPLICACION)
    st.divider()

    opciones = _controles()
    t, y = backend.señal(
        tipo=opciones["tipo"],
        frecuencia=opciones["frecuencia"],
        fs=opciones["fs"],
        duracion=4.0,
        ruido=opciones["ruido"],
    )
    tramos = backend.particion_temporal(len(t))
    x_train, y_train = t[tramos.entrenamiento], y[tramos.entrenamiento]

    armonicos = backend.ajustar_armonicos(x_train, y_train, opciones["frecuencia"])
    polinomio = backend.ajustar_polinomio(x_train, y_train, opciones["grado"])

    predicciones = {
        "Armónicos": backend.predecir_armonicos(armonicos, t, opciones["frecuencia"]),
        "Polinomio": backend.predecir_polinomio(polinomio, t),
        "Baseline": np.concatenate(
            [
                np.full(len(tramos.entrenamiento) + len(tramos.prueba), y_train[-1]),
                backend.predecir_baseline(y_train, len(tramos.futuro)),
            ]
        ),
    }

    filas = []
    for nombre, prediccion in predicciones.items():
        prueba = backend.metricas(y[tramos.prueba], prediccion[tramos.prueba])
        futuro = backend.metricas(y[tramos.futuro], prediccion[tramos.futuro])
        filas.append(
            {
                "Modelo": nombre,
                "MAE prueba": prueba["mae"],
                "MAE futuro": futuro["mae"],
                "Peor error futuro": futuro["max"],
            }
        )

    periodo = 1.0 / opciones["frecuencia"]
    columnas = st.columns(4)
    columnas[0].metric("Períodos en entrenamiento", f"{opciones['frecuencia'] * 4.0 * 0.7:.1f}")
    columnas[1].metric("MAE futuro armónicos", f"{filas[0]['MAE futuro']:.3f}")
    columnas[2].metric("MAE futuro polinomio", f"{filas[1]['MAE futuro']:.1f}")
    columnas[3].metric("Amplitud estimada", f"{armonicos.amplitud:.3f}", delta=f"real 1.000", delta_color="off")

    izquierda, derecha = st.columns([3, 2], gap="large")
    with izquierda:
        figura, eje = plt.subplots(figsize=(7.5, 3.6))
        eje.plot(t, y, color="#94a3b8", linewidth=0.8, label="señal")
        eje.plot(t[tramos.entrenamiento], predicciones["Armónicos"][tramos.entrenamiento], color="#15803d", linewidth=1.6, label="armónicos")
        eje.plot(t, predicciones["Polinomio"], color="#b91c1c", linewidth=1.2, linestyle="--", label=f"polinomio g{opciones['grado']}")
        eje.axvspan(0.0, t[tramos.entrenamiento][-1], color="#dbeafe", alpha=0.35)
        eje.axvspan(t[tramos.prueba][0], t[tramos.prueba][-1], color="#fef3c7", alpha=0.45)
        eje.axvspan(t[tramos.futuro][0], t[tramos.futuro][-1], color="#fee2e2", alpha=0.5)
        eje.axvline(t[tramos.entrenamiento][-1], color="#475569", linewidth=0.8, linestyle=":")
        eje.set(
            xlabel="tiempo (s)",
            ylabel="y",
            title=f"Entrenamiento | prueba | futuro · período {periodo:.2f} s",
        )
        eje.legend(fontsize=8, loc="lower left")
        st.pyplot(figura)
        plt.close(figura)
        st.caption(
            "Azul: lo que el modelo vio. Amarillo: tramo siguiente. Rojo: lo que viene después "
            "del último dato entrenado. Ahí se ve quién sabe que la señal se repite."
        )

    with derecha:
        figura, eje = plt.subplots(figsize=(5, 3.6))
        posiciones = np.arange(len(filas))
        ancho = 0.38
        eje.bar(
            posiciones - ancho / 2,
            [fila["MAE prueba"] for fila in filas],
            ancho,
            label="prueba (dentro)",
            color="#f59e0b",
        )
        eje.bar(
            posiciones + ancho / 2,
            [fila["MAE futuro"] for fila in filas],
            ancho,
            label="futuro (fuera)",
            color="#b91c1c",
        )
        eje.set_yscale("log")
        eje.set_xticks(posiciones, [fila["Modelo"] for fila in filas], fontsize=8)
        eje.set(ylabel="MAE (escala log)", title="El error en cada tramo")
        eje.legend(fontsize=8)
        st.pyplot(figura)
        plt.close(figura)

    st.dataframe(
        pd.DataFrame(filas).style.format(
            {"MAE prueba": "{:.3f}", "MAE futuro": "{:.3f}", "Peor error futuro": "{:.1f}"}
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"El ruido del tramo futuro es σ = {opciones['ruido']:.2f}: un modelo que aprendió la "
        "señal no puede bajar mucho de ahí. Los armónicos quedan ahí; el polinomio, no."
    )
    st.info(
        "El cuaderno ajusta esta misma señal con una red densa sobre `t`. Con el tiempo crudo, "
        "la red se queda cerca del promedio y su resultado depende del azar del entrenamiento; "
        "por eso acá la comparación es determinista y la red aparece como caso mencionado."
    )
