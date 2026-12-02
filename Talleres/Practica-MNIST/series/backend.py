"""Señales de tiempo y dos formas de aprenderlas.

El cuaderno de clase (`experimentos/scratchpad_4.ipynb`, sección "EJEMPLO COSENO") ajusta
`y = cos(2πft)` con una red densa sobre el tiempo y parte los datos **al azar**. Ese split
mide interpolación, no pronóstico: los puntos de prueba quedan entre los de entrenamiento.

Acá el corte es **por tiempo**, como en una serie real: se entrena con el principio, se
evalúa en el tramo siguiente y se pronostica fuera del rango entrenado. Con eso se ve el
contraste que importa:

* una **densa sobre `t`** aprende la forma de memoria dentro del rango y se aplana afuera;
* los **armónicos** (`sin`, `cos`) extrapolan, porque la base ya es periódica:
  `y ≈ a·sin(2πft) + b·cos(2πft) + c` se resuelve con tres números por mínimos cuadrados;
* el **baseline** de repetir el último valor no aprende nada y sirve para no vender como
  logro algo que el baseline ya hace.
"""

from dataclasses import dataclass

import numpy as np

SEMILLA = 42
FRACCION_PRUEBA = 0.2
FRACCION_EXTRAPOLACION = 0.1


@dataclass(frozen=True)
class Tramos:
    """Índices de los tres tramos temporales, en orden: entrenamiento, prueba, futuro."""

    entrenamiento: np.ndarray
    prueba: np.ndarray
    futuro: np.ndarray


def señal(
    tipo: str = "seno",
    frecuencia: float = 2.0,
    fs: float = 1000.0,
    duracion: float = 4.0,
    ruido: float = 0.0,
    fase: float = 0.0,
    semilla: int = SEMILLA,
) -> tuple[np.ndarray, np.ndarray]:
    """Genera `t` y `y = A·sen(2πft + φ)` (o coseno), con ruido opcional y semilla fija."""
    if frecuencia <= 0.0 or fs <= 0.0 or duracion <= 0.0:
        raise ValueError("La frecuencia, la frecuencia de muestreo y la duración tienen que ser positivas.")
    if tipo not in ("seno", "coseno"):
        raise ValueError("El tipo de señal tiene que ser 'seno' o 'coseno'.")

    muestras = max(2, int(round(duracion * fs)))
    t = np.linspace(0.0, duracion, muestras, endpoint=False)
    argumento = 2.0 * np.pi * frecuencia * t + fase
    y = np.sin(argumento) if tipo == "seno" else np.cos(argumento)
    if ruido > 0.0:
        y = y + np.random.default_rng(semilla).normal(0.0, ruido, t.size)
    return t, y


def particion_temporal(
    cantidad: int,
    fraccion_prueba: float = FRACCION_PRUEBA,
    fraccion_extrapolacion: float = FRACCION_EXTRAPOLACION,
) -> Tramos:
    """Corta los índices por tiempo: primero entrenamiento, después prueba, y el futuro al final.

    A diferencia de una regresión con puntos independientes, acá **no se mezcla**: mezclar
    deja puntos de prueba rodeados de puntos de entrenamiento y convierte el pronóstico en
    una interpolación disfrazada.
    """
    corte_prueba = min(cantidad - 2, max(1, int(round(cantidad * (1.0 - fraccion_prueba - fraccion_extrapolacion)))))
    corte_futuro = min(cantidad - 1, max(corte_prueba + 1, int(round(cantidad * (1.0 - fraccion_extrapolacion)))))
    return Tramos(
        entrenamiento=np.arange(0, corte_prueba),
        prueba=np.arange(corte_prueba, corte_futuro),
        futuro=np.arange(corte_futuro, cantidad),
    )


def features_armonicas(t: np.ndarray, frecuencia: float) -> np.ndarray:
    """Base periódica `[sin(2πft), cos(2πft), 1]`: tres números describen la señal."""
    t = np.asarray(t, dtype=np.float64).ravel()
    argumento = 2.0 * np.pi * frecuencia * t
    return np.column_stack([np.sin(argumento), np.cos(argumento), np.ones_like(t)])


@dataclass(frozen=True)
class Armonicos:
    """Coeficientes de la señal en la base seno/coseno."""

    seno: float
    coseno: float
    continua: float

    @property
    def amplitud(self) -> float:
        return float(np.hypot(self.seno, self.coseno))


def ajustar_armonicos(t: np.ndarray, y: np.ndarray, frecuencia: float) -> Armonicos:
    """Mínimos cuadrados sobre la base periódica: la cuenta cerrada, sin gradiente."""
    A = features_armonicas(t, frecuencia)
    seno, coseno, continua = np.linalg.lstsq(A, np.asarray(y, dtype=np.float64).ravel(), rcond=None)[0]
    return Armonicos(seno=float(seno), coseno=float(coseno), continua=float(continua))


def predecir_armonicos(coeficientes: Armonicos, t: np.ndarray, frecuencia: float) -> np.ndarray:
    return features_armonicas(t, frecuencia) @ np.array(
        [coeficientes.seno, coeficientes.coseno, coeficientes.continua]
    )


def ajustar_polinomio(t: np.ndarray, y: np.ndarray, grado: int = 5) -> np.ndarray:
    """Ajusta un polinomio en `t` por mínimos cuadrados y devuelve sus coeficientes.

    Es el contraste del cuaderno con más parámetros que los armónicos y ninguna noción de
    periodicidad: dentro del rango puede acercarse, afuera se dispara.
    """
    if int(grado) < 1:
        raise ValueError("El grado del polinomio tiene que ser al menos 1.")
    return np.polyfit(
        np.asarray(t, dtype=np.float64).ravel(),
        np.asarray(y, dtype=np.float64).ravel(),
        int(grado),
    )


def predecir_polinomio(coeficientes: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.polyval(coeficientes, np.asarray(t, dtype=np.float64).ravel())


def predecir_baseline(y_entrenamiento: np.ndarray, cantidad: int) -> np.ndarray:
    """Repite el último valor visto: el piso que cualquier modelo tiene que superar."""
    return np.full(int(cantidad), float(np.asarray(y_entrenamiento).ravel()[-1]))


def metricas(y: np.ndarray, prediccion: np.ndarray) -> dict[str, float]:
    """Error absoluto medio y cuadrático medio: las dos cuentas que importan acá."""
    real = np.asarray(y, dtype=np.float64).ravel()
    estimado = np.asarray(prediccion, dtype=np.float64).ravel()
    error = real - estimado
    return {
        "mae": float(np.mean(np.abs(error))),
        "mse": float(np.mean(error**2)),
        "max": float(np.max(np.abs(error))),
    }


def periodos_observados(frecuencia: float, duracion: float, fraccion: float = 1.0) -> float:
    """Cuántos ciclos completos entraron en el tramo de entrenamiento."""
    return float(frecuencia * duracion * fraccion)
