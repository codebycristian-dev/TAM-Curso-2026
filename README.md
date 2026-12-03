# TAM — Curso 2026

Materiales de **Teoría de Aprendizaje de Máquina (2026-2)** de
**Cristian David Dorado Gomez**, **Juan Diego Restrepo**: los talleres del curso y los parciales resueltos.

La práctica central es la clasificación de dígitos escritos a mano con MNIST: un
cuaderno que entrena una red densa y una app de Streamlit que la usa para predecir
lo que uno escribe.

## Estructura

```
TAM-Curso-2026/
├── Talleres/
│   ├── Practica-MNIST/             práctica de dígitos: cuaderno + app + tests
│   └── Taller-ALternativo-Repaso/  taller de repaso: solución, figuras e informe
├── Parciales/
│   └── Parcial-1/                  parcial resuelto
└── README.md
```

---

## Talleres

### `Talleres/Practica-MNIST/`

| Archivo | Qué es |
| --- | --- |
| `CodeTAM.ipynb` | Cuaderno: prepara MNIST, entrena la red densa, la evalúa y permite probar una imagen propia (en Colab y en VS Code) |
| `app.py` | App de Streamlit: subir una foto del dígito y ver la predicción. Además muestra las dos redes del cuaderno de clase, cada una con su anatomía, y las compara |
| `entrenar_modelo.py` | Entrena la red del cuaderno y guarda el artefacto `modelo/mnist_digits.keras` que consume la app |
| `entrenar_comparacion.py` | Entrena la densa 64-64 y la convolucional del cuaderno de clase y guarda sus artefactos en `modelo/comparacion/` |
| `tam_mnist/` | Núcleo reutilizable: preprocesamiento de imágenes (`preproceso.py`), modelo del cuaderno (`modelo.py`) y las dos redes comparadas (`comparacion.py`) |
| `series/` | Pestaña de series: `backend.py` (serie sintética, corte cronológico, ventanas y las cuatro arquitecturas) y `tab.py` (explicación, entrenamiento y gráficos) |
| `regresion/` | Pestaña de regresión: `backend.py` (datos, estimadores y métricas) y `tab.py` (explicación e interfaz) |
| `agent/` | Pestaña del agente: `backend.py` (recuperación con Chroma y Ollama, guardrail de dominio), `tab.py` (interfaz) y `prompt.md` (arnés del dominio) |
| `agent/docs/` | Biblioteca base del agente: el libro de circuitos de Kuphaldt, con fuente, licencia y `sha256` en `FUENTES.md` |
| `tests/` | 47 tests de preprocesamiento, modelo, comparación, app y agente, sin navegador ni red |
| `muestras-reales/` | Siete fotos de dígitos hechos a mano, con lapicera y con lápiz, para probar la app con fotos reales |
| `experimentos/` | Cuadernos de clase: red densa, convolucional simple y convolucional con pooling |
| `requirements.txt` | Dependencias del cuaderno y de la app |
| `requirements-dev.txt` | Dependencias para correr los tests |

**La app.** La primera sección de la pestaña `Red densa` es la entrada de la red densa 64-16
del cuaderno `CodeTAM.ipynb`: una o varias fotos o recortes PNG/JPG del dígito hecho a mano,
que la app pasa a escala de grises, recorta y centra en 28 × 28 píxeles.

**Las cinco pestañas.** La app reúne la práctica y el material de clase en una sola página.
La foto se sube una vez, arriba de las pestañas, y todas las vistas leen esa misma imagen:

| Pestaña | Qué muestra |
| --- | --- |
| `Red densa` | La red densa 64-16 de `CodeTAM.ipynb` prediciendo cada imagen subida, y la densa 64-64 del cuaderno de clase (55.050 parámetros) con su predicción y su tabla de capas |
| `Red convolucional` | La de la celda 7 del cuaderno (50.186 parámetros): predicción, tabla de capas, los 32 filtros 3 × 3 de `Convolucion_1`, los 64 mapas de activación de `Convolucion_2` y la comparación con la densa sobre la misma entrada |
| `Agente` | Chat sobre la biblioteca base de circuitos y dispositivos más los PDFs que subas en la sesión: índice Chroma en memoria con embeddings de Ollama, respuestas con archivo y página, y rechazo fijo para cualquier otro tema |
| `Regresión` | Ajuste de una recta sobre datos con ruido: fórmula cerrada, ridge con `λ` y red densa, con métricas contra el piso `σ²` y extrapolación. Arriba explica qué minimiza y cómo se resuelve |
| `Series de tiempo` | La receta del cuaderno `scratchpad_General(2).ipynb`: serie con tendencia y dos ciclos, corte **cronológico** 70/15/15, normalización con el entrenamiento y **ventanas deslizantes** `w → p`. Compara DNN, RNN, LSTM y GRU con los mismos 64 unidades |

Las dos redes de clase se entrenan con un script aparte y sus artefactos quedan en
`modelo/comparacion/`, sin tocar el artefacto de la red densa 64-16:

```bash
python entrenar_comparacion.py                 # las dos redes, 5 épocas
python entrenar_comparacion.py --redes densa   # sólo una de las dos
```

**El agente.** La pestaña `Agente` responde con la biblioteca base de circuitos y dispositivos
más los PDFs que subas en la sesión. La base viaja con el repositorio y se indexa sola al abrir
la pestaña por primera vez (con un spinner); el botón `Reindexar biblioteca base` fuerza el
indexado de nuevo si hace falta.

Para ampliar el corpus, subí tus propios PDFs con el uploader `PDFs de circuitos y
dispositivos` y apretá `Indexar PDFs subidos`: entran a la misma colección de la sesión, y el
backend deduplica por `sha256`, así que resubir un archivo ya indexado es un no-op. El botón
`Quitar documentos` vacía la colección de la sesión y deja solo la biblioteca base, sin borrar
nada de `agent/docs/`. Todo vive en memoria: si abrís una sesión nueva, la base se reindexa y
los PDFs subidos hay que subirlos otra vez. Ningún documento sale de la máquina.

| Libro | Autor | Licencia | Páginas |
| --- | --- | --- | --- |
| *Lessons In Electric Circuits, Vol. I — DC* | Tony R. Kuphaldt | CC BY | 557 |

El alcance está acotado a ese texto a propósito: cubre electricidad y circuitos (Ohm,
Kirchhoff, mallas y nodos, Thevenin y Norton, capacidad e inductancia) y deja fuera los
semiconductores. Para preguntar por diodos o transistores podés subir el PDF correspondiente
en la pestaña, o sumarlo como biblioteca base en `agent/docs/` si querés que esté en todas las
sesiones. Los datos de la edición, la URL de descarga y el `sha256` están en
`agent/docs/FUENTES.md`.

Con embeddings `nomic-embed-text`, cada respuesta se arma sobre un índice Chroma en memoria y
cita archivo y página; sin documentos indexados no contesta con conocimiento general, y
cualquier pregunta fuera de circuitos y dispositivos recibe un rechazo fijo. La primera
indexación tarda unos minutos (557 páginas); después queda en la sesión.

Todo corre en la máquina; lo único que hay que tener andando es Ollama:

```bash
ollama serve                      # servicio local
ollama pull nomic-embed-text      # embeddings del índice
ollama pull llama3.2:3b           # modelo de chat por defecto (la pestaña ofrece otros)
ollama pull qwen2.5:1.5b          # alternativa liviana, por si el equipo va justo de memoria
```

Si Ollama no está corriendo, la pestaña lo dice y el resto de la página sigue funcionando;
el indexado automático se reintenta con `Reindexar biblioteca base` una vez que el servicio
esté arriba. Los documentos quedan en memoria: al cerrar la sesión hay que volver a indexarlos.

`muestras-reales/` guarda siete fotos de dígitos hechos a mano y tomadas con el celular:
`1`, `2`, `3`, `5`, `6`, `8` y `9`, con el dígito fotografiado como nombre de archivo. La del
`6` está escrita con lápiz claro sobre papel en sombra y es la que rompía el preproceso: sirve
como caso de regresión y como muestra de lo que el pipeline tolera. Las fotos se usan para
probar la pestaña `Red densa`; los tests generan sus propias fotos sintéticas, salvo el caso
del `6`, que se prueba con la foto real.

`experimentos/` reúne los cuadernos de clase, en el orden en que se probaron:
`scratchpad.ipynb` (red densa de 64-64), `scratchpad_2.ipynb` (la densa y una
convolucional de dos capas), `scratchpad_3.ipynb` (la convolucional con
`MaxPooling`, nombres en las capas y la visualización de los filtros y de las
activaciones) y `scratchpad_4.ipynb` (agrega los experimentos de regresión y de la
señal coseno que van a alimentar las últimas pestañas). `Agentes_local_TAM_(1).ipynb`
recorre el RAG clásico y el agente con herramientas sobre el RETIE: es la referencia
conceptual de la pestaña `Agente`. Se ejecutan con el mismo entorno que `CodeTAM.ipynb`.

El modelo se entrena una sola vez y queda en disco; la app sólo lo carga. Lo mismo vale
para las dos redes de comparación:

```bash
cd Talleres/Practica-MNIST
source ../../.venv/bin/activate          # o el entorno con TensorFlow 2.21
python entrenar_modelo.py               # ~12 s: genera modelo/mnist_digits.keras
python entrenar_comparacion.py          # ~1,5 min: genera modelo/comparacion/
streamlit run app.py                    # abre la app en el navegador
```

Si `streamlit` responde «orden no encontrada», el entorno no está activado en esa shell: el
mismo comando con el intérprete del entorno es `../../.venv/bin/python -m streamlit run app.py`.

`entrenar_modelo.py` acepta `--epochs`, `--batch-size`, `--validation-split`,
`--seed` y `--directory` (ver `python entrenar_modelo.py --help`). El artefacto
queda en `modelo/`, ignorado por Git porque se regenera con el script.

**Tests:** 88 pruebas, sin navegador y sin Ollama (la pestaña del agente se prueba
con su guardrail y las demás con su matemática):

```bash
cd Talleres/Practica-MNIST
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

La pestaña `Agente` necesita además **Ollama** corriendo, que no se instala con
`pip`; las instrucciones están en su sección más arriba.

**El cuaderno.** Abrir `CodeTAM.ipynb` y ejecutar las celdas en orden. El
directorio de trabajo debe ser `Talleres/Practica-MNIST/`, porque el cuaderno
resuelve rutas relativas a esa carpeta. La primera ejecución descarga MNIST y
necesita conexión a Internet; después queda en caché.

**Dos diferencias deliberadas de la app con el cuaderno:**

1. Al preparar una imagen externa, la app centra el trazo por su **centro de
   masa**, que es como MNIST normaliza sus propios dígitos, en lugar de por el
   punto medio de la caja del trazo. Con el centrado del cuaderno una foto del
   mismo dígito se predice bien 71 de cada 100 veces; con el centrado por masa, 95.
2. El umbral que separa tinta de papel es **local y adaptativo** en vez de un valor
   fijo sobre la imagen completa. Con un umbral fijo, el ruido del sensor y la
   sombra del papel se detectan como tinta y el dígito se achica hasta desaparecer.

El modelo es exactamente el mismo en los dos casos: 784 entradas, capas densas de
64 y 16 neuronas, salida `softmax` de 10 clases, Adam y 5 épocas con lotes de 128.

### `Talleres/Taller-ALternativo-Repaso/`

| Ruta | Qué es |
| --- | --- |
| `Taller_Alternativo_TAM_2026_2.pdf` | Enunciado del taller |
| `solucion/solucion_taller.ipynb` | Cuaderno de la solución, ya ejecutado con sus salidas |
| `solucion/Taller_Alternativo_TAM_2026_2_solucion.pdf` | Solución en PDF |
| `figuras/` | Figuras producidas por el cuaderno |
| `informe/informe.tex` | Informe en LaTeX |
| `resultados.json` | Resumen numérico exportado por el cuaderno |
| `scripts/generar_notebook.py` | Regenera `solucion/solucion_taller.ipynb` |
| `scripts/ejecutar_notebook.py` | Ejecuta el cuaderno de punta a punta y guarda las salidas |
| `requirements.txt` | Dependencias de Python del taller |

```bash
cd Talleres/Taller-ALternativo-Repaso
python -m pip install -r requirements.txt
python scripts/generar_notebook.py    # escribe solucion/solucion_taller.ipynb
python scripts/ejecutar_notebook.py   # lo ejecuta y actualiza sus salidas
```

`informe.tex` necesita una instalación de LaTeX (`pdflatex`) para compilarse. Ambos
scripts se ejecutan desde esa carpeta: las figuras y `resultados.json` se escriben ahí.

---

## Parciales

### `Parciales/Parcial-1/`

| Archivo | Qué es |
| --- | --- |
| `Solución_Parcial-1_TAM_2026.pdf` | Parcial 1 resuelto, en PDF |
| `Parcial_1_TAM_2026_2_Pearson_RKHS.pdf` | Material del parcial 1 sobre el coeficiente de Pearson y RKHS, en PDF |
| `solucion_parcial_1.ipynb` | Cuaderno ejecutado de punta a punta: punto 1.5 (MCO, ridge, MV y MAP con N = 300, P = 5, Q = 20) y punto 2.4 (estimador empírico de MMD² con kernel gaussiano, aplicado solo a MNIST: primeros 500 datos contra segundos 500), con gráficas de las comparaciones |

El cuaderno usa TensorFlow solo para cargar MNIST, NumPy para las cuentas y
matplotlib para las seis figuras; no usa scikit-learn. Hay que ejecutarlo con el
entorno que tenga TensorFlow (`.venv/`, Python 3.13) y con
`Parciales/Parcial-1/` como directorio de trabajo:

```bash
cd Parciales/Parcial-1
jupyter lab solucion_parcial_1.ipynb      # o abrirlo en VS Code y elegir el kernel
```

La primera ejecución descarga MNIST en la caché de Keras (`~/.keras/datasets/`);
después corre sin red. Un aviso de CUDA en la primera celda es normal: TensorFlow
trabaja en CPU.

---

## Entorno de Python

TensorFlow 2.21 —el que fija `requirements.txt`— publica ruedas para Python
3.10–3.13. Un Python 3.14 del sistema no sirve, y en Ubuntu 26.04 sólo está esa
versión. La ruta sin `sudo` es `uv`, que descarga un CPython 3.13 propio y lo usa
sólo para este proyecto:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
cd ~/TAM-Curso-2026
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r Talleres/Practica-MNIST/requirements.txt
```

Ese `.venv/` es el entorno de toda la página: MNIST, agente, regresión y series.
El taller de repaso necesita además `scikit-learn`, que no está en ese archivo
porque la página no lo usa.
