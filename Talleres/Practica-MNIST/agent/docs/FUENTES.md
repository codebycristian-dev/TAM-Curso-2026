# Biblioteca base del agente — circuitos y dispositivos

Los tres PDFs de esta carpeta son la **base documental cerrada** del agente: todo lo que
responda tiene que salir de acá o de los PDFs que cargue el usuario. Son libros de acceso
abierto, con licencia que permite copiarlos y distribuirlos, y están versionados junto a la
pestaña para que el agente funcione sin depender de descargas.

Descargados el **2 de diciembre de 2026** desde las URLs indicadas. El `sha256` permite
comprobar que el archivo no cambió.

## 1. Circuitos — conceptos básicos

| Campo | Valor |
| --- | --- |
| Título | *Lessons In Electric Circuits, Volume I — DC* |
| Autor | Tony R. Kuphaldt |
| Edición | Fifth Edition, last update November 06, 2021 |
| Extensión | 557 páginas |
| Licencia | Creative Commons (CC BY), según el Apéndice 3 del propio libro: permite copiar, distribuir y modificar con atribución |
| Fuente | https://www.ibiblio.org/kuphaldt/electricCircuits/DC/DC.pdf |
| Archivo | `kuphaldt-dc-vol1.pdf` |
| `sha256` | `b49dc6038ef2e2988c30e8920451b076602f54c959c5f56949d7fad6f08bf3f0` |

Cubre lo mínimo de circuitos: conceptos de electricidad y carga, tensión y corriente, ley de
Ohm, potencia, series y paralelo, leyes de Kirchhoff, análisis de mallas y nodos, teoremas de
Thevenin y Norton, capacidad e inductancia.

## 2. Dispositivos — semiconductores

| Campo | Valor |
| --- | --- |
| Título | *Semiconductor Devices: Theory and Application, 2E* |
| Autor | James M. Fiore |
| Edición | Version 2.0.10, 04 August 2026 |
| Extensión | 485 páginas |
| Licencia | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0) |
| Fuente | https://www2.mvcc.edu/users/faculty/jfiore/books/SemiconductorDevices.pdf |
| Archivo | `fiore-dispositivos-semiconductores.pdf` |
| `sha256` | `92b35dd15db40f508f4ba7507d82c78b5e976742c49d693186bd5270efa43c38` |

Cubre dispositivos discretos: unión PN, diodos y sus aplicaciones (rectificado, recorte,
fijado), transistores bipolares, JFET, MOSFET e IGBT, polarización y amplificadores.

## 3. Dispositivos — complemento de semiconductores

| Campo | Valor |
| --- | --- |
| Título | *Lessons In Electric Circuits, Volume III — Semiconductors* |
| Autor | Tony R. Kuphaldt |
| Edición | Fifth Edition, last update November 06, 2021 |
| Extensión | 535 páginas |
| Licencia | Creative Commons (CC BY), según el Apéndice 3 del propio libro |
| Fuente | https://www.ibiblio.org/kuphaldt/electricCircuits/Semi/SEMI.pdf |
| Archivo | `kuphaldt-semiconductores-vol3.pdf` |
| `sha256` | `6734b64b5eb916da5641218dbd2fac32f233b9714a11e3c1485f779782b537f1` |

Complementa al anterior con la explicación desde cero: materiales semiconductores, diodos,
transistores de unión y de efecto de campo, amplificadores operacionales, osciladores y fuentes
de alimentación.

## Cómo se usan

En la pestaña `Agente`, el botón **Indexar biblioteca base** carga estos tres libros en Chroma
con los embeddings de Ollama (`nomic-embed-text`). A partir de ahí el agente responde con
citas del tipo `[archivo.pdf, pág. N]`. Los PDFs que suba el usuario se suman a la misma
colección.

Si el agente no encuentra evidencia suficiente en estos libros ni en los documentos cargados,
responde con el rechazo fijo en vez de inventar. Para preguntas fuera de circuitos y
dispositivos también hay rechazo fijo.

## Aviso sobre las licencias

Los dos volúmenes de Kuphaldt son CC BY: se pueden redistribuir citando al autor. El libro de
Fiore es **CC BY-NC-SA**: se puede redistribuir para uso no comercial, con atribución y
compartiendo igual. Este repositorio es material de curso sin fines comerciales; si se
reutiliza con otro fin, hay que revisar esa condición. Los derechos son de sus autores: estos
archivos se incluyen como bibliografía, no se modificaron.
