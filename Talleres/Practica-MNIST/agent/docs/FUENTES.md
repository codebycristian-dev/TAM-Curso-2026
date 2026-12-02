# Biblioteca base del agente — circuitos y dispositivos

El agente tiene **una sola fuente base**: este libro. Todo lo que responda sobre circuitos y
dispositivos tiene que salir de sus páginas o de los PDFs que el usuario suba a la pestaña. El
alcance quedó acotado a propósito a un único texto para que la respuesta sea rastreable: cada
afirmación se puede ir a buscar en un libro concreto.

Descargado el **2 de diciembre de 2026** desde la URL indicada. El `sha256` permite comprobar
que el archivo no cambió.

## Fuente única

| Campo | Valor |
| --- | --- |
| Título | *Lessons In Electric Circuits, Volume I — DC* |
| Autor | Tony R. Kuphaldt |
| Edición | Fifth Edition, last update November 06, 2021 |
| Extensión | 557 páginas |
| Licencia | Creative Commons (CC BY), según el Apéndice 3 del propio libro: permite copiar, distribuir y modificar con atribución |
| Fuente | https://www.ibiblio.org/kuphaldt/electricCircuits/DC/DC.pdf |
| Archivo | `kuphaldt-dc-vol1.pdf` |
| Tamaño | 4,3 MB |
| `sha256` | `b49dc6038ef2e2988c30e8920451b076602f54c959c5f56949d7fad6f08bf3f0` |

### Qué cubre

Conceptos básicos de electricidad y circuitos: carga y corriente, tensión y resistencia, ley de
Ohm, potencia y energía, series y paralelo, leyes de Kirchhoff, análisis de mallas y de nodos,
divisores de tensión y corriente, teoremas de Thevenin y Norton, máxima transferencia de
potencia, capacidad e inductancia, y los instrumentos de medición con sus efectos de carga.

### Qué queda fuera

Dispositivos semiconductores (diodos, transistores, FET), electrónica de potencia y
amplificadores. Sobre esos temas el agente solo puede responder si el usuario sube un PDF que
los cubra, y si no hay evidencia en los documentos cargados responde con el rechazo fijo.

## Cómo se usa

En la pestaña `Agente`, el botón **Indexar biblioteca base** carga este libro en Chroma con los
embeddings de Ollama (`nomic-embed-text`). A partir de ahí el agente responde con citas del
tipo `[kuphaldt-dc-vol1.pdf, pág. N]`. Los PDFs que suba el usuario se suman a la misma
colección.

Si el agente no encuentra evidencia suficiente en este libro ni en los documentos cargados,
responde con el rechazo fijo en vez de inventar. Para preguntas fuera de circuitos y
dispositivos también hay rechazo fijo.

## Aviso sobre la licencia

El libro es **CC BY**: se puede redistribuir y modificar citando al autor. Los derechos son de
Tony R. Kuphaldt; este archivo se incluye como bibliografía y no se modificó. El texto completo
de la licencia está en el Apéndice 3 del propio PDF.
