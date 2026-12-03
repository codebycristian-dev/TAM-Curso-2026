"""Tests de la pestaña del agente, sin Ollama ni red: guardrail y render.

El guardrail se prueba sobre la clasificación previa, que es pura: ninguna de estas pruebas
levanta un modelo. La respuesta con documentos queda cubierta por el contrato del backend
(recuperar → citar) y se verifica a mano con Ollama corriendo.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from agent import backend
from agent import tab as agent_tab

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 180
MODEL = "llama3.2:3b"


def test_classify_question_separates_greetings_domain_and_off_domain():
    """La clasificación previa decide sin gastar una corrida del modelo."""
    assert backend.classify_question("hola") == backend.SALUDO
    assert backend.classify_question("¿Qué podés hacer?") == backend.SALUDO
    assert backend.classify_question("   ") == backend.SALUDO
    assert backend.classify_question("¿Cómo se calcula la impedancia de un capacitor?") == (
        backend.EN_DOMINIO
    )
    assert backend.classify_question("Explícame el divisor de tensión") == backend.EN_DOMINIO

    assert backend.classify_question("¿Cuál es la capital de Francia?") == backend.FUERA_DE_DOMINIO
    assert backend.classify_question("Pasame una receta de milanesas") == backend.FUERA_DE_DOMINIO


def test_out_of_domain_questions_get_the_fixed_refusal():
    """Un tema de la lista de bloqueo se rechaza sin consultar los documentos."""
    assert backend.answer_question(None, MODEL, "Pasame una receta de milanesas") == backend.REFUSAL


def test_off_domain_question_without_evidence_is_refused():
    """Sin fragmentos relevantes rechaza aunque el filtro de palabras no haya atrapado el tema.

    Cubre el caso real: preguntar por fútbol con PDFs de circuitos indexados no puede terminar
    en una respuesta con conocimiento general.
    """

    class _SinEvidencia:
        def similarity_search_with_relevance_scores(self, question, k):
            return [("fragmento irrelevante", 0.01)]

    answer = backend.answer_question(_SinEvidencia(), MODEL, "¿Quién ganó el último mundial?")

    assert answer == backend.REFUSAL


def test_questions_need_documents_before_any_answer():
    """Sin PDFs indexados no contesta con conocimiento general: pide documentos."""
    assert backend.answer_question(None, MODEL, "Explicá la ley de Ohm") == backend.NO_DOCUMENTS


def test_greetings_do_not_need_documents():
    """Un saludo se responde con la presentación del asistente y qué hacer a continuación."""
    assert backend.answer_question(None, MODEL, "hola") == backend.GREETING


class _Fragmento:
    def __init__(self, source: str, page: int, text: str):
        self.metadata = {"source": source, "page_number": page}
        self.page_content = text


class _ConEvidencia:
    def similarity_search_with_relevance_scores(self, question, k):
        return [
            (_Fragmento("kuphaldt-dc-vol1.pdf", 48, "E = I R. La ley de Ohm..."), 0.72),
            (_Fragmento("kuphaldt-dc-vol1.pdf", 48, "Otra parte de la misma página."), 0.61),
            (_Fragmento("kuphaldt-dc-vol1.pdf", 49, "Potencia y energía."), 0.55),
        ]


def test_answer_cites_the_retrieved_pages(monkeypatch):
    """El camino recuperar → responder agrega las citas por código, no por el modelo."""

    class _Modelo:
        def invoke(self, prompt):
            assert "E = I R" in prompt, "el modelo tiene que recibir los fragmentos"
            return type("Respuesta", (), {"content": "La ley de Ohm es E = I R."})()

    monkeypatch.setattr(backend, "get_llm", lambda model_name: _Modelo())

    answer = backend.answer_question(_ConEvidencia(), MODEL, "¿Cómo se enuncia la ley de Ohm?")

    assert answer.startswith("La ley de Ohm es E = I R.")
    assert "**Fuentes consultadas**" in answer
    assert "kuphaldt-dc-vol1.pdf, pág. 48" in answer
    assert "kuphaldt-dc-vol1.pdf, pág. 49" in answer
    assert answer.count("pág. 48") == 1, "la misma página no se repite"


def test_answer_normalises_a_refusal_that_comes_from_the_model(monkeypatch):
    """Si el modelo rechaza, se devuelve el rechazo fijo y sin fuentes."""

    class _Modelo:
        def invoke(self, prompt):
            return type(
                "Respuesta", (), {"content": "No puedo responder a eso. Es otro tema."}
            )()

    monkeypatch.setattr(backend, "get_llm", lambda model_name: _Modelo())

    assert backend.answer_question(_ConEvidencia(), MODEL, "¿Y el precio del dólar?") == (
        backend.REFUSAL
    )


def test_prompt_keeps_the_domain_and_the_refusal_text():
    """El arnés de la pestaña fija el dominio y la frase de rechazo."""
    prompt = backend.system_prompt()

    assert "Circuitos y Dispositivos" in prompt
    assert "No puedo responder a eso" in prompt
    assert "pág. N" in prompt


def test_base_library_ships_the_cited_book():
    """La biblioteca base viaja con la pestaña: un PDF real, citado y con licencia."""
    names = backend.base_book_names()

    assert names == ["kuphaldt-dc-vol1.pdf"], "el alcance base es un solo libro"
    for name, content in backend.base_documents():
        assert content.startswith(b"%PDF"), f"{name} no es un PDF"
        assert len(content) > 1_000_000, f"{name} parece incompleto"


def test_base_library_sources_document_citation_and_license():
    """El libro base tiene fuente, licencia, hash y alcance declarado en `FUENTES.md`."""
    sources = (backend.BASE_DIR / "FUENTES.md").read_text(encoding="utf-8")

    for name in backend.base_book_names():
        assert name in sources, f"falta la ficha de {name}"
    assert "ibiblio.org/kuphaldt/electricCircuits/DC/DC.pdf" in sources
    assert "b49dc6038ef2e2988c30e8920451b076602f54c959c5f56949d7fad6f08bf3f0" in sources
    assert "CC BY" in sources
    assert "Qué queda fuera" in sources, "el alcance tiene que estar declarado"


def test_agent_tab_renders_its_controls_without_touching_ollama(trained_artifact, monkeypatch):
    """La pestaña se dibuja con sus controles y no llama a Ollama al renderizar."""
    monkeypatch.setenv("TAM_AGENT_AUTOINDEX", "0")
    app = AppTest.from_file(APP_FILE, default_timeout=TIMEOUT).run()

    assert not app.exception
    markdown = " ".join(block.value for block in app.markdown)
    assert "Agente local de circuitos y dispositivos" in markdown

    labels = [button.label for button in app.button]
    assert "Reindexar biblioteca base" in labels
    assert "Limpiar chat" in labels
    assert "Indexar PDFs subidos" in labels
    assert "Quitar documentos" in labels

    assert "qwen2.5:1.5b" in app.selectbox[0].options
    # El corpus es la biblioteca base más los PDFs que suba el usuario: la pestaña tiene su
    # propio uploader junto al de imágenes de MNIST, compartido por las vistas de dígitos.
    uploader_labels = [element.label for element in app.file_uploader]
    assert "PDFs de circuitos y dispositivos" in uploader_labels
    assert "Imágenes del dígito" in uploader_labels
    assert any("Escribí tu pregunta" in element.placeholder for element in app.chat_input)


def test_autoindex_is_on_by_default_and_disables_with_the_env_flag(monkeypatch):
    """El indexado automático se apaga con una variable de entorno, para los tests."""
    monkeypatch.delenv("TAM_AGENT_AUTOINDEX", raising=False)
    assert agent_tab._autoindex_habilitado() is True

    for value in ("0", "false", "FALSE", "no"):
        monkeypatch.setenv("TAM_AGENT_AUTOINDEX", value)
        assert agent_tab._autoindex_habilitado() is False, value

    monkeypatch.setenv("TAM_AGENT_AUTOINDEX", "1")
    assert agent_tab._autoindex_habilitado() is True


def test_agent_tab_does_not_crash_when_ollama_is_down(trained_artifact, monkeypatch):
    """Sin Ollama la pestaña avisa y sigue dibujándose: el indexado automático no la rompe."""
    monkeypatch.delenv("TAM_AGENT_AUTOINDEX", raising=False)

    def _sin_ollama(*args, **kwargs):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(backend, "index_pdfs", _sin_ollama)
    app = AppTest.from_file(APP_FILE, default_timeout=TIMEOUT).run()

    assert not app.exception
    errors = " ".join(element.value for element in app.error)
    assert "No pude hablar con Ollama" in errors
    assert "llama3.2:3b" in errors
