"""Tests de la pestaña del agente, sin Ollama ni red: guardrail y render.

El guardrail se prueba sobre la clasificación previa, que es pura: ninguna de estas pruebas
levanta un modelo. La respuesta con documentos queda cubierta por el contrato del backend
(recuperar → citar) y se verifica a mano con Ollama corriendo.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from agent import backend

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 180
MODEL = "qwen2.5:1.5b"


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


def test_prompt_keeps_the_domain_and_the_refusal_text():
    """El arnés de la pestaña fija el dominio y la frase de rechazo."""
    prompt = backend.system_prompt()

    assert "Circuitos y Dispositivos" in prompt
    assert "No puedo responder a eso" in prompt
    assert "pág. N" in prompt


def test_base_library_ships_the_three_cited_books():
    """La biblioteca base viaja con la pestaña: tres PDFs reales, citados y con licencia."""
    names = backend.base_book_names()

    assert names == [
        "fiore-dispositivos-semiconductores.pdf",
        "kuphaldt-dc-vol1.pdf",
        "kuphaldt-semiconductores-vol3.pdf",
    ]
    for name, content in backend.base_documents():
        assert content.startswith(b"%PDF"), f"{name} no es un PDF"
        assert len(content) > 1_000_000, f"{name} parece incompleto"


def test_base_library_sources_document_citation_and_license():
    """Cada libro base tiene fuente, licencia y hash en `FUENTES.md`."""
    sources = (backend.BASE_DIR / "FUENTES.md").read_text(encoding="utf-8")

    for name in backend.base_book_names():
        assert name in sources, f"falta la ficha de {name}"
    assert "ibiblio.org/kuphaldt/electricCircuits/DC/DC.pdf" in sources
    assert "ibiblio.org/kuphaldt/electricCircuits/Semi/SEMI.pdf" in sources
    assert "mvcc.edu/users/faculty/jfiore/books/SemiconductorDevices.pdf" in sources
    assert "CC BY-NC-SA 4.0" in sources, "el libro de Fiore no es de dominio público"
    assert "Creative Commons" in sources


def test_agent_tab_renders_its_controls_without_touching_ollama(trained_artifact):
    """La pestaña se dibuja con sus controles y no llama a Ollama al renderizar."""
    app = AppTest.from_file(APP_FILE, default_timeout=TIMEOUT).run()

    assert not app.exception
    markdown = " ".join(block.value for block in app.markdown)
    assert "Agente local de circuitos y dispositivos" in markdown

    labels = [button.label for button in app.button]
    assert "Indexar PDFs subidos" in labels
    assert "Indexar biblioteca base (3 libros)" in labels
    assert "Limpiar chat" in labels
    assert "Quitar documentos" in labels

    assert "qwen2.5:1.5b" in app.selectbox[0].options
    assert any(element.label == "PDFs de circuitos y dispositivos" for element in app.file_uploader)
    assert any("Escribí tu pregunta" in element.placeholder for element in app.chat_input)
