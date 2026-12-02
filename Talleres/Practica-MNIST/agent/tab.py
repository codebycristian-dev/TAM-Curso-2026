"""Pestaña del agente: carga de PDFs, índice local y chat con estética de terminal.

El backend se importa dentro de la función a propósito: si falta el stack de LangChain, la
página sigue funcionando para MNIST y esta pestaña explica cómo instalar lo que falta en vez de
tumbar la app entera.
"""

import streamlit as st

MODELS = ["qwen2.5:1.5b", "llama3.2:3b", "qwen2.5:7b", "llama3.1:8b"]
RETRO_CSS = """
<style>
.st-key-agente {
    background: #0b0f0c;
    border: 1px solid #33ff66;
    border-radius: 2px;
    padding: 1rem 1.2rem;
    color: #33ff66;
    font-family: "Fira Code", "Courier New", monospace;
}
.st-key-agente p, .st-key-agente li, .st-key-agente label, .st-key-agente .stCaption {
    color: #9ab89f;
    font-family: "Fira Code", "Courier New", monospace;
}
.st-key-agente h3, .st-key-agente h4 { color: #33ff66; }
.st-key-agente [data-testid="stChatMessage"] {
    background: #111912;
    border: 1px solid #33ff66;
    border-radius: 2px;
    box-shadow: 3px 3px 0 #18321e;
}
.st-key-agente [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    border-color: #ffb000;
}
.st-key-agente .stButton > button {
    background: #111912;
    color: #33ff66;
    border: 1px solid #33ff66;
    border-radius: 0;
    font-family: "Fira Code", "Courier New", monospace;
}
.st-key-agente .stButton > button:hover { background: #33ff66; color: #0b0f0c; }
.st-key-agente [data-testid="stFileUploader"] section {
    background: #111912;
    border: 1px dashed #ffb000;
}
</style>
"""
MISSING_STACK = (
    "Falta el stack del agente (LangChain, Chroma y Ollama). Instalá las dependencias con "
    "`python -m pip install -r requirements.txt` y volvé a cargar la página."
)
NO_OLLAMA = (
    "No pude hablar con Ollama. Iniciá el servicio con `ollama serve`, bajá los modelos con "
    "`ollama pull nomic-embed-text` y `ollama pull {model}`, y volvé a intentar."
)


def _state() -> None:
    """Inicializa el estado del chat una sola vez por sesión."""
    st.session_state.setdefault("agente_mensajes", [])
    st.session_state.setdefault("agente_vectorstore", None)
    st.session_state.setdefault("agente_archivos", [])


def _error_de_conexion(model_name: str) -> str:
    return NO_OLLAMA.format(model=model_name)


def _index(backend, files: list[tuple[str, bytes]], model_name: str) -> bool:
    """Indexa archivos en la colección de la sesión. Devuelve si salió bien."""
    try:
        st.session_state.agente_vectorstore = backend.index_pdfs(
            files, st.session_state.agente_vectorstore
        )
    except ValueError as error:
        st.error(str(error))
        return False
    except Exception as error:  # noqa: BLE001 - la UI no puede caerse por Ollama
        st.error(f"{_error_de_conexion(model_name)} Detalle: {error}")
        return False

    st.session_state.agente_archivos = backend.indexed_filenames(
        st.session_state.agente_vectorstore
    )
    st.success("Documentos indexados.")
    return True


def _controls(backend) -> str:
    """Panel de control de la pestaña: modelo, biblioteca base, PDFs e índice."""
    st.markdown("### Agente local de circuitos y dispositivos")
    st.caption(
        "Responde solo con los PDFs que cargues o con la biblioteca base. Usa Ollama en tu "
        "equipo: ningún documento sale de la máquina."
    )

    models_column, documents_column = st.columns([2, 3], gap="large")

    with models_column:
        model_name = st.selectbox("Modelo de Ollama", MODELS, index=0)
        if st.button("Limpiar chat", key="agente_limpiar"):
            st.session_state.agente_mensajes = []
            st.rerun()
        if st.button("Quitar documentos", key="agente_quitar"):
            st.session_state.agente_vectorstore = None
            st.session_state.agente_archivos = []
            st.session_state.agente_mensajes = []
            st.rerun()

    with documents_column:
        books = backend.base_book_names()
        st.caption(
            "Biblioteca base: "
            + ", ".join(books)
            + ". Las fuentes y licencias están en `agent/docs/FUENTES.md`."
        )
        book_label = "libro" if len(books) == 1 else "libros"
        if st.button(
            f"Indexar biblioteca base ({len(books)} {book_label})",
            key="agente_base",
            type="primary",
        ):
            _index(backend, backend.base_documents(), model_name)

        uploaded = st.file_uploader(
            "PDFs de circuitos y dispositivos",
            type=["pdf"],
            accept_multiple_files=True,
            key="agente_pdfs",
        )
        if st.button("Indexar PDFs subidos", key="agente_indexar"):
            _index(backend, [(file.name, file.getvalue()) for file in uploaded or []], model_name)

        if st.session_state.agente_archivos:
            st.caption("ARCHIVOS INDEXADOS")
            for filename in st.session_state.agente_archivos:
                st.caption(f"› {filename}")
        else:
            st.caption("Todavía no hay documentos indexados.")

    return model_name


def _chat(backend, model_name: str) -> None:
    """Historial y entrada del chat; responde solo cuando el usuario pregunta."""
    for message in st.session_state.agente_mensajes:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Escribí tu pregunta sobre los documentos…", key="agente_pregunta")
    if not question:
        return

    st.session_state.agente_mensajes.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    history = [
        ("human" if message["role"] == "user" else "ai", message["content"])
        for message in st.session_state.agente_mensajes[:-1][-8:]
    ]
    with st.chat_message("assistant"):
        with st.spinner("Consultando los documentos locales…"):
            try:
                response = backend.answer_question(
                    vectorstore=st.session_state.agente_vectorstore,
                    model_name=model_name,
                    question=question,
                    chat_history=history,
                )
            except Exception as error:  # noqa: BLE001 - idem: avisar, no romper la página
                st.error(_error_de_conexion(model_name))
                st.session_state.agente_mensajes.pop()
                st.caption(f"Detalle: {error}")
                return
        st.markdown(response)
        st.session_state.agente_mensajes.append({"role": "assistant", "content": response})


def render_agent_tab() -> None:
    """Dibuja la pestaña completa del agente."""
    try:
        from . import backend
    except ImportError:
        st.error(MISSING_STACK)
        return

    _state()
    st.markdown(RETRO_CSS, unsafe_allow_html=True)
    with st.container(key="agente"):
        model_name = _controls(backend)
        _chat(backend, model_name)
