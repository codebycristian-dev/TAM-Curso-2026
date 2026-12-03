"""Recuperación local y respuesta para preguntas de circuitos y dispositivos.

Todo corre en la máquina: Ollama sirve el modelo de chat y los embeddings, Chroma guarda los
fragmentos en memoria y PyPDF lee los documentos. El agente sólo afirma lo que está en los
PDFs cargados; fuera de ese material, o si todavía no hay documentos, devuelve un texto fijo.

El port viene del backend del repo `JhonysIV/TAM` (rama `integracion-agente-mnist`), recortado
a lo que la pestaña usa de verdad: se fue el agente con herramientas, que agregaba un bucle de
decisiones sobre modelos chicos sin mejorar la respuesta, y quedó el camino directo
recuperar → responder con citas.
"""

import hashlib
import re
import tempfile
import unicodedata
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

REFUSAL = (
    "No puedo responder a eso. Solo tengo permitido responder sobre Circuitos y "
    "Dispositivos basándome en los documentos PDF que me proporciones."
)
NO_DOCUMENTS = (
    "La biblioteca base de circuitos todavía no está indexada. Volvé a intentar con «Reindexar "
    "biblioteca base»: el agente sólo responde con evidencia de los documentos cargados."
)
GREETING = (
    "Soy un asistente especializado en Circuitos y Dispositivos Electrónicos. Cargá uno o "
    "varios PDFs en esta pestaña, indexalos y preguntame sobre su contenido: respondo con "
    "citas del archivo y la página."
)
RELEVANCE_THRESHOLD = 0.10
COLLECTION_NAME = "circuitos_dispositivos"
EMBEDDING_BATCH_SIZE = 8
PROMPT_PATH = Path(__file__).with_name("prompt.md")
BASE_DIR = Path(__file__).resolve().parent / "docs"

EN_DOMINIO = "del_dominio"
FUERA_DE_DOMINIO = "fuera_de_dominio"
SALUDO = "saludo"

GENERAL_QUESTION_PATTERNS = (
    r"\b(?:hola|buenos d[ií]as|buenas tardes|buenas noches|que tal)\b",
    r"\b(?:que podes hacer|que puedes hacer|como podes ayudar|como puedes ayudar|"
    r"cuales son tus funciones|que preguntas podes responder|que preguntas puedes responder|"
    r"para que servis|para que sirves)\b",
)
OUT_OF_DOMAIN_PATTERNS = (
    r"\b(?:receta|cocina|programaci[oó]n|python|java|javascript|historia|"
    r"pol[ií]tica|deporte|f[uú]tbol|m[uú]sica|cine|medicina|derecho|"
    r"presidente|pa[ií]s|capital)\b",
)


def _normalize(question: str) -> str:
    """Pasa la pregunta a minúsculas y sin acentos, para que los patrones no dependan de ellos."""
    decomposed = unicodedata.normalize("NFKD", question)
    without_accents = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"[^\w\s]", "", without_accents).strip().lower()


def classify_question(question: str) -> str:
    """Clasifica la pregunta antes de tocar el modelo, para no gastar una corrida en vano.

    Devuelve `saludo` para los saludos y preguntas sobre el propio asistente, `fuera_de_dominio`
    cuando el tema no es de circuitos y `del_dominio` cuando corresponde buscar en los PDFs.
    """
    normalized = _normalize(question)
    if not normalized:
        return SALUDO
    if any(re.search(pattern, normalized) for pattern in GENERAL_QUESTION_PATTERNS):
        return SALUDO
    if any(re.search(pattern, normalized) for pattern in OUT_OF_DOMAIN_PATTERNS):
        return FUERA_DE_DOMINIO
    return EN_DOMINIO


def get_llm(model_name: str) -> ChatOllama:
    """Crea un modelo de chat servido localmente por Ollama."""
    return ChatOllama(model=model_name, temperature=0, num_ctx=4096, num_predict=500)


def get_embeddings() -> OllamaEmbeddings:
    """Crea el modelo local de embeddings usado por Chroma."""
    return OllamaEmbeddings(model="nomic-embed-text")


def system_prompt() -> str:
    """Lee el arnés de la pestaña, que fija el dominio y el formato de las citas."""
    return PROMPT_PATH.read_text(encoding="utf-8").strip()


def base_book_names() -> list[str]:
    """Nombres de los libros base versionados, sin leer los archivos."""
    return sorted(path.name for path in BASE_DIR.glob("*.pdf"))


def base_documents() -> list[tuple[str, bytes]]:
    """Libros base de circuitos y dispositivos que viajan con la pestaña."""
    return [(name, (BASE_DIR / name).read_bytes()) for name in base_book_names()]


def open_vectorstore() -> Chroma:
    """Crea una colección Chroma temporal en memoria."""
    return Chroma(collection_name=COLLECTION_NAME, embedding_function=get_embeddings())


def indexed_filenames(vectorstore: Chroma) -> list[str]:
    """Devuelve los nombres de los PDFs presentes en la colección."""
    metadata = vectorstore.get(include=["metadatas"])["metadatas"]
    return sorted({item["source"] for item in metadata if item.get("source")})


def index_pdfs(
    pdf_files: list[tuple[str, bytes]],
    vectorstore: Chroma | None = None,
) -> Chroma:
    """Carga y fragmenta los PDFs en la colección, sin volver a indexar lo ya cargado."""
    if not pdf_files:
        raise ValueError("Seleccioná al menos un PDF para indexar.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    store = vectorstore if vectorstore is not None else open_vectorstore()
    found_chunks = False

    with tempfile.TemporaryDirectory(prefix="circuitos_pdfs_") as temp_dir:
        for position, (filename, content) in enumerate(pdf_files, start=1):
            safe_name = Path(filename).name or f"documento_{position}.pdf"
            file_hash = hashlib.sha256(content).hexdigest()
            pdf_path = Path(temp_dir) / f"{position}_{safe_name}"
            pdf_path.write_bytes(content)

            documents = PyPDFLoader(str(pdf_path)).load()
            for document in documents:
                document.metadata["source"] = safe_name
                document.metadata["page_number"] = document.metadata.get("page", 0) + 1
                document.metadata["file_hash"] = file_hash

            chunks = splitter.split_documents(documents)
            if not chunks:
                continue
            found_chunks = True

            chunk_ids = [
                hashlib.sha256(f"{file_hash}:{index}".encode()).hexdigest()
                for index in range(len(chunks))
            ]
            existing_ids = set(store.get(where={"file_hash": file_hash}, include=[])["ids"])
            if set(chunk_ids).issubset(existing_ids):
                continue

            for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
                store.add_documents(
                    chunks[start:start + EMBEDDING_BATCH_SIZE],
                    ids=chunk_ids[start:start + EMBEDDING_BATCH_SIZE],
                )

    if not found_chunks:
        raise ValueError("Los PDFs no contienen texto que se pueda indexar.")
    return store


def answer_question(
    vectorstore: Chroma | None,
    model_name: str,
    question: str,
    chat_history: list[tuple[str, str]] | None = None,
) -> str:
    """Responde con evidencia de los PDFs indexados, o con el rechazo del dominio.

    El orden importa: primero el dominio, después la disponibilidad de documentos. Sin
    evidencia suficiente en los fragmentos también rechaza, así que una pregunta ajena que el
    filtro de palabras no atrapó (un partido de fútbol, por ejemplo) no se contesta igual.
    """
    intent = classify_question(question)
    if intent == SALUDO:
        return GREETING
    if intent == FUERA_DE_DOMINIO:
        return REFUSAL
    if vectorstore is None:
        return NO_DOCUMENTS
    matches = vectorstore.similarity_search_with_relevance_scores(question, k=6)
    usable = [
        (document, score) for document, score in matches if score >= RELEVANCE_THRESHOLD
    ]
    if not usable:
        return REFUSAL
    context = "\n\n".join(
        f"[{document.metadata.get('source', 'PDF')}, "
        f"pág. {document.metadata.get('page_number', 0)}] {document.page_content}"
        for document, _ in usable
    )
    history = ""
    if chat_history:
        history = "\n".join(
            f"{'Usuario' if role == 'human' else 'Asistente'}: {text}"
            for role, text in chat_history[-6:]
        ) + "\n"

    prompt = (
        f"{system_prompt()}\n\n"
        f"Fragmentos recuperados:\n{context}\n\n"
        f"{history}Usuario: {question}\nAsistente:"
    )
    answer = get_llm(model_name).invoke(prompt).content.strip()
    if answer.startswith("No puedo responder"):
        return REFUSAL
    return f"{answer}\n\n{_sources_block(usable)}"


def _sources_block(matches: list[tuple[object, float]]) -> str:
    """Arma las citas con el código, no con el modelo.

    Un modelo chico omite las citas aunque se las pida el arnés, así que el bloque de fuentes
    sale de los fragmentos recuperados: la trazabilidad no depende de que el modelo obedezca.
    """
    seen: list[str] = []
    for document, _ in matches:
        source = document.metadata.get("source", "PDF")
        page = document.metadata.get("page_number", 0)
        entry = f"- {source}, pág. {page}"
        if entry not in seen:
            seen.append(entry)
    return "**Fuentes consultadas**\n" + "\n".join(seen[:4])
