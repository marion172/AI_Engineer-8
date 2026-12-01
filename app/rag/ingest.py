"""
app/rag/ingest.py
=================
Carga, fragmentación con metadatos enriquecidos y persistencia de las pólizas
de seguro en `data/policies/` para su indexación híbrida (Vectorial + BM25).
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import DATA_DIR, POLICIES_DIR, settings

logger = logging.getLogger("insurance_eval.rag.ingest")

PROCESSED_CHUNKS_PATH = DATA_DIR / "processed_chunks.json"


def _extract_policy_metadata(text: str, filename: str) -> Dict[str, Any]:
    """Extrae metadatos estructurados (ramo, policy_code, title) desde el Markdown."""
    ramo_match = re.search(r"\*\*Ramo:\*\*\s*([a-zA-Z0-9_-]+)", text, re.IGNORECASE)
    code_match = re.search(
        r"\*\*C[oó]digo(?:\s+de\s+(?:P[oó]liza|Documento))?:\*\*\s*([A-Z0-9-]+)",
        text,
        re.IGNORECASE,
    )
    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)

    return {
        "source": filename,
        "ramo": ramo_match.group(1).lower() if ramo_match else "general",
        "policy_code": code_match.group(1).upper() if code_match else "COND-GRAL-2026",
        "document_title": title_match.group(1).strip() if title_match else filename,
    }


def load_policy_documents(policies_dir: Path = POLICIES_DIR) -> List[Document]:
    """Lee todos los archivos Markdown de pólizas y adjunta metadatos por archivo."""
    if not policies_dir.exists():
        raise FileNotFoundError(f"No se encontró el directorio de pólizas: {policies_dir}")

    documents: List[Document] = []
    for file_path in sorted(policies_dir.glob("*.md")):
        content = file_path.read_text(encoding="utf-8")
        metadata = _extract_policy_metadata(content, file_path.name)
        documents.append(Document(page_content=content, metadata=metadata))

    logger.info(f"[RAG Ingest] Cargados {len(documents)} documentos de pólizas.")
    return documents


def chunk_policy_documents(documents: List[Document]) -> List[Document]:
    """Divide los documentos en chunks respetando secciones y preservando metadatos."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n## ", "\n### ", "\n- ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(documents)

    # Enriquecer cada chunk con su sección más probable e índice
    for idx, chunk in enumerate(chunks):
        section_match = re.search(r"^#{1,3}\s+(.+)$", chunk.page_content, re.MULTILINE)
        chunk.metadata["chunk_id"] = f"{chunk.metadata.get('policy_code', 'DOC')}_{idx}"
        chunk.metadata["section"] = (
            section_match.group(1).strip() if section_match else "Detalle de cláusula"
        )

    logger.info(f"[RAG Ingest] Generados {len(chunks)} chunks con metadatos.")
    return chunks


def save_chunks_locally(chunks: List[Document], path: Path = PROCESSED_CHUNKS_PATH) -> None:
    """Persiste los chunks en JSON para arranque rápido sin re-procesar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {"page_content": c.page_content, "metadata": c.metadata} for c in chunks
    ]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_or_build_chunks() -> List[Document]:
    """Carga los chunks desde disco o los construye desde los archivos Markdown."""
    if PROCESSED_CHUNKS_PATH.exists():
        try:
            raw = json.loads(PROCESSED_CHUNKS_PATH.read_text(encoding="utf-8"))
            if raw:
                return [
                    Document(page_content=item["page_content"], metadata=item["metadata"])
                    for item in raw
                ]
        except Exception as exc:
            logger.warning(f"[RAG Ingest] Error leyendo caché de chunks ({exc}), reconstruyendo...")

    docs = load_policy_documents()
    chunks = chunk_policy_documents(docs)
    save_chunks_locally(chunks)
    return chunks
