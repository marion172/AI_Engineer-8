"""
app/tools/policy_tools.py
=========================
Herramientas RAG asíncronas con validación Pydantic para consultar coberturas,
exclusiones, franquicias y requisitos documentales de las pólizas.
"""

from typing import Optional
from langchain_core.tools import tool

from app.rag.retriever import policy_retriever
from app.schemas import PolicySearchInput


@tool("search_policy_clauses", args_schema=PolicySearchInput)
async def search_policy_clauses(
    query: str,
    ramo: Optional[str] = None,
    top_k: int = 5,
) -> str:
    """
    Busca cláusulas, coberturas, franquicias, exclusiones y documentación obligatoria
    en las pólizas de seguro mediante recuperación híbrida (Semántica + BM25).
    """
    results = await policy_retriever.asearch(query=query, ramo=ramo, top_k=top_k)
    if not results:
        return "No se encontraron cláusulas relevantes en la base de pólizas."

    blocks = []
    for i, (doc, score) in enumerate(results, start=1):
        meta = doc.metadata
        header = (
            f"[{i}] Póliza: {meta.get('policy_code', 'N/A')} | "
            f"Ramo: {meta.get('ramo', 'general')} | "
            f"Sección: {meta.get('section', 'General')} | "
            f"Fuente: {meta.get('source', 'N/A')} (score={score})"
        )
        blocks.append(f"{header}\n{doc.page_content}")

    return "\n\n---\n\n".join(blocks)
