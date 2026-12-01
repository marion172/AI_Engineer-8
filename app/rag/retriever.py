"""
app/rag/retriever.py
====================
Recuperador Híbrido Asíncrono para Pólizas de Seguro.
Combina:
1. Búsqueda léxica BM25 (exactitud en códigos de póliza, montos y términos legales).
2. Búsqueda semántica vectorial (OpenAIEmbeddings + similitud coseno o Pinecone).
3. Filtrado por metadatos (`ramo` + condiciones `general`).
4. Fusión de rankings mediante Reciprocal Rank Fusion (RRF) ponderada.
"""

import asyncio
import hashlib
import logging
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.config import settings
from app.rag.ingest import load_or_build_chunks

logger = logging.getLogger("insurance_eval.rag.retriever")


def _tokenize(text: str) -> List[str]:
    """Tokenizador simple en minúsculas preservando palabras y números en español."""
    return re.findall(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ0-9]+", text.lower())


def _local_ngram_vector(text: str, dim: int = 384) -> np.ndarray:
    """
    Vectorizador denso local determinístico basado en hashing de palabras y n-gramas.
    Se utiliza automáticamente como respaldo si el proveedor LLM no habilita
    un endpoint de embeddings remoto (p. ej. ciertas cuentas gratuitas de OpenRouter).
    """
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _tokenize(text)
    features = tokens + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] % 2 == 0) else -1.0
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class HybridPolicyRetriever:
    """Motor de recuperación híbrida asíncrona con soporte de metadatos."""

    def __init__(self) -> None:
        self._chunks: List[Document] = []
        self._bm25: Optional[BM25Okapi] = None
        self._embeddings_matrix: Optional[np.ndarray] = None
        self._use_remote_embeddings: bool = False
        self._remote_embedder: Optional[Any] = None
        self._initialized: bool = False
        self._init_lock = asyncio.Lock()

    async def initialize(self, force_rebuild: bool = False) -> None:
        """Inicializa índices BM25 y vectoriales de forma asíncrona y segura."""
        async with self._init_lock:
            if self._initialized and not force_rebuild:
                return

            self._chunks = await asyncio.to_thread(load_or_build_chunks)
            tokenized_corpus = [_tokenize(c.page_content) for c in self._chunks]
            self._bm25 = BM25Okapi(tokenized_corpus)

            # Intentar inicializar embeddings remotos si hay API key configurada
            if settings.openai_api_key and settings.openai_api_key != "clave_api":
                try:
                    from langchain_openai import OpenAIEmbeddings

                    kwargs: Dict[str, Any] = {
                        "model": settings.embedding_model,
                        "api_key": settings.openai_api_key,
                    }
                    if settings.openai_base_url:
                        kwargs["base_url"] = settings.openai_base_url

                    embedder = OpenAIEmbeddings(**kwargs)
                    vectors = await embedder.aembed_documents(
                        [c.page_content for c in self._chunks]
                    )
                    mat = np.array(vectors, dtype=np.float32)
                    norms = np.linalg.norm(mat, axis=1, keepdims=True)
                    norms[norms == 0] = 1.0
                    self._embeddings_matrix = mat / norms
                    self._remote_embedder = embedder
                    self._use_remote_embeddings = True
                    logger.info(
                        f"[RAG] Embeddings remotos activos ({settings.embedding_model}) "
                        f"para {len(self._chunks)} fragmentos."
                    )
                except Exception as exc:
                    logger.warning(
                        f"[RAG] Embeddings remotos no disponibles ({exc}). "
                        "Activando vectorización híbrida local + BM25."
                    )
                    self._use_remote_embeddings = False

            if not self._use_remote_embeddings:
                local_vecs = await asyncio.to_thread(
                    lambda: np.vstack([_local_ngram_vector(c.page_content) for c in self._chunks])
                )
                self._embeddings_matrix = local_vecs
                logger.info(
                    f"[RAG] Índice híbrido local (BM25 + Vector n-gramas) listo con {len(self._chunks)} fragmentos."
                )

            self._initialized = True

    def _matches_ramo(self, doc: Document, ramo: Optional[str]) -> bool:
        """Filtra por ramo e incluye siempre condiciones generales."""
        if not ramo:
            return True
        doc_ramo = str(doc.metadata.get("ramo", "general")).lower()
        return doc_ramo == ramo.lower() or doc_ramo == "general"

    async def asearch(
        self,
        query: str,
        ramo: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> List[Tuple[Document, float]]:
        """
        Ejecuta búsqueda híbrida asíncrona (Vectorial + BM25) con filtro por `ramo`
        y retorna los `top_k` documentos más relevantes junto con su score RRF.
        """
        if not self._initialized:
            await self.initialize()

        k = top_k or settings.rag_top_k
        assert self._bm25 is not None and self._embeddings_matrix is not None

        # 1. Índices elegibles según filtro de metadatos
        eligible_indices = [
            i for i, doc in enumerate(self._chunks) if self._matches_ramo(doc, ramo)
        ]
        if not eligible_indices:
            eligible_indices = list(range(len(self._chunks)))

        # 2. Ranking BM25 (CPU-bound -> to_thread)
        query_tokens = _tokenize(query)
        bm25_scores = await asyncio.to_thread(self._bm25.get_scores, query_tokens)
        bm25_ranked = sorted(
            eligible_indices, key=lambda idx: float(bm25_scores[idx]), reverse=True
        )

        # 3. Ranking Semántico Vectorial
        if self._use_remote_embeddings and self._remote_embedder is not None:
            q_vec_list = await self._remote_embedder.aembed_query(query)
            q_vec = np.array(q_vec_list, dtype=np.float32)
            q_norm = np.linalg.norm(q_vec)
            if q_norm > 0:
                q_vec = q_vec / q_norm
        else:
            q_vec = await asyncio.to_thread(_local_ngram_vector, query)

        cosine_scores = self._embeddings_matrix @ q_vec
        semantic_ranked = sorted(
            eligible_indices, key=lambda idx: float(cosine_scores[idx]), reverse=True
        )

        # 4. Fusión Reciprocal Rank Fusion (RRF) ponderada
        rrf_k = 60.0
        fused_scores: Dict[int, float] = {}
        for rank, idx in enumerate(semantic_ranked):
            fused_scores[idx] = fused_scores.get(idx, 0.0) + (
                settings.semantic_weight / (rrf_k + rank + 1)
            )
        for rank, idx in enumerate(bm25_ranked):
            fused_scores[idx] = fused_scores.get(idx, 0.0) + (
                settings.bm25_weight / (rrf_k + rank + 1)
            )

        top_indices = sorted(
            fused_scores.keys(), key=lambda idx: fused_scores[idx], reverse=True
        )[:k]

        return [(self._chunks[idx], round(fused_scores[idx], 5)) for idx in top_indices]


# Instancia singleton reutilizable en toda la API y agentes
policy_retriever = HybridPolicyRetriever()
