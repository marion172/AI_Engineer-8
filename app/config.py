"""
app/config.py
=============
Configuración centralizada mediante pydantic-settings.
Todas las credenciales, modelos, endpoints y parámetros de negocio se cargan
desde variables de entorno (.env) para evitar valores hardcodeados en el código.
"""

from pathlib import Path
from typing import Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
POLICIES_DIR = DATA_DIR / "policies"


class Settings(BaseSettings):
    """Parámetros de configuración de la aplicación validados con Pydantic."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM ---
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_base_url: Optional[str] = Field(
        default="https://openrouter.ai/api/v1", alias="OPENAI_BASE_URL"
    )
    openai_model: str = Field(
        default="nvidia/nemotron-3.5-lightning:free", alias="OPENAI_MODEL"
    )
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0, alias="LLM_TEMPERATURE")

    # --- Embeddings & RAG ---
    embedding_model: str = Field(
        default="text-embedding-3-small", alias="EMBEDDING_MODEL"
    )
    embedding_dimension: int = Field(default=1536, alias="EMBEDDING_DIMENSION")
    vector_backend: Literal["local_hybrid", "pinecone"] = Field(
        default="local_hybrid", alias="VECTOR_BACKEND"
    )
    pinecone_api_key: str = Field(default="", alias="PINECONE_API_KEY")
    pinecone_index_name: str = Field(
        default="insurance-policies-rag", alias="PINECONE_INDEX_NAME"
    )
    pinecone_namespace: str = Field(default="policies-v1", alias="PINECONE_NAMESPACE")

    chunk_size: int = Field(default=650, ge=150, le=2000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=80, ge=0, le=400, alias="CHUNK_OVERLAP")
    rag_top_k: int = Field(default=5, ge=1, le=20, alias="RAG_TOP_K")
    semantic_weight: float = Field(default=0.6, ge=0.0, le=1.0, alias="SEMANTIC_WEIGHT")
    bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0, alias="BM25_WEIGHT")

    # --- Persistencia ---
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    checkpoint_db_path: str = Field(
        default=str(DATA_DIR / "checkpoints.db"), alias="CHECKPOINT_DB_PATH"
    )

    # --- Reglas de Negocio del Grafo ---
    max_supervisor_iterations: int = Field(
        default=6, ge=2, le=15, alias="MAX_SUPERVISOR_ITERATIONS"
    )
    hitl_amount_threshold_usd: float = Field(
        default=5000.0, ge=0.0, alias="HITL_AMOUNT_THRESHOLD_USD"
    )

    # --- Observabilidad ---
    langchain_tracing_v2: bool = Field(default=True, alias="LANGCHAIN_TRACING_V2")
    langchain_api_key: str = Field(default="", alias="LANGCHAIN_API_KEY")
    langchain_project: str = Field(
        default="evaluador-siniestros-final", alias="LANGCHAIN_PROJECT"
    )
    langchain_endpoint: str = Field(
        default="https://api.smith.langchain.com", alias="LANGCHAIN_ENDPOINT"
    )


settings = Settings()
