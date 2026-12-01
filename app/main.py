"""
app/main.py
===========
API REST profesional con FastAPI para el Evaluador de Pólizas de Seguro
y Cobertura de Siniestros.

Características principales:
- Endpoints 100% asíncronos (sin bloqueo del Event Loop).
- Validación estricta de entradas y salidas con Pydantic.
- Persistencia de conversaciones/evaluaciones en LangGraph Checkpointer (SQLite async)
  y de trabajos en Redis (`redis.asyncio`).
- Trazabilidad completa con LangSmith.
"""

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.graph import close_async_graph, get_async_graph
from app.observability import setup_observability
from app.rag.retriever import policy_retriever
from app.schemas import (
    ApprovalRequest,
    ClaimEvaluationRequest,
    ClaimFinalVerdict,
    ClaimTaskDetailResponse,
    ClaimTaskResponse,
    TaskStatus,
)
from app.worker import (
    close_async_redis,
    get_async_redis,
    get_task_from_storage,
    list_recent_tasks,
    resume_claim_evaluation_bg,
    run_claim_evaluation_bg,
    save_task_to_storage,
    update_task_status,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("insurance_eval.api")

_OBS_STATUS: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Inicializa observabilidad, índice RAG, checkpointer y Redis al arrancar."""
    global _OBS_STATUS
    logger.info("[Startup] Configurando observabilidad...")
    _OBS_STATUS = setup_observability()

    logger.info("[Startup] Inicializando recuperador RAG híbrido de pólizas...")
    await policy_retriever.initialize()

    logger.info("[Startup] Inicializando grafo LangGraph con Checkpointer persistente...")
    await get_async_graph()

    logger.info("[Startup] Verificando conexión asíncrona con Redis...")
    await get_async_redis()

    yield

    logger.info("[Shutdown] Cerrando conexiones de Checkpointer y Redis...")
    await close_async_graph()
    await close_async_redis()


app = FastAPI(
    title="Evaluador de Pólizas de Seguro y Cobertura de Siniestros",
    description=(
        "Sistema Intelligence de grado de producción que integra RAG Híbrido (Vectorial + BM25), "
        "orquestación multi-agente con Supervisor en LangGraph, Checkpointer persistente, "
        "validación Pydantic y trazabilidad completa."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Sistema"])
async def health_check() -> Dict[str, Any]:
    """Verifica el estado operativo de la API, Redis, RAG, Checkpointer y Observabilidad."""
    redis_conn = await get_async_redis()
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "llm_model": settings.openai_model,
        "redis_connected": redis_conn is not None,
        "rag_chunks_indexed": len(policy_retriever._chunks),
        "rag_remote_embeddings": policy_retriever._use_remote_embeddings,
        "checkpointer_db": settings.checkpoint_db_path,
        "observability": _OBS_STATUS,
    }


@app.get("/policies", tags=["Pólizas RAG"])
async def list_indexed_policies() -> Dict[str, Any]:
    """Lista las pólizas y cantidad de fragmentos indexados en el motor RAG híbrido."""
    summary: Dict[str, Dict[str, Any]] = {}
    for chunk in policy_retriever._chunks:
        code = str(chunk.metadata.get("policy_code", "DESCONOCIDO"))
        if code not in summary:
            summary[code] = {
                "policy_code": code,
                "ramo": chunk.metadata.get("ramo", "general"),
                "title": chunk.metadata.get("document_title", ""),
                "source": chunk.metadata.get("source", ""),
                "chunks": 0,
            }
        summary[code]["chunks"] += 1
    return {"total_chunks": len(policy_retriever._chunks), "policies": list(summary.values())}


@app.post(
    "/claims/evaluate",
    response_model=ClaimTaskResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Evaluación de Siniestros"],
)
async def evaluate_claim(request: ClaimEvaluationRequest) -> ClaimTaskResponse:
    """
    Recibe un reporte de siniestro y la póliza contratada, encola la evaluación
    multi-agente en segundo plano y retorna un `job_id` inmediato.
    """
    job_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    initial_record = {
        "job_id": job_id,
        "status": TaskStatus.PENDING.value,
        "claim_type": request.claim_type.value,
        "policy_code": request.policy_code,
        "created_at": created_at,
        "iterations": 0,
        "requires_hitl": request.require_approval
        or request.estimated_damage_usd >= settings.hitl_amount_threshold_usd,
        "approval_status": "PENDING"
        if (request.require_approval or request.estimated_damage_usd >= settings.hitl_amount_threshold_usd)
        else "NOT_REQUIRED",
        "metrics": {},
    }
    await save_task_to_storage(job_id, initial_record)

    asyncio.create_task(run_claim_evaluation_bg(job_id, request))

    return ClaimTaskResponse(
        job_id=job_id,
        status=TaskStatus.PENDING,
        claim_type=request.claim_type,
        policy_code=request.policy_code,
        created_at=created_at,
        message="Evaluación de siniestro encolada correctamente.",
    )


@app.get(
    "/claims/{job_id}",
    response_model=ClaimTaskDetailResponse,
    tags=["Evaluación de Siniestros"],
)
async def get_claim_status(job_id: str) -> ClaimTaskDetailResponse:
    """Consulta el estado, métricas y dictamen final de una evaluación."""
    record = await get_task_from_storage(job_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No se encontró evaluación con job_id='{job_id}'.",
        )

    verdict_obj = None
    if record.get("verdict"):
        verdict_obj = ClaimFinalVerdict.model_validate(record["verdict"])

    return ClaimTaskDetailResponse(
        job_id=record["job_id"],
        status=TaskStatus(record["status"]),
        claim_type=record.get("claim_type"),
        policy_code=record.get("policy_code"),
        created_at=record["created_at"],
        updated_at=record.get("updated_at"),
        execution_time_seconds=record.get("execution_time_seconds"),
        iterations=record.get("iterations", 0),
        requires_hitl=record.get("requires_hitl", False),
        approval_status=record.get("approval_status", "NOT_REQUIRED"),
        verdict=verdict_obj,
        final_report_markdown=record.get("final_report_markdown"),
        metrics=record.get("metrics", {}),
        error=record.get("error"),
    )


@app.post(
    "/claims/{job_id}/approve",
    response_model=ClaimTaskResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Human-in-the-Loop (HITL)"],
)
async def approve_or_reject_claim(
    job_id: str, payload: ApprovalRequest
) -> ClaimTaskResponse:
    """Aprueba o rechaza una evaluación pausada en el nodo HITL y reanuda el grafo."""
    record = await get_task_from_storage(job_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No se encontró evaluación con job_id='{job_id}'.",
        )
    if record.get("status") != TaskStatus.WAITING_APPROVAL.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"La evaluación está en estado '{record.get('status')}' y no espera aprobación.",
        )

    await update_task_status(job_id, TaskStatus.RUNNING, approval_status="RESUMING")

    asyncio.create_task(
        resume_claim_evaluation_bg(
            job_id=job_id,
            approved=payload.approved,
            reviewer_notes=payload.reviewer_notes,
            reviewer_id=payload.reviewer_id,
        )
    )

    return ClaimTaskResponse(
        job_id=job_id,
        status=TaskStatus.RUNNING,
        claim_type=record["claim_type"],
        policy_code=record["policy_code"],
        created_at=record["created_at"],
        message="Decisión HITL registrada; reanudando evaluación desde Checkpointer.",
    )


@app.get("/claims", tags=["Evaluación de Siniestros"])
async def list_claims(limit: int = 20) -> List[Dict[str, Any]]:
    """Lista las evaluaciones recientes almacenadas."""
    return await list_recent_tasks(limit=limit)
