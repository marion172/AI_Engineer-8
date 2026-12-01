"""
app/worker.py
=============
Worker asíncrono para ejecutar y reanudar evaluaciones de siniestros en segundo plano.
Toda la persistencia en Redis utiliza `redis.asyncio` (no bloqueante), con
respaldo automático en memoria si Redis no está disponible en el entorno local.
"""

import json
import logging
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import redis.asyncio as aioredis
from langgraph.types import Command

from app.agents.state import create_initial_state
from app.config import settings
from app.graph import get_async_graph
from app.observability import calculate_estimated_cost
from app.schemas import ClaimEvaluationRequest, TaskStatus

logger = logging.getLogger("insurance_eval.worker")

_MEMORY_TASK_STORE: Dict[str, Dict[str, Any]] = {}
_REDIS_CLIENT: Optional[aioredis.Redis] = None
_REDIS_CHECKED: bool = False


async def get_async_redis() -> Optional[aioredis.Redis]:
    """Obtiene o verifica la conexión asíncrona con Redis."""
    global _REDIS_CLIENT, _REDIS_CHECKED
    if _REDIS_CLIENT is not None:
        return _REDIS_CLIENT
    if _REDIS_CHECKED:
        return None

    _REDIS_CHECKED = True
    try:
        client = aioredis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        await client.ping()
        _REDIS_CLIENT = client
        logger.info(f"[Redis] Conectado de forma asíncrona a {settings.redis_url}")
        return _REDIS_CLIENT
    except Exception as exc:
        logger.warning(
            f"[Redis] No disponible en {settings.redis_url} ({exc}). "
            "Usando almacenamiento en memoria como fallback local."
        )
        _REDIS_CLIENT = None
        return None


async def close_async_redis() -> None:
    """Cierra la conexión asíncrona de Redis al apagar la aplicación."""
    global _REDIS_CLIENT, _REDIS_CHECKED
    if _REDIS_CLIENT is not None:
        await _REDIS_CLIENT.aclose()
        _REDIS_CLIENT = None
    _REDIS_CHECKED = False


async def get_task_from_storage(job_id: str) -> Optional[Dict[str, Any]]:
    """Lee el estado de un trabajo desde Redis o desde memoria."""
    client = await get_async_redis()
    if client:
        try:
            raw = await client.get(f"claim_job:{job_id}")
            if raw:
                return json.loads(raw)
        except Exception as exc:
            logger.error(f"[Redis] Error leyendo job {job_id}: {exc}")
    return _MEMORY_TASK_STORE.get(job_id)


async def save_task_to_storage(job_id: str, data: Dict[str, Any]) -> None:
    """Guarda el estado del trabajo en Redis (TTL 7 días) y en memoria."""
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    _MEMORY_TASK_STORE[job_id] = data

    client = await get_async_redis()
    if client:
        try:
            await client.set(
                f"claim_job:{job_id}",
                json.dumps(data, default=str, ensure_ascii=False),
                ex=604800,
            )
            await client.zadd("claim_jobs_recent", {job_id: time.time()})
        except Exception as exc:
            logger.error(f"[Redis] Error guardando job {job_id}: {exc}")


async def update_task_status(job_id: str, status: TaskStatus, **kwargs: Any) -> Dict[str, Any]:
    """Actualiza campos y estado de un trabajo existente."""
    current = await get_task_from_storage(job_id) or {
        "job_id": job_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    current["status"] = status.value
    for k, v in kwargs.items():
        current[k] = v
    await save_task_to_storage(job_id, current)
    return current


async def list_recent_tasks(limit: int = 20) -> List[Dict[str, Any]]:
    """Lista las evaluaciones recientes ordenadas de más nueva a más antigua."""
    client = await get_async_redis()
    if client:
        try:
            ids = await client.zrevrange("claim_jobs_recent", 0, limit - 1)
            tasks = []
            for jid in ids:
                t = await get_task_from_storage(jid)
                if t:
                    tasks.append(t)
            return tasks
        except Exception as exc:
            logger.error(f"[Redis] Error listando tareas: {exc}")

    items = list(_MEMORY_TASK_STORE.values())
    items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return items[:limit]


def _build_run_config(job_id: str, claim_type: str, policy_code: str) -> Dict[str, Any]:
    """Configuración de ejecución LangGraph con thread_id y etiquetas de trazabilidad."""
    return {
        "configurable": {"thread_id": job_id},
        "run_name": f"claim_{claim_type}_{job_id[:8]}",
        "tags": ["insurance-evaluator", claim_type, policy_code],
        "metadata": {
            "job_id": job_id,
            "claim_type": claim_type,
            "policy_code": policy_code,
            "model": settings.openai_model,
        },
    }


async def _finalize_from_graph_state(
    job_id: str,
    graph: Any,
    config: Dict[str, Any],
    elapsed: float,
) -> None:
    """Inspecciona el snapshot del Checkpointer para determinar si pausó en HITL o finalizó."""
    snapshot = await graph.aget_state(config)
    values = snapshot.values or {}

    prompt_t = int(values.get("prompt_tokens", 0))
    comp_t = int(values.get("completion_tokens", 0))
    metrics = {
        "prompt_tokens": prompt_t,
        "completion_tokens": comp_t,
        "total_tokens": prompt_t + comp_t,
        "estimated_cost_usd": calculate_estimated_cost(prompt_t, comp_t, settings.openai_model),
        "model": settings.openai_model,
    }

    # Si hay tareas pendientes con interrupts, el grafo está pausado esperando HITL
    if snapshot.next:
        await update_task_status(
            job_id,
            TaskStatus.WAITING_APPROVAL,
            execution_time_seconds=round(elapsed, 3),
            iterations=values.get("iteration_count", 0),
            requires_hitl=True,
            approval_status="PENDING",
            metrics=metrics,
        )
        logger.info(f"[Worker] Job {job_id} pausado en HITL (esperando aprobación humana).")
        return

    approval_status = values.get("approval_status", "NOT_REQUIRED")
    final_status = (
        TaskStatus.REJECTED if approval_status == "REJECTED" else TaskStatus.COMPLETED
    )

    await update_task_status(
        job_id,
        final_status,
        execution_time_seconds=round(elapsed, 3),
        iterations=values.get("iteration_count", 0),
        requires_hitl=values.get("is_critical", False),
        approval_status=approval_status,
        verdict=values.get("verdict"),
        final_report_markdown=values.get("final_report_markdown", ""),
        metrics=metrics,
    )
    logger.info(f"[Worker] Job {job_id} finalizado con estado {final_status.value} en {elapsed:.2f}s.")


async def run_claim_evaluation_bg(job_id: str, request: ClaimEvaluationRequest) -> None:
    """Ejecuta en segundo plano el grafo multi-agente para evaluar un siniestro."""
    start = time.perf_counter()
    await update_task_status(job_id, TaskStatus.RUNNING)

    try:
        graph = await get_async_graph()
        initial_state = create_initial_state(request)
        config = _build_run_config(job_id, request.claim_type.value, request.policy_code)

        await graph.ainvoke(initial_state, config=config)
        elapsed = time.perf_counter() - start
        await _finalize_from_graph_state(job_id, graph, config, elapsed)

    except Exception as exc:
        elapsed = time.perf_counter() - start
        logger.error(f"[Worker] Error en job {job_id}: {exc}\n{traceback.format_exc()}")
        await update_task_status(
            job_id,
            TaskStatus.FAILED,
            execution_time_seconds=round(elapsed, 3),
            error=str(exc),
        )


async def resume_claim_evaluation_bg(
    job_id: str,
    approved: bool,
    reviewer_notes: str,
    reviewer_id: str,
) -> None:
    """Reanuda desde el Checkpointer una evaluación pausada en el nodo HITL."""
    start = time.perf_counter()
    existing = await get_task_from_storage(job_id) or {}
    claim_type = existing.get("claim_type", "unknown")
    policy_code = existing.get("policy_code", "unknown")

    await update_task_status(job_id, TaskStatus.RUNNING)

    try:
        graph = await get_async_graph()
        config = _build_run_config(job_id, claim_type, policy_code)
        resume_cmd = Command(
            resume={
                "approved": approved,
                "reviewer_notes": reviewer_notes,
                "reviewer_id": reviewer_id,
            }
        )
        await graph.ainvoke(resume_cmd, config=config)
        elapsed = time.perf_counter() - start
        await _finalize_from_graph_state(job_id, graph, config, elapsed)

    except Exception as exc:
        elapsed = time.perf_counter() - start
        logger.error(f"[Worker] Error reanudando job {job_id}: {exc}\n{traceback.format_exc()}")
        await update_task_status(
            job_id,
            TaskStatus.FAILED,
            execution_time_seconds=round(elapsed, 3),
            error=str(exc),
        )
