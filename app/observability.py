"""
app/observability.py
====================
Capa de observabilidad integral con LangSmith.
Registra trazas completas de cada nodo del grafo, latencias, tokens consumidos
y costo estimado por evaluación.
"""

import functools
import inspect
import logging
import os
import time
from typing import Any, Callable, Dict, Optional

from app.config import settings

logger = logging.getLogger("insurance_eval.observability")


def setup_observability() -> Dict[str, Any]:
    """
    Configura LangSmith a partir de `settings`.
    """
    if settings.langchain_tracing_v2:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
        os.environ["LANGCHAIN_ENDPOINT"] = settings.langchain_endpoint
        if settings.langchain_api_key and settings.langchain_api_key != "langsmith_api_key":
            os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
    else:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    langsmith_ready = bool(
        settings.langchain_tracing_v2
        and settings.langchain_api_key
        and settings.langchain_api_key != "langsmith_api_key"
    )

    if langsmith_ready:
        logger.info(
            f"[Observability] LangSmith ACTIVO en proyecto '{settings.langchain_project}'."
        )
    else:
        logger.warning(
            "[Observability] LangSmith sin API key válida. Configura LANGCHAIN_API_KEY en .env."
        )

    return {
        "langsmith_active": langsmith_ready,
        "langsmith_project": settings.langchain_project,
    }


def trace_node(node_name: Optional[str] = None):
    """Decorador asíncrono/síncrono para medir latencia y loguear trazas de nodos."""

    def decorator(func: Callable):
        name = node_name or func.__name__

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            start = time.perf_counter()
            logger.info(f"[TRACE START] Nodo '{name}'")
            try:
                res = await func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                logger.info(f"[TRACE END] Nodo '{name}' completado en {elapsed:.3f}s")
                return res
            except Exception as exc:
                elapsed = time.perf_counter() - start
                logger.error(f"[TRACE ERROR] Nodo '{name}' falló en {elapsed:.3f}s: {exc}")
                raise

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            start = time.perf_counter()
            logger.info(f"[TRACE START] '{name}'")
            try:
                res = func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                logger.info(f"[TRACE END] '{name}' completado en {elapsed:.3f}s")
                return res
            except Exception as exc:
                elapsed = time.perf_counter() - start
                logger.error(f"[TRACE ERROR] '{name}' falló en {elapsed:.3f}s: {exc}")
                raise

        return async_wrapper if inspect.iscoroutinefunction(func) else sync_wrapper

    return decorator


def calculate_estimated_cost(prompt_tokens: int, completion_tokens: int, model: str) -> float:
    """Estima el costo en USD según tarifas de referencia del modelo configurado."""
    rates = {
        "gpt-4o-mini": {"prompt": 0.15 / 1_000_000, "completion": 0.60 / 1_000_000},
        "gpt-4o": {"prompt": 2.50 / 1_000_000, "completion": 10.00 / 1_000_000},
    }
    if ":free" in model:
        return 0.0
    pricing = rates.get(model, {"prompt": 0.0, "completion": 0.0})
    return round((prompt_tokens * pricing["prompt"]) + (completion_tokens * pricing["completion"]), 6)
