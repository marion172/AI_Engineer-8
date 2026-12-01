"""
app/agents/state.py
===================
Esquema de estado compartido (`ClaimAgentState`) para el grafo LangGraph
y fábrica del cliente LLM asíncrono configurado desde `settings`.
"""

from typing import Annotated, Any, Dict, List, Optional, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages

from app.config import settings
from app.schemas import ClaimEvaluationRequest


class ClaimAgentState(TypedDict):
    """Estado compartido que fluye entre Supervisor, Especialistas, HITL y Síntesis."""

    # Historial de mensajes del grafo
    messages: Annotated[List[BaseMessage], add_messages]

    # Datos estructurados del siniestro recibido por la API
    claim_type: str
    policy_code: str
    incident_description: str
    estimated_damage_usd: float
    hours_since_incident: float
    submitted_documents: List[str]
    policy_paid_up_to_date: bool

    # Control de orquestación del Supervisor
    next_agent: str
    iteration_count: int
    max_iterations: int

    # Hallazgos acumulados de los especialistas
    policy_findings: str
    cited_policy_sections: List[str]
    deductible_analysis: Dict[str, Any]
    documentation_analysis: Dict[str, Any]

    # Control Human-in-the-Loop (HITL)
    is_critical: bool
    approval_status: str  # NOT_REQUIRED | PENDING | APPROVED | REJECTED
    reviewer_notes: str

    # Salida final validada con Pydantic (serializada como dict) y reporte Markdown
    verdict: Optional[Dict[str, Any]]
    final_report_markdown: str

    # Métricas de observabilidad
    prompt_tokens: int
    completion_tokens: int


def create_initial_state(request: ClaimEvaluationRequest) -> ClaimAgentState:
    """Inicializa el estado del grafo a partir de un `ClaimEvaluationRequest` validado."""
    is_critical = (
        request.require_approval
        or request.estimated_damage_usd >= settings.hitl_amount_threshold_usd
    )
    summary_prompt = (
        f"Evaluar siniestro ramo '{request.claim_type.value}' bajo póliza '{request.policy_code}'. "
        f"Daño estimado: USD {request.estimated_damage_usd:,.2f}. "
        f"Horas desde el hecho: {request.hours_since_incident}. "
        f"Póliza al día: {'Sí' if request.policy_paid_up_to_date else 'No'}. "
        f"Relato: {request.incident_description}. "
        f"Documentación adjunta: {request.submitted_documents}."
    )
    return ClaimAgentState(
        messages=[HumanMessage(content=summary_prompt)],
        claim_type=request.claim_type.value,
        policy_code=request.policy_code,
        incident_description=request.incident_description,
        estimated_damage_usd=request.estimated_damage_usd,
        hours_since_incident=request.hours_since_incident,
        submitted_documents=list(request.submitted_documents),
        policy_paid_up_to_date=request.policy_paid_up_to_date,
        next_agent="policy_rag_agent",
        iteration_count=0,
        max_iterations=request.max_iterations,
        policy_findings="",
        cited_policy_sections=[],
        deductible_analysis={},
        documentation_analysis={},
        is_critical=is_critical,
        approval_status="PENDING" if is_critical else "NOT_REQUIRED",
        reviewer_notes="",
        verdict=None,
        final_report_markdown="",
        prompt_tokens=0,
        completion_tokens=0,
    )


def get_async_llm(temperature: Optional[float] = None) -> ChatOpenAI:
    """
    Construye el cliente ChatOpenAI asíncrono usando exclusivamente variables de entorno.
    Compatible con OpenAI, OpenRouter o cualquier endpoint OpenAI-compatible.
    """
    kwargs: Dict[str, Any] = {
        "model": settings.openai_model,
        "api_key": settings.openai_api_key,
        "temperature": settings.llm_temperature if temperature is None else temperature,
        "timeout": 45.0,
        "max_retries": 2,
    }
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return ChatOpenAI(**kwargs)


def extract_token_usage(response: Any) -> tuple[int, int]:
    """Extrae tokens de entrada y salida de la respuesta de LangChain si están disponibles."""
    meta = getattr(response, "usage_metadata", None) or {}
    if isinstance(meta, dict) and meta:
        return int(meta.get("input_tokens", 0)), int(meta.get("output_tokens", 0))
    resp_meta = getattr(response, "response_metadata", None) or {}
    token_usage = resp_meta.get("token_usage", {})
    if isinstance(token_usage, dict):
        return int(token_usage.get("prompt_tokens", 0)), int(token_usage.get("completion_tokens", 0))
    return 0, 0
