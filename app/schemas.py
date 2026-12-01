"""
app/schemas.py
==============
Esquemas Pydantic para validación estricta de:
1. Entradas y salidas de la API REST (FastAPI).
2. Entradas y salidas de las herramientas de los agentes.
3. Dictámenes estructurados emitidos por los especialistas y el sintetizador.
"""

from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


# ==============================================================================
# Enumeraciones de Dominio
# ==============================================================================

class ClaimType(str, Enum):
    AUTOMOTOR = "automotor"
    HOGAR = "hogar"
    VIAJERO = "viajero"


class CoverageStatus(str, Enum):
    COVERED = "CUBIERTO"
    PARTIALLY_COVERED = "CUBIERTO_CON_FRANQUICIA"
    PENDING_DOCS = "PENDIENTE_DOCUMENTACION"
    NOT_COVERED = "NO_CUBIERTO"


class TaskStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    REJECTED = "REJECTED"


# ==============================================================================
# Modelos de API REST (Request / Response)
# ==============================================================================

class ClaimEvaluationRequest(BaseModel):
    """Solicitud de evaluación de un siniestro contra una póliza contratada."""

    claim_type: ClaimType = Field(
        ...,
        description="Ramo del siniestro: 'automotor', 'hogar' o 'viajero'.",
        examples=["automotor"],
    )
    policy_code: str = Field(
        ...,
        min_length=3,
        max_length=50,
        description="Código o plan de la póliza contratada (ej. AUTO-TR-2026, HOGAR-PLUS-2026, VIAJE-GLOBAL-2026).",
        examples=["AUTO-TR-2026"],
    )
    incident_description: str = Field(
        ...,
        min_length=15,
        max_length=4000,
        description="Relato detallado del siniestro ocurrido, circunstancias, fecha/hora y daños.",
        examples=[
            "Choque trasero en avenida mientras esperaba el semáforo. El tercero admitió la culpa y tiene seguro vigente."
        ],
    )
    estimated_damage_usd: float = Field(
        default=0.0,
        ge=0.0,
        le=1_000_000.0,
        description="Monto estimado del daño o gasto reclamado en USD.",
        examples=[1800.0],
    )
    hours_since_incident: float = Field(
        default=12.0,
        ge=0.0,
        description="Horas transcurridas desde que ocurrió el siniestro hasta la denuncia.",
        examples=[12.0],
    )
    submitted_documents: List[str] = Field(
        default_factory=list,
        description="Lista de documentos que el asegurado ya presentó junto al reporte.",
        examples=[["formulario de denuncia", "licencia de conducir vigente", "cédula verde", "fotos de los daños"]],
    )
    policy_paid_up_to_date: bool = Field(
        default=True,
        description="Indica si las cuotas de la póliza están al día al momento del siniestro.",
    )
    require_approval: bool = Field(
        default=False,
        description="Fuerza una pausa Human-in-the-Loop (HITL) para aprobación de un liquidador senior.",
    )
    max_iterations: int = Field(
        default=6,
        ge=2,
        le=15,
        description="Límite de iteraciones del Supervisor para evitar bucles infinitos.",
    )

    @field_validator("policy_code")
    @classmethod
    def normalize_policy_code(cls, v: str) -> str:
        return v.strip().upper()


class ClaimTaskResponse(BaseModel):
    """Respuesta inmediata (HTTP 202) al encolar una evaluación de siniestro."""

    job_id: str
    status: TaskStatus
    claim_type: ClaimType
    policy_code: str
    created_at: str
    message: str


class ApprovalRequest(BaseModel):
    """Payload para aprobar o rechazar una evaluación pausada en HITL."""

    approved: bool = Field(
        ...,
        description="True para aprobar la liquidación/dictamen, False para rechazar.",
    )
    reviewer_notes: str = Field(
        default="",
        max_length=1000,
        description="Observaciones del liquidador humano.",
    )
    reviewer_id: str = Field(
        default="liquidador-senior",
        min_length=2,
        max_length=100,
    )


class ClaimFinalVerdict(BaseModel):
    """Dictamen final estructurado y validado con Pydantic."""

    is_covered: bool = Field(..., description="Indica si el evento tiene cobertura bajo la póliza.")
    coverage_status: CoverageStatus = Field(..., description="Estado resolutivo de la cobertura.")
    coverage_reasoning: str = Field(..., description="Fundamento técnico y cláusulas aplicables.")
    applicable_deductible_usd: float = Field(
        ..., ge=0.0, description="Franquicia o deducible aplicable en USD."
    )
    coverage_limit_usd: Optional[float] = Field(
        default=None, ge=0.0, description="Tope máximo de cobertura aplicable en USD."
    )
    estimated_payout_usd: float = Field(
        ..., ge=0.0, description="Indemnización neta estimada tras descontar franquicia y aplicar topes."
    )
    missing_documents: List[str] = Field(
        default_factory=list, description="Documentación obligatoria faltante para liquidar."
    )
    submitted_documents_verified: List[str] = Field(
        default_factory=list, description="Documentación presentada que cumple requisitos."
    )
    exclusions_triggered: List[str] = Field(
        default_factory=list, description="Exclusiones de póliza detectadas (si las hubiera)."
    )
    next_steps: List[str] = Field(
        default_factory=list, description="Pasos recomendados para el asegurado o liquidador."
    )
    cited_policy_sections: List[str] = Field(
        default_factory=list, description="Secciones/fuentes de póliza recuperadas vía RAG."
    )

    @field_validator(
        "missing_documents",
        "submitted_documents_verified",
        "exclusions_triggered",
        "next_steps",
        "cited_policy_sections",
        mode="before",
    )
    @classmethod
    def coerce_str_to_list(cls, v: Any) -> Any:
        if isinstance(v, str):
            return [v] if v.strip() else []
        return v


class ClaimTaskDetailResponse(BaseModel):
    """Estado detallado y resultado de una evaluación consultada vía GET."""

    job_id: str
    status: TaskStatus
    claim_type: Optional[str] = None
    policy_code: Optional[str] = None
    created_at: str
    updated_at: Optional[str] = None
    execution_time_seconds: Optional[float] = None
    iterations: int = 0
    requires_hitl: bool = False
    approval_status: str = "NOT_REQUIRED"
    verdict: Optional[ClaimFinalVerdict] = None
    final_report_markdown: Optional[str] = None
    metrics: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


# ==============================================================================
# Modelos Pydantic para Herramientas de Agentes y Salidas Estructuradas
# ==============================================================================

class PolicySearchInput(BaseModel):
    """Esquema de entrada validado para la herramienta de búsqueda RAG en pólizas."""

    query: str = Field(
        ...,
        min_length=3,
        description="Consulta técnica sobre coberturas, franquicias, exclusiones o requisitos.",
    )
    ramo: Optional[Literal["automotor", "hogar", "viajero", "general"]] = Field(
        default=None,
        description="Filtro opcional de metadatos por ramo de seguro.",
    )
    top_k: int = Field(default=5, ge=1, le=10, description="Cantidad de fragmentos a recuperar.")


class DeductibleCalcInput(BaseModel):
    """Esquema de entrada para calcular franquicia e indemnización neta."""

    estimated_damage_usd: float = Field(..., ge=0.0, description="Daño estimado en USD.")
    deductible_type: Literal["fixed", "percentage", "none"] = Field(
        ..., description="Tipo de franquicia: 'fixed', 'percentage' o 'none'."
    )
    deductible_value: float = Field(
        ..., ge=0.0, description="Valor fijo en USD o porcentaje (ej. 10 para 10%)."
    )
    min_deductible_usd: float = Field(
        default=0.0, ge=0.0, description="Franquicia mínima en USD cuando es porcentual."
    )
    insured_sum_usd: float = Field(
        default=0.0, ge=0.0, description="Suma asegurada de referencia (si aplica % sobre suma)."
    )
    coverage_limit_usd: float = Field(
        default=100000.0, gt=0.0, description="Tope máximo de indemnización de la cobertura."
    )
    percentage_base: Literal["damage", "insured_sum"] = Field(
        default="damage",
        description="Base sobre la cual se calcula el porcentaje de franquicia.",
    )


class DeductibleCalcOutput(BaseModel):
    """Resultado validado del cálculo de franquicia e indemnización."""

    estimated_damage_usd: float
    calculated_deductible_usd: float
    coverage_limit_usd: float
    net_indemnity_usd: float
    damage_exceeds_deductible: bool
    explanation: str


class DocChecklistInput(BaseModel):
    """Esquema de entrada para validar documentación presentada contra la requerida."""

    ramo: Literal["automotor", "hogar", "viajero"] = Field(
        ..., description="Ramo del siniestro."
    )
    submitted_documents: List[str] = Field(
        default_factory=list, description="Documentos presentados por el asegurado."
    )
    has_third_party: bool = Field(
        default=False, description="Si hubo terceros involucrados (aplica a choque o linderos)."
    )
    estimated_damage_usd: float = Field(
        default=0.0, ge=0.0, description="Monto estimado del daño."
    )
    is_theft_or_fire: bool = Field(
        default=False, description="Si el siniestro involucra robo, hurto o incendio."
    )
    is_baggage_issue: bool = Field(
        default=False, description="Si es demora o pérdida de equipaje (viajero)."
    )


class DocChecklistOutput(BaseModel):
    """Resultado de verificación documental."""

    required_documents: List[str]
    matched_documents: List[str]
    missing_documents: List[str]
    completeness_pct: float
    is_complete: bool


class SupervisorDecision(BaseModel):
    """Decisión estructurada del Supervisor sobre el próximo paso del grafo."""

    next_agent: Literal["policy_rag_agent", "claims_analyst", "human_approval", "synthesizer"]
    reasoning: str = Field(..., description="Justificación breve de la delegación.")
