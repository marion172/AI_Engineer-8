"""
app/agents/claims_analyst.py
============================
Especialista en Liquidación de Siniestros.
Extrae parámetros de franquicia/tope desde los hallazgos de póliza, ejecuta
las herramientas Pydantic (`calculate_deductible_and_payout` y `verify_claim_documentation`)
y deja los resultados estructurados en el estado del grafo.
"""

import asyncio
import json
import logging
import re
from typing import Any, Dict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agents.state import ClaimAgentState, extract_token_usage, get_async_llm
from app.observability import trace_node
from app.tools.claim_tools import (
    calculate_deductible_and_payout,
    verify_claim_documentation,
)

logger = logging.getLogger("insurance_eval.agents.claims_analyst")


class _AnalystExtraction(BaseModel):
    deductible_type: str = Field(default="fixed")
    deductible_value: float = Field(default=350.0)
    min_deductible_usd: float = Field(default=0.0)
    insured_sum_usd: float = Field(default=0.0)
    coverage_limit_usd: float = Field(default=45000.0)
    percentage_base: str = Field(default="damage")
    has_third_party: bool = Field(default=False)
    is_theft_or_fire: bool = Field(default=False)
    is_baggage_issue: bool = Field(default=False)


def _heuristic_params(state: ClaimAgentState) -> _AnalystExtraction:
    """Parámetros de respaldo determinísticos según ramo y relato si el LLM falla."""
    ramo = state["claim_type"]
    desc = state["incident_description"].lower()
    has_third = any(w in desc for w in ["tercero", "otro auto", "otro vehículo", "lindero", "vecino"])
    is_theft_fire = any(w in desc for w in ["robo", "hurto", "incendio", "fuego"])
    is_baggage = any(w in desc for w in ["equipaje", "valija", "maleta", "vuelo"])

    if ramo == "automotor":
        if "cristal" in desc or "parabrisas" in desc or "luneta" in desc:
            return _AnalystExtraction(deductible_type="none", deductible_value=0.0, coverage_limit_usd=1200.0, has_third_party=has_third, is_theft_or_fire=is_theft_fire)
        if has_third:
            d_val = 175.0 if ("denuncia" in str(state["submitted_documents"]).lower() or "tercero" in desc) else 350.0
            return _AnalystExtraction(deductible_type="fixed", deductible_value=d_val, coverage_limit_usd=45000.0, has_third_party=True, is_theft_or_fire=is_theft_fire)
        return _AnalystExtraction(deductible_type="percentage", deductible_value=2.0, min_deductible_usd=500.0, insured_sum_usd=45000.0, coverage_limit_usd=45000.0, percentage_base="insured_sum", is_theft_or_fire=is_theft_fire)

    if ramo == "hogar":
        if any(w in desc for w in ["electrodom", "tension", "tensión", "heladera", "tv", "cortocircuito"]):
            return _AnalystExtraction(deductible_type="percentage", deductible_value=10.0, min_deductible_usd=100.0, coverage_limit_usd=4500.0, percentage_base="damage", has_third_party=has_third, is_theft_or_fire=is_theft_fire)
        return _AnalystExtraction(deductible_type="fixed", deductible_value=200.0, coverage_limit_usd=8000.0, has_third_party=has_third, is_theft_or_fire=is_theft_fire)

    # viajero
    if is_baggage:
        return _AnalystExtraction(deductible_type="none", deductible_value=0.0, coverage_limit_usd=1500.0 if "perdida" in desc or "pérdida" in desc else 300.0, is_baggage_issue=True)
    if "reintegro" in desc and "autoriz" not in desc:
        return _AnalystExtraction(deductible_type="fixed", deductible_value=100.0, coverage_limit_usd=80000.0)
    return _AnalystExtraction(deductible_type="none", deductible_value=0.0, coverage_limit_usd=80000.0)


@trace_node("claims_analyst")
async def claims_analyst_node(state: ClaimAgentState) -> Dict[str, Any]:
    """Calcula franquicias/topes y verifica documentación faltante usando herramientas Pydantic."""
    system_prompt = (
        "Eres un Analista Liquidador de Siniestros. A partir del relato y los hallazgos de póliza, "
        "extrae los parámetros exactos para calcular franquicia y validar documentación.\n"
        "Responde ÚNICAMENTE con un JSON válido con estas claves:\n"
        '{"deductible_type": "fixed|percentage|none", "deductible_value": float, '
        '"min_deductible_usd": float, "insured_sum_usd": float, "coverage_limit_usd": float, '
        '"percentage_base": "damage|insured_sum", "has_third_party": bool, '
        '"is_theft_or_fire": bool, "is_baggage_issue": bool}'
    )

    user_msg = (
        f"Ramo: {state['claim_type']} | Daño estimado: USD {state['estimated_damage_usd']}\n"
        f"Relato: {state['incident_description']}\n"
        f"Hallazgos de póliza:\n{state['policy_findings'][:2000]}"
    )

    prompt_toks = state.get("prompt_tokens", 0)
    comp_toks = state.get("completion_tokens", 0)

    try:
        llm = get_async_llm(temperature=0.0)
        response = await llm.ainvoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_msg)]
        )
        p_t, c_t = extract_token_usage(response)
        prompt_toks += p_t
        comp_toks += c_t
        match = re.search(r"\{.*\}", str(response.content), re.DOTALL)
        if not match:
            raise ValueError("JSON no encontrado")
        params = _AnalystExtraction.model_validate(json.loads(match.group(0)))
    except Exception as exc:
        logger.warning(f"[ClaimsAnalyst] Usando parámetros heurísticos ({exc}).")
        params = _heuristic_params(state)

    # Normalizar valores válidos para DeductibleCalcInput
    d_type = params.deductible_type if params.deductible_type in ("fixed", "percentage", "none") else "fixed"
    if d_type == "percentage" and params.deductible_value > 50.0:
        # Si el LLM devolvió el monto ya calculado en USD (ej. 900) bajo tipo 'percentage', tratar como fijo
        d_type = "fixed"
    p_base = params.percentage_base if params.percentage_base in ("damage", "insured_sum") else "damage"
    cov_limit = params.coverage_limit_usd if params.coverage_limit_usd > 0 else 50000.0

    # Ejecutar ambas herramientas Pydantic en paralelo
    deductible_json, docs_json = await asyncio.gather(
        calculate_deductible_and_payout.ainvoke(
            {
                "estimated_damage_usd": state["estimated_damage_usd"],
                "deductible_type": d_type,
                "deductible_value": params.deductible_value,
                "min_deductible_usd": params.min_deductible_usd,
                "insured_sum_usd": params.insured_sum_usd,
                "coverage_limit_usd": cov_limit,
                "percentage_base": p_base,
            }
        ),
        verify_claim_documentation.ainvoke(
            {
                "ramo": state["claim_type"],
                "submitted_documents": state["submitted_documents"],
                "has_third_party": params.has_third_party,
                "estimated_damage_usd": state["estimated_damage_usd"],
                "is_theft_or_fire": params.is_theft_or_fire,
                "is_baggage_issue": params.is_baggage_issue,
            }
        ),
    )

    deductible_data = json.loads(deductible_json)
    docs_data = json.loads(docs_json)

    return {
        "deductible_analysis": deductible_data,
        "documentation_analysis": docs_data,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "messages": [
            AIMessage(
                content=(
                    f"[ClaimsAnalyst] Franquicia: USD {deductible_data['calculated_deductible_usd']} | "
                    f"Indemnización neta: USD {deductible_data['net_indemnity_usd']} | "
                    f"Documentación faltante: {len(docs_data['missing_documents'])} ítems."
                )
            )
        ],
    }
