"""
app/agents/policy_rag_agent.py
==============================
Especialista en Pólizas y Coberturas.
Consulta de forma asíncrona el recuperador híbrido (Vectorial + BM25 + Metadatos)
para identificar coberturas aplicables, franquicias, topes, exclusiones y plazos.
"""

import logging
import re
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agents.state import ClaimAgentState, extract_token_usage, get_async_llm
from app.observability import trace_node
from app.tools.policy_tools import search_policy_clauses

logger = logging.getLogger("insurance_eval.agents.policy_rag")


@trace_node("policy_rag_agent")
async def policy_rag_agent_node(state: ClaimAgentState) -> Dict[str, Any]:
    """Recupera cláusulas relevantes vía RAG híbrido y sintetiza el análisis de póliza."""
    claim_type = state["claim_type"]
    policy_code = state["policy_code"]
    incident = state["incident_description"]

    # Dos búsquedas RAG paralelas con filtro de metadatos por ramo:
    # 1) Cobertura, franquicias y topes según el incidente
    # 2) Exclusiones, plazos de denuncia y documentación obligatoria
    q_coverage = f"{policy_code} {claim_type} cobertura franquicia deducible tope {incident[:220]}"
    q_exclusions = f"{policy_code} {claim_type} exclusiones no cubierto plazo denuncia documentacion obligatoria"

    import asyncio
    cov_chunks, excl_chunks = await asyncio.gather(
        search_policy_clauses.ainvoke({"query": q_coverage, "ramo": claim_type, "top_k": 4}),
        search_policy_clauses.ainvoke({"query": q_exclusions, "ramo": claim_type, "top_k": 4}),
    )

    combined_context = f"=== COBERTURAS Y FRANQUICIAS ===\n{cov_chunks}\n\n=== EXCLUSIONES Y REQUISITOS ===\n{excl_chunks}"

    # Extraer secciones citadas desde los encabezados de los chunks
    cited = list(
        dict.fromkeys(
            re.findall(r"Póliza:\s*([^|]+)\|\s*Ramo:\s*[^|]+\|\s*Sección:\s*([^|\n]+)", combined_context)
        )
    )
    cited_sections = [f"{p.strip()} - {s.strip()}" for p, s in cited]

    system_prompt = (
        "Eres un Especialista Senior en Pólizas de Seguro. "
        "Analiza ÚNICAMENTE con base en las cláusulas recuperadas por RAG si el siniestro está cubierto, "
        "qué exclusiones podrían aplicar (ej. alcoholemia, falta de licencia, mora en pagos, "
        "deshabitación >45 días, enfermedad preexistente, denuncia fuera de plazo), "
        "y qué franquicia (fija o porcentual) y tope corresponden.\n"
        "Sé preciso con los montos en USD y cita las secciones recuperadas."
    )

    user_msg = (
        f"Siniestro ramo: {claim_type} | Póliza declarada: {policy_code}\n"
        f"Horas desde el incidente: {state['hours_since_incident']}h | "
        f"Póliza al día: {'Sí' if state['policy_paid_up_to_date'] else 'No'}\n"
        f"Daño estimado: USD {state['estimated_damage_usd']:,.2f}\n"
        f"Relato: {incident}\n\n"
        f"Cláusulas recuperadas vía RAG:\n{combined_context}"
    )

    prompt_toks = state.get("prompt_tokens", 0)
    comp_toks = state.get("completion_tokens", 0)

    try:
        llm = get_async_llm(temperature=0.1)
        response = await llm.ainvoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_msg)]
        )
        p_t, c_t = extract_token_usage(response)
        prompt_toks += p_t
        comp_toks += c_t
        findings = str(response.content)
    except Exception as exc:
        logger.error(f"[PolicyRAGAgent] Error invocando LLM ({exc}), devolviendo contexto RAG directo.")
        findings = f"Cláusulas recuperadas directamente:\n{combined_context[:2500]}"

    return {
        "policy_findings": findings,
        "cited_policy_sections": cited_sections,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "messages": [AIMessage(content=f"[PolicyRAGAgent] Análisis de póliza completado ({len(cited_sections)} secciones citadas).")],
    }
