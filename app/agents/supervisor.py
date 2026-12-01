"""
app/agents/supervisor.py
========================
Nodo Supervisor asíncrono del grafo multi-agente.
Coordina el orden de ejecución entre los especialistas (`policy_rag_agent`,
`claims_analyst`), el punto de control humano (`human_approval`) y el
sintetizador final (`synthesizer`), aplicando límites estrictos de iteración.
"""

import json
import logging
import re
from typing import Any, Dict

from langchain_core.messages import AIMessage, SystemMessage

from app.agents.state import ClaimAgentState, extract_token_usage, get_async_llm
from app.observability import trace_node
from app.schemas import SupervisorDecision

logger = logging.getLogger("insurance_eval.agents.supervisor")


def _parse_supervisor_json(text: str) -> SupervisorDecision:
    """Extrae y valida con Pydantic la decisión del Supervisor desde texto o JSON."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        data = json.loads(match.group(0))
        return SupervisorDecision.model_validate(data)
    raise ValueError("No se encontró JSON válido en la respuesta del Supervisor.")


@trace_node("supervisor")
async def supervisor_node(state: ClaimAgentState) -> Dict[str, Any]:
    """Evalúa el progreso actual del expediente y decide el próximo agente."""
    iteration = state.get("iteration_count", 0) + 1
    max_iter = state.get("max_iterations", 6)

    has_policy = bool(state.get("policy_findings"))
    has_analysis = bool(state.get("deductible_analysis")) and bool(
        state.get("documentation_analysis")
    )
    is_critical = state.get("is_critical", False)
    approval_status = state.get("approval_status", "NOT_REQUIRED")

    # Salvaguarda de límite de iteraciones
    if iteration >= max_iter:
        target = "human_approval" if (is_critical and approval_status == "PENDING") else "synthesizer"
        logger.warning(f"[Supervisor] Límite de iteraciones ({max_iter}) alcanzado -> '{target}'.")
        return {
            "next_agent": target,
            "iteration_count": iteration,
            "messages": [AIMessage(content=f"[Supervisor] Límite alcanzado; derivando a {target}.")],
        }

    system_prompt = (
        "Eres el Supervisor de Liquidación de Siniestros de una aseguradora. "
        "Debes orquestar el análisis delegando al siguiente especialista según lo que falte:\n"
        "1. 'policy_rag_agent': si aún no se consultaron las cláusulas de la póliza vía RAG.\n"
        "2. 'claims_analyst': si ya hay hallazgos de póliza pero falta calcular franquicia o verificar documentación.\n"
        "3. 'human_approval': si ya están ambos análisis, el caso es crítico y approval_status es 'PENDING'.\n"
        "4. 'synthesizer': cuando todo está completo y listo para emitir el dictamen final.\n\n"
        "Responde ÚNICAMENTE con un JSON válido: "
        '{"next_agent": "<opcion>", "reasoning": "<explicación breve>"}'
    )

    status_summary = (
        f"Iteración: {iteration}/{max_iter}\n"
        f"- Ramo: {state.get('claim_type')} | Póliza: {state.get('policy_code')}\n"
        f"- Hallazgos RAG de póliza completados: {'SÍ' if has_policy else 'NO'}\n"
        f"- Análisis de franquicias y documentación completado: {'SÍ' if has_analysis else 'NO'}\n"
        f"- Caso crítico (requiere HITL): {'SÍ' if is_critical else 'NO'} (estado={approval_status})"
    )

    prompt_toks = state.get("prompt_tokens", 0)
    comp_toks = state.get("completion_tokens", 0)

    try:
        llm = get_async_llm(temperature=0.0)
        response = await llm.ainvoke(
            [
                SystemMessage(content=system_prompt),
                AIMessage(content=status_summary),
            ]
        )
        p_t, c_t = extract_token_usage(response)
        prompt_toks += p_t
        comp_toks += c_t
        decision = _parse_supervisor_json(str(response.content))
        next_agent = decision.next_agent
        reasoning = decision.reasoning
    except Exception as exc:
        logger.warning(f"[Supervisor] Fallback determinístico por error de parseo/LLM ({exc}).")
        if not has_policy:
            next_agent = "policy_rag_agent"
            reasoning = "Se requiere consultar primero las cláusulas de la póliza vía RAG."
        elif not has_analysis:
            next_agent = "claims_analyst"
            reasoning = "Se requiere calcular franquicias y validar documentación."
        elif is_critical and approval_status == "PENDING":
            next_agent = "human_approval"
            reasoning = "El siniestro supera el umbral crítico y requiere aprobación humana."
        else:
            next_agent = "synthesizer"
            reasoning = "Análisis completo; derivando a síntesis del dictamen final."

    # Guardrail: evitar delegar a un especialista si ya completó su trabajo o saltar HITL pendiente
    if next_agent == "policy_rag_agent" and has_policy:
        next_agent = "claims_analyst" if not has_analysis else "synthesizer"
    if next_agent == "claims_analyst" and has_analysis:
        next_agent = "human_approval" if (is_critical and approval_status == "PENDING") else "synthesizer"
    if next_agent == "synthesizer" and is_critical and approval_status == "PENDING":
        next_agent = "human_approval"

    logger.info(f"[Supervisor] Iteración {iteration}: -> {next_agent} ({reasoning})")
    return {
        "next_agent": next_agent,
        "iteration_count": iteration,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "messages": [AIMessage(content=f"[Supervisor -> {next_agent}] {reasoning}")],
    }
