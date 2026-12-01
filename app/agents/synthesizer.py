"""
app/agents/synthesizer.py
=========================
Nodo Sintetizador Final.
Consolida los hallazgos de RAG, los cálculos determinísticos de franquicia,
el control documental y la decisión HITL (si aplicó) en un `ClaimFinalVerdict`
validado con Pydantic y un informe ejecutivo en Markdown.
"""

import json
import logging
import re
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agents.state import ClaimAgentState, extract_token_usage, get_async_llm
from app.observability import trace_node
from app.schemas import ClaimFinalVerdict, CoverageStatus

logger = logging.getLogger("insurance_eval.agents.synthesizer")


def _build_fallback_verdict(state: ClaimAgentState) -> ClaimFinalVerdict:
    """Construye un dictamen determinístico validado si el LLM no devuelve JSON válido."""
    ded = state.get("deductible_analysis", {})
    docs = state.get("documentation_analysis", {})
    missing = list(docs.get("missing_documents", []))
    matched = list(docs.get("matched_documents", []))
    deductible_usd = float(ded.get("calculated_deductible_usd", 0.0))
    net_usd = float(ded.get("net_indemnity_usd", 0.0))
    limit_usd = float(ded.get("coverage_limit_usd", 0.0)) or None

    exclusions: List[str] = []
    if not state.get("policy_paid_up_to_date", True):
        exclusions.append("Póliza con mora / cuotas impagas al momento del siniestro.")
    max_hours = 48.0 if state["claim_type"] == "viajero" else 72.0
    if state.get("hours_since_incident", 0.0) > max_hours:
        exclusions.append(f"Denuncia fuera del plazo límite de {int(max_hours)} horas.")

    is_covered = len(exclusions) == 0
    if not is_covered:
        cov_status = CoverageStatus.NOT_COVERED
        net_usd = 0.0
    elif missing:
        cov_status = CoverageStatus.PENDING_DOCS
    elif deductible_usd > 0:
        cov_status = CoverageStatus.PARTIALLY_COVERED
    else:
        cov_status = CoverageStatus.COVERED

    return ClaimFinalVerdict(
        is_covered=is_covered,
        coverage_status=cov_status,
        coverage_reasoning=state.get("policy_findings", "")[:800] or "Evaluación basada en cláusulas de póliza.",
        applicable_deductible_usd=deductible_usd,
        coverage_limit_usd=limit_usd,
        estimated_payout_usd=net_usd,
        missing_documents=missing,
        submitted_documents_verified=matched,
        exclusions_triggered=exclusions,
        next_steps=(
            ["Presentar la documentación faltante dentro de los próximos 10 días hábiles."]
            if (is_covered and missing)
            else ["Proceder con la orden de liquidación." if is_covered else "Notificar rechazo fundamentado al asegurado."]
        ),
        cited_policy_sections=state.get("cited_policy_sections", []),
    )


def _format_markdown_report(state: ClaimAgentState, verdict: ClaimFinalVerdict) -> str:
    """Genera un informe claro y legible en Markdown a partir del dictamen Pydantic."""
    status_badge = " CUBIERTO" if verdict.is_covered else " NO CUBIERTO"
    docs_missing_md = (
        "\n".join(f"-  {d}" for d in verdict.missing_documents)
        if verdict.missing_documents
        else "-  Documentación obligatoria completa."
    )
    docs_ok_md = (
        "\n".join(f"-  {d}" for d in verdict.submitted_documents_verified)
        if verdict.submitted_documents_verified
        else "- Ninguno verificado."
    )
    excl_md = (
        "\n".join(f"-  {e}" for e in verdict.exclusions_triggered)
        if verdict.exclusions_triggered
        else "- Sin exclusiones aplicables."
    )
    steps_md = "\n".join(f"{i}. {s}" for i, s in enumerate(verdict.next_steps, start=1))
    sources_md = "\n".join(f"- `{s}`" for s in verdict.cited_policy_sections) or "- Condiciones generales."

    return (
        f"# Dictamen de Evaluación de Siniestro\n\n"
        f"- **Póliza:** `{state['policy_code']}` (Ramo: `{state['claim_type']}`)\n"
        f"- **Resolución:** {status_badge} (`{verdict.coverage_status.value}`)\n"
        f"- **Daño Estimado:** USD {state['estimated_damage_usd']:,.2f}\n"
        f"- **Franquicia Aplicable:** USD {verdict.applicable_deductible_usd:,.2f}\n"
        f"- **Indemnización Neta Estimada:** USD {verdict.estimated_payout_usd:,.2f}\n\n"
        f"## Fundamento Técnico\n{verdict.coverage_reasoning}\n\n"
        f"## Exclusiones Detectadas\n{excl_md}\n\n"
        f"## Documentación Verificada\n{docs_ok_md}\n\n"
        f"## Documentación Faltante\n{docs_missing_md}\n\n"
        f"## Próximos Pasos\n{steps_md}\n\n"
        f"## Cláusulas Citadas (RAG)\n{sources_md}\n"
    )


@trace_node("synthesizer")
async def synthesizer_node(state: ClaimAgentState) -> Dict[str, Any]:
    """Produce el dictamen final estructurado (Pydantic) y el reporte Markdown."""
    ded = state.get("deductible_analysis", {})
    docs = state.get("documentation_analysis", {})

    system_prompt = (
        "Eres el Director de Dictámenes de Siniestros. Debes emitir el dictamen final en JSON "
        "estricto respetando exactamente los cálculos y análisis previos.\n"
        "REGLAS CRÍTICAS:\n"
        "- Si la póliza NO está al día, o hay una exclusión (ej. alcoholemia, falta de licencia, "
        "vivienda deshabitada >45 días, enfermedad preexistente, denuncia fuera de plazo sin justificación), "
        "is_covered=false, coverage_status='NO_CUBIERTO', estimated_payout_usd=0.\n"
        "- Si está cubierto pero missing_documents NO está vacío, coverage_status='PENDIENTE_DOCUMENTACION'.\n"
        "- Si está cubierto, documentación completa y franquicia > 0, coverage_status='CUBIERTO_CON_FRANQUICIA'.\n"
        "- Si está cubierto, documentación completa y franquicia == 0, coverage_status='CUBIERTO'.\n\n"
        "Devuelve ÚNICAMENTE un JSON válido con las claves:\n"
        '{"is_covered": bool, "coverage_status": "CUBIERTO|CUBIERTO_CON_FRANQUICIA|PENDIENTE_DOCUMENTACION|NO_CUBIERTO", '
        '"coverage_reasoning": str, "applicable_deductible_usd": float, "coverage_limit_usd": float|null, '
        '"estimated_payout_usd": float, "missing_documents": [str], "submitted_documents_verified": [str], '
        '"exclusions_triggered": [str], "next_steps": [str], "cited_policy_sections": [str]}'
    )

    user_msg = (
        f"Póliza: {state['policy_code']} | Ramo: {state['claim_type']}\n"
        f"Póliza al día: {state['policy_paid_up_to_date']} | Horas desde incidente: {state['hours_since_incident']}\n"
        f"Relato: {state['incident_description']}\n"
        f"Notas HITL: {state.get('reviewer_notes') or 'N/A'}\n\n"
        f"Hallazgos RAG de póliza:\n{state.get('policy_findings', '')}\n\n"
        f"Cálculo de franquicia:\n{json.dumps(ded, ensure_ascii=False)}\n\n"
        f"Control documental:\n{json.dumps(docs, ensure_ascii=False)}\n\n"
        f"Secciones citadas:\n{state.get('cited_policy_sections', [])}"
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
            raise ValueError("No se encontró JSON en la respuesta del sintetizador.")
        verdict = ClaimFinalVerdict.model_validate(json.loads(match.group(0)))

        # Asegurar consistencia con cálculo determinístico si el evento está cubierto
        if verdict.is_covered and ded:
            verdict.applicable_deductible_usd = float(ded.get("calculated_deductible_usd", verdict.applicable_deductible_usd))
            verdict.estimated_payout_usd = float(ded.get("net_indemnity_usd", verdict.estimated_payout_usd))
        if not verdict.is_covered:
            verdict.estimated_payout_usd = 0.0
        if not verdict.cited_policy_sections:
            verdict.cited_policy_sections = state.get("cited_policy_sections", [])
    except Exception as exc:
        logger.warning(f"[Synthesizer] Usando dictamen de respaldo validado ({exc}).")
        verdict = _build_fallback_verdict(state)

    report_md = _format_markdown_report(state, verdict)

    return {
        "verdict": verdict.model_dump(),
        "final_report_markdown": report_md,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "messages": [AIMessage(content=f"[Synthesizer] Dictamen emitido: {verdict.coverage_status.value}")],
    }
