"""
app/agents/hitl.py
==================
Nodo Human-in-the-Loop (HITL) usando `interrupt` nativo de LangGraph.
Pausa el grafo cuando el siniestro supera el umbral de monto crítico o cuando
se solicita explícitamente revisión humana, persistiendo el estado en el Checkpointer.
"""

import logging
from typing import Any, Dict

from langchain_core.messages import AIMessage
from langgraph.types import interrupt

from app.agents.state import ClaimAgentState
from app.observability import trace_node

logger = logging.getLogger("insurance_eval.agents.hitl")


@trace_node("human_approval")
async def human_approval_node(state: ClaimAgentState) -> Dict[str, Any]:
    """Interrumpe la ejecución hasta recibir aprobación o rechazo de un liquidador."""
    deductible_info = state.get("deductible_analysis", {})
    payload = {
        "message": "Siniestro crítico: requiere autorización de Liquidador Senior antes de emitir dictamen.",
        "claim_type": state.get("claim_type"),
        "policy_code": state.get("policy_code"),
        "estimated_damage_usd": state.get("estimated_damage_usd"),
        "net_indemnity_usd": deductible_info.get("net_indemnity_usd", 0.0),
    }

    logger.info(
        f"[HITL] Pausando ejecución para aprobación humana (daño=USD {payload['estimated_damage_usd']})."
    )
    decision = interrupt(payload)

    approved = bool(decision.get("approved", False)) if isinstance(decision, dict) else False
    notes = str(decision.get("reviewer_notes", "")) if isinstance(decision, dict) else ""
    reviewer = str(decision.get("reviewer_id", "liquidador")) if isinstance(decision, dict) else "liquidador"

    new_status = "APPROVED" if approved else "REJECTED"
    logger.info(f"[HITL] Resolución recibida de {reviewer}: {new_status}")

    return {
        "approval_status": new_status,
        "reviewer_notes": f"[{reviewer}] {notes}".strip(),
        "messages": [AIMessage(content=f"[HITL] Decisión de {reviewer}: {new_status}. {notes}")],
    }
