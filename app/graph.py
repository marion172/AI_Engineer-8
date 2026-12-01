"""
app/graph.py
============
Definición del grafo LangGraph con Supervisor, Especialistas, HITL y
Checkpointer asíncrono persistente (`AsyncSqliteSaver`) para garantizar que
las evaluaciones y conversaciones sobrevivan a reinicios del servidor.
"""

import logging
from pathlib import Path
from typing import Literal, Optional

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from app.agents.claims_analyst import claims_analyst_node
from app.agents.hitl import human_approval_node
from app.agents.policy_rag_agent import policy_rag_agent_node
from app.agents.state import ClaimAgentState
from app.agents.supervisor import supervisor_node
from app.agents.synthesizer import synthesizer_node
from app.config import settings

logger = logging.getLogger("insurance_eval.graph")

_COMPILED_GRAPH = None
_CHECKPOINTER: Optional[AsyncSqliteSaver] = None
_SQLITE_CONN: Optional[aiosqlite.Connection] = None


def supervisor_router(
    state: ClaimAgentState,
) -> Literal["policy_rag_agent", "claims_analyst", "human_approval", "synthesizer"]:
    """Ruteo condicional desde el nodo Supervisor hacia el especialista adecuado."""
    next_step = state.get("next_agent", "policy_rag_agent")
    if next_step in ("policy_rag_agent", "claims_analyst", "human_approval", "synthesizer"):
        return next_step  # type: ignore[return-value]
    return "policy_rag_agent"


def hitl_router(state: ClaimAgentState) -> Literal["synthesizer", "end"]:
    """Ruteo posterior a la intervención humana (HITL)."""
    if state.get("approval_status") == "REJECTED":
        return "end"
    return "synthesizer"


def build_claims_graph() -> StateGraph:
    """Construye la topología del grafo multi-agente."""
    workflow = StateGraph(ClaimAgentState)

    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("policy_rag_agent", policy_rag_agent_node)
    workflow.add_node("claims_analyst", claims_analyst_node)
    workflow.add_node("human_approval", human_approval_node)
    workflow.add_node("synthesizer", synthesizer_node)

    workflow.add_edge(START, "supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        supervisor_router,
        {
            "policy_rag_agent": "policy_rag_agent",
            "claims_analyst": "claims_analyst",
            "human_approval": "human_approval",
            "synthesizer": "synthesizer",
        },
    )

    workflow.add_edge("policy_rag_agent", "supervisor")
    workflow.add_edge("claims_analyst", "supervisor")

    workflow.add_conditional_edges(
        "human_approval",
        hitl_router,
        {
            "synthesizer": "synthesizer",
            "end": END,
        },
    )

    workflow.add_edge("synthesizer", END)
    return workflow


async def get_async_graph():
    """
    Inicializa y retorna el grafo compilado con `AsyncSqliteSaver` persistente.
    De esta manera, los checkpoints sobreviven a reinicios del servidor.
    """
    global _COMPILED_GRAPH, _CHECKPOINTER, _SQLITE_CONN

    if _COMPILED_GRAPH is not None:
        return _COMPILED_GRAPH

    db_path = Path(settings.checkpoint_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    _SQLITE_CONN = await aiosqlite.connect(str(db_path))
    _CHECKPOINTER = AsyncSqliteSaver(_SQLITE_CONN)
    await _CHECKPOINTER.setup()

    workflow = build_claims_graph()
    _COMPILED_GRAPH = workflow.compile(checkpointer=_CHECKPOINTER)
    logger.info(f"[Graph] Grafo compilado con AsyncSqliteSaver persistente en '{db_path}'.")
    return _COMPILED_GRAPH


async def close_async_graph() -> None:
    """Cierra limpiamente la conexión SQLite del checkpointer al apagar la API."""
    global _COMPILED_GRAPH, _CHECKPOINTER, _SQLITE_CONN
    if _SQLITE_CONN is not None:
        await _SQLITE_CONN.close()
        _SQLITE_CONN = None
    _CHECKPOINTER = None
    _COMPILED_GRAPH = None
