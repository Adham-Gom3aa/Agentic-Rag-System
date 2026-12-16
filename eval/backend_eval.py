"""
eval/backend_eval.py  -  Owner: M5

Builds the 3 runners (direct LLM, traditional RAG, agentic RAG) from the real
AppBackend and runs the evaluation. The Evaluation screen calls only this.
"""

from __future__ import annotations

from typing import Optional

from core.contracts import ChatResponse, EvalMode, EvalReport
from core.llm import get_llm
from eval.run_eval import (load_test_questions, run_agentic_rag, run_direct_llm,
                           run_evaluation, run_traditional_rag)

_ALL_MODES = list(EvalMode)


def build_runners(backend) -> dict:
    """The 3 runners, each: runner(question, history, session_id) -> ChatResponse."""
    llm = get_llm()
    agents = backend.supervisor.agents
    tools = backend.tools

    def direct(question, history, session_id) -> ChatResponse:
        return run_direct_llm(llm, question, history, session_id)

    def traditional(question, history, session_id) -> ChatResponse:
        return run_traditional_rag(agents, tools, question, history,
                                   backend.get_settings(), session_id)

    def agentic(question, history, session_id) -> ChatResponse:
        # The backend keeps its own history per session_id (follow-ups work).
        return run_agentic_rag(backend, question, session_id)

    return {EvalMode.DIRECT_LLM: direct,
            EvalMode.TRADITIONAL_RAG: traditional,
            EvalMode.AGENTIC_RAG: agentic}


def get_chunk_fn(backend):
    getter = getattr(backend, "get_chunk", None)

    def get_chunk(chunk_id: str):
        if getter is None:
            return None
        try:
            return getter(chunk_id)
        except Exception:  # noqa: BLE001
            return None

    return get_chunk


def evaluate(backend, modes: Optional[list[EvalMode]] = None) -> EvalReport:
    """Run the evaluation on the real backend."""
    llm = get_llm()
    return run_evaluation(modes or _ALL_MODES, build_runners(backend), llm,
                          get_chunk_fn(backend), model_name=getattr(llm, "model", ""))


__all__ = ["evaluate", "build_runners", "load_test_questions"]