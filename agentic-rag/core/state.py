"""
core/state.py  -  Owner: M1

Helpers for creating and updating SharedState (the class itself lives in
core/contracts.py). Only the Supervisor calls apply_result / record_event.

    state = new_state(session_id, "Can I stack +2 cards in UNO?", history, settings)
    result = router.run(state)
    record_event(state, result)
    apply_result(state, result)
"""

from __future__ import annotations

from typing import Optional

from core.contracts import (AgentName, AgentResult, Answer, Event, Grade, Message, Plan,
                            RerankResult, RetrievalResult, RetrievalSettings, RewriteResult,
                            RouteDecision, SharedState, Status, Verification, new_id, now)

# Which output class each agent must return. The Supervisor checks this.
EXPECTED_OUTPUT = {
    AgentName.ROUTER: RouteDecision,
    AgentName.PLANNER: Plan,
    AgentName.REWRITER: RewriteResult,
    AgentName.RETRIEVER: RetrievalResult,
    AgentName.RERANKER: RerankResult,
    AgentName.GRADER: Grade,
    AgentName.GENERATOR: Answer,
    AgentName.VERIFIER: Verification,
}


def new_state(session_id: str, question: str, history: Optional[list[Message]] = None,
              settings: Optional[RetrievalSettings] = None) -> SharedState:
    """Start a fresh run for one user question."""
    return SharedState(
        run_id=new_id("run_"),
        session_id=session_id,
        question=question.strip(),
        history=list(history or []),
        settings=settings or RetrievalSettings(),
    )


def record_event(state: SharedState, result: AgentResult, details: Optional[dict] = None) -> Event:
    """Add one line to the Agent Activity log and count the call."""
    state.agent_calls += 1
    event = Event(
        order=len(state.events) + 1,
        agent=result.agent,
        status=result.status,
        summary=result.summary,
        started_at=now() - result.duration_ms / 1000,
        duration_ms=result.duration_ms,
        retrieval_round=state.retrieval_round,
        details=details or {},
        error=result.error,
    )
    state.events.append(event)
    if result.error:
        state.errors.append(f"{result.agent.value}: {result.error}")
    if result.tokens_used:
        state.total_tokens += result.tokens_used
    return event


def apply_result(state: SharedState, result: AgentResult) -> bool:
    """Copy an agent's output into its own SharedState fields.
    Returns False (and records an error) if the output is missing or the wrong type."""
    if result.status != Status.OK or result.output is None:
        return False
    expected = EXPECTED_OUTPUT.get(result.agent)
    out = result.output
    if expected and not isinstance(out, expected):
        state.errors.append(f"{result.agent.value}: returned {type(out).__name__}, "
                            f"expected {expected.__name__}")
        return False

    if result.agent == AgentName.ROUTER:
        state.route = out
    elif result.agent == AgentName.PLANNER:
        state.plan = out
    elif result.agent == AgentName.REWRITER:
        if out.resolved_question:
            state.resolved_question = out.resolved_question
        fresh = [q for q in out.queries if q.strip().lower() not in
                 {t.strip().lower() for t in state.queries_tried}]
        state.current_queries = fresh
    elif result.agent == AgentName.RETRIEVER:
        state.candidates = out.candidates
        state.queries_tried.extend(q for q in out.queries_used if q not in state.queries_tried)
        state.retrieval_round += 1
    elif result.agent == AgentName.RERANKER:
        state.evidence = out.evidence
    elif result.agent == AgentName.GRADER:
        state.grade = out
    elif result.agent == AgentName.GENERATOR:
        state.answer = out
    elif result.agent == AgentName.VERIFIER:
        state.verification = out
    return True


def limits_reached(state: SharedState) -> Optional[str]:
    """Return a reason string if any retry limit is hit, else None."""
    s = state.settings
    if state.agent_calls >= s.max_agent_calls:
        return f"Reached the limit of {s.max_agent_calls} agent calls."
    if state.retrieval_round >= s.max_retrieval_rounds:
        return f"Reached the limit of {s.max_retrieval_rounds} retrieval rounds."
    if state.revision_count > s.max_revisions:
        return f"Reached the limit of {s.max_revisions} answer revisions."
    return None
