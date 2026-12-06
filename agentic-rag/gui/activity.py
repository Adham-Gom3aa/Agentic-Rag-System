"""
gui/activity.py  -  Owner: M3
Screen 4 - Agent Activity.

Shows what actually happened in a run (brief, section 7):
  - which agents ran and in what order, with durations
  - the route the Router picked
  - every retrieval attempt (rewritten queries -> search -> rerank -> grade)
  - grading / verification status and any errors
  - totals: latency, agent calls, retrieval rounds, tokens
Only the agents' short decision summaries are shown, never chain-of-thought.

Data: the ChatResponse objects the Chat screen keeps in st.session_state.traces
(assistant message index -> ChatResponse), with backend.last_response() as fallback.
"""

from __future__ import annotations

import html
from typing import Optional

import streamlit as st

from core.contracts import AgentName, ChatResponse, Event, RunOutcome, Status
from gui.style import chip, section, stepper

_OUTCOME = {
    RunOutcome.ANSWERED: ("Answered", "ok"),
    RunOutcome.CLARIFICATION_NEEDED: ("Clarification needed", "src"),
    RunOutcome.INSUFFICIENT_EVIDENCE: ("Insufficient evidence", "err"),
    RunOutcome.FAILED: ("Failed", "err"),
}
_RETRIEVAL_AGENTS = (AgentName.REWRITER, AgentName.RETRIEVER, AgentName.RERANKER, AgentName.GRADER)


# ---------------------------------------------------------------------------
# Pure helpers (no Streamlit, easy to unit-test)
# ---------------------------------------------------------------------------

def find_route(events: list[Event]) -> Optional[str]:
    """The Router's decision summary, e.g. 'Route: knowledge'."""
    return next((e.summary for e in events if e.agent == AgentName.ROUTER), None)


def retrieval_attempts(events: list[Event]) -> list[list[Event]]:
    """Group the knowledge-path events into attempts. Each attempt is
    [Rewriter?] -> Retriever -> Reranker -> Grader."""
    attempts: list[list[Event]] = []
    pending: list[Event] = []                 # a Rewriter waiting for its Retriever
    for e in events:
        if e.agent not in _RETRIEVAL_AGENTS:
            continue
        if e.agent == AgentName.REWRITER:
            pending = [e]
        elif e.agent == AgentName.RETRIEVER:
            attempts.append(pending + [e])
            pending = []
        elif attempts:                         # Reranker / Grader join the current attempt
            attempts[-1].append(e)
    if pending:                                # Rewriter ran but no search followed
        attempts.append(pending)
    return attempts


def attempt_numbers(events: list[Event]) -> dict[int, int]:
    """Event order -> retrieval attempt number (1, 2, ...) for the table."""
    return {e.order: n for n, attempt in enumerate(retrieval_attempts(events), start=1)
            for e in attempt}


def last_summary(events: list[Event], agent: AgentName) -> Optional[Event]:
    return next((e for e in reversed(events) if e.agent == agent), None)


def duration_by_agent(events: list[Event]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for e in events:
        totals[e.agent.value] = totals.get(e.agent.value, 0.0) + e.duration_ms
    return totals


# ---------------------------------------------------------------------------
# Screen
# ---------------------------------------------------------------------------

def _pick_run(backend) -> Optional[ChatResponse]:
    """Let the user choose which answer of this conversation to inspect."""
    session_id = st.session_state.get("session_id")
    traces: dict[int, ChatResponse] = st.session_state.get("traces") or {}
    if not traces:
        return backend.last_response(session_id) if session_id else None

    history = backend.get_history(session_id) if session_id else []
    indexes = sorted(traces, reverse=True)              # newest first

    def label(i: int) -> str:
        question = history[i - 1].content if 0 < i <= len(history) else "question"
        question = question if len(question) <= 70 else question[:70] + "..."
        return f"#{i // 2 + 1}  {question}"

    choice = st.selectbox("Run to inspect", indexes, format_func=label, key="activity_run")
    return traces[choice]


def _totals(r: ChatResponse) -> None:
    text, kind = _OUTCOME.get(r.outcome, (r.outcome.value, "muted"))
    st.markdown(f"Outcome {chip(text, kind)}"
                + (f" &nbsp; {chip('document-grounded', 'ok')}" if r.grounded else
                   f" &nbsp; {chip('not document-grounded', 'muted')}"),
                unsafe_allow_html=True)
    c = st.columns(4)
    latency = f"{r.latency_ms:.0f} ms" if r.latency_ms < 1000 else f"{r.latency_ms / 1000:.2f} s"
    c[0].metric("Latency", latency)
    c[1].metric("Agent calls", r.agent_calls)
    c[2].metric("Retrieval rounds", r.retrieval_rounds)
    c[3].metric("Tokens", r.tokens_used if r.tokens_used is not None else "N/A")


def _timeline(events: list[Event]) -> None:
    section("Execution order")
    st.markdown(stepper(events), unsafe_allow_html=True)
    attempt = attempt_numbers(events)
    rows = [{
        "#": e.order,
        "Agent": e.agent.value,
        "Status": "ok" if e.status == Status.OK else "error",
        "Attempt": attempt.get(e.order, ""),
        "Decision summary": e.summary,
        "Duration (ms)": round(e.duration_ms, 1),
        "Error": e.error or "",
    } for e in events]
    st.dataframe(rows, hide_index=True, use_container_width=True,
                 column_config={"Decision summary": st.column_config.TextColumn(width="large")})


def _decisions(events: list[Event]) -> None:
    section("Key decisions")
    route = find_route(events)
    grade = last_summary(events, AgentName.GRADER)
    verify = last_summary(events, AgentName.VERIFIER)
    c = st.columns(3)
    with c[0]:
        st.caption("Router")
        st.markdown(html.escape(route) if route else "_did not run_")
    with c[1]:
        st.caption("Grader (last)")
        st.markdown(html.escape(grade.summary) if grade else "_did not run_")
    with c[2]:
        st.caption("Verifier (last)")
        st.markdown(html.escape(verify.summary) if verify else "_did not run_")


def _attempts(events: list[Event]) -> None:
    attempts = retrieval_attempts(events)
    section(f"Retrieval attempts ({len(attempts)})")
    if not attempts:
        st.caption("No document search in this run (general question or clarification).")
        return
    for n, attempt in enumerate(attempts, start=1):
        failed = any(e.status != Status.OK for e in attempt)
        grade = next((e for e in attempt if e.agent == AgentName.GRADER), None)
        verdict = grade.summary if grade else "not graded"
        mark = "⚠ " if failed else ""
        with st.expander(f"{mark}Attempt {n} · {verdict}", expanded=(n == len(attempts))):
            for e in attempt:
                badge = chip(e.agent.value, "ok" if e.status == Status.OK else "err")
                st.markdown(f"{badge} {html.escape(e.summary)} "
                            f"<span style='color:var(--muted)'>· {round(e.duration_ms)} ms</span>",
                            unsafe_allow_html=True)
                if e.error:
                    st.error(e.error, icon=":material/error:")


def _errors(events: list[Event]) -> None:
    errors = [e for e in events if e.error or e.status != Status.OK]
    section(f"Errors ({len(errors)})")
    if not errors:
        st.caption("No agent errors in this run.")
    for e in errors:
        st.error(f"#{e.order} {e.agent.value}: {e.error or e.summary}", icon=":material/error:")


def _durations(events: list[Event]) -> None:
    section("Time per agent (ms)")
    st.bar_chart(duration_by_agent(events), height=260)


def render(backend) -> None:
    st.markdown("### Agent Activity")
    st.caption("What each agent decided, in the order the Supervisor ran them. "
               "Short decision summaries only.")

    response = _pick_run(backend)
    if response is None:
        st.info("Ask a question in the Chat tab, then come back here to see how it was answered.",
                icon=":material/info:")
        return
    if not response.events:
        st.warning("This run has no recorded agent events.")
        return

    _totals(response)
    _timeline(response.events)
    _decisions(response.events)
    _attempts(response.events)
    left, right = st.columns(2)
    with left:
        _errors(response.events)
    with right:
        _durations(response.events)
