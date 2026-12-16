"""
agents/supervisor.py  -  Owner: M1

The Supervisor controls the whole run for one user question:
it decides which agent runs next, records every step, enforces the
retry limits and always ends with a clear outcome.

    supervisor = Supervisor({
        AgentName.ROUTER: Router(), AgentName.PLANNER: Planner(), ...
    })
    response = supervisor.run("Can I stack Draw Two cards in UNO?", session_id, history)

Flow (matches the project brief):
    Router -> clarify ............................ stop, ask the user
           -> general ............................ Generator -> Verifier
           -> knowledge ......................... Planner -> [Rewriter] -> Retriever
                                                  -> Reranker -> Grader
                 Grader insufficient ............ search again (Rewriter) until max_retrieval_rounds
                 Grader sufficient .............. Generator -> Verifier
                 Verifier revise ................ Generator again until max_revisions
                 Verifier retrieve_more ......... search again
                 Verifier pass .................. done
    Any limit reached ........................... explicit insufficient-evidence / failure message
"""

from __future__ import annotations

import threading
import time
from typing import Optional

from agents.base_agent import BaseAgent
from core.contracts import (AgentName, AgentResult, ChatResponse, Message, RetrievalSettings,
                            Route, RunOutcome, SharedState, Status, Verdict, new_id)
from core.state import apply_result, limits_reached, new_state, record_event

INSUFFICIENT_MSG = ("I couldn't find enough information in the rulebooks to answer this "
                    "reliably. Try rephrasing, or ask about a specific game.")
FAILED_MSG = "Something went wrong while answering. Please try again."

STEP_LABELS = {
    "router": "Understanding the question...",
    "planner": "Planning the search...",
    "rewriter": "Rewriting the search query...",
    "retriever": "Searching the rulebooks...",
    "reranker": "Ranking the passages...",
    "grader": "Checking if the evidence is enough...",
    "generator": "Writing the answer...",
    "verifier": "Verifying the answer against the sources...",
}


class _Stop(Exception):
    """Internal: end the run with an outcome and a message."""

    def __init__(self, outcome: RunOutcome, message: str):
        super().__init__(message)
        self.outcome = outcome
        self.message = message


class Supervisor:
    def __init__(self, agents: dict[AgentName, BaseAgent]):
        self.agents = agents
        self._local = threading.local()      # progress callback of the current run

    def _notify(self, text: str) -> None:
        callback = getattr(self._local, "on_progress", None)
        if callback:
            try:
                callback(text)
            except Exception:  # noqa: BLE001 - a display problem must never stop an answer
                pass

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------
    def run(self, question: str, session_id: Optional[str] = None,
            history: Optional[list[Message]] = None,
            settings: Optional[RetrievalSettings] = None,
            on_progress=None) -> ChatResponse:
        self._local.on_progress = on_progress
        start = time.perf_counter()
        state = new_state(session_id or new_id("s_"), question, history, settings)

        if not state.question:
            state.outcome, state.final_message = RunOutcome.CLARIFICATION_NEEDED, "Please type a question."
            return self._response(state, start)

        try:
            self._run_together(state, required=[AgentName.ROUTER],
                               optional=[AgentName.PLANNER])
            route = state.route
            if route.route == Route.CLARIFY:
                raise _Stop(RunOutcome.CLARIFICATION_NEEDED,
                            route.clarification_question or "Could you clarify your question?")
            if route.route == Route.GENERAL:
                self._answer_and_verify(state, allow_retrieval=False)
            else:
                self._knowledge_path(state)
        except _Stop as stop:
            state.outcome, state.final_message = stop.outcome, stop.message

        return self._response(state, start)

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    def _knowledge_path(self, state: SharedState) -> None:
        if state.plan is None:                     # did not run (or failed) next to the Router
            self._step(state, AgentName.PLANNER)
        while True:
            self._retrieve_and_grade(state)
            if self._answer_and_verify(state, allow_retrieval=True):
                return
            # Verifier asked for more evidence -> loop and search again

    def _retrieve_and_grade(self, state: SharedState) -> None:
        """Search until the Grader says the evidence is sufficient (or limits hit)."""
        seen_ids: set = set()
        while True:
            if state.retrieval_round >= state.settings.max_retrieval_rounds:
                raise _Stop(RunOutcome.INSUFFICIENT_EVIDENCE, INSUFFICIENT_MSG)

            self._prepare_queries(state)
            self._step(state, AgentName.RETRIEVER)
            self._step(state, AgentName.RERANKER)

            # Nothing new found by this round: the Grader would reject the same
            # passages again, so stop now instead of paying for another call.
            round_ids = {sc.chunk.chunk_id for sc in (state.evidence or [])}
            if round_ids and round_ids <= seen_ids:
                raise _Stop(RunOutcome.INSUFFICIENT_EVIDENCE, INSUFFICIENT_MSG)
            seen_ids |= round_ids

            grade = self._step(state, AgentName.GRADER).grade
            if grade.sufficient and grade.accepted_chunk_ids:
                return

    def _prepare_queries(self, state: SharedState) -> None:
        """First round of a simple, standalone question: search with the question itself.
        Follow-ups and every later round go through the Rewriter."""
        first_round = state.retrieval_round == 0
        if first_round and not state.history:
            plan = state.plan
            state.current_queries = ([sq.text for sq in plan.subquestions]
                                     if plan and plan.subquestions else [state.question])
            return
        self._step(state, AgentName.REWRITER)
        if not state.current_queries:            # Rewriter had nothing new to try
            raise _Stop(RunOutcome.INSUFFICIENT_EVIDENCE, INSUFFICIENT_MSG)

    def _answer_and_verify(self, state: SharedState, allow_retrieval: bool) -> bool:
        """Generate, verify, revise. Returns True when the answer passed,
        False when the Verifier wants more retrieval."""
        state.revision_count = 0
        state.verification = None
        while True:
            self._step(state, AgentName.GENERATOR)
            verdict = self._step(state, AgentName.VERIFIER).verification.verdict

            if verdict == Verdict.PASS:
                state.outcome = RunOutcome.ANSWERED
                return True
            if verdict == Verdict.RETRIEVE_MORE and allow_retrieval:
                return False
            # REVISE (or retrieve_more on the general path): try the Generator again
            state.revision_count += 1
            if state.revision_count > state.settings.max_revisions:
                raise _Stop(RunOutcome.INSUFFICIENT_EVIDENCE if allow_retrieval else RunOutcome.FAILED,
                            INSUFFICIENT_MSG if allow_retrieval else FAILED_MSG)
                
    def _run_together(self, state: SharedState, required: list, optional: list = ()) -> None:
        """Run independent agents at the same time, then apply their results in order.
        A failed 'optional' agent is only recorded, it does not stop the run."""
        from concurrent.futures import ThreadPoolExecutor

        reason = limits_reached(state)
        if reason and state.agent_calls >= state.settings.max_agent_calls:
            raise _Stop(RunOutcome.FAILED, f"{FAILED_MSG} ({reason})")

        names = list(required) + list(optional)
        agents = {}
        for name in names:
            agent = self.agents.get(name)
            if agent is None:
                if name in required:
                    raise _Stop(RunOutcome.FAILED,
                                f"{FAILED_MSG} (agent '{name.value}' is not available)")
                continue
            agents[name] = agent

        self._notify("Understanding and planning the question...")
        with ThreadPoolExecutor(max_workers=max(1, len(agents))) as pool:
            futures = {name: pool.submit(agent.run, state) for name, agent in agents.items()}
            results = {name: future.result() for name, future in futures.items()}

        for name in names:
            result = results.get(name)
            if result is None:
                continue
            record_event(state, result)
            applied = result.status == Status.OK and apply_result(state, result)
            if not applied and name in required:
                raise _Stop(RunOutcome.FAILED, f"{FAILED_MSG} ({name.value}: "
                                               f"{result.error or 'invalid output'})")
    # ------------------------------------------------------------------
    # One agent call
    # ------------------------------------------------------------------
    def _step(self, state: SharedState, name: AgentName) -> SharedState:
        reason = limits_reached(state)
        if reason and state.agent_calls >= state.settings.max_agent_calls:
            raise _Stop(RunOutcome.FAILED, f"{FAILED_MSG} ({reason})")

        agent = self.agents.get(name)
        if agent is None:
            raise _Stop(RunOutcome.FAILED, f"{FAILED_MSG} (agent '{name.value}' is not available)")

        self._notify(STEP_LABELS.get(name.value, name.value))
        result: AgentResult = agent.run(state)
        record_event(state, result)
        if result.status != Status.OK or not apply_result(state, result):
            raise _Stop(RunOutcome.FAILED, f"{FAILED_MSG} ({name.value}: "
                                           f"{result.error or 'invalid output'})")
        return state

    # ------------------------------------------------------------------
    # Build the response for the GUI
    # ------------------------------------------------------------------
    @staticmethod
    def _response(state: SharedState, start: float) -> ChatResponse:
        answered = state.outcome == RunOutcome.ANSWERED and state.answer is not None
        return ChatResponse(
            session_id=state.session_id,
            run_id=state.run_id,
            outcome=state.outcome or RunOutcome.FAILED,
            text=state.answer.text if answered else (state.final_message or FAILED_MSG),
            citations=state.answer.citations if answered else [],
            grounded=state.answer.grounded if answered else False,
            events=state.events,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
            agent_calls=state.agent_calls,
            retrieval_rounds=state.retrieval_round,
            tokens_used=state.total_tokens or None,
        )
