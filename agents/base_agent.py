"""
agents/base_agent.py  -  Owner: M3

Every agent inherits BaseAgent. You only write `_run()`:

    from agents.base_agent import BaseAgent
    from core.contracts import AgentName, RouteDecision, Route

    class Router(BaseAgent):
        name = AgentName.ROUTER

        def _run(self, state):
            decision = RouteDecision(route=Route.KNOWLEDGE, summary="Asks about game rules")
            return decision, decision.summary          # (output, short summary)

`run()` (inherited, do not override) adds timing and error handling and
always returns an AgentResult, so one broken agent never crashes the app.

Rules
- Read from `state`, but DO NOT write to it. Return your output; the
  Supervisor copies it into the right SharedState field.
- Return one of the output classes from core.contracts (RouteDecision, Plan,
  RewriteResult, RetrievalResult, RerankResult, Grade, Answer, Verification).
- The summary is shown on the Agent Activity screen: one short sentence
  about the decision, never private reasoning.
- Raise AgentError("reason") for an expected failure (e.g. bad LLM output);
  any other exception is caught too and reported as an error.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Optional

from core.contracts import AgentName, AgentResult, SharedState, Status
from core.llm import LLMClient, get_llm
from core.tools import ToolRegistry


class AgentError(Exception):
    """Raise inside _run() for an expected, explainable failure."""


class BaseAgent(ABC):
    name: AgentName  # every subclass must set this

    def __init__(self, llm: Optional[LLMClient] = None, tools: Optional[ToolRegistry] = None):
        # Agents receive the LLM and tools from the Supervisor, so tests can
        # pass a FakeLLM and fake tools instead of the real ones.
        self.llm = llm if llm is not None else get_llm()
        self.tools = tools

    # ------------------------------------------------------------------
    # Write this in your agent
    # ------------------------------------------------------------------
    @abstractmethod
    def _run(self, state: SharedState) -> tuple[Any, str]:
        """Return (output, summary)."""

    # ------------------------------------------------------------------
    # Do not override
    # ------------------------------------------------------------------
    def run(self, state: SharedState) -> AgentResult:
        start = time.perf_counter()
        tokens_before = self.llm.tokens_used if self.llm else 0
        try:
            output, summary = self._run(state)
            status, error = Status.OK, None
        except AgentError as exc:
            output, summary, status, error = None, f"{self.name.value} failed", Status.ERROR, str(exc)
        except Exception as exc:  # noqa: BLE001 - we never want an agent to crash the app
            output, summary, status = None, f"{self.name.value} crashed", Status.ERROR
            error = f"{type(exc).__name__}: {exc}"
        duration_ms = (time.perf_counter() - start) * 1000
        tokens_used = (self.llm.tokens_used - tokens_before) if self.llm else None
        return AgentResult(
            agent=self.name,
            status=status,
            output=output,
            summary=summary,
            error=error,
            duration_ms=round(duration_ms, 1),
            tokens_used=tokens_used,
        )

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name.value}>"
