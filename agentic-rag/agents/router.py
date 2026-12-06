"""
agents/router.py  -  Owner: M2

Router: classifies the user's request as
  - knowledge : about the rules of a board / card game (needs the documents)
  - general   : anything else (answered from general knowledge, no citations)
  - clarify   : too vague to answer; we ask the user one question and stop

Input : state.question, state.history (this session only)
Output: RouteDecision(route, summary, clarification_question)
"""

from __future__ import annotations

from agents.base_agent import AgentError, BaseAgent
from core.contracts import AgentName, Route, RouteDecision, SharedState
from core.llm import LLMError, LLMJSONError

MAX_HISTORY_MESSAGES = 6          # only the last few turns are needed to understand a follow-up
MAX_MESSAGE_CHARS = 300           # keep the prompt short
DEFAULT_CLARIFICATION = "Could you tell me more? Which game and which rule are you asking about?"

SYSTEM_PROMPT = """You are the Router of a question-answering system.
The document collection contains the official rulebooks of board and card games
(for example UNO, Monopoly, Catan, Chess, Risk, Scrabble, Yahtzee).

Classify the user's LATEST message into exactly one route:
- "knowledge": the user asks about the rules, setup, scoring, cards, pieces or
  gameplay of a board/card game, or compares such rules. Follow-up questions
  that clearly refer to a game from the previous messages are "knowledge".
- "general": the question is NOT about game rules from rulebooks (history of a
  game, other topics, small talk, math, general facts).
- "clarify": the message is too vague to answer and the previous messages do
  not help (e.g. "can I do that?", "how many?", no game is identifiable).

Return JSON with these keys:
{"route": "knowledge" | "general" | "clarify",
 "summary": "one short sentence explaining the decision",
 "clarification_question": "a short question for the user (ONLY when route is clarify, otherwise null)"}
"""


def format_history(history, max_messages: int = MAX_HISTORY_MESSAGES) -> str:
    """Turn the last few Messages into plain text for the prompt."""
    lines = []
    for msg in history[-max_messages:]:
        text = " ".join(msg.content.split())[:MAX_MESSAGE_CHARS]
        lines.append(f"{msg.role}: {text}")
    return "\n".join(lines) if lines else "(no previous messages)"


class Router(BaseAgent):
    name = AgentName.ROUTER

    def _run(self, state: SharedState):
        question = (state.question or "").strip()

        # Empty input: no need to call the LLM.
        if not question:
            decision = RouteDecision(
                route=Route.CLARIFY,
                summary="Empty question, asking the user to write one",
                clarification_question="Your question is empty. What would you like to know?",
            )
            return decision, decision.summary

        prompt = (f"Previous messages:\n{format_history(state.history)}\n\n"
                  f"Latest message:\n{question}")

        try:
            decision = self.llm.complete_json(prompt, schema=RouteDecision, system=SYSTEM_PROMPT)
        except LLMJSONError:
            # The model answered but not with valid JSON. Safe default: search the documents.
            decision = RouteDecision(route=Route.KNOWLEDGE,
                                     summary="Router fallback: invalid LLM output, searching documents")
            return decision, decision.summary
        except LLMError as exc:                       # network, auth, rate limit
            raise AgentError(f"LLM call failed: {exc}") from exc

        return self._clean(decision)

    @staticmethod
    def _clean(decision: RouteDecision):
        """Make sure the decision follows the contract rules."""
        decision.summary = " ".join((decision.summary or "").split()) or f"Route: {decision.route.value}"

        if decision.route == Route.CLARIFY:
            question = (decision.clarification_question or "").strip()
            decision.clarification_question = question or DEFAULT_CLARIFICATION
        else:
            decision.clarification_question = None    # only used for clarify

        return decision, decision.summary
