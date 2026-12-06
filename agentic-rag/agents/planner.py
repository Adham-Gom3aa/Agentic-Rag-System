"""
agents/planner.py  -  Owner: M2

Planner: decides if a knowledge question is simple or complex.
  - simple  -> ONE subquestion, which is the question itself
  - complex -> 2..MAX_SUBQUESTIONS standalone subquestions + a short retrieval plan
               (e.g. a comparison between two games, or a question with several parts)

Input : state.effective_question, state.history
Output: Plan(complexity, subquestions, retrieval_plan, summary)
"""

from __future__ import annotations

from agents.base_agent import AgentError, BaseAgent
from agents.router import format_history
from core.contracts import AgentName, Complexity, Plan, SharedState, SubQuestion
from core.llm import LLMError, LLMJSONError

MAX_SUBQUESTIONS = 4              # keeps retrieval bounded and fast
DEFAULT_RETRIEVAL_PLAN = "Search the documents for the question."

SYSTEM_PROMPT = """You are the Planner of a question-answering system.
The documents are the official rulebooks of board and card games
(for example UNO, Monopoly, Catan, Chess, Risk, Scrabble).

Decide if the user's LATEST question is simple or complex.
- "simple": it can be answered from one place in one rulebook.
- "complex": it compares games, covers more than one game, or has several
  separate parts that each need their own search.

Rules for subquestions:
- A simple question has exactly ONE subquestion: the question itself.
- A complex question has 2 to 4 subquestions. Each one must be short, standalone
  (no "it", "that game", "the same rule": use the previous messages to name the
  game) and searchable on its own.
- Do not invent topics the user did not ask about.

Return JSON with these keys:
{"complexity": "simple" | "complex",
 "subquestions": [{"id": "sq1", "text": "..."}, {"id": "sq2", "text": "..."}],
 "retrieval_plan": "one short sentence on what to search and where",
 "summary": "one short sentence explaining the decision"}
"""


class Planner(BaseAgent):
    name = AgentName.PLANNER

    def _run(self, state: SharedState):
        question = (state.effective_question or "").strip()
        if not question:
            raise AgentError("Planner received an empty question")

        prompt = (f"Previous messages:\n{format_history(state.history)}\n\n"
                  f"Latest question:\n{question}")

        try:
            plan = self.llm.complete_json(prompt, schema=Plan, system=SYSTEM_PROMPT)
        except LLMJSONError:
            plan = self._simple_plan(question, "Planner fallback: invalid LLM output, using one search")
            return plan, plan.summary
        except LLMError as exc:                       # network, auth, rate limit
            raise AgentError(f"LLM call failed: {exc}") from exc

        plan = self._clean(plan, question)
        return plan, plan.summary

    # ------------------------------------------------------------------
    @staticmethod
    def _simple_plan(question: str, summary: str) -> Plan:
        return Plan(complexity=Complexity.SIMPLE,
                    subquestions=[SubQuestion(id="sq1", text=question)],
                    retrieval_plan=DEFAULT_RETRIEVAL_PLAN,
                    summary=summary)

    @classmethod
    def _clean(cls, plan: Plan, question: str) -> Plan:
        """Make the plan follow the contract rules, whatever the LLM returned."""
        # 1. keep non-empty, non-duplicate subquestion texts (max MAX_SUBQUESTIONS)
        texts, seen = [], set()
        for sq in plan.subquestions:
            text = " ".join((sq.text or "").split())
            if text and text.lower() not in seen:
                seen.add(text.lower())
                texts.append(text)
        texts = texts[:MAX_SUBQUESTIONS]

        # 2. a complex plan needs at least two subquestions, a simple one exactly one
        if plan.complexity == Complexity.COMPLEX and len(texts) >= 2:
            complexity = Complexity.COMPLEX
        else:
            complexity = Complexity.SIMPLE
            texts = [question]

        summary = " ".join((plan.summary or "").split()) or f"Question is {complexity.value}"
        retrieval_plan = " ".join((plan.retrieval_plan or "").split()) or DEFAULT_RETRIEVAL_PLAN

        # 3. fresh ids (sq1, sq2, ...) and nothing marked answered yet
        return Plan(complexity=complexity,
                    subquestions=[SubQuestion(id=f"sq{i}", text=t) for i, t in enumerate(texts, 1)],
                    retrieval_plan=retrieval_plan,
                    summary=summary)
