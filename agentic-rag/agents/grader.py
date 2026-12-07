"""
agents/grader.py  -  Owner: M5

Grader: decides whether the reranked evidence is enough to answer the question.

Input : state.effective_question, state.plan, state.evidence
Output: Grade(sufficient, accepted_chunk_ids, missing_information, per_subquestion, summary)

If the evidence is not enough, the Supervisor sends the run back to the
Rewriter (bounded by settings.max_retrieval_rounds).
"""

from __future__ import annotations

from agents.base_agent import AgentError, BaseAgent
from core.contracts import AgentName, Grade, SharedState, SubQuestionGrade
from core.llm import LLMError, LLMJSONError

MAX_CHUNK_CHARS = 700             # cut very long chunks so the prompt stays short

SYSTEM_PROMPT = """You are the Grader of a question-answering system that answers
questions about the rules of board and card games, using only retrieved text chunks.

You receive a question, optional sub-questions, and numbered evidence chunks,
each with an ID. Decide whether the chunks contain enough information to
answer the question fully and correctly.

Rules:
- Use ONLY the chunks. Do not use your own knowledge.
- "accepted_chunk_ids": the IDs of chunks that are really useful for the answer.
  Use ONLY IDs that appear in the evidence. Leave out irrelevant chunks.
- "sufficient": true only if the accepted chunks answer ALL parts of the question.
- "missing_information": short list of what is still missing. Must be empty
  when sufficient is true, and must not be empty when sufficient is false.
- If sub-questions are given, fill "per_subquestion" with one item for each:
  {"subquestion_id": "sq1", "covered": true/false,
   "accepted_chunk_ids": [...], "missing": "what is missing or null"}.

Return JSON:
{"sufficient": true | false,
 "accepted_chunk_ids": ["..."],
 "missing_information": ["..."],
 "per_subquestion": [],
 "summary": "one short sentence explaining the decision"}
"""


class Grader(BaseAgent):
    name = AgentName.GRADER

    def _run(self, state: SharedState):
        evidence = state.evidence or []

        # No evidence at all: no need to call the LLM.
        if not evidence:
            grade = Grade(
                sufficient=False,
                accepted_chunk_ids=[],
                missing_information=["No evidence was retrieved"],
                summary="No evidence retrieved, need to search again",
            )
            return grade, grade.summary

        valid_ids = {sc.chunk.chunk_id for sc in evidence}
        prompt = self._build_prompt(state)

        try:
            grade = self.llm.complete_json(prompt, schema=Grade, system=SYSTEM_PROMPT)
        except LLMJSONError:
            # The model answered but not with valid JSON. Safe default: ask for more search.
            grade = Grade(
                sufficient=False,
                accepted_chunk_ids=[],
                missing_information=["Grader fallback: invalid LLM output"],
                summary="Grader fallback: invalid LLM output, searching again",
            )
            return grade, grade.summary
        except LLMError as exc:                       # network, auth, rate limit
            raise AgentError(f"LLM call failed: {exc}") from exc

        return self._clean(grade, valid_ids)

    # ------------------------------------------------------------------
    @staticmethod
    def _build_prompt(state: SharedState) -> str:
        lines = [f"Question:\n{state.effective_question}", ""]

        if state.plan and state.plan.subquestions:
            lines.append("Sub-questions:")
            for sq in state.plan.subquestions:
                lines.append(f"- {sq.id}: {sq.text}")
            lines.append("")

        lines.append("Evidence chunks:")
        for sc in state.evidence:
            c = sc.chunk
            page = f", page {c.page}" if c.page is not None else ""
            text = " ".join(c.text.split())[:MAX_CHUNK_CHARS]
            lines.append(f"[{c.chunk_id}] ({c.doc_name}{page})\n{text}\n")

        return "\n".join(lines)

    @staticmethod
    def _clean(grade: Grade, valid_ids: set[str]):
        """Make sure the grade follows the contract rules."""
        # 1. Keep only IDs that really exist in the evidence (no invented IDs).
        grade.accepted_chunk_ids = [i for i in dict.fromkeys(grade.accepted_chunk_ids) if i in valid_ids]
        grade.per_subquestion = [
            SubQuestionGrade(
                subquestion_id=p.subquestion_id,
                covered=p.covered,
                accepted_chunk_ids=[i for i in p.accepted_chunk_ids if i in valid_ids],
                missing=p.missing,
            )
            for p in grade.per_subquestion
        ]

        # 2. "Sufficient" with nothing accepted makes no sense.
        if grade.sufficient and not grade.accepted_chunk_ids:
            grade.sufficient = False
            grade.missing_information = grade.missing_information or ["No useful chunk was accepted"]

        # 3. Missing information must be empty when sufficient.
        if grade.sufficient:
            grade.missing_information = []
        elif not grade.missing_information:
            grade.missing_information = ["The evidence does not fully answer the question"]

        grade.summary = " ".join((grade.summary or "").split()) or (
            f"Evidence sufficient ({len(grade.accepted_chunk_ids)} chunks accepted)"
            if grade.sufficient else "Evidence not sufficient, searching again"
        )
        return grade, grade.summary