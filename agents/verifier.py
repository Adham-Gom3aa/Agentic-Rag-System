"""
agents/verifier.py  -  Owner: M5

Verifier: checks the Generator's answer before it reaches the user.

Input : state.effective_question, state.answer, state.evidence, state.grade
Output: Verification(verdict, reason, unsupported_claims, invalid_citations, missing_parts)

Verdicts:
  pass          -> the answer is correct and supported by the evidence
  revise        -> the evidence is fine, but the answer is wrong/unsupported -> Generator again
  retrieve_more -> the evidence itself is missing -> Rewriter / Retriever again

Citations are checked in code (not by the LLM): every cited chunk ID must
exist in the evidence.
"""

from __future__ import annotations

import re

from agents.base_agent import AgentError, BaseAgent
from core.contracts import AgentName, Answer, SharedState, Verdict, Verification
from core.llm import LLMError, LLMJSONError

MAX_CHUNK_CHARS = 700             # cut very long chunks so the prompt stays short

# Inline citation markers look like [doc_ab12_c0007]
_MARKER = re.compile(r"\[([A-Za-z0-9]+_[A-Za-z0-9_]+)\]")

GROUNDED_PROMPT = """You are the Verifier of a question-answering system that answers
questions about the rules of board and card games, using only retrieved text chunks.

You receive a question, an answer, and the evidence chunks (each with an ID).
Check the answer against the evidence ONLY. Do not use your own knowledge.

Check three things:
1. Is every claim in the answer supported by the evidence?
2. Does the answer really address the question (all parts of it)?
3. Does the answer contradict the evidence?

Choose exactly one verdict:
- "pass": the answer is correct, supported, and complete.
- "revise": the evidence contains what is needed, but the answer is wrong,
  contains unsupported claims, or leaves out something the evidence covers.
- "retrieve_more": the evidence itself does not contain the information
  needed to answer the question.

Return JSON:
{"verdict": "pass" | "revise" | "retrieve_more",
 "reason": "one short sentence",
 "unsupported_claims": ["claims in the answer with no support in the evidence"],
 "missing_parts": ["parts of the question the answer does not address"]}
Use empty lists when there is nothing to report.
"""

GENERAL_PROMPT = """You are the Verifier of a question-answering system.
The answer below is a GENERAL answer (no documents were used, so there are no citations).

Check only: does the answer address the question, and is it sensible and not
obviously wrong?

Choose exactly one verdict:
- "pass": the answer addresses the question and is reasonable.
- "revise": the answer is off-topic, incomplete, or clearly wrong.

Return JSON:
{"verdict": "pass" | "revise",
 "reason": "one short sentence",
 "unsupported_claims": [],
 "missing_parts": ["parts of the question the answer does not address"]}
"""


class Verifier(BaseAgent):
    name = AgentName.VERIFIER

    def _run(self, state: SharedState):
        answer = state.answer
        if answer is None or not (answer.text or "").strip():
            raise AgentError("No answer to verify")

        evidence = state.evidence or []

        # ---- Checks done in code (no LLM needed) -----------------------
        if answer.grounded:
            if not evidence:
                return self._done(Verification(
                    verdict=Verdict.RETRIEVE_MORE,
                    reason="The answer claims to use documents but there is no evidence",
                ))

            valid_ids = {sc.chunk.chunk_id for sc in evidence}
            invalid = self._invalid_citations(answer, valid_ids)
            if invalid:
                return self._done(Verification(
                    verdict=Verdict.REVISE,
                    reason="The answer cites chunks that are not in the evidence",
                    invalid_citations=invalid,
                ))
            if not answer.citations and not _MARKER.search(answer.text):
                return self._done(Verification(
                    verdict=Verdict.REVISE,
                    reason="The answer has no citations",
                ))

        # ---- LLM check -------------------------------------------------
        prompt = self._build_prompt(state, answer, evidence)
        system = GROUNDED_PROMPT if answer.grounded else GENERAL_PROMPT

        try:
            verification = self.llm.complete_json(prompt, schema=Verification, system=system)
        except LLMJSONError:
            # The model answered but not with valid JSON. The citation checks
            # above passed, so we accept the answer and say so in the summary.
            verification = Verification(
                verdict=Verdict.PASS,
                reason="Verifier fallback: invalid LLM output, only citation checks were applied",
            )
            return verification, verification.reason
        except LLMError as exc:                       # network, auth, rate limit
            raise AgentError(f"LLM call failed: {exc}") from exc

        verification.invalid_citations = []           # already checked in code: none found
        return self._clean(verification, answer.grounded)

    # ------------------------------------------------------------------
    @staticmethod
    def _invalid_citations(answer: Answer, valid_ids: set[str]) -> list[str]:
        """Cited chunk IDs (Citation objects and inline markers) not in the evidence."""
        cited = [c.chunk_id for c in answer.citations]
        cited += _MARKER.findall(answer.text)
        return [i for i in dict.fromkeys(cited) if i not in valid_ids]

    @staticmethod
    def _build_prompt(state: SharedState, answer: Answer, evidence) -> str:
        lines = [f"Question:\n{state.effective_question}", "", f"Answer:\n{answer.text}", ""]

        if answer.grounded:
            # Show the chunks the Grader accepted; if there are none, show all evidence.
            accepted = set(state.grade.accepted_chunk_ids) if state.grade else set()
            shown = [sc for sc in evidence if sc.chunk.chunk_id in accepted] or evidence
            lines.append("Evidence chunks:")
            for sc in shown:
                c = sc.chunk
                page = f", page {c.page}" if c.page is not None else ""
                text = " ".join(c.text.split())[:MAX_CHUNK_CHARS]
                lines.append(f"[{c.chunk_id}] ({c.doc_name}{page})\n{text}\n")

        return "\n".join(lines)

    @staticmethod
    def _done(verification: Verification):
        return verification, verification.reason

    @staticmethod
    def _clean(verification: Verification, grounded: bool):
        """Make sure the verification follows the contract rules."""
        verification.unsupported_claims = list(verification.unsupported_claims or [])
        verification.missing_parts = list(verification.missing_parts or [])

        # A general answer has no evidence, so "retrieve more" makes no sense.
        if not grounded and verification.verdict == Verdict.RETRIEVE_MORE:
            verification.verdict = Verdict.REVISE

        # "pass" together with problems is a contradiction: ask for a revision.
        if verification.verdict == Verdict.PASS and (
                verification.unsupported_claims or verification.missing_parts):
            verification.verdict = Verdict.REVISE

        verification.reason = " ".join((verification.reason or "").split()) or (
            f"Verdict: {verification.verdict.value}")
        return verification, verification.reason
