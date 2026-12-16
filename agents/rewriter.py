"""
agents/rewriter.py  -  Owner: M3
Query Rewriter agent.

Responsibilities (project brief, section 4):
  1. Resolve follow-up references   "what about with 2 players?" -> standalone question
  2. Reformulate failed / ambiguous searches, aimed at what the Grader / Verifier
     said is still missing
  3. Never repeat a query that was already tried (state.queries_tried)

Reads : question, history, plan, grade, verification, queries_tried, retrieval_round
Returns: RewriteResult(queries, resolved_question, subquestion_id, summary)

The LLM does the creative part; its JSON is validated against RewriteResult.
If the LLM fails or only repeats old queries, a rule-based fallback still
produces NEW queries, so the Supervisor always gets a usable result.
"""

from __future__ import annotations

import re
from typing import Optional

from agents.base_agent import BaseAgent
from core.contracts import AgentName, Message, RewriteResult, SharedState
from core.llm import LLMError

MAX_QUERIES = 3          # queries returned per round
HISTORY_TURNS = 4        # how many earlier messages the LLM sees for follow-ups

_STOPWORDS = set("""
a an the is are was were be been being do does did can could should would will shall may might
must i you he she it we they me him her us them my your his its our their this that these those
what which who whom whose when where why how if then than so and or but not no of to in on at by
for with from about as into over under again there here any some all each more most other such
only own same too very just also please tell explain rule rules game
""".split())

_SYSTEM = """You are the Query Rewriter in a retrieval system over board-game rulebooks.
Your job:
1. If the conversation history is given, rewrite the user's latest question as a STANDALONE
   question (replace pronouns like "it", "that", "this game" with what they refer to).
   If it is already standalone, copy it unchanged.
2. Write up to {max_q} short search queries (3-10 words, keywords, include the game name
   when known) that would find the rulebook passages answering the question.
   Focus on the MISSING information if any is listed.
3. NEVER repeat or trivially reword any query in "Already tried". Use different words,
   synonyms, or a narrower / broader angle.

Return JSON: {{"resolved_question": "...", "queries": ["...", "..."], "summary": "one short sentence"}}"""


def _norm(text: str) -> str:
    """Normalize a query for duplicate checks: lowercase, no punctuation, single spaces."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _keywords(text: str) -> str:
    words = [w for w in _norm(text).split() if w not in _STOPWORDS and len(w) > 1]
    return " ".join(words)


class Rewriter(BaseAgent):
    name = AgentName.REWRITER

    # ------------------------------------------------------------------
    def _run(self, state: SharedState) -> tuple[RewriteResult, str]:
        tried = {_norm(q) for q in state.queries_tried}
        target_id, targets = self._targets(state)
        missing = self._missing_info(state)

        llm_result: Optional[RewriteResult] = None
        llm_error: Optional[str] = None
        try:
            llm_result = self._ask_llm(state, targets, missing)
        except LLMError as exc:          # includes invalid JSON after retry
            llm_error = str(exc)

        # 1) standalone question
        resolved = None
        if state.history:
            resolved = (llm_result.resolved_question if llm_result else None) \
                or state.resolved_question or self._fallback_resolve(state)
        resolved = (resolved or "").strip() or None

        # 2) fresh queries: LLM first, then rule-based, never anything already tried
        llm_queries = list(llm_result.queries) if llm_result else []
        queries = self._fresh(llm_queries, tried)
        used_fallback = not queries
        if used_fallback:
            if resolved and targets == [state.effective_question]:
                targets = [resolved]          # no plan: search the standalone question
            fallback = self._fallback_queries(resolved or state.effective_question, targets, missing)
            queries = self._fresh(fallback, tried)
        summary = self._summary(state, resolved, queries, used_fallback, llm_error)
        return RewriteResult(queries=queries, resolved_question=resolved,
                             subquestion_id=target_id, summary=summary), summary

    # ------------------------------------------------------------------
    # What to search for
    # ------------------------------------------------------------------
    @staticmethod
    def _targets(state: SharedState) -> tuple[Optional[str], list[str]]:
        """Subquestions still not covered (from the Grader), else all of them, else the question."""
        plan, grade = state.plan, state.grade
        if plan and plan.subquestions:
            uncovered = set()
            if grade and grade.per_subquestion:
                uncovered = {g.subquestion_id for g in grade.per_subquestion if not g.covered}
            subs = [sq for sq in plan.subquestions if sq.id in uncovered] or \
                   [sq for sq in plan.subquestions if not sq.answered] or plan.subquestions
            target_id = subs[0].id if len(subs) == 1 else None
            return target_id, [sq.text for sq in subs]
        return None, [state.effective_question]

    @staticmethod
    def _missing_info(state: SharedState) -> list[str]:
        missing: list[str] = []
        if state.grade:
            missing += state.grade.missing_information
            missing += [g.missing for g in state.grade.per_subquestion if g.missing]
        if state.verification:
            missing += state.verification.missing_parts
        seen, out = set(), []
        for m in missing:
            if m and _norm(m) not in seen:
                seen.add(_norm(m))
                out.append(m)
        return out

    # ------------------------------------------------------------------
    # LLM
    # ------------------------------------------------------------------
    def _ask_llm(self, state: SharedState, targets: list[str], missing: list[str]) -> RewriteResult:
        parts = []
        if state.history:
            parts.append("Conversation history:\n" + self._format_history(state.history))
        parts.append(f"Latest user question: {state.question}")
        if state.resolved_question:
            parts.append(f"Standalone version (already resolved): {state.resolved_question}")
        parts.append("Search targets:\n" + "\n".join(f"- {t}" for t in targets))
        if missing:
            parts.append("Missing information:\n" + "\n".join(f"- {m}" for m in missing))
        if state.queries_tried:
            parts.append("Already tried (do NOT repeat):\n"
                         + "\n".join(f"- {q}" for q in state.queries_tried))
        return self.llm.complete_json("\n\n".join(parts), schema=RewriteResult,
                                      system=_SYSTEM.format(max_q=MAX_QUERIES))

    @staticmethod
    def _format_history(history: list[Message]) -> str:
        lines = []
        for m in history[-HISTORY_TURNS:]:
            content = m.content if len(m.content) <= 300 else m.content[:300] + "..."
            lines.append(f"{m.role}: {content}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Rule-based fallback (no LLM needed)
    # ------------------------------------------------------------------
    @staticmethod
    def _fallback_resolve(state: SharedState) -> Optional[str]:
        """Attach the previous user question as context."""
        previous = next((m.content for m in reversed(state.history) if m.role == "user"), None)
        if not previous:
            return None
        return f"{state.question} (context: {previous})"

    @staticmethod
    def _fallback_queries(question: str, targets: list[str], missing: list[str]) -> list[str]:
        # Search for the targets (uncovered subquestions), not the whole question,
        # so a retry does not pull back evidence for parts already covered.
        out: list[str] = []
        for t in targets:
            k = _keywords(t)
            out += [f"{k} {_keywords(m)}".strip() for m in missing]
            out += [t, k, f"{k} official rules", f"{k} exceptions"]
        if len(targets) == 1 and targets[0] == question:     # no plan: also vary the question
            base = _keywords(question)
            out += [f"how {base} works", f"{base} rulebook"]
        return [q for q in out if q.strip()]

    @staticmethod
    def _fresh(candidates: list[str], tried: set[str]) -> list[str]:
        """Keep the first MAX_QUERIES queries that are new and not duplicates of each other."""
        seen = set(tried)
        fresh = []
        for q in candidates:
            q = " ".join(str(q).split())
            n = _norm(q)
            if n and n not in seen:
                seen.add(n)
                fresh.append(q)
            if len(fresh) == MAX_QUERIES:
                break
        return fresh

    # ------------------------------------------------------------------
    @staticmethod
    def _summary(state, resolved, queries, used_fallback, llm_error) -> str:
        if not queries:
            return "No new queries left to try"
        text = f"{len(queries)} new quer{'y' if len(queries) == 1 else 'ies'}"
        if state.retrieval_round > 0:
            text += f" for round {state.retrieval_round + 1}"
        if resolved and resolved != state.question:
            text = "Resolved follow-up; " + text
        if used_fallback:
            text += " (rule-based" + (", LLM unavailable)" if llm_error else ")")
        return f"{text}: {queries[0]!r}"
