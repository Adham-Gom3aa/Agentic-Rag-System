"""
agents/reranker.py  -  Owner: M4
Reranker agent (rule-based, no LLM call).

Re-scores the candidates with three simple signals, drops near-duplicates,
and keeps at most settings.top_k passages that fit settings.context_budget_tokens.

  rerank_score = 0.6 * retrieval score (scaled to the best candidate)
               + 0.3 * share of question keywords found in the passage
               + 0.1 * rulebook name matches the question (e.g. "Monopoly Deal")

Reads : candidates, effective_question, plan, settings
Returns: RerankResult(evidence, summary)
"""

from __future__ import annotations

import re

from agents.base_agent import BaseAgent
from core.contracts import AgentName, RerankResult, SharedState
from rag.search import simple_stem, tokenize

WEIGHT_RETRIEVAL = 0.6
WEIGHT_KEYWORDS = 0.3
WEIGHT_DOCUMENT_NAME = 0.1
DUPLICATE_OVERLAP = 0.8
CHARACTERS_PER_TOKEN = 4
GENERIC_NAME_WORDS = {"rules", "rule", "game", "games", "instructions", "pdf", "classic", "card"}


def question_keywords(state: SharedState):
    text = state.effective_question
    if state.plan:
        for subquestion in state.plan.subquestions:
            text += " " + subquestion.text
    return set(tokenize(text))


def document_name_words(doc_name):
    stem = re.sub(r"\.[A-Za-z0-9]+$", "", doc_name)
    words = set()
    for word in re.findall(r"[a-z0-9]+", stem.lower()):
        if word not in GENERIC_NAME_WORDS:
          words.add(simple_stem(word))
    return words


ASKS_FOR_NUMBER = re.compile(r"\bhow (many|much)\b", re.IGNORECASE)
WEIGHT_NUMBER = 0.15


def question_asks_for_number(question_text):
    return ASKS_FOR_NUMBER.search(question_text) is not None


def chunk_has_number(chunk_text):
    return re.search(r"\d", chunk_text) is not None


def keyword_share(keywords, chunk_text):
    if not keywords:
        return 0.0
    chunk_words = set(tokenize(chunk_text))
    found = len(keywords & chunk_words)
    return found / len(keywords)


def document_name_score(keywords, doc_name):
    name_words = document_name_words(doc_name)
    matched = len(keywords & name_words)
    return min(matched, 2) / 2


def word_overlap(text_a, text_b):
    words_a = set(tokenize(text_a))
    words_b = set(tokenize(text_b))
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / min(len(words_a), len(words_b))


def estimate_tokens(text):
    return max(1, len(text) // CHARACTERS_PER_TOKEN)


class Reranker(BaseAgent):
    name = AgentName.RERANKER

    def _run(self, state: SharedState) -> tuple[RerankResult, str]:
        candidates = list(state.candidates)
        if not candidates:
            return RerankResult(evidence=[], summary="No candidates to rerank"), "No candidates to rerank"

        keywords = question_keywords(state)
        best_retrieval_score = max(scored.score for scored in candidates)
        if best_retrieval_score <= 0.0:
            best_retrieval_score = 1.0

        asks_for_number = question_asks_for_number(state.effective_question)

        for scored in candidates:
            retrieval_part = scored.score / best_retrieval_score
            keyword_part = keyword_share(keywords, scored.chunk.text)
            name_part = document_name_score(keywords, scored.chunk.doc_name)
            scored.rerank_score = (WEIGHT_RETRIEVAL * retrieval_part
                                   + WEIGHT_KEYWORDS * keyword_part
                                   + WEIGHT_DOCUMENT_NAME * name_part)
            if asks_for_number and chunk_has_number(scored.chunk.text):
                scored.rerank_score += WEIGHT_NUMBER
        candidates.sort(key=lambda scored: -(scored.rerank_score or 0.0))

        settings = state.settings
        evidence = []
        tokens_used = 0
        for scored in candidates:
            if len(evidence) >= settings.top_k:
                break
            if self._is_duplicate(scored, evidence):
                continue
            chunk_tokens = estimate_tokens(scored.chunk.text)
            if evidence and tokens_used + chunk_tokens > settings.context_budget_tokens:
                break
            tokens_used += chunk_tokens
            evidence.append(scored)

        for rank_index, scored in enumerate(evidence):
            scored.rank = rank_index + 1

        summary = f"Kept {len(evidence)} of {len(candidates)} passages (about {tokens_used} tokens)"
        return RerankResult(evidence=evidence, summary=summary), summary

    @staticmethod
    def _is_duplicate(scored, kept):
        for other in kept:
            if word_overlap(scored.chunk.text, other.chunk.text) >= DUPLICATE_OVERLAP:
                return True
        return False
