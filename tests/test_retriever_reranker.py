"""Tests for agents/retriever.py and agents/reranker.py (M4).
Run:  python -m pytest tests/test_retriever_reranker.py -q"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.reranker import Reranker
from agents.retriever import Retriever
from core.contracts import Chunk, RetrievalSettings, ScoredChunk, Status, ToolParam, ToolSpec
from core.fakes import fake_search_tools, sample_state
from core.llm import FakeLLM
from core.state import apply_result
from core.tools import ToolRegistry


def _scored(chunk_id, text, score, doc_name="UNO.pdf"):
    chunk = Chunk(chunk_id=chunk_id, doc_id=doc_name, doc_name=doc_name, text=text, page=1)
    return ScoredChunk(chunk=chunk, score=score)


def test_retriever_returns_candidates_and_works_with_apply_result():
    state = sample_state("Can you stack Draw Two cards in UNO?")
    result = Retriever(llm=FakeLLM([]), tools=fake_search_tools()).run(state)
    assert result.status == Status.OK
    assert result.output.candidates
    assert apply_result(state, result)
    assert state.retrieval_round == 1


def test_retriever_runs_every_query_and_merges_by_chunk():
    state = sample_state("stack draw two")
    state.current_queries = ["stack draw two", "draw two stacking"]
    result = Retriever(llm=FakeLLM([]), tools=fake_search_tools()).run(state)
    chunk_ids = [scored.chunk.chunk_id for scored in result.output.candidates]
    assert len(chunk_ids) == len(set(chunk_ids))
    assert result.output.queries_used == state.current_queries


def test_retriever_fails_cleanly_without_search_tool():
    state = sample_state()
    result = Retriever(llm=FakeLLM([]), tools=ToolRegistry()).run(state)
    assert result.status == Status.ERROR


def test_retriever_reports_tool_error():
    registry = ToolRegistry()

    def broken_search(query, top_k=5):
        raise RuntimeError("index missing")

    registry.register(ToolSpec(name="hybrid_search", description="x",
                               params=[ToolParam("query", "str"), ToolParam("top_k", "int", required=False)]),
                      broken_search)
    result = Retriever(llm=FakeLLM([]), tools=registry).run(sample_state())
    assert result.status == Status.ERROR


def test_reranker_keeps_at_most_top_k_and_sets_ranks():
    state = sample_state("How many points is a Wild Draw Four worth in UNO?")
    state.settings = RetrievalSettings(top_k=2)
    state.candidates = [
        _scored("a", "Wild Draw Four is worth 50 points in UNO scoring", 0.9),
        _scored("b", "Players take turns clockwise around the table", 0.8),
        _scored("c", "Draw Two cards are worth 20 points each", 0.7),
    ]
    result = Reranker(llm=FakeLLM([])).run(state)
    assert result.status == Status.OK
    evidence = result.output.evidence
    assert len(evidence) == 2
    assert [scored.rank for scored in evidence] == [1, 2]
    assert evidence[0].chunk.chunk_id == "a"
    assert evidence[0].rerank_score is not None


def test_reranker_prefers_rulebook_named_in_question():
    state = sample_state("How do I win Monopoly Deal?")
    state.candidates = [
        _scored("m1", "Win the game by owning three complete sets", 0.9, "MONOPOLY.pdf"),
        _scored("d1", "Win the game by owning three complete sets", 0.9, "monopoly-deal.pdf"),
    ]
    result = Reranker(llm=FakeLLM([])).run(state)
    assert result.output.evidence[0].chunk.doc_name == "monopoly-deal.pdf"


def test_reranker_drops_near_duplicates():
    state = sample_state("draw two")
    same_text = "Draw Two makes the next player draw two cards and skip a turn"
    state.candidates = [_scored("a", same_text, 0.9), _scored("b", same_text, 0.8)]
    result = Reranker(llm=FakeLLM([])).run(state)
    assert len(result.output.evidence) == 1


def test_reranker_respects_token_budget():
    state = sample_state("rules")
    state.settings = RetrievalSettings(top_k=5, context_budget_tokens=100)
    long_text = "word " * 100
    state.candidates = [_scored("a", long_text + "alpha", 0.9), _scored("b", long_text + "beta", 0.8)]
    result = Reranker(llm=FakeLLM([])).run(state)
    assert len(result.output.evidence) == 1


def test_reranker_handles_no_candidates():
    state = sample_state()
    state.candidates = []
    result = Reranker(llm=FakeLLM([])).run(state)
    assert result.status == Status.OK
    assert result.output.evidence == []