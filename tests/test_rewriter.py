"""Tests for agents/rewriter.py (M3).  Run:  python -m pytest tests/test_rewriter.py -q"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.rewriter import MAX_QUERIES, Rewriter, _norm
from core.contracts import (AgentName, Complexity, Grade, Message, Plan, RewriteResult, Status,
                            SubQuestion, SubQuestionGrade)
from core.fakes import sample_state
from core.llm import FakeLLM
from core.state import apply_result


def _llm(**reply):
    return FakeLLM([json.dumps(reply)])


def test_returns_rewrite_result():
    llm = _llm(resolved_question="x", queries=["uno draw two stacking"], summary="ok")
    result = Rewriter(llm=llm).run(sample_state())
    assert result.status == Status.OK
    assert result.agent == AgentName.REWRITER
    assert isinstance(result.output, RewriteResult)
    assert result.output.queries == ["uno draw two stacking"]


def test_resolves_follow_up():
    history = [Message("user", "How do you get out of jail in Monopoly?"),
               Message("assistant", "Roll doubles, pay $50, or use a card.")]
    state = sample_state("And how much does it cost?", history)
    llm = _llm(resolved_question="How much does it cost to get out of jail in Monopoly?",
               queries=["monopoly jail fine cost"])
    out = Rewriter(llm=llm).run(state).output
    assert "jail" in out.resolved_question.lower()
    # the LLM actually saw the history
    assert "Monopoly" in llm.prompts[0][-1]["content"]


def test_no_resolution_without_history():
    out = Rewriter(llm=_llm(resolved_question="something else", queries=["q1"])).run(sample_state()).output
    assert out.resolved_question is None


def test_never_repeats_tried_queries():
    state = sample_state()
    state.queries_tried = ["UNO draw two stacking", "can you stack draw two cards in uno"]
    llm = _llm(queries=["uno draw two stacking", "UNO  Draw Two stacking!"])   # LLM repeats
    out = Rewriter(llm=llm).run(state).output
    tried = {_norm(q) for q in state.queries_tried}
    assert out.queries, "fallback must still give new queries"
    assert all(_norm(q) not in tried for q in out.queries)
    assert len({_norm(q) for q in out.queries}) == len(out.queries)   # no duplicates
    assert len(out.queries) <= MAX_QUERIES


def test_invalid_llm_json_uses_fallback():
    result = Rewriter(llm=FakeLLM(["not json at all"])).run(sample_state())
    assert result.status == Status.OK
    assert result.output.queries
    assert "rule-based" in result.summary


def test_targets_uncovered_subquestion_and_missing_info():
    state = sample_state("Compare jail in Monopoly and the robber in Catan")
    state.plan = Plan(Complexity.COMPLEX,
                      [SubQuestion("sq1", "How does jail work in Monopoly?"),
                       SubQuestion("sq2", "What does the robber do in Catan?")],
                      "search each game", "2 parts")
    state.grade = Grade(False, ["doc_monopoly_c0004"], ["robber movement rule"],
                        [SubQuestionGrade("sq1", True, ["doc_monopoly_c0004"]),
                         SubQuestionGrade("sq2", False, [], "robber movement rule")])
    state.retrieval_round = 1
    llm = FakeLLM(["{}"])                     # force fallback to check targeting
    out = Rewriter(llm=llm).run(state).output
    assert out.subquestion_id == "sq2"
    assert any("robber" in q.lower() for q in out.queries)
    assert not any("jail" in q.lower() for q in out.queries)
    prompt = llm.prompts[0][-1]["content"]
    assert "robber movement rule" in prompt and "Missing information" in prompt


def test_works_with_supervisor_apply_result():
    state = sample_state()
    state.queries_tried = ["old query"]
    result = Rewriter(llm=_llm(queries=["old query", "uno draw two rules"])).run(state)
    assert apply_result(state, result)
    assert state.current_queries == ["uno draw two rules"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
