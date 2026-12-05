"""Tests for the shared foundation (contracts, LLM helpers, tools, state, BaseAgent).
Run from the project root:  python -m pytest -q   (or:  python tests/test_foundation.py)"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.base_agent import AgentError, BaseAgent
from core.contracts import (AgentName, Grade, Plan, Route, RouteDecision, RetrievalResult,
                            RetrievalMode, Status, ToolCall, from_dict, to_dict)
from core.fakes import fake_search_tools, sample_scored_chunks, sample_state
from core.llm import FakeLLM, LLMJSONError, extract_json, validate_llm_json
from core.state import apply_result, limits_reached, record_event


def test_from_dict_nested():
    plan = from_dict(Plan, {"complexity": "complex", "retrieval_plan": "search each game",
                            "summary": "2 parts",
                            "subquestions": [{"id": "sq1", "text": "UNO wild"},
                                             {"id": "sq2", "text": "Monopoly jail"}]})
    assert plan.subquestions[1].text == "Monopoly jail"
    assert plan.complexity.value == "complex"


def test_from_dict_missing_field():
    try:
        from_dict(RouteDecision, {"route": "general"})
        assert False
    except TypeError as e:
        assert "summary" in str(e)


def test_round_trip():
    st = sample_state()
    st.evidence = sample_scored_chunks("uno")
    assert to_dict(st)["evidence"][0]["chunk"]["doc_name"]


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": 2} hope it helps') == {"a": 2}
    try:
        extract_json("no json here")
        assert False
    except LLMJSONError:
        pass


def test_validate_bad_enum():
    try:
        validate_llm_json('{"route": "maybe", "summary": "x"}', RouteDecision)
        assert False
    except LLMJSONError:
        pass


def test_complete_json_retries_once():
    llm = FakeLLM(["not json", '{"route": "knowledge", "summary": "rules"}'])
    d = llm.complete_json("q", RouteDecision)
    assert d.route == Route.KNOWLEDGE and llm.calls == 2


def test_tools_validation_and_call():
    tools = fake_search_tools()
    assert tools.call(ToolCall("nope", {})).status == Status.ERROR
    assert tools.call(ToolCall("hybrid_search", {})).status == Status.ERROR
    assert tools.call(ToolCall("hybrid_search", {"query": "uno", "top_k": True})).status == Status.ERROR
    ok = tools.call(ToolCall("hybrid_search", {"query": "draw two uno", "top_k": 3}))
    assert ok.status == Status.OK and len(ok.data) == 3


class _Router(BaseAgent):
    name = AgentName.ROUTER

    def _run(self, state):
        d = self.llm.complete_json(state.question, RouteDecision)
        return d, d.summary


class _Broken(BaseAgent):
    name = AgentName.GRADER

    def _run(self, state):
        raise AgentError("no evidence")


def test_agent_run_and_state():
    st = sample_state()
    r = _Router(llm=FakeLLM(['{"route": "knowledge", "summary": "UNO rules"}'])).run(st)
    assert r.status == Status.OK and r.duration_ms >= 0
    record_event(st, r)
    assert apply_result(st, r) and st.route.route == Route.KNOWLEDGE
    assert st.events[0].order == 1 and st.agent_calls == 1

    bad = _Broken(llm=FakeLLM()).run(st)
    assert bad.status == Status.ERROR and bad.error == "no evidence"
    assert not apply_result(st, bad)


def test_wrong_output_type_rejected():
    st = sample_state()
    r = _Router(llm=FakeLLM(['{"route": "general", "summary": "hi"}'])).run(st)
    r.output = Grade(sufficient=True, accepted_chunk_ids=[], missing_information=[])
    assert not apply_result(st, r) and st.errors


def test_retriever_updates_queries_and_limits():
    st = sample_state()
    from core.contracts import AgentResult
    for _ in range(3):
        apply_result(st, AgentResult(agent=AgentName.RETRIEVER, status=Status.OK,
                                     output=RetrievalResult(candidates=[], queries_used=["uno"],
                                                            mode=RetrievalMode.HYBRID)))
    assert st.queries_tried == ["uno"] and st.retrieval_round == 3
    assert limits_reached(st)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
