"""
tests/test_grader.py  -  Owner: M5

Tests for the Grader agent. They use FakeLLM, so no API key is needed.
"""

from __future__ import annotations

import json

from agents.grader import Grader
from core.contracts import AgentName, Grade, Status
from core.fakes import sample_scored_chunks, sample_state
from core.llm import FakeLLM, LLMError

QUESTION = "Can you stack Draw Two cards in UNO?"
DRAW_TWO_ID = "doc_uno_c0000"      # the Draw Two chunk in core/fakes.py


def make_state():
    state = sample_state(QUESTION)
    state.evidence = sample_scored_chunks(QUESTION)
    return state


def reply(**fields) -> str:
    """Build a fake LLM reply (JSON text) with sensible defaults."""
    data = {"sufficient": True, "accepted_chunk_ids": [DRAW_TWO_ID],
            "missing_information": [], "per_subquestion": [], "summary": "ok"}
    data.update(fields)
    return json.dumps(data)


def test_sufficient_evidence():
    result = Grader(llm=FakeLLM([reply()])).run(make_state())
    assert result.status == Status.OK
    assert result.agent == AgentName.GRADER
    assert isinstance(result.output, Grade)
    assert result.output.sufficient is True
    assert result.output.accepted_chunk_ids == [DRAW_TWO_ID]
    assert result.output.missing_information == []


def test_not_sufficient_keeps_missing_information():
    llm = FakeLLM([reply(sufficient=False, accepted_chunk_ids=[],
                         missing_information=["Rule about stacking is missing"])])
    result = Grader(llm=llm).run(make_state())
    assert result.output.sufficient is False
    assert result.output.missing_information == ["Rule about stacking is missing"]


def test_invented_chunk_ids_are_removed():
    llm = FakeLLM([reply(accepted_chunk_ids=[DRAW_TWO_ID, "doc_fake_c9999"])])
    result = Grader(llm=llm).run(make_state())
    assert result.output.accepted_chunk_ids == [DRAW_TWO_ID]


def test_sufficient_with_only_invented_ids_becomes_not_sufficient():
    llm = FakeLLM([reply(accepted_chunk_ids=["doc_fake_c9999"])])
    result = Grader(llm=llm).run(make_state())
    assert result.output.sufficient is False
    assert result.output.accepted_chunk_ids == []
    assert result.output.missing_information        # not empty


def test_sufficient_clears_missing_information():
    llm = FakeLLM([reply(missing_information=["something"])])
    result = Grader(llm=llm).run(make_state())
    assert result.output.sufficient is True
    assert result.output.missing_information == []


def test_not_sufficient_gets_default_missing_information():
    llm = FakeLLM([reply(sufficient=False, accepted_chunk_ids=[], missing_information=[])])
    result = Grader(llm=llm).run(make_state())
    assert result.output.sufficient is False
    assert result.output.missing_information        # filled with a default message


def test_no_evidence_skips_the_llm():
    state = make_state()
    state.evidence = []
    llm = FakeLLM([reply()])
    result = Grader(llm=llm).run(state)
    assert llm.calls == 0
    assert result.status == Status.OK
    assert result.output.sufficient is False


def test_invalid_json_falls_back_to_not_sufficient():
    llm = FakeLLM(["this is not json"])
    result = Grader(llm=llm).run(make_state())
    assert result.status == Status.OK
    assert result.output.sufficient is False
    assert "fallback" in result.summary.lower()


def test_llm_failure_returns_error_result():
    def boom(messages):
        raise LLMError("network down")

    result = Grader(llm=FakeLLM(responder=boom)).run(make_state())
    assert result.status == Status.ERROR
    assert result.output is None
    assert "LLM call failed" in result.error


def test_prompt_contains_question_and_chunk_ids():
    llm = FakeLLM([reply()])
    Grader(llm=llm).run(make_state())
    sent = " ".join(m["content"] for m in llm.prompts[0])
    assert QUESTION in sent
    assert DRAW_TWO_ID in sent