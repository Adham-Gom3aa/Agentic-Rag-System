"""
tests/test_verifier.py  -  Owner: M5

Tests for the Verifier agent. They use FakeLLM, so no API key is needed.
"""

from __future__ import annotations

import json

from agents.verifier import Verifier
from core.contracts import AgentName, Answer, Citation, Status, Verdict, Verification
from core.fakes import sample_chunks, sample_citation, sample_scored_chunks, sample_state
from core.llm import FakeLLM, LLMError

QUESTION = "Can you stack Draw Two cards in UNO?"
DRAW_TWO_ID = "doc_uno_c0000"      # the Draw Two chunk in core/fakes.py
ANSWER_TEXT = f"Yes, a Draw Two card may be played on another Draw Two card [{DRAW_TWO_ID}]."


def make_state():
    state = sample_state(QUESTION)
    state.evidence = sample_scored_chunks(QUESTION)
    state.answer = Answer(text=ANSWER_TEXT,
                          citations=[sample_citation(sample_chunks()[0])],
                          grounded=True)
    return state


def general_state():
    state = sample_state("Hello, who are you?")
    state.answer = Answer(text="I am an assistant for board game rules.",
                          citations=[], grounded=False)
    return state


def reply(**fields) -> str:
    """Build a fake LLM reply (JSON text) with sensible defaults."""
    data = {"verdict": "pass", "reason": "ok", "unsupported_claims": [], "missing_parts": []}
    data.update(fields)
    return json.dumps(data)


def test_pass():
    result = Verifier(llm=FakeLLM([reply()])).run(make_state())
    assert result.status == Status.OK
    assert result.agent == AgentName.VERIFIER
    assert isinstance(result.output, Verification)
    assert result.output.verdict == Verdict.PASS


def test_revise_keeps_unsupported_claims():
    llm = FakeLLM([reply(verdict="revise", reason="Invented fact",
                         unsupported_claims=["Players get 10 cards"])])
    result = Verifier(llm=llm).run(make_state())
    assert result.output.verdict == Verdict.REVISE
    assert result.output.unsupported_claims == ["Players get 10 cards"]


def test_retrieve_more():
    llm = FakeLLM([reply(verdict="retrieve_more", reason="Evidence lacks the rule",
                         missing_parts=["stacking rule"])])
    result = Verifier(llm=llm).run(make_state())
    assert result.output.verdict == Verdict.RETRIEVE_MORE
    assert result.output.missing_parts == ["stacking rule"]


def test_invalid_citation_object_forces_revise_without_llm():
    state = make_state()
    state.answer.citations = [Citation(chunk_id="doc_fake_c9999", doc_id="doc_fake",
                                       doc_name="fake.pdf", page=1, excerpt="x")]
    llm = FakeLLM([reply()])
    result = Verifier(llm=llm).run(state)
    assert llm.calls == 0
    assert result.output.verdict == Verdict.REVISE
    assert result.output.invalid_citations == ["doc_fake_c9999"]


def test_invalid_inline_marker_forces_revise():
    state = make_state()
    state.answer.text = "Yes, you can stack them [doc_fake_c9999]."
    llm = FakeLLM([reply()])
    result = Verifier(llm=llm).run(state)
    assert llm.calls == 0
    assert result.output.verdict == Verdict.REVISE
    assert "doc_fake_c9999" in result.output.invalid_citations


def test_grounded_answer_without_citations_forces_revise():
    state = make_state()
    state.answer.text = "Yes, you can stack them."
    state.answer.citations = []
    llm = FakeLLM([reply()])
    result = Verifier(llm=llm).run(state)
    assert llm.calls == 0
    assert result.output.verdict == Verdict.REVISE


def test_grounded_answer_without_evidence_asks_for_more_search():
    state = make_state()
    state.evidence = []
    llm = FakeLLM([reply()])
    result = Verifier(llm=llm).run(state)
    assert llm.calls == 0
    assert result.output.verdict == Verdict.RETRIEVE_MORE


def test_pass_with_unsupported_claims_becomes_revise():
    llm = FakeLLM([reply(verdict="pass", unsupported_claims=["something invented"])])
    result = Verifier(llm=llm).run(make_state())
    assert result.output.verdict == Verdict.REVISE


def test_general_answer_passes_without_citations():
    result = Verifier(llm=FakeLLM([reply()])).run(general_state())
    assert result.status == Status.OK
    assert result.output.verdict == Verdict.PASS


def test_general_answer_never_retrieves_more():
    llm = FakeLLM([reply(verdict="retrieve_more", reason="needs documents")])
    result = Verifier(llm=llm).run(general_state())
    assert result.output.verdict == Verdict.REVISE


def test_no_answer_returns_error_result():
    state = make_state()
    state.answer = None
    result = Verifier(llm=FakeLLM([reply()])).run(state)
    assert result.status == Status.ERROR
    assert "No answer" in result.error


def test_invalid_json_falls_back_to_pass_with_note():
    result = Verifier(llm=FakeLLM(["this is not json"])).run(make_state())
    assert result.status == Status.OK
    assert result.output.verdict == Verdict.PASS
    assert "fallback" in result.summary.lower()


def test_llm_failure_returns_error_result():
    def boom(messages):
        raise LLMError("network down")

    result = Verifier(llm=FakeLLM(responder=boom)).run(make_state())
    assert result.status == Status.ERROR
    assert result.output is None
    assert "LLM call failed" in result.error


def test_prompt_contains_question_answer_and_chunk_id():
    llm = FakeLLM([reply()])
    Verifier(llm=llm).run(make_state())
    sent = " ".join(m["content"] for m in llm.prompts[0])
    assert QUESTION in sent
    assert ANSWER_TEXT in sent
    assert DRAW_TWO_ID in sent