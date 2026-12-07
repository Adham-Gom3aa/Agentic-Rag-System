"""
tests/test_eval.py  -  Owner: M5

Tests for the evaluation module. No API key needed.
"""

from __future__ import annotations

import json

import pytest

from core.contracts import QuestionType, RunOutcome, TestQuestion
from eval.run_eval import load_test_questions


def test_loads_all_questions():
    questions = load_test_questions()
    assert len(questions) >= 20
    assert all(isinstance(q, TestQuestion) for q in questions)


def test_ids_are_unique():
    ids = [q.id for q in load_test_questions()]
    assert len(ids) == len(set(ids))


def test_every_question_type_is_present():
    types = {q.type for q in load_test_questions()}
    assert types == set(QuestionType)


def test_follow_ups_point_to_an_earlier_question():
    questions = load_test_questions()
    position = {q.id: i for i, q in enumerate(questions)}
    for q in questions:
        if q.type == QuestionType.FOLLOW_UP:
            assert q.follow_up_of in position
            assert position[q.follow_up_of] < position[q.id]


def test_expected_outcomes_match_question_type():
    for q in load_test_questions():
        if q.type == QuestionType.AMBIGUOUS:
            assert q.expected_outcome == RunOutcome.CLARIFICATION_NEEDED
        elif q.type == QuestionType.UNANSWERABLE:
            assert q.expected_outcome == RunOutcome.INSUFFICIENT_EVIDENCE
        else:
            assert q.expected_outcome == RunOutcome.ANSWERED
            assert q.reference_answer


def test_broken_file_gives_clear_error(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"id": "q1"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_test_questions(bad)

        

# ---- run_questions -----------------------------------------------------------

from core.contracts import ChatResponse
from eval.run_eval import run_questions


def _fake_response(text="ok"):
    return ChatResponse(session_id="s", run_id="r", outcome=RunOutcome.ANSWERED, text=text,
                        citations=[], grounded=False, events=[], latency_ms=1.0,
                        agent_calls=1, retrieval_rounds=0)


def test_run_questions_answers_every_question():
    questions = load_test_questions()
    out = run_questions(questions, lambda q, h, s: _fake_response())
    assert set(out) == {q.id for q in questions}


def test_follow_up_shares_session_and_sees_history():
    questions = load_test_questions()
    seen = {}

    def runner(question, history, session_id):
        seen[question] = (session_id, len(history))
        return _fake_response()

    run_questions(questions, runner)
    first = next(q for q in questions if q.id == "q02")
    follow = next(q for q in questions if q.id == "q17")
    assert seen[follow.question][0] == seen[first.question][0]   # same session
    assert seen[follow.question][1] == 2                         # sees q02 + its answer


def test_normal_questions_get_fresh_sessions_without_history():
    questions = load_test_questions()
    seen = {}

    def runner(question, history, session_id):
        seen[question] = (session_id, len(history))
        return _fake_response()

    run_questions(questions, runner)
    q01 = next(q for q in questions if q.id == "q01")
    assert seen[q01.question][1] == 0


def test_a_crashing_runner_does_not_stop_the_run():
    questions = load_test_questions()

    def runner(question, history, session_id):
        raise RuntimeError("boom")

    out = run_questions(questions, runner)
    assert len(out) == len(questions)
    assert all(r.outcome == RunOutcome.FAILED for r in out.values())