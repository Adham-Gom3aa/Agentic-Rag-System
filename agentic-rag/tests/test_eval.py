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