"""Checks that eval/test_questions.json is valid. Run: python -m pytest -q"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import core.contracts as contracts
from core.contracts import QuestionType, RunOutcome, from_dict


def load():
    with open(config.TEST_QUESTIONS_FILE, encoding="utf-8") as f:
        return [from_dict(contracts.TestQuestion, item) for item in json.load(f)]


def test_file_loads_into_contract():
    assert len(load()) >= 20


def test_ids_are_unique():
    ids = [q.id for q in load()]
    assert len(ids) == len(set(ids))


def test_all_question_types_are_covered():
    types = {q.type for q in load()}
    assert types == set(QuestionType)


def test_answerable_questions_have_reference_and_source():
    for q in load():
        if q.type != QuestionType.UNANSWERABLE and q.expected_outcome == RunOutcome.ANSWERED:
            assert q.reference_answer.strip(), q.id
            assert q.expected_doc_ids, q.id


def test_ambiguous_and_unanswerable_expect_the_right_outcome():
    for q in load():
        if q.type == QuestionType.AMBIGUOUS:
            assert q.expected_outcome == RunOutcome.CLARIFICATION_NEEDED, q.id
        if q.type == QuestionType.UNANSWERABLE:
            assert q.expected_outcome == RunOutcome.INSUFFICIENT_EVIDENCE, q.id


def test_follow_ups_point_to_an_earlier_question():
    questions = load()
    ids = [q.id for q in questions]
    for q in questions:
        if q.type == QuestionType.FOLLOW_UP:
            assert q.follow_up_of in ids, q.id
            assert ids.index(q.follow_up_of) < ids.index(q.id), q.id


def test_multi_document_questions_use_two_or_more_documents():
    for q in load():
        if q.type == QuestionType.MULTI_DOCUMENT:
            assert len(set(q.expected_doc_ids)) >= 2, q.id


def test_expected_documents_exist_in_the_collection():
    files = {p.name for p in config.DOCUMENTS_DIR.glob("*.pdf")} | \
            {p.name for p in config.DOCUMENTS_DIR.glob("*.txt")}
    if not files:
        return                       # documents are not on this machine
    for q in load():
        for name in q.expected_doc_ids:
            assert name in files, f"{q.id}: {name} not in data/documents"
