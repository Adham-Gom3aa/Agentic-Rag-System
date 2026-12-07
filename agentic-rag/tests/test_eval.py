"""
tests/test_eval.py  -  Owner: M5

Tests for the evaluation module. No API key needed.
"""

from __future__ import annotations

import json

import pytest

from core.contracts import QuestionType, RunOutcome, TestQuestion
from eval.run_eval import load_test_questions

import eval.run_eval as _run_eval_module
_run_eval_module.PAUSE_BETWEEN_QUESTIONS = 0.0     # no waiting in tests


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


# ---- metrics in code ---------------------------------------------------------

from core.contracts import Citation, EvalMode
from eval.run_eval import (build_case_result, citation_validity, cited_expected_doc,
                           correct_abstention)


def _q(qid):
    return next(q for q in load_test_questions() if q.id == qid)


def _resp(outcome=RunOutcome.ANSWERED, citations=None):
    r = _fake_response()
    r.outcome = outcome
    r.citations = citations or []
    return r


def _cit(doc_name="UNO.pdf"):
    return Citation(chunk_id="doc_uno_c0001", doc_id="doc_uno", doc_name=doc_name,
                    page=1, excerpt="text")


def test_citation_validity_none_without_citations():
    assert citation_validity(_resp()) is None


def test_citation_validity_full_for_good_citations():
    assert citation_validity(_resp(citations=[_cit()])) == 1.0


def test_cited_expected_doc_matches_file_name():
    assert cited_expected_doc(_resp(citations=[_cit("UNO.pdf")]), _q("q01")) is True
    assert cited_expected_doc(_resp(citations=[_cit("MONOPOLY.pdf")]), _q("q01")) is False
    assert cited_expected_doc(_resp(), _q("q21")) is None


def test_correct_abstention_for_unanswerable():
    q = _q("q24")
    assert correct_abstention(_resp(RunOutcome.INSUFFICIENT_EVIDENCE), q) is True
    assert correct_abstention(_resp(RunOutcome.ANSWERED), q) is False
    assert correct_abstention(_resp(), _q("q01")) is None


def test_build_case_result_direct_llm_has_no_retrieval_metrics():
    case = build_case_result(_q("q01"), EvalMode.DIRECT_LLM, _resp(), correctness=1.0)
    assert case.citation_validity is None
    assert case.retrieval_rounds is None
    assert case.faithfulness is None
    assert case.passed is True


def test_build_case_result_wrong_abstention_fails_with_reason():
    case = build_case_result(_q("q27"), EvalMode.DIRECT_LLM, _resp(RunOutcome.ANSWERED))
    assert case.passed is False
    assert "expected insufficient_evidence" in case.failure_reason


# ---- LLM judge ---------------------------------------------------------------

from core.llm import FakeLLM
from eval.run_eval import judge_correctness, judge_faithfulness


def test_judge_correctness_returns_score_from_llm():
    llm = FakeLLM(['{"score": 1.0, "reason": "same facts"}'])
    result = judge_correctness(llm, _q("q01"), _resp())
    assert result.score == 1.0


def test_judge_snaps_odd_scores_to_the_rubric():
    llm = FakeLLM(['{"score": 0.7, "reason": "mostly"}'])
    assert judge_correctness(llm, _q("q01"), _resp()).score == 0.5


def test_judge_with_invalid_json_gives_zero():
    llm = FakeLLM(["not json"])
    result = judge_correctness(llm, _q("q01"), _resp())
    assert result.score == 0.0
    assert "judge failed" in result.reason


def test_judge_correctness_skips_llm_without_reference():
    llm = FakeLLM(['{"score": 1.0}'])
    assert judge_correctness(llm, _q("q21"), _resp()).score == 0.0
    assert llm.calls == 0


def test_judge_faithfulness_none_without_citations():
    llm = FakeLLM(['{"score": 1.0}'])
    assert judge_faithfulness(llm, _resp(), lambda cid: None) is None
    assert llm.calls == 0


def test_judge_faithfulness_uses_cited_chunks():
    llm = FakeLLM(['{"score": 1.0, "reason": "supported"}'])
    result = judge_faithfulness(llm, _resp(citations=[_cit()]), lambda cid: None)
    assert result.score == 1.0
    assert "doc_uno_c0001" in " ".join(m["content"] for m in llm.prompts[0])


# ---- run_evaluation ----------------------------------------------------------

from eval.run_eval import run_evaluation


def _judge_llm():
    return FakeLLM(['{"score": 1.0, "reason": "ok"}'])


def test_run_evaluation_builds_report_for_every_mode():
    runner = lambda q, h, s: _fake_response()
    runners = {m: runner for m in EvalMode}
    report = run_evaluation(list(EvalMode), runners, _judge_llm(), lambda cid: None,
                            save=False)
    questions = load_test_questions()
    assert [s.mode for s in report.summaries] == list(EvalMode)
    assert len(report.cases) == 3 * len(questions)
    assert all(s.num_questions == len(questions) for s in report.summaries)


def test_direct_llm_summary_has_na_retrieval_metrics():
    runners = {EvalMode.DIRECT_LLM: lambda q, h, s: _fake_response()}
    report = run_evaluation([EvalMode.DIRECT_LLM], runners, _judge_llm(), lambda cid: None,
                            save=False)
    summary = report.summaries[0]
    assert summary.avg_faithfulness is None
    assert summary.avg_citation_validity is None
    assert summary.avg_retrieval_rounds is None


def test_run_evaluation_saves_a_json_file(tmp_path, monkeypatch):
    import eval.run_eval as module
    monkeypatch.setattr(module, "RESULTS_DIR", tmp_path)
    runners = {EvalMode.DIRECT_LLM: lambda q, h, s: _fake_response()}
    run_evaluation([EvalMode.DIRECT_LLM], runners, _judge_llm(), lambda cid: None)
    files = list(tmp_path.glob("report_*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text(encoding="utf-8"))["summaries"]