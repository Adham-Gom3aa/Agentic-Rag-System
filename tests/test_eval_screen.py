"""tests/test_eval_screen.py  -  Owner: M5"""

from __future__ import annotations

from core.contracts import EvalCaseResult, EvalMode, EvalReport, EvalSummary, RunOutcome
from gui.evaluation import case_rows, pass_rates, summary_rows


def _report():
    cases = [
        EvalCaseResult("q01", EvalMode.DIRECT_LLM, "a", RunOutcome.ANSWERED, 1.0, passed=True),
        EvalCaseResult("q02", EvalMode.DIRECT_LLM, "b", RunOutcome.ANSWERED, 0.0,
                       passed=False, failure_reason="low correctness (0.00)"),
    ]
    summary = EvalSummary(mode=EvalMode.DIRECT_LLM, num_questions=2, avg_correctness=0.5,
                          abstention_accuracy=None, avg_faithfulness=None,
                          avg_citation_validity=None, avg_latency_ms=1000.0,
                          avg_agent_calls=1.0, avg_retrieval_rounds=None)
    return EvalReport(model_name="fake", summaries=[summary], cases=cases)


def test_summary_rows_show_na_for_direct_llm():
    row = summary_rows(_report())[0]
    assert row["Mode"] == "Direct LLM"
    assert row["Faithfulness"] == "N/A"
    assert row["Retrieval rounds"] == "N/A"


def test_case_rows_can_show_only_failed():
    rows = case_rows(_report(), only_failed=True)
    assert [r["Question"] for r in rows] == ["q02"]
    assert rows[0]["Why failed"] == "low correctness (0.00)"


def test_pass_rates():
    assert pass_rates(_report()) == {"Direct LLM": 0.5}