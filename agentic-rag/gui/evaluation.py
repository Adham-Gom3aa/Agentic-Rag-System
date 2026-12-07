"""
gui/evaluation.py  -  Owner: M5
Screen 6 - Evaluation.

Compares 3 modes on the same test questions:
  direct LLM, traditional RAG, agentic RAG.
Shows a summary table, a per-question table, and the failed cases.
The screen calls only eval.backend_eval (never the agents directly).
"""

from __future__ import annotations

from typing import Optional

import streamlit as st

from core.contracts import EvalMode, EvalReport, EvalSummary
from gui.style import section

MODE_LABELS = {
    EvalMode.DIRECT_LLM: "Direct LLM",
    EvalMode.TRADITIONAL_RAG: "Traditional RAG",
    EvalMode.AGENTIC_RAG: "Agentic RAG",
}


# ---------------------------------------------------------------------------
# Pure helpers (no Streamlit, easy to unit-test)
# ---------------------------------------------------------------------------

def _fmt(value: Optional[float], digits: int = 2) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def summary_rows(report: EvalReport) -> list[dict]:
    """One row per mode for the comparison table."""
    rows = []
    for s in report.summaries:
        rows.append({
            "Mode": MODE_LABELS.get(s.mode, s.mode.value),
            "Questions": s.num_questions,
            "Correctness": _fmt(s.avg_correctness),
            "Abstention accuracy": _fmt(s.abstention_accuracy),
            "Faithfulness": _fmt(s.avg_faithfulness),
            "Citation validity": _fmt(s.avg_citation_validity),
            "Latency (s)": _fmt(s.avg_latency_ms / 1000),
            "Agent calls": _fmt(s.avg_agent_calls, 1),
            "Retrieval rounds": _fmt(s.avg_retrieval_rounds, 1),
            "Tokens": "N/A" if s.total_tokens is None else s.total_tokens,
        })
    return rows


def case_rows(report: EvalReport, only_failed: bool = False) -> list[dict]:
    """One row per (question, mode)."""
    rows = []
    for c in report.cases:
        if only_failed and c.passed:
            continue
        rows.append({
            "Question": c.question_id,
            "Mode": MODE_LABELS.get(c.mode, c.mode.value),
            "Passed": "yes" if c.passed else "no",
            "Outcome": c.outcome.value,
            "Correctness": _fmt(c.correctness),
            "Faithfulness": _fmt(c.faithfulness),
            "Latency (s)": _fmt(c.latency_ms / 1000),
            "Why failed": c.failure_reason or "",
        })
    return rows


def pass_rates(report: EvalReport) -> dict[str, float]:
    """{mode label: share of passed questions}."""
    rates = {}
    for s in report.summaries:
        cases = [c for c in report.cases if c.mode == s.mode]
        rates[MODE_LABELS.get(s.mode, s.mode.value)] = (
            sum(1 for c in cases if c.passed) / len(cases) if cases else 0.0)
    return rates


# ---------------------------------------------------------------------------
# Screen
# ---------------------------------------------------------------------------

def _run(backend, modes: list[EvalMode]) -> Optional[EvalReport]:
    try:
        from eval.backend_eval import evaluate
        return evaluate(backend, modes)
    except Exception as exc:  # noqa: BLE001 - show the problem, do not crash the app
        st.error(f"The evaluation failed: {type(exc).__name__}: {exc}")
        return None


def render(backend) -> None:
    st.markdown("### Evaluation")
    st.caption("Same questions, three systems: direct LLM, traditional RAG and agentic RAG. "
               "Retrieval metrics are N/A for the direct LLM because it does not search.")

    try:
        from eval.backend_eval import load_test_questions
        questions = load_test_questions()
        st.markdown(f"**{len(questions)}** test questions loaded.")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load the test questions: {exc}")
        return

    chosen = st.multiselect("Modes to run", list(EvalMode), default=list(EvalMode),
                            format_func=lambda m: MODE_LABELS[m], key="eval_modes")
    st.warning("Running the evaluation calls the LLM many times and can take several minutes. "
               "Free API keys may hit rate limits.", icon=":material/warning:")

    if st.button("Run evaluation", type="primary", disabled=not chosen):
        with st.spinner("Running the evaluation..."):
            report = _run(backend, chosen)
        if report is not None:
            st.session_state["eval_report"] = report

    report: Optional[EvalReport] = st.session_state.get("eval_report")
    if report is None:
        st.info("Press **Run evaluation** to compare the modes.", icon=":material/info:")
        return

    section("Summary")
    st.dataframe(summary_rows(report), use_container_width=True, hide_index=True)
    st.bar_chart(pass_rates(report))
    st.caption(f"Model: {report.model_name}. Pass rate per mode shown above.")

    section("Failed cases")
    failed = case_rows(report, only_failed=True)
    if failed:
        st.dataframe(failed, use_container_width=True, hide_index=True)
    else:
        st.success("No failed cases.", icon=":material/check_circle:")

    with st.expander("All results"):
        st.dataframe(case_rows(report), use_container_width=True, hide_index=True)