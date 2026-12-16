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

def _status_rows(be, questions, modes) -> list[dict]:
    """One row per question, one column per mode: not run / passed / failed."""
    rows = []
    for q in questions:
        row = {"Question": q.id, "Type": str(getattr(q.type, "value", q.type))}
        for mode in modes:
            case = be.JOB.store.get_case(mode, q.id)
            row[MODE_LABELS[mode]] = "not run" if case is None else ("passed" if case.passed else "failed")
        rows.append(row)
    return rows


def _live_panel(be, questions, modes) -> None:
    """Progress + status table. Refreshes itself every 2 s while a run is going."""
    job = be.JOB
    if job.running:
        st.session_state["eval_was_running"] = True
        st.progress(min(job.done / job.total, 1.0) if job.total else 0.0,
                    text=f"{job.done} of {job.total} answers done")
        for line in job.active_lines():
            st.caption(f"Running: {line}")
    elif st.session_state.pop("eval_was_running", False):
        st.rerun()                      # the run just finished: refresh the whole screen once
    for message in job.errors:
        st.warning(message)
    st.dataframe(_status_rows(be, questions, modes), hide_index=True)


def _start(be, backend, questions, modes, batch_size, only_missing) -> None:
    work = be.plan_work(questions, modes, only_missing)
    if not work:
        st.info("Nothing to run: every selected question already has a saved answer.")
        return
    be.JOB.start(backend, work, batch_size)
    st.rerun()


def _answers_view(be, backend, questions, modes, batch_size) -> None:
    section("Answers")
    by_id = {q.id: q for q in questions}
    picked = st.selectbox("Question", list(by_id), key="eval_pick",
                          format_func=lambda i: f"{i} - {by_id[i].question[:70]}")
    q = by_id[picked]
    st.markdown(f"**Question:** {q.question}")
    if q.reference_answer:
        st.markdown(f"**Reference answer:** {q.reference_answer}")
    st.caption("A follow-up question is asked again together with the questions it follows "
               "(for context). Only its own saved answer is replaced.")
    for mode, column in zip(modes, st.columns(len(modes))):
        with column:
            st.markdown(f"**{MODE_LABELS[mode]}**")
            case = be.JOB.store.get_case(mode, q.id)
            if case is None:
                st.caption("Not run yet.")
            else:
                st.markdown(f"{'Passed' if case.passed else 'Failed'} · {case.outcome.value} · "
                            f"{case.latency_ms / 1000:.1f}s")
                st.write(case.answer_text)
                for c in be.JOB.store.citations(mode, q.id):
                    page = f", p.{c['page']}" if c.get("page") is not None else ""
                    st.caption(f"{c['doc_name']}{page} [{c['chunk_id']}]")
                if case.failure_reason:
                    st.caption(f"Why failed: {case.failure_reason}")
            if st.button("Run this one again", key=f"rerun_{mode.value}_{q.id}",
                         disabled=be.JOB.running):
                be.JOB.start(backend, [(mode, be.chain_for(questions, q.id), {q.id})], 1)
                st.rerun()


def render(backend) -> None:
    st.markdown("### Evaluation")
    st.caption("Same questions, three systems: direct LLM, traditional RAG and agentic RAG. "
               "Retrieval metrics are N/A for the direct LLM because it does not search. "
               "Answers are saved as soon as they finish.")

    try:
        from eval import batch_eval as be
        questions = be.ev.load_test_questions()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load the evaluation: {type(exc).__name__}: {exc}")
        return
    st.markdown(f"**{len(questions)}** test questions loaded.")
    job = be.JOB

    chosen = st.multiselect("Modes to run", list(EvalMode), default=list(EvalMode),
                            format_func=lambda m: MODE_LABELS[m], key="eval_modes")
    batch_size = st.number_input("Questions at the same time", min_value=1, max_value=8,
                                 value=3, step=1, key="eval_batch")
    st.caption("Latency and token numbers are less exact when questions run at the same time. "
               "Set this to 1 when you collect the final numbers for the report.")

    run_col, all_col, stop_col, clear_col = st.columns(4)
    with run_col:
        if st.button("Run remaining", type="primary", disabled=job.running or not chosen):
            _start(be, backend, questions, chosen, batch_size, only_missing=True)
    with all_col:
        if st.button("Run all again", disabled=job.running or not chosen):
            _start(be, backend, questions, chosen, batch_size, only_missing=False)
    with stop_col:
        if st.button("Stop", disabled=not job.running):
            job.stop.set()
            st.caption("Stopping after the current questions finish...")
    with clear_col:
        if st.button("Clear saved results", disabled=job.running):
            job.store.clear()
            st.rerun()

    if not chosen:
        st.info("Choose at least one mode.", icon=":material/info:")
        return

    section("Progress")
    panel = st.fragment(run_every=2 if job.running else None)(_live_panel)
    panel(be, questions, chosen)

    from core.llm import get_llm
    report = be.build_report(questions, chosen, job.store, getattr(get_llm(), "model", ""))
    if report.summaries:
        section("Summary")
        st.dataframe(summary_rows(report), hide_index=True)
        st.bar_chart(pass_rates(report))
        st.caption(f"Model: {report.model_name}. Pass rate per mode shown above.")
        if st.button("Save report file"):
            st.success(f"Saved {be.save_report(report).name} in eval/results/")

        section("Failed cases")
        failed = case_rows(report, only_failed=True)
        if failed:
            st.dataframe(failed, hide_index=True)
        else:
            st.success("No failed cases.", icon=":material/check_circle:")

    _answers_view(be, backend, questions, chosen, batch_size)