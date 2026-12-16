"""Tests for gui/activity.py (M3).  Run:  python -m pytest tests/test_activity.py -q"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.contracts import AgentName, Event, Status
from gui.activity import duration_by_agent, find_route, retrieval_attempts

A = AgentName


def _ev(order, agent, summary="", status=Status.OK, ms=10.0):
    return Event(order=order, agent=agent, status=status, summary=summary,
                 started_at=0.0, duration_ms=ms)


def _retry_run():
    names = [A.ROUTER, A.PLANNER, A.RETRIEVER, A.RERANKER, A.GRADER,          # attempt 1
             A.REWRITER, A.RETRIEVER, A.RERANKER, A.GRADER,                    # attempt 2
             A.GENERATOR, A.VERIFIER]
    return [_ev(i + 1, n, "Route: knowledge" if n == A.ROUTER else n.value)
            for i, n in enumerate(names)]


def test_groups_retry_into_two_attempts():
    attempts = retrieval_attempts(_retry_run())
    assert len(attempts) == 2
    assert [e.agent for e in attempts[0]] == [A.RETRIEVER, A.RERANKER, A.GRADER]
    assert [e.agent for e in attempts[1]] == [A.REWRITER, A.RETRIEVER, A.RERANKER, A.GRADER]


def test_general_path_has_no_attempts():
    events = [_ev(1, A.ROUTER, "Route: general"), _ev(2, A.GENERATOR), _ev(3, A.VERIFIER)]
    assert retrieval_attempts(events) == []
    assert find_route(events) == "Route: general"


def test_rewriter_without_search_is_kept():
    events = [_ev(1, A.ROUTER), _ev(2, A.PLANNER), _ev(3, A.REWRITER, "No new queries left")]
    assert [[e.agent for e in a] for a in retrieval_attempts(events)] == [[A.REWRITER]]


def test_duration_totals():
    totals = duration_by_agent(_retry_run())
    assert totals["retriever"] == 20.0 and totals["router"] == 10.0


def test_screen_renders_after_a_question():
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        return

    def page():
        import streamlit as st
        from app import AppBackend
        from gui import activity
        if "backend" not in st.session_state:
            b = AppBackend()
            st.session_state.backend = b
            st.session_state.session_id = b.new_session().session_id
            r = b.ask(st.session_state.session_id, "Can you stack Draw Two cards in UNO?")
            st.session_state.traces = {1: r}
        activity.render(st.session_state.backend)

    os.environ.setdefault("LLM_PROVIDER", "fake")
    at = AppTest.from_function(page, default_timeout=180)
    os.chdir(ROOT)
    at.run()
    assert not at.exception, at.exception
    assert any("Agent calls" in m.label for m in at.metric)
    assert at.dataframe, "execution table missing"


def test_screen_empty_state():
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        return

    def page():
        from app import AppBackend
        from gui import activity
        activity.render(AppBackend())

    at = AppTest.from_function(page, default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert at.info, "should tell the user to ask a question first"


def test_attempt_numbers():
    from gui.activity import attempt_numbers
    nums = attempt_numbers(_retry_run())
    assert nums[3] == 1 and nums[6] == 2 and 1 not in nums      # router has no attempt
