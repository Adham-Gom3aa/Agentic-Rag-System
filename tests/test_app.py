"""Backend + Chat screen tests (demo agents, no API key needed).
Run:  python -m pytest tests/test_app.py -q"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("LLM_PROVIDER", "fake")

from agents.demo_agents import DEMO_AGENTS
from agents.supervisor import Supervisor
from app import AppBackend as _RealBackend
from core.contracts import RunOutcome
from core.llm import FakeLLM


def AppBackend():
    """Backend wired to the demo agents, so these tests check M1's chat logic only
    (they must not depend on teammates' real agents or on Gemini)."""
    return _RealBackend(supervisor=Supervisor(
        {name: cls(llm=FakeLLM()) for name, cls in DEMO_AGENTS.items()}))


def test_ask_and_history():
    b = AppBackend()
    sid = b.new_session().session_id
    r = b.ask(sid, "Can you stack Draw Two cards in UNO?")
    assert r.outcome == RunOutcome.ANSWERED and r.citations
    hist = b.get_history(sid)
    assert [m.role for m in hist] == ["user", "assistant"]
    assert b.last_response(sid) is r


def test_sessions_do_not_mix():
    b = AppBackend()
    a, c = b.new_session().session_id, b.new_session().session_id
    b.ask(a, "What happens when you roll a 7 in Catan?")
    assert b.get_history(c) == []


def test_clear_history():
    b = AppBackend()
    sid = b.new_session().session_id
    b.ask(sid, "hello")
    b.clear_history(sid)
    assert b.get_history(sid) == [] and b.last_response(sid) is None


def test_clarify_and_unknown_session():
    b = AppBackend()
    r = b.ask("s_new", "deadline?")          # session created on the fly
    assert r.outcome == RunOutcome.CLARIFICATION_NEEDED
    assert len(b.get_history("s_new")) == 2


def test_settings_validation():
    b = AppBackend()
    s = b.get_settings()
    s.top_k = 0
    assert b.update_settings(s)


def test_streamlit_chat_screen():
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        return  # streamlit not installed
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180).run()
    assert not at.exception
    at.chat_input[0].set_value("Can you stack Draw Two cards in UNO?").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Draw Two" in text


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok ", n)