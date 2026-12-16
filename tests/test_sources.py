"""Tests for gui/sources.py (M6).  Run:  python -m pytest tests/test_sources.py -q"""

import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.contracts import Chunk, ChatResponse, Citation, Message, RunOutcome
from gui.sources import (citations_markdown, group_by_document, highlight_excerpt, number_markers,
                         page_label)

C1 = Citation("doc_uno_c0000", "doc_uno", "uno.pdf", 1, "Draw Two makes the next player draw 2 cards.")
C2 = Citation("doc_uno_c0001", "doc_uno", "uno.pdf", None, "Wild Draw Four lets you call a color.")
C3 = Citation("doc_catan_c0005", "doc_catan", "catan.pdf", 5, "Discard half of your cards if a 7 is rolled.")


def response(citations, outcome=RunOutcome.ANSWERED, grounded=True, text="t"):
    return ChatResponse("s_1", "r_1", outcome, text, citations, grounded, [], 5.0, 3, 1)


def test_page_label():
    assert page_label(3) == "page 3" and page_label(None) == "page n/a"


def test_number_markers_follow_citation_order():
    text = "Draw 2 [doc_uno_c0000]. Call color [doc_uno_c0001]. Again [doc_uno_c0000]."
    out = number_markers(text, [C1, C2])
    assert out == "Draw 2 **[1]**. Call color **[2]**. Again **[1]**."
    assert number_markers("no markers", [C1]) == "no markers"


def test_group_by_document_keeps_numbers():
    groups = group_by_document([C1, C3, C2])
    assert list(groups) == ["uno.pdf", "catan.pdf"]
    assert [n for n, _ in groups["uno.pdf"]] == [1, 3] and groups["catan.pdf"][0][0] == 2
    assert group_by_document([]) == {}


def test_highlight_marks_excerpt_and_escapes_html():
    chunk = "Intro.  Draw Two makes the\nnext player draw 2 cards. <script>x</script>"
    out = highlight_excerpt(chunk, "Draw Two makes the next player draw 2 cards.")
    assert "<mark>Draw Two makes the next player draw 2 cards.</mark>" in out
    assert "<script>" not in out and "&lt;script&gt;" in out


def test_highlight_handles_ellipsis_and_missing_excerpt():
    chunk = "alpha beta gamma delta epsilon"
    assert "<mark>alpha beta</mark>" in highlight_excerpt(chunk, "alpha beta …")
    assert "<mark>" not in highlight_excerpt(chunk, "not in the chunk")
    assert highlight_excerpt("", "x") == "" and "<mark>" not in highlight_excerpt(chunk, "")


def test_markdown_export():
    md = citations_markdown("Can I stack?", response([C1, C2]))
    assert "# Sources for: Can I stack?" in md and "## [1] uno.pdf (page 1)" in md
    assert "`doc_uno_c0001`" in md and "page n/a" in md
    assert "No sources were cited" in citations_markdown("q", response([], grounded=False))


# ---- the real screen, run with Streamlit's test runner -------------------------------

def _run_screen(backend, traces=None, session=True):
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        return None

    def script():
        import streamlit as st
        from gui import sources
        sources.render(st.session_state["_backend"])

    at = AppTest.from_function(script, default_timeout=30)
    at.session_state["_backend"] = backend
    if session:
        at.session_state["session_id"] = "s_1"
        at.session_state["traces"] = traces or {}
    return at.run()


class FakeBackend:
    def __init__(self, response=None, chunks=None, history=()):
        self._response, self._chunks, self._history = response, chunks, list(history)

    def last_response(self, session_id):
        return self._response

    def get_history(self, session_id):
        return self._history


class BackendWithIndex(FakeBackend):
    def get_chunk(self, chunk_id):
        return self._chunks.get(chunk_id)


def _all_text(at):
    parts = [m.value for m in at.markdown] + [i.value for i in at.info] + [w.value for w in at.warning]
    return " ".join(parts)


def test_screen_empty_state():
    at = _run_screen(FakeBackend(), session=False)
    if at is None:
        return
    assert not at.exception and "Ask a question in the Chat tab" in _all_text(at)


def test_screen_shows_citations_and_full_chunk():
    hist = [Message("user", "Can I stack Draw Two?"), Message("assistant", "t")]
    resp = response([C1, C2], text="Yes [doc_uno_c0000] and [doc_uno_c0001].")
    chunks = {C1.chunk_id: Chunk(C1.chunk_id, "doc_uno", "uno.pdf", "Intro. " + C1.excerpt, 1)}
    at = _run_screen(BackendWithIndex(resp, chunks, hist), traces={2: resp})
    if at is None:
        return
    assert not at.exception
    text = _all_text(at)
    assert "uno.pdf" in text and "doc_uno_c0000" in text and "page 1" in text and "page n/a" in text
    assert "**[1]**" in text                                       # numbered answer markers
    assert "<mark>" in text                                        # chunk highlighted
    assert "no longer in the index" in text                        # C2 is not in the index
    assert at.metric[0].value == "2"


def test_screen_without_get_chunk_does_not_warn():
    resp = response([C1], text="Yes [doc_uno_c0000].")
    at = _run_screen(FakeBackend(resp), traces={2: resp})
    if at is None:
        return
    assert not at.exception and "no longer in the index" not in _all_text(at)


def test_screen_general_and_insufficient_outcomes():
    general = response([], grounded=False)
    at = _run_screen(FakeBackend(general), traces={2: general})
    if at is None:
        return
    assert "general-knowledge answer" in _all_text(at)
    none = response([], outcome=RunOutcome.INSUFFICIENT_EVIDENCE, grounded=False)
    at = _run_screen(FakeBackend(none), traces={2: none})
    assert "did not contain enough evidence" in _all_text(at)


def test_sources_file_lists_every_document():
    docs = {p.name for p in Path(ROOT, "data", "documents").glob("*.pdf")}
    if not docs:
        return                                   # documents are shared via Drive in some clones
    rows = [l.split("|")[0].strip() for l in Path(ROOT, "data", "sources.txt").read_text(
        encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    assert set(rows) == docs and len(rows) == len(set(rows))
