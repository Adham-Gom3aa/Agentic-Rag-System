"""
gui/sources.py  -  Owner: M6
Screen 3 - Sources.

Shows the evidence behind an answer (brief, section 7):
  - cited document names, page numbers (when available) and chunk IDs
  - the relevant excerpt of each citation
  - the full chunk text, loaded from the index, with the excerpt highlighted,
    so the user can check the real evidence, not only our summary
  - a warning when a cited chunk no longer exists in the index

Data: the ChatResponse objects the Chat screen keeps in st.session_state.traces
(assistant message index -> ChatResponse), with backend.last_response() as fallback.
Optional backend function: get_chunk(chunk_id) -> Chunk | None (M4). Without it the
screen still works and only shows the excerpts.
"""

from __future__ import annotations

import html
import re
from typing import Optional

import streamlit as st

from core.contracts import ChatResponse, Chunk, Citation, RunOutcome
from gui.style import chip, section

_NO_SOURCES = {
    RunOutcome.CLARIFICATION_NEEDED: "The assistant asked for clarification, so nothing was searched yet.",
    RunOutcome.INSUFFICIENT_EVIDENCE: "No answer was given because the documents did not contain enough "
                                      "evidence. Nothing is cited.",
    RunOutcome.FAILED: "This run failed before an answer was produced, so there are no sources.",
}


# ---------------------------------------------------------------------------
# Pure helpers (no Streamlit, easy to unit-test)
# ---------------------------------------------------------------------------

def page_label(page: Optional[int]) -> str:
    return f"page {page}" if page else "page n/a"


def number_markers(text: str, citations: list[Citation]) -> str:
    """Replace [chunk_id] markers in the answer with [1], [2] ... in citation order,
    so the answer text matches the numbered cards below it."""
    numbered = text
    for n, c in enumerate(citations, start=1):
        numbered = numbered.replace(f"[{c.chunk_id}]", f"**[{n}]**")
    return numbered


def group_by_document(citations: list[Citation]) -> dict[str, list[tuple[int, Citation]]]:
    """{doc_name: [(number, citation), ...]} - numbers follow the original order."""
    groups: dict[str, list[tuple[int, Citation]]] = {}
    for n, c in enumerate(citations, start=1):
        groups.setdefault(c.doc_name, []).append((n, c))
    return groups


def highlight_excerpt(chunk_text: str, excerpt: str) -> str:
    """HTML of the full chunk with the cited excerpt in <mark>. Everything is
    escaped. If the excerpt cannot be located the chunk is shown unmarked."""
    text = re.sub(r"\s+", " ", chunk_text or "").strip()
    needle = (excerpt or "").rstrip("… ").strip()
    start = text.find(needle) if needle else -1
    if start < 0:
        return html.escape(text)
    end = start + len(needle)
    return (f"{html.escape(text[:start])}<mark>{html.escape(text[start:end])}</mark>"
            f"{html.escape(text[end:])}")


def citations_markdown(question: str, response: ChatResponse) -> str:
    """The sources of one answer as a Markdown file (download button)."""
    lines = [f"# Sources for: {question}", "", f"Outcome: {response.outcome.value}", ""]
    for n, c in enumerate(response.citations, start=1):
        lines += [f"## [{n}] {c.doc_name} ({page_label(c.page)})",
                  f"Chunk ID: `{c.chunk_id}`", "", f"> {c.excerpt}", ""]
    if not response.citations:
        lines.append("No sources were cited for this answer.")
    return "\n".join(lines)


def _get_chunk(backend, chunk_id: str) -> tuple[Optional[Chunk], bool]:
    """(chunk, index_available). index_available is False when the backend has no
    get_chunk yet or it fails, so a missing chunk is only reported as an error
    when the index could really be asked."""
    getter = getattr(backend, "get_chunk", None)
    if getter is None:
        return None, False
    try:
        return getter(chunk_id), True
    except Exception:  # noqa: BLE001 - a broken index must not break this screen
        return None, False


# ---------------------------------------------------------------------------
# Screen
# ---------------------------------------------------------------------------

def _pick_run(backend) -> tuple[Optional[ChatResponse], str]:
    """Let the user choose which answer of this conversation to inspect.
    Returns (response, the question that produced it)."""
    session_id = st.session_state.get("session_id")
    traces: dict[int, ChatResponse] = st.session_state.get("traces") or {}
    history = backend.get_history(session_id) if session_id else []

    def question_of(index: int) -> str:
        return history[index - 1].content if 0 < index <= len(history) else "question"

    if not traces:
        response = backend.last_response(session_id) if session_id else None
        question = next((m.content for m in reversed(history) if m.role == "user"), "question")
        return response, question

    indexes = sorted(traces, reverse=True)                   # newest first

    def label(i: int) -> str:
        q = question_of(i)
        return f"#{i // 2 + 1}  {q if len(q) <= 70 else q[:70] + '...'}"

    choice = st.selectbox("Answer to inspect", indexes, format_func=label, key="sources_run")
    return traces[choice], question_of(choice)


def _summary(response: ChatResponse) -> None:
    docs = {c.doc_name for c in response.citations}
    cols = st.columns(3)
    cols[0].metric("Sources cited", len(response.citations))
    cols[1].metric("Documents", len(docs))
    cols[2].metric("Answer type", "From documents" if response.grounded else "General knowledge")


def _card(backend, number: int, c: Citation) -> None:
    chunk, index_ok = _get_chunk(backend, c.chunk_id)
    missing = index_ok and chunk is None
    badges = (chip(page_label(c.page), "src") + chip(c.chunk_id, "muted")
              + (chip("chunk not found in index", "err") if missing else ""))
    st.markdown(
        f'<div class="cite"><div class="cite-num">{number}</div><div>'
        f'<div class="cite-doc">{html.escape(c.doc_name)}</div>{badges}'
        f'<div class="cite-text">“{html.escape(c.excerpt)}”</div></div></div>',
        unsafe_allow_html=True)
    if chunk is not None:
        with st.expander("Show the full chunk from the index"):
            st.markdown(f'<div style="font-size:.86rem;line-height:1.55">'
                        f'{highlight_excerpt(chunk.text, c.excerpt)}</div>', unsafe_allow_html=True)
    elif missing:
        st.warning("This chunk is no longer in the index (the document may have been removed "
                   "or the index rebuilt). The excerpt above is what was cited at answer time.",
                   icon=":material/warning:")


def render(backend) -> None:
    st.markdown("### Sources")
    st.caption("The document passages behind each answer. Open a card to see the full chunk.")

    response, question = _pick_run(backend)
    if response is None:
        st.info("Ask a question in the Chat tab, then come back here to inspect the evidence.",
                icon=":material/info:")
        return

    _summary(response)

    if not response.citations:
        if response.outcome == RunOutcome.ANSWERED and not response.grounded:
            st.info("This was a general-knowledge answer. It is not based on the documents, "
                    "so it has no sources.", icon=":material/info:")
        else:
            st.info(_NO_SOURCES.get(response.outcome, "This answer has no sources."),
                    icon=":material/info:")
        return

    section("Answer")
    st.markdown(number_markers(response.text, response.citations))

    groups = group_by_document(response.citations)
    chosen = list(groups)
    if len(groups) > 1:
        chosen = st.multiselect("Filter by document", list(groups), default=list(groups),
                                key="sources_docs")

    section(f"Evidence ({sum(len(groups[d]) for d in chosen)})")
    for doc_name in chosen:
        for number, citation in groups[doc_name]:
            _card(backend, number, citation)

    st.download_button("Download sources (.md)", citations_markdown(question, response),
                       file_name="sources.md", mime="text/markdown",
                       icon=":material/download:")
