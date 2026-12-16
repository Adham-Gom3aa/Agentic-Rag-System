"""
gui/chat.py  -  Owner: M1
Screen 2 - Chat.

- Game filter: pick a game to focus the question on it
- Example question cards (one click to ask)
- Answers shown as "ruling cards" that type out, with numbered rulebook citations
- Agent stepper + full reasoning trace
- Feedback buttons and suggested follow-ups
Talks to the backend only through: new_session(), ask(), get_history(), clear_history().
"""

from __future__ import annotations

import html
import time

import streamlit as st

from core.contracts import ChatResponse, Message, RunOutcome
from gui.style import chip, section, stepper

EXAMPLES = [
    ("UNO", "Can you stack Draw Two cards?"),
    ("Catan", "What happens when a 7 is rolled?"),
    ("Monopoly", "How do you get out of jail?"),
    ("Chess", "When is castling allowed?"),
    ("Scrabble", "How many tiles does each player take at the start?"),
    ("Ticket to Ride", "How many trains does each player start with?"),
]
GAME_FILTERS = ["Any game", "UNO", "Monopoly", "Catan", "Chess", "Scrabble", "Risk", "Clue"]
FOLLOW_UPS = ["Give me an example", "Are there exceptions?", "Does it change with 2 players?"]

USER_AVATAR = ":material/person:"
BOT_AVATAR = ":material/sports:"

_OUTCOME_LABEL = {
    RunOutcome.ANSWERED: ("RULING", ""),
    RunOutcome.CLARIFICATION_NEEDED: ("NEEDS CLARIFICATION", "warn"),
    RunOutcome.INSUFFICIENT_EVIDENCE: ("NO RULING · NOT IN THE RULEBOOKS", "warn"),
    RunOutcome.FAILED: ("ERROR", "err"),
}


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------

def _session_id(backend) -> str:
    if "session_id" not in st.session_state:
        st.session_state.session_id = backend.new_session().session_id
        st.session_state.traces = {}          # assistant message index -> ChatResponse
    return st.session_state.session_id


def _queue(question: str) -> None:
    st.session_state.pending_question = question


def _reset(backend, clear_only: bool) -> None:
    if clear_only:
        backend.clear_history(st.session_state.session_id)
    else:
        st.session_state.session_id = backend.new_session().session_id
    st.session_state.traces = {}


def _with_game(question: str) -> str:
    """Add the selected game to the question if it isn't mentioned already."""
    game = st.session_state.get("game_filter") or "Any game"
    if game == "Any game" or game.lower() in question.lower():
        return question
    return f"In {game}: {question}"


# ---------------------------------------------------------------------------
# Ruling card
# ---------------------------------------------------------------------------

def _stream(text: str):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.012)


def _citations_html(citations) -> str:
    rows = []
    for i, c in enumerate(citations, start=1):
        page = f" · page {c.page}" if c.page else ""
        rows.append(
            f'<div class="cite"><div class="cite-num">{i}</div><div>'
            f'<div class="cite-doc">{html.escape(c.doc_name)}{page} '
            f'<span class="mono" style="color:#9AA096">{html.escape(c.chunk_id)}</span></div>'
            f'<div class="cite-text">“{html.escape(c.excerpt)}”</div></div></div>')
    return "".join(rows)


def _ruling(text: str, outcome, citations, grounded: bool,
            response: ChatResponse | None, key: str, animate: bool) -> None:
    label, tone = _OUTCOME_LABEL.get(outcome, ("RESPONSE", ""))
    if outcome == RunOutcome.ANSWERED and not grounded:
        label = "GENERAL RESPONSE · NOT FROM THE RULEBOOKS"
    meta = (f"{response.agent_calls} steps · {response.latency_ms / 1000:.2f}s"
            if response else "")

    with st.container(key=f"ruling_{key}"):
        st.markdown(f'<div class="ruling-head"><span class="ruling-label {tone}">{label}</span>'
                    f'<span class="ruling-meta">{meta}</span></div>', unsafe_allow_html=True)
        if animate and outcome == RunOutcome.ANSWERED:
            st.write_stream(_stream(text))
        else:
            st.markdown(text)

        if citations:
            st.markdown(" ".join(
                chip(f"[{i}] {c.doc_name}" + (f" · p. {c.page}" if c.page else ""), "src")
                for i, c in enumerate(citations, start=1)), unsafe_allow_html=True)
            with st.expander("Rulebook excerpts", icon=":material/menu_book:"):
                st.markdown(_citations_html(citations), unsafe_allow_html=True)

        if response is not None and response.events:
            with st.expander("Reasoning trace", icon=":material/account_tree:"):
                st.markdown(stepper(response.events), unsafe_allow_html=True)
                st.dataframe(
                    [{"#": e.order, "Agent": e.agent.value, "Decision": e.summary,
                      "ms": round(e.duration_ms), "Status": e.status.value}
                     for e in response.events],
                    hide_index=True, use_container_width=True)

        if hasattr(st, "feedback"):
            st.feedback("thumbs", key=f"fb_{key}")


# ---------------------------------------------------------------------------
# Screen parts
# ---------------------------------------------------------------------------

def _welcome() -> None:
    st.markdown('<div class="welcome"><h2>Settle the argument.</h2>'
                '<p>Ask any rules question. The referee searches the official rulebooks, checks '
                'its own answer, and shows you the exact page.</p></div>',
                unsafe_allow_html=True)
    section("Try a question")
    cols = st.columns(3)
    for i, (game, q) in enumerate(EXAMPLES):
        full = f"In {game}: {q}"
        cols[i % 3].button(f"**{game}**\n\n{q}", key=f"ex_{i}", on_click=_queue, args=(full,),
                           use_container_width=True)


def _show_history(history: list[Message]) -> None:
    traces = st.session_state.get("traces", {})
    for i, msg in enumerate(history):
        if msg.role == "user":
            with st.chat_message("user", avatar=USER_AVATAR):
                st.markdown(f"**{html.escape(msg.content)}**")
        else:
            with st.chat_message("assistant", avatar=BOT_AVATAR):
                _ruling(msg.content, msg.outcome, msg.citations, bool(msg.citations),
                        traces.get(i), key=f"{st.session_state.session_id}_{i}", animate=False)


def _answer(backend, session_id: str, question: str) -> None:
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(f"**{html.escape(question)}**")
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        with st.status("Consulting the rulebooks...", expanded=True) as status:
            try:
                response = backend.ask(session_id, question)
            except Exception as exc:  # noqa: BLE001 - never show a crash to the user
                status.update(label="Something went wrong", state="error")
                st.error(str(exc), icon=":material/error:")
                return
            st.markdown(stepper(response.events), unsafe_allow_html=True)
            status.update(label=f"Ruling ready · {response.agent_calls} steps", state="complete",
                          expanded=False)
        index = len(backend.get_history(session_id)) - 1
        st.session_state.traces[index] = response
        _ruling(response.text, response.outcome, response.citations, response.grounded,
                response, key=f"{session_id}_{index}", animate=True)


def render(backend) -> None:
    session_id = _session_id(backend)

    with st.sidebar:
        section("Conversation")
        st.button("New conversation", icon=":material/add:", use_container_width=True,
                  on_click=_reset, args=(backend, False))
        st.button("Clear history", icon=":material/delete:", use_container_width=True,
                  on_click=_reset, args=(backend, True))

    # game filter
    if hasattr(st, "pills"):
        st.pills("Focus on a game", GAME_FILTERS, default="Any game", key="game_filter",
                 label_visibility="collapsed")

    history = backend.get_history(session_id)
    messages = st.container()                      # messages stay ABOVE the input box
    game = st.session_state.get("game_filter") or "Any game"
    typed = st.chat_input("Ask a rules question" + ("" if game == "Any game" else f" about {game}"))
    question = typed or st.session_state.pop("pending_question", None) or ""
    question = _with_game(question.strip()) if typed else question.strip()

    with messages:
        if history:
            _show_history(history)
        elif not question:
            _welcome()

        if question:
            _answer(backend, session_id, question)
            section("Suggested follow-ups")
            cols = st.columns(len(FOLLOW_UPS))
            for i, f in enumerate(FOLLOW_UPS):
                cols[i].button(f, key=f"fu_{len(history)}_{i}", on_click=_queue, args=(f,),
                               use_container_width=True)