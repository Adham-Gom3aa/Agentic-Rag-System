"""
app.py  -  Owner: M1

Two jobs:
  1. Backend  - the ONLY functions the screens call (see core.contracts.Backend).
  2. Main app - the window with the 6 screens as tabs.

Run the app:
    streamlit run app.py

Agents: for each agent, app.py loads the REAL class from its file
(e.g. class Router in agents/router.py). If it isn't written yet, a demo
agent from agents/demo_agents.py is used instead, so the app always runs.
Real class names expected:
    Router, Planner, Rewriter, Retriever, Reranker, Grader, Generator, Verifier

Screens: each gui/<screen>.py must define   render(backend)  .
Until it does, its tab shows "coming soon".
"""

from __future__ import annotations

import os

os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

import importlib
from typing import Optional

from agents.demo_agents import DEMO_AGENTS
from agents.supervisor import Supervisor
from core.contracts import (AgentName, Chunk, ChatResponse, DocumentInfo, IndexStats, Message,
                            RetrievalSettings, Session, UploadResult, new_id)
from core.llm import get_llm
from gui.settings import SettingsService

# file + class name for each real agent
AGENT_CLASSES = {
    AgentName.ROUTER: ("agents.router", "Router"),
    AgentName.PLANNER: ("agents.planner", "Planner"),
    AgentName.REWRITER: ("agents.rewriter", "Rewriter"),
    AgentName.RETRIEVER: ("agents.retriever", "Retriever"),
    AgentName.RERANKER: ("agents.reranker", "Reranker"),
    AgentName.GRADER: ("agents.grader", "Grader"),
    AgentName.GENERATOR: ("agents.generator", "Generator"),
    AgentName.VERIFIER: ("agents.verifier", "Verifier"),
}

# tab title, gui module, owner
SCREENS = [
    ("Chat", "gui.chat", "M1"),
    ("Knowledge Base", "gui.knowledge_base", "M4"),
    ("Sources", "gui.sources", "M6"),
    ("Agent Activity", "gui.activity", "M3"),
    ("Settings", "gui.settings", "M2"),
    ("Evaluation", "gui.evaluation", "M5"),
]


def _load_knowledge_base(get_settings):
    """M4's document manager (rag.knowledge_base), or None if it can't be loaded."""
    try:
        module = importlib.import_module("rag.knowledge_base")
        return module.KnowledgeBase(get_settings=get_settings)
    except Exception:  # noqa: BLE001 - a broken/unfinished file must not stop the app
        return None


def _load_tools(knowledge_base=None, get_settings=None):
    """Real search tools from M4 if ready (rag.search.build_tools), else the fake search."""
    try:
        module = importlib.import_module("rag.search")
        if hasattr(module, "build_tools"):
            store = knowledge_base.store if knowledge_base else None
            return module.build_tools(store=store, get_settings=get_settings), True
    except Exception:  # noqa: BLE001 - a broken/unfinished file must not stop the app
        pass
    from core.fakes import fake_search_tools
    return fake_search_tools(), False


def _load_agents(tools) -> tuple[dict, dict[AgentName, str]]:
    """Real agent if its class exists, otherwise the demo one.
    Returns (agents, {agent: "real" | "demo" | "demo (error: ...)"})."""
    llm = get_llm()
    agents, status = {}, {}
    for name, (module_name, class_name) in AGENT_CLASSES.items():
        try:
            cls = getattr(importlib.import_module(module_name), class_name, None)
            label = "real" if cls else "demo"
        except Exception as exc:  # noqa: BLE001
            cls, label = None, f"demo (error: {type(exc).__name__})"
        cls = cls or DEMO_AGENTS[name]
        agents[name] = cls(llm=llm, tools=tools)
        status[name] = label
    return agents, status


# ---------------------------------------------------------------------------
# 1. Backend
# ---------------------------------------------------------------------------

class AppBackend:
    """Holds the sessions, settings and the Supervisor.
    Chat functions are M1's; other members add theirs here
    (e.g. M4: upload_document, list_documents, remove_document, rebuild_index, index_stats)."""

    def __init__(self, supervisor: Optional[Supervisor] = None):
        self._settings = SettingsService(rebuild_index=self._rebuild_if_available)
        self.knowledge_base = _load_knowledge_base(self.get_settings)
        self.kb_error: Optional[str] = None
        tools, self.real_search = _load_tools(self.knowledge_base, self.get_settings)
        if supervisor is None:
            agents, self.agent_status = _load_agents(tools)
            supervisor = Supervisor(agents)
        else:
            self.agent_status = {}
        self.supervisor = supervisor
        self.tools = tools
        # Temporary in-memory history. M6 replaces this with core/memory.py.
        self._sessions: dict[str, Session] = {}
        self._last_response: dict[str, ChatResponse] = {}

    # ---- Chat (M1) ---------------------------------------------------------
    def new_session(self) -> Session:
        session = Session(session_id=new_id("s_"))
        self._sessions[session.session_id] = session
        return session

    def get_history(self, session_id: str) -> list[Message]:
        session = self._sessions.get(session_id)
        return list(session.messages) if session else []

    def clear_history(self, session_id: str) -> None:
        if session_id in self._sessions:
            self._sessions[session_id].messages.clear()
        self._last_response.pop(session_id, None)

    def ask(self, session_id: str, question: str) -> ChatResponse:
        session = self._sessions.get(session_id) or self._create(session_id)
        history = list(session.messages)                     # earlier turns only
        response = self.supervisor.run(question, session_id, history, self.get_settings())

        session.messages.append(Message(role="user", content=question))
        session.messages.append(Message(role="assistant", content=response.text,
                                        citations=response.citations,
                                        outcome=response.outcome))
        self._last_response[session_id] = response
        return response

    def last_response(self, session_id: str) -> Optional[ChatResponse]:
        """Latest answer of a session - used by the Sources and Agent Activity screens."""
        return self._last_response.get(session_id)

    # ---- Knowledge base (M4) -----------------------------------------------
    def prepare(self) -> None:
        """Build the index on first start. Called once by the app window, not by tests."""
        try:
            if self.knowledge_base:
                self.knowledge_base.ensure_index()
                self.knowledge_base.store._load_model()
        except Exception as exc:  # noqa: BLE001 - show it on the Knowledge Base screen
            self.kb_error = f"{type(exc).__name__}: {exc}"

    def _kb(self):
        if self.knowledge_base is None:
            raise RuntimeError("Knowledge base is not available (check the rag/ files and requirements).")
        return self.knowledge_base

    def upload_document(self, file_path: str) -> UploadResult:
        return self._kb().upload_document(file_path)

    def list_documents(self) -> list[DocumentInfo]:
        return self._kb().list_documents()

    def remove_document(self, doc_id: str) -> bool:
        """Also removes the document's chunks."""
        return self._kb().remove_document(doc_id)

    def rebuild_index(self) -> IndexStats:
        return self._kb().rebuild_index()

    def index_stats(self) -> IndexStats:
        return self._kb().index_stats()

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        return self._kb().get_chunk(chunk_id)

    # ---- Settings (M2) -----------------------------------------------------
    def get_settings(self) -> RetrievalSettings:
        return self._settings.get_settings()

    def update_settings(self, settings: RetrievalSettings) -> list[str]:
        """Validate, save, and rebuild the index if the chunking changed."""
        return self._settings.update_settings(settings)

    def _rebuild_if_available(self) -> None:
        rebuild = getattr(self, "rebuild_index", None)       # M4 adds rebuild_index() to this class
        if rebuild:
            rebuild()

    # ------------------------------------------------------------------------
    def _create(self, session_id: str) -> Session:
        session = Session(session_id=session_id)
        self._sessions[session_id] = session
        return session


# ---------------------------------------------------------------------------
# 2. Main app window (Streamlit)
# ---------------------------------------------------------------------------

def _game_names() -> list[str]:
    """Pretty game names from the files in data/documents/."""
    import config
    files = sorted(p for p in config.DOCUMENTS_DIR.glob("*")
                   if p.suffix.lower() in config.SUPPORTED_FILE_TYPES)
    return [p.stem.replace("_", " ").replace("-", " ").title() for p in files]


def main() -> None:
    import streamlit as st

    from gui.style import apply_style, chip, section

    st.set_page_config(page_title="Board Game Referee", page_icon=":material/sports:",
                       layout="wide")
    apply_style()

    @st.cache_resource(show_spinner="Loading the rulebooks and the search model (first start takes a while)...")
    def get_backend() -> AppBackend:
        backend = AppBackend()
        backend.prepare()
        return backend

    backend = get_backend()
    games = _game_names()
    live = sum(1 for s in backend.agent_status.values() if s == "real")

    st.markdown(
        '<div class="ref-header"><div class="ref-brand"><div class="ref-badge">R</div><div>'
        '<div class="ref-title">Board Game Referee</div>'
        '<div class="ref-sub">Official rulings, cited page by page</div></div></div>'
        '<div class="ref-stats">'
        f'<div class="ref-stat"><b>{len(games)}</b><span>Rulebooks</span></div>'
        f'<div class="ref-stat"><b>{live}/8</b><span>Agents live</span></div>'
        '</div></div>', unsafe_allow_html=True)

    # ---- sidebar: games + system status ----
    with st.sidebar:
        section("Knowledge base")
        st.markdown(f"**{len(games)}** rulebooks indexed")
        with st.expander("View games", expanded=False):
            st.markdown(" ".join(chip(g) for g in games) or "No rulebooks yet.",
                        unsafe_allow_html=True)

        section("System status")
        badges = [chip(n.value, "ok" if s == "real" else "muted")
                  for n, s in backend.agent_status.items()]
        badges.append(chip("search", "ok" if backend.real_search else "muted"))
        st.markdown(" ".join(badges), unsafe_allow_html=True)
        st.caption("Gold: live component · Grey: placeholder")

    tabs = st.tabs([title for title, _, _ in SCREENS])
    for tab, (title, module_name, owner) in zip(tabs, SCREENS):
        with tab:
            try:
                render = getattr(importlib.import_module(module_name), "render", None)
            except Exception as exc:  # noqa: BLE001
                st.error(f"{title} failed to load: {exc}")
                continue
            if render is None:
                st.markdown(f'<div class="card welcome"><h2>{title}</h2>'
                            f'<p>This screen is under development · owner {owner}.</p></div>',
                            unsafe_allow_html=True)
            else:
                render(backend)


if __name__ == "__main__":
    main()
