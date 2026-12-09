"""
app.py  -  Owner: M1

Two jobs:
  1. Backend  - the ONLY functions the screens call (see core.contracts.Backend).
  2. Main app - the window with the 6 screens as tabs.

Run the app:
    streamlit run app.py

Agents: for each agent, app.py loads the real class from its file
(e.g. class Router in agents/router.py). If a class cannot be loaded, the app
stops with a clear message saying which agent and why.
Class names expected:
    Router, Planner, Rewriter, Retriever, Reranker, Grader, Generator, Verifier

Screens: each gui/<screen>.py must define   render(backend)  .
A screen without it shows an "under development" card.
"""

from __future__ import annotations

import os

os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

import importlib
import threading
from typing import Optional

from agents.supervisor import Supervisor
from core.contracts import (AgentName, Chunk, ChatResponse, DocumentInfo, IndexStats, Message,
                            RetrievalSettings, Session, UploadResult)
from core.llm import get_llm
from core.memory import ConversationMemory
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


def _load_knowledge_base(get_settings, errors: list):
    """M4's document manager (rag.knowledge_base), or None if it can't be loaded."""
    try:
        module = importlib.import_module("rag.knowledge_base")
        return module.KnowledgeBase(get_settings=get_settings)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        errors.append(f"Knowledge base: {type(exc).__name__}: {exc}")
        return None


def _load_tools(knowledge_base=None, get_settings=None, errors: list = None):
    """Real search tools from M4 if ready (rag.search.build_tools), else the fake search."""
    errors = errors if errors is not None else []
    try:
        module = importlib.import_module("rag.search")
        if hasattr(module, "build_tools"):
            store = knowledge_base.store if knowledge_base else None
            return module.build_tools(store=store, get_settings=get_settings), True
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        errors.append(f"Search tools: {type(exc).__name__}: {exc}")
    from core.fakes import fake_search_tools
    return fake_search_tools(), False

def _load_agents(tools) -> tuple[dict, dict[AgentName, str]]:
    """Load the real class of every agent.
    Returns (agents, {agent: "real"}). Stops with a clear error if one is missing."""
    llm = get_llm()
    agents, status = {}, {}
    for name, (module_name, class_name) in AGENT_CLASSES.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Agent {name.value} could not be loaded from "
                               f"{module_name}: {type(exc).__name__}: {exc}") from exc
        cls = getattr(module, class_name, None)
        if cls is None:
            raise RuntimeError(f"Agent {name.value}: class {class_name} not found in {module_name}")
        agents[name] = cls(llm=llm, tools=tools)
        status[name] = "real"
    return agents, status


# ---------------------------------------------------------------------------
# 1. Backend
# ---------------------------------------------------------------------------

class AppBackend:
    """Holds the chat history (core/memory.py), the settings and the Supervisor.
    The screens call only the functions of this class."""

    def __init__(self, supervisor: Optional[Supervisor] = None):
        self.load_errors: list[str] = []
        self._model_ready = threading.Event()
        self._settings = SettingsService(rebuild_index=self._rebuild_if_available)
        self.knowledge_base = _load_knowledge_base(self.get_settings, self.load_errors)
        self.kb_error: Optional[str] = None
        tools, self.real_search = _load_tools(self.knowledge_base, self.get_settings,
                                              self.load_errors)
        if supervisor is None:
            agents, self.agent_status = _load_agents(tools)
            supervisor = Supervisor(agents)
        else:
            self.agent_status = {}
        self.supervisor = supervisor
        self.tools = tools
        # Chat history lives in M6's ConversationMemory (RAM only; to keep chats
        # between restarts use ConversationMemory(persist_dir=config.SESSIONS_DIR)).
        self.memory = ConversationMemory()
        self._last_response: dict[str, ChatResponse] = {}

    # ---- Chat (M1) ---------------------------------------------------------
    def new_session(self) -> Session:
        return self.memory.new_session()

    def get_history(self, session_id: str) -> list[Message]:
        return self.memory.get_history(session_id)

    def clear_history(self, session_id: str) -> None:
        self.memory.clear_history(session_id)
        self._last_response.pop(session_id, None)

    def ask(self, session_id: str, question: str, on_progress=None) -> ChatResponse:
        history = self.memory.get_history(session_id)        # earlier turns only
        if on_progress:
            response = self.supervisor.run(question, session_id, history,
                                           self.get_settings(), on_progress=on_progress)
        else:
            response = self.supervisor.run(question, session_id, history, self.get_settings())
        self.memory.add_turn(session_id, question, response)
        self._last_response[session_id] = response
        return response

    def last_response(self, session_id: str) -> Optional[ChatResponse]:
        """Latest answer of a session - used by the Sources and Agent Activity screens."""
        return self._last_response.get(session_id)

    def prepare(self) -> None:
        """Load the saved index, then load the search model in the background."""
        import time
        try:
            if self.knowledge_base:
                t0 = time.perf_counter()
                self.knowledge_base.ensure_index()
                print(f"[startup] ensure_index: {time.perf_counter() - t0:.1f}s")
                store = self.knowledge_base.store

                def _warm_up():
                    t1 = time.perf_counter()
                    try:
                        store._load_model()
                        print(f"[startup] load_model (background): {time.perf_counter() - t1:.1f}s")
                    except Exception as exc:  # noqa: BLE001
                        print(f"[startup] load_model failed: {type(exc).__name__}: {exc}")
                    finally:
                        self._model_ready.set()

                threading.Thread(target=_warm_up, daemon=True).start()
            else:
                self._model_ready.set()
        except Exception as exc:  # noqa: BLE001 - show it on the Knowledge Base screen
            import traceback
            traceback.print_exc()
            self.kb_error = f"{type(exc).__name__}: {exc}"
            self._model_ready.set()

    def model_ready(self) -> bool:
        return self._model_ready.is_set()

    def wait_until_ready(self, timeout=None) -> bool:
        return self._model_ready.wait(timeout)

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
        st.caption("Gold: live component · Grey: not loaded")
        for err in backend.load_errors + ([backend.kb_error] if backend.kb_error else []):
            st.error(err)

    if not backend.model_ready():
        with st.spinner("Loading the search model (about 20 seconds, first start only). "
                        "The screens will appear when it is ready..."):
            backend.wait_until_ready()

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