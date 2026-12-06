"""
core/memory.py  -  Owner: M6

Chat memory and context building. Three jobs (brief, section 3 "Context and memory"):

1. Per-session chat history     ConversationMemory
   Sessions never share messages: every read returns a copy, every write
   goes to exactly one session id.
2. Evidence deduplication       dedup_evidence()
   Same chunk, same text, or a chunk fully contained in another is kept once.
3. Configurable context budget  select_within_budget() / prepare_evidence()
   Evidence given to the Generator never exceeds
   RetrievalSettings.context_budget_tokens.

Usage

    memory = ConversationMemory()                       # in RAM
    memory = ConversationMemory(config.SESSIONS_DIR)    # also saved as JSON files

    session = memory.new_session()
    history = memory.get_history(session.session_id)    # -> list[Message]
    memory.add_turn(session.session_id, question, response)

    ctx = prepare_evidence(state.evidence, accepted_ids, state.settings.context_budget_tokens)
    ctx.chunks      # deduplicated, within budget, best first
    ctx.block       # text for the prompt, one "[chunk_id] doc, page" header per chunk

Follow-up questions: this module only guarantees that a session's history is
complete and isolated. Turning "and how much does it cost?" into a standalone
question is the Rewriter's job (it reads state.history).

Nothing here calls an LLM, so everything is deterministic and unit-testable.
"""

from __future__ import annotations

import json
import math
import re
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Optional

from core.contracts import (Chunk, Citation, Message, ScoredChunk, Session, from_dict, new_id,
                            to_dict)

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

_WS = re.compile(r"\s+")
_WORD = re.compile(r"\w+", re.UNICODE)


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace (used only for comparing texts)."""
    return _WS.sub(" ", (text or "").strip().lower())


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (about 4 characters per token). No tokenizer needed,
    and good enough for budgeting."""
    return math.ceil(len(text) / 4) if text else 0


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Cut text to roughly max_tokens, at a word boundary, adding an ellipsis."""
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    cut = text[: max_tokens * 4]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip() + " …"


# ---------------------------------------------------------------------------
# 1. Conversation memory
# ---------------------------------------------------------------------------

class ConversationMemory:
    """Chat history for many sessions. Thread-safe (Streamlit reruns are threaded).

    persist_dir=None keeps everything in RAM. With a folder, each session is
    saved as <session_id>.json after every change and reloaded on start-up.
    """

    def __init__(self, persist_dir: Optional[Path | str] = None, max_messages: int = 200):
        self._sessions: dict[str, Session] = {}
        self._lock = threading.RLock()
        self._dir = Path(persist_dir) if persist_dir else None
        self.max_messages = max_messages          # hard cap per session (oldest dropped)
        if self._dir:
            self._dir.mkdir(parents=True, exist_ok=True)
            self._load_all()

    # ---- sessions ----------------------------------------------------------
    def new_session(self) -> Session:
        with self._lock:
            session = Session(session_id=new_id("s_"))
            self._sessions[session.session_id] = session
            self._save(session)
            return self._copy(session)

    def has_session(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._sessions

    def get_session(self, session_id: str) -> Optional[Session]:
        with self._lock:
            session = self._sessions.get(session_id)
            return self._copy(session) if session else None

    def list_sessions(self) -> list[Session]:
        """Newest first."""
        with self._lock:
            return sorted((self._copy(s) for s in self._sessions.values()),
                          key=lambda s: s.created_at, reverse=True)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            existed = self._sessions.pop(session_id, None) is not None
            if existed and self._dir:
                self._path(session_id).unlink(missing_ok=True)
            return existed

    # ---- messages ----------------------------------------------------------
    def get_history(self, session_id: str, max_messages: Optional[int] = None) -> list[Message]:
        """Messages of THIS session only (oldest first). Unknown id -> []."""
        with self._lock:
            session = self._sessions.get(session_id)
            messages = list(session.messages) if session else []
        if max_messages is not None:
            messages = messages[-max_messages:] if max_messages > 0 else []
        return messages

    def add_message(self, session_id: str, message: Message) -> None:
        """Append one message. The session is created if it does not exist yet."""
        with self._lock:
            session = self._sessions.setdefault(session_id, Session(session_id=session_id))
            session.messages.append(message)
            if len(session.messages) > self.max_messages:
                del session.messages[: len(session.messages) - self.max_messages]
            self._save(session)

    def add_turn(self, session_id: str, question: str, response: Any) -> None:
        """Store a user question and the assistant reply (a ChatResponse, or any
        object with .text / .citations / .outcome)."""
        self.add_message(session_id, Message(role="user", content=question))
        self.add_message(session_id, Message(
            role="assistant",
            content=getattr(response, "text", str(response)),
            citations=list(getattr(response, "citations", None) or []),
            outcome=getattr(response, "outcome", None)))

    def clear_history(self, session_id: str) -> None:
        """Remove the messages of one session (the session itself stays)."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.messages.clear()
                self._save(session)

    # ---- persistence -------------------------------------------------------
    @staticmethod
    def _copy(session: Session) -> Session:
        return Session(session.session_id, list(session.messages), session.created_at)

    def _path(self, session_id: str) -> Path:
        safe = re.sub(r"[^\w\-]", "_", session_id)      # session ids come from the GUI
        return self._dir / f"{safe}.json"

    def _save(self, session: Session) -> None:
        if not self._dir:
            return
        try:
            target = self._path(session.session_id)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(to_dict(session), ensure_ascii=False, indent=1),
                           encoding="utf-8")
            tmp.replace(target)
        except OSError:
            pass            # saving is best effort; the chat keeps working from RAM

    def _load_all(self) -> None:
        for path in self._dir.glob("*.json"):
            try:
                session = from_dict(Session, json.loads(path.read_text(encoding="utf-8")))
                self._sessions[session.session_id] = session
            except (OSError, ValueError, TypeError):
                continue    # skip a corrupt file instead of failing the whole app


# ---------------------------------------------------------------------------
# 2. History -> prompt text
# ---------------------------------------------------------------------------

def history_to_messages(history: Iterable[Message], max_messages: int = 6,
                        budget_tokens: int = 800) -> list[dict]:
    """Recent turns as [{"role", "content"}] for LLMClient.complete(history=...).
    Keeps the NEWEST messages that fit; each message is shortened if it alone
    is too long. Order is oldest -> newest."""
    recent = list(history)[-max_messages:] if max_messages > 0 else []
    kept: list[dict] = []
    used = 0
    for msg in reversed(recent):
        if msg.role not in ("user", "assistant") or not msg.content.strip():
            continue
        room = budget_tokens - used
        if room <= 0:
            break
        content = truncate_to_tokens(msg.content.strip(), min(room, 400))
        kept.append({"role": msg.role, "content": content})
        used += estimate_tokens(content)
    kept.reverse()
    return kept


def format_history(history: Iterable[Message], max_messages: int = 6,
                   max_chars: int = 400) -> str:
    """The same recent turns as plain text ('User: ...' / 'Assistant: ...')."""
    recent = list(history)[-max_messages:] if max_messages > 0 else []
    lines = []
    for msg in recent:
        if msg.role not in ("user", "assistant"):
            continue
        text = _WS.sub(" ", msg.content).strip()
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + " …"
        lines.append(f"{'User' if msg.role == 'user' else 'Assistant'}: {text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Evidence: dedup + context budget
# ---------------------------------------------------------------------------

def _shingles(text: str, n: int = 3) -> set[tuple[str, ...]]:
    words = _WORD.findall(text.lower())
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def _contained(a: set, b: set, threshold: float) -> bool:
    """True when the smaller shingle set is (almost) inside the other one."""
    if not a or not b:
        return False
    return len(a & b) / min(len(a), len(b)) >= threshold


def dedup_evidence(chunks: Iterable[ScoredChunk], containment: float = 0.9) -> list[ScoredChunk]:
    """Remove repeated evidence. The first occurrence wins, so pass the list
    best-first (Retriever / Reranker output already is).

    A chunk is dropped when (a) its chunk_id was already seen, (b) its text is
    identical after whitespace/case normalisation, or (c) at least `containment`
    of its 3-word shingles are inside an already kept chunk (or the other way
    round). Neighbouring chunks that merely overlap by the chunk overlap
    (~150 of 800 characters) are NOT duplicates and are kept."""
    kept: list[ScoredChunk] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    kept_shingles: list[set] = []
    for sc in chunks:
        norm = normalize_text(sc.chunk.text)
        if not norm or sc.chunk.chunk_id in seen_ids or norm in seen_texts:
            continue
        sh = _shingles(norm)
        if any(_contained(sh, other, containment) for other in kept_shingles):
            continue
        kept.append(sc)
        seen_ids.add(sc.chunk.chunk_id)
        seen_texts.add(norm)
        kept_shingles.append(sh)
    return kept


def evidence_header(chunk: Chunk) -> str:
    page = f", page {chunk.page}" if chunk.page else ""
    return f"[{chunk.chunk_id}] {chunk.doc_name}{page}"


def chunk_tokens(sc: ScoredChunk) -> int:
    """Tokens this chunk costs in the prompt (text plus its header line)."""
    return estimate_tokens(sc.chunk.text) + estimate_tokens(evidence_header(sc.chunk)) + 1


def select_within_budget(chunks: Iterable[ScoredChunk], budget_tokens: int) -> list[ScoredChunk]:
    """Keep chunks in the given (ranked) order while the total stays within the
    budget. A chunk that does not fit is skipped, a smaller later one may still
    fit. If even the best chunk is larger than the whole budget it is
    shortened instead of dropped, so the Generator never gets empty evidence."""
    selected: list[ScoredChunk] = []
    used = 0
    for sc in chunks:
        cost = chunk_tokens(sc)
        if used + cost <= budget_tokens:
            selected.append(sc)
            used += cost
        elif not selected:
            room = budget_tokens - estimate_tokens(evidence_header(sc.chunk)) - 1
            short = replace(sc.chunk, text=truncate_to_tokens(sc.chunk.text, room))
            selected.append(replace(sc, chunk=short))
            used = budget_tokens
    return selected


def format_evidence(chunks: Iterable[ScoredChunk]) -> str:
    """The evidence block put into the Generator prompt."""
    return "\n\n".join(f"{evidence_header(sc.chunk)}\n{_WS.sub(' ', sc.chunk.text).strip()}"
                       for sc in chunks)


@dataclass
class EvidenceContext:
    chunks: list[ScoredChunk]                 # final evidence, best first
    block: str                                # formatted for the prompt
    tokens: int                               # estimated size of `block`
    budget_tokens: int
    duplicates_removed: int = 0
    dropped_for_budget: int = 0
    missing_ids: list[str] = field(default_factory=list)   # accepted ids not found

    @property
    def chunk_ids(self) -> list[str]:
        return [sc.chunk.chunk_id for sc in self.chunks]


def prepare_evidence(pool: Iterable[ScoredChunk], accepted_ids: Optional[Iterable[str]],
                     budget_tokens: int) -> EvidenceContext:
    """accepted chunks (Grader) -> dedup -> context budget -> prompt block.

    pool:         ranked chunks, usually state.evidence followed by state.candidates
    accepted_ids: chunk ids accepted by the Grader; None / empty = nothing accepted"""
    wanted = list(dict.fromkeys(accepted_ids or []))        # unique, keeps order
    by_id: dict[str, ScoredChunk] = {}
    for sc in pool:
        by_id.setdefault(sc.chunk.chunk_id, sc)             # first (best-ranked) copy wins
    order = {cid: n for n, cid in enumerate(by_id)}         # keep the pool's ranking
    found = sorted((by_id[i] for i in wanted if i in by_id),
                   key=lambda sc: order[sc.chunk.chunk_id])

    unique = dedup_evidence(found)
    chosen = select_within_budget(unique, budget_tokens)
    block = format_evidence(chosen)
    return EvidenceContext(
        chunks=chosen, block=block, tokens=estimate_tokens(block), budget_tokens=budget_tokens,
        duplicates_removed=len(found) - len(unique),
        dropped_for_budget=len(unique) - len(chosen),
        missing_ids=[i for i in wanted if i not in by_id])


# ---------------------------------------------------------------------------
# Citation excerpts (used by the Generator, shown on the Sources screen)
# ---------------------------------------------------------------------------

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def best_excerpt(chunk_text: str, claim: str = "", max_chars: int = 300) -> str:
    """The sentence of the chunk that best matches `claim` (word overlap), with
    the following sentence added while it fits. Falls back to the chunk start.
    The result is a whitespace-normalised part of the chunk (ending in an
    ellipsis only when it had to be shortened)."""
    text = _WS.sub(" ", chunk_text or "").strip()
    if not text:
        return ""
    sentences = [s for s in _SENTENCE.split(text) if s]
    claim_words = set(_WORD.findall(claim.lower())) if claim else set()
    best = 0
    if claim_words and len(sentences) > 1:
        scores = [len(claim_words & set(_WORD.findall(s.lower()))) for s in sentences]
        best = max(range(len(sentences)), key=lambda i: (scores[i], -i))
    excerpt = sentences[best]
    if len(excerpt) < max_chars // 2 and best + 1 < len(sentences):
        extended = f"{excerpt} {sentences[best + 1]}"
        if len(extended) <= max_chars:
            excerpt = extended
    if len(excerpt) > max_chars:
        excerpt = excerpt[:max_chars].rsplit(" ", 1)[0].rstrip() + " …"
    return excerpt


def make_citation(chunk: Chunk, claim: str = "", max_chars: int = 300) -> Citation:
    return Citation(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, doc_name=chunk.doc_name,
                    page=chunk.page, excerpt=best_excerpt(chunk.text, claim, max_chars))
