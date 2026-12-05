"""
core/contracts.py  -  Owner: M1 + M3

The ONE place where every shared data shape is defined.
Every agent, the index, the GUI and the evaluation use these classes.

RULES
- Do not change a field name or type without telling the whole team.
- Adding a new OPTIONAL field (with a default) is safe.
- Agents return AgentResult; the Supervisor copies `output` into SharedState.
- Any JSON produced by an LLM must be validated (see validate_llm_json in
  core/llm.py) and turned into one of these classes before it is used.
- Use to_dict() / from_dict() for saving, logging and the GUI.

Sections
  1. Enums (fixed choices)
  2. Documents, chunks and the index
  3. Retrieval settings
  4. Agent outputs (one per agent)
  5. Tools
  6. Execution events and AgentResult
  7. Conversation memory
  8. SharedState
  9. Backend API (what the GUI calls)
 10. Evaluation
"""

from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, Optional, Protocol, Union, get_args, get_origin, get_type_hints
import time
import uuid


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def new_id(prefix: str = "") -> str:
    """Short unique id, e.g. new_id('doc_') -> 'doc_3f9a1c2b'."""
    return f"{prefix}{uuid.uuid4().hex[:8]}"


def now() -> float:
    """Current time in seconds (use for timestamps and durations)."""
    return time.time()


def to_dict(obj: Any) -> Any:
    """Turn any contract object (and enums inside it) into plain JSON-safe data."""
    if is_dataclass(obj):
        return {k: to_dict(v) for k, v in asdict(obj).items()}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    return obj


def _convert(hint, value):
    """Turn plain JSON data into the type described by `hint` (recursive)."""
    if value is None:
        return None
    origin = get_origin(hint)
    if origin is Union:                                   # Optional[X]
        inner = [a for a in get_args(hint) if a is not type(None)]
        return _convert(inner[0], value) if len(inner) == 1 else value
    if origin in (list, tuple):
        args = get_args(hint)
        item = args[0] if args else Any
        return [_convert(item, v) for v in value]
    if origin is dict:
        args = get_args(hint)
        vt = args[1] if len(args) == 2 else Any
        return {k: _convert(vt, v) for k, v in value.items()}
    if isinstance(hint, type) and issubclass(hint, Enum):
        return value if isinstance(value, hint) else hint(value)
    if isinstance(hint, type) and is_dataclass(hint):
        return value if isinstance(value, hint) else from_dict(hint, value)
    return value


def from_dict(cls, data: dict):
    """Build a contract object from a dict (nested dataclasses, lists and
    enums are converted too). Unknown keys are ignored. Raises TypeError if a
    required field is missing and ValueError if an enum value is invalid."""
    if not isinstance(data, dict):
        raise TypeError(f"{cls.__name__}: expected an object, got {type(data).__name__}")
    hints = get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        if f.name in data:
            kwargs[f.name] = _convert(hints.get(f.name, Any), data[f.name])
    missing = [f.name for f in fields(cls)
               if f.name not in kwargs and f.default is MISSING and f.default_factory is MISSING]
    if missing:
        raise TypeError(f"{cls.__name__}: missing required field(s): {', '.join(missing)}")
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# 1. Enums
# ---------------------------------------------------------------------------

class Route(str, Enum):
    """Router decision."""
    GENERAL = "general"            # answer from general knowledge, no citations
    KNOWLEDGE = "knowledge"        # needs the document collection
    CLARIFY = "clarify"            # ask the user, stop this run


class Complexity(str, Enum):
    SIMPLE = "simple"
    COMPLEX = "complex"


class RetrievalMode(str, Enum):
    SEMANTIC = "semantic"          # embeddings + cosine similarity
    KEYWORD = "keyword"            # BM25 / TF-IDF
    HYBRID = "hybrid"              # both, fused


class FusionMethod(str, Enum):
    NORMALIZED_SUM = "normalized_sum"   # min-max normalize then weighted sum
    RRF = "rrf"                         # reciprocal rank fusion


class Verdict(str, Enum):
    """Verifier decision."""
    PASS = "pass"
    REVISE = "revise"                  # answer misuses evidence -> Generator again
    RETRIEVE_MORE = "retrieve_more"    # evidence missing -> Rewriter/Retriever again


class Status(str, Enum):
    """Result status for agents and tools."""
    OK = "ok"
    ERROR = "error"


class IndexStatus(str, Enum):
    PENDING = "pending"
    INDEXED = "indexed"
    FAILED = "failed"


class RunOutcome(str, Enum):
    """How a whole run (one user question) ended."""
    ANSWERED = "answered"                       # verified answer
    CLARIFICATION_NEEDED = "clarification_needed"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"   # limits reached, no good evidence
    FAILED = "failed"                           # error / limits reached


class AgentName(str, Enum):
    SUPERVISOR = "supervisor"
    ROUTER = "router"
    PLANNER = "planner"
    REWRITER = "rewriter"
    RETRIEVER = "retriever"
    RERANKER = "reranker"
    GRADER = "grader"
    GENERATOR = "generator"
    VERIFIER = "verifier"


class EvalMode(str, Enum):
    DIRECT_LLM = "direct_llm"
    TRADITIONAL_RAG = "traditional_rag"
    AGENTIC_RAG = "agentic_rag"


class QuestionType(str, Enum):
    ANSWERABLE = "answerable"
    MULTI_DOCUMENT = "multi_document"
    FOLLOW_UP = "follow_up"
    AMBIGUOUS = "ambiguous"
    UNANSWERABLE = "unanswerable"


# ---------------------------------------------------------------------------
# 2. Documents, chunks and the index   (M4)
# ---------------------------------------------------------------------------

@dataclass
class DocumentInfo:
    """One uploaded file. Shown on the Knowledge Base screen."""
    doc_id: str
    doc_name: str                      # original file name
    file_type: str                     # "pdf" or "txt"
    path: str                          # where the file is stored locally
    num_pages: Optional[int] = None    # None for TXT
    num_chunks: int = 0
    status: IndexStatus = IndexStatus.PENDING
    error: Optional[str] = None        # e.g. "empty file", "invalid PDF"
    uploaded_at: float = field(default_factory=now)


@dataclass
class Chunk:
    """One piece of a document. Source metadata is REQUIRED for every chunk."""
    chunk_id: str                      # unique across the whole index, e.g. "doc_ab12_c0007"
    doc_id: str
    doc_name: str
    text: str
    page: Optional[int] = None         # None when not available (TXT)
    chunk_index: int = 0               # position inside its document
    start_char: Optional[int] = None
    end_char: Optional[int] = None


@dataclass
class ScoredChunk:
    """A chunk with retrieval / rerank scores. Passed Retriever -> Reranker -> Grader -> Generator."""
    chunk: Chunk
    score: float                       # final score used for ranking (normalized 0..1 or fused)
    semantic_score: Optional[float] = None
    keyword_score: Optional[float] = None
    rerank_score: Optional[float] = None
    rank: int = 0                      # 1 = best
    query: str = ""                    # the query that found it
    subquestion_id: Optional[str] = None


@dataclass
class IndexStats:
    """Shown on the Knowledge Base screen."""
    num_documents: int
    num_chunks: int
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    last_built_at: Optional[float] = None
    needs_rebuild: bool = False        # True after chunk settings change


# ---------------------------------------------------------------------------
# 3. Retrieval settings   (M2 screen, M4 uses them)
# ---------------------------------------------------------------------------

@dataclass
class RetrievalSettings:
    """Screen 5. Changing chunk_size or chunk_overlap requires an index rebuild."""
    top_k: int = 5                     # final evidence kept after reranking
    candidate_k: int = 20              # candidates fetched before reranking
    mode: RetrievalMode = RetrievalMode.HYBRID
    fusion: FusionMethod = FusionMethod.RRF
    semantic_weight: float = 0.5       # only for NORMALIZED_SUM (keyword = 1 - this)
    chunk_size: int = 800              # characters
    chunk_overlap: int = 150           # characters, must be < chunk_size
    context_budget_tokens: int = 3000  # max evidence tokens given to the Generator
    max_retrieval_rounds: int = 3      # bounded retries for retrieval
    max_revisions: int = 2             # bounded retries for Generator revisions
    max_agent_calls: int = 25          # hard stop for one run

    def validate(self) -> list[str]:
        """Return a list of error messages (empty = valid). The GUI shows these."""
        errors = []
        if not (1 <= self.top_k <= 50):
            errors.append("Top-K must be between 1 and 50.")
        if self.candidate_k < self.top_k:
            errors.append("Candidate K must be >= Top-K.")
        if not (100 <= self.chunk_size <= 5000):
            errors.append("Chunk size must be between 100 and 5000.")
        if not (0 <= self.chunk_overlap < self.chunk_size):
            errors.append("Overlap must be >= 0 and smaller than chunk size.")
        if not (0.0 <= self.semantic_weight <= 1.0):
            errors.append("Semantic weight must be between 0 and 1.")
        if self.context_budget_tokens < 100:
            errors.append("Context budget must be at least 100 tokens.")
        if self.max_retrieval_rounds < 1 or self.max_revisions < 0 or self.max_agent_calls < 1:
            errors.append("Retry limits must be positive.")
        return errors


# ---------------------------------------------------------------------------
# 4. Agent outputs (one class per agent)
# ---------------------------------------------------------------------------

@dataclass
class RouteDecision:                   # Router (M2)
    route: Route
    summary: str                       # short reason, shown on Agent Activity
    clarification_question: Optional[str] = None   # required when route == CLARIFY


@dataclass
class SubQuestion:
    id: str                            # e.g. "sq1"
    text: str
    answered: bool = False             # set by Grader when covered


@dataclass
class Plan:                            # Planner (M2)
    complexity: Complexity
    subquestions: list[SubQuestion]    # simple question -> one subquestion = the question
    retrieval_plan: str                # short description of the search strategy
    summary: str


@dataclass
class RewriteResult:                   # Query Rewriter (M3)
    queries: list[str]                 # new queries to search; never identical to queries_tried
    resolved_question: Optional[str] = None   # follow-up made standalone, e.g. "it" -> "the refund policy"
    subquestion_id: Optional[str] = None      # which subquestion these queries target
    summary: str = ""


@dataclass
class RetrievalResult:                 # Retriever (M4)
    candidates: list[ScoredChunk]
    queries_used: list[str]
    mode: RetrievalMode
    summary: str = ""


@dataclass
class RerankResult:                    # Reranker (M4)
    evidence: list[ScoredChunk]        # smaller, re-ordered set (<= top_k)
    summary: str = ""


@dataclass
class SubQuestionGrade:
    subquestion_id: str
    covered: bool
    accepted_chunk_ids: list[str]
    missing: Optional[str] = None      # what information is still missing


@dataclass
class Grade:                           # Grader (M5)
    sufficient: bool
    accepted_chunk_ids: list[str]
    missing_information: list[str]     # empty when sufficient
    per_subquestion: list[SubQuestionGrade] = field(default_factory=list)
    summary: str = ""


@dataclass
class Citation:
    """Everything the Sources screen needs for one cited chunk."""
    chunk_id: str
    doc_id: str
    doc_name: str
    page: Optional[int]
    excerpt: str                       # relevant text shown to the user


@dataclass
class Answer:                          # Generator (M6)
    text: str                          # contains inline markers like [doc_ab12_c0007]
    citations: list[Citation]          # must only reference accepted chunk IDs
    grounded: bool                     # False = general knowledge, NOT document-grounded
    revision: int = 0                  # 0 = first draft
    summary: str = ""


@dataclass
class Verification:                    # Verifier (M5)
    verdict: Verdict
    reason: str                        # short, shown on Agent Activity
    unsupported_claims: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)   # chunk IDs not in evidence
    missing_parts: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 5. Tools   (M3 registry)
# ---------------------------------------------------------------------------

@dataclass
class ToolParam:
    name: str
    type: str                          # "str", "int", "float", "bool", "list", "dict"
    required: bool = True
    description: str = ""


@dataclass
class ToolSpec:
    name: str                          # e.g. "semantic_search", "keyword_search", "hybrid_search"
    description: str
    params: list[ToolParam]


@dataclass
class ToolCall:
    tool: str
    params: dict[str, Any]


@dataclass
class ToolResult:
    tool: str
    status: Status
    data: Any = None                   # e.g. list[ScoredChunk]
    error: Optional[str] = None        # set when status == ERROR (bad params, tool failure)
    duration_ms: float = 0.0


# ---------------------------------------------------------------------------
# 6. Execution events and AgentResult
# ---------------------------------------------------------------------------

@dataclass
class Event:
    """One line on the Agent Activity screen. Decision summaries only,
    never private chain-of-thought."""
    order: int                         # 1, 2, 3 ... within the run
    agent: AgentName
    status: Status
    summary: str                       # e.g. "Route: knowledge (mentions course policy)"
    started_at: float
    duration_ms: float
    retrieval_round: int = 0
    details: dict[str, Any] = field(default_factory=dict)   # route, verdict, num chunks, ...
    error: Optional[str] = None


@dataclass
class AgentResult:
    """What EVERY agent's run(state) returns."""
    agent: AgentName
    status: Status
    output: Any = None                 # one of the section-4 classes, or None on error
    summary: str = ""
    error: Optional[str] = None
    duration_ms: float = 0.0
    tokens_used: Optional[int] = None  # when the LLM reports it


class BaseAgentProtocol(Protocol):
    """Shape every agent must follow (implemented in agents/base_agent.py)."""
    name: AgentName
    def run(self, state: "SharedState") -> AgentResult: ...


# ---------------------------------------------------------------------------
# 7. Conversation memory   (M6)
# ---------------------------------------------------------------------------

@dataclass
class Message:
    role: str                          # "user" or "assistant"
    content: str
    timestamp: float = field(default_factory=now)
    citations: list[Citation] = field(default_factory=list)   # assistant messages only
    outcome: Optional[RunOutcome] = None


@dataclass
class Session:
    """One conversation. Sessions must never share history."""
    session_id: str = field(default_factory=lambda: new_id("s_"))
    messages: list[Message] = field(default_factory=list)
    created_at: float = field(default_factory=now)


# ---------------------------------------------------------------------------
# 8. SharedState   (M1 owns; each agent writes only its own fields)
# ---------------------------------------------------------------------------

@dataclass
class SharedState:
    # --- input (Supervisor) ---
    run_id: str
    session_id: str
    question: str                                  # raw user question
    history: list[Message]                         # previous turns of THIS session only
    settings: RetrievalSettings

    # --- Router ---
    route: Optional[RouteDecision] = None
    # --- Planner ---
    plan: Optional[Plan] = None
    # --- Rewriter ---
    resolved_question: Optional[str] = None        # standalone version of a follow-up
    current_queries: list[str] = field(default_factory=list)
    queries_tried: list[str] = field(default_factory=list)   # never search the same query twice
    # --- Retriever ---
    candidates: list[ScoredChunk] = field(default_factory=list)
    # --- Reranker ---
    evidence: list[ScoredChunk] = field(default_factory=list)
    # --- Grader ---
    grade: Optional[Grade] = None
    # --- Generator ---
    answer: Optional[Answer] = None
    # --- Verifier ---
    verification: Optional[Verification] = None

    # --- Supervisor bookkeeping ---
    retrieval_round: int = 0
    revision_count: int = 0
    agent_calls: int = 0
    events: list[Event] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    outcome: Optional[RunOutcome] = None
    final_message: Optional[str] = None            # clarification / insufficient / failure text
    started_at: float = field(default_factory=now)
    total_tokens: int = 0

    @property
    def effective_question(self) -> str:
        """The question agents should work on (resolved follow-up if available)."""
        return self.resolved_question or self.question


# ---------------------------------------------------------------------------
# 9. Backend API  -  the ONLY functions the GUI calls
# ---------------------------------------------------------------------------

@dataclass
class ChatResponse:
    """Returned by ask(). Feeds Chat, Sources and Agent Activity screens."""
    session_id: str
    run_id: str
    outcome: RunOutcome
    text: str                          # answer, clarification question, or failure message
    citations: list[Citation]
    grounded: bool
    events: list[Event]
    latency_ms: float
    agent_calls: int
    retrieval_rounds: int
    tokens_used: Optional[int] = None


@dataclass
class UploadResult:
    doc: Optional[DocumentInfo]
    ok: bool
    error: Optional[str] = None        # "empty file", "unsupported type", ...


class Backend(Protocol):
    # Chat (M1)
    def ask(self, session_id: str, question: str) -> ChatResponse: ...
    def new_session(self) -> Session: ...
    def clear_history(self, session_id: str) -> None: ...
    def get_history(self, session_id: str) -> list[Message]: ...

    # Knowledge base (M4)
    def upload_document(self, file_path: str) -> UploadResult: ...
    def list_documents(self) -> list[DocumentInfo]: ...
    def remove_document(self, doc_id: str) -> bool: ...   # also removes its chunks
    def rebuild_index(self) -> IndexStats: ...
    def index_stats(self) -> IndexStats: ...
    def get_chunk(self, chunk_id: str) -> Optional[Chunk]: ...

    # Settings (M2 screen)
    def get_settings(self) -> RetrievalSettings: ...
    def update_settings(self, settings: RetrievalSettings) -> list[str]: ...  # returns errors; rebuilds if chunking changed

    # Evaluation (M5)
    def load_test_questions(self) -> list["TestQuestion"]: ...
    def run_evaluation(self, modes: list[EvalMode]) -> "EvalReport": ...


# ---------------------------------------------------------------------------
# 10. Evaluation   (questions: M2, everything else: M5)
# ---------------------------------------------------------------------------

@dataclass
class TestQuestion:
    """One entry in eval/test_questions.json."""
    id: str                            # "q01"
    question: str
    type: QuestionType
    reference_answer: str              # "" allowed for unanswerable / ambiguous
    expected_doc_ids: list[str] = field(default_factory=list)
    expected_outcome: RunOutcome = RunOutcome.ANSWERED   # e.g. CLARIFICATION_NEEDED for ambiguous
    follow_up_of: Optional[str] = None  # id of the previous question in the same session
    notes: str = ""


@dataclass
class EvalCaseResult:
    question_id: str
    mode: EvalMode
    answer_text: str
    outcome: RunOutcome
    correctness: float                 # 0..1 from the documented rubric
    correct_abstention: Optional[bool] = None    # unanswerable / ambiguous cases
    faithfulness: Optional[float] = None         # None (N/A) for DIRECT_LLM
    citation_validity: Optional[float] = None    # None (N/A) for DIRECT_LLM
    latency_ms: float = 0.0
    agent_calls: int = 0
    retrieval_rounds: Optional[int] = None       # None (N/A) for DIRECT_LLM
    tokens_used: Optional[int] = None
    passed: bool = False
    failure_reason: Optional[str] = None         # shown when inspecting failed cases


@dataclass
class EvalSummary:
    mode: EvalMode
    num_questions: int
    avg_correctness: float
    abstention_accuracy: Optional[float]
    avg_faithfulness: Optional[float]            # None for DIRECT_LLM
    avg_citation_validity: Optional[float]       # None for DIRECT_LLM
    avg_latency_ms: float
    avg_agent_calls: float
    avg_retrieval_rounds: Optional[float]        # None for DIRECT_LLM
    total_tokens: Optional[int] = None


@dataclass
class EvalReport:
    model_name: str                    # same model for all 3 modes
    summaries: list[EvalSummary]
    cases: list[EvalCaseResult]
    created_at: float = field(default_factory=now)
