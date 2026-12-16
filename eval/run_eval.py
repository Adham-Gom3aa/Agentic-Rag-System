"""
eval/run_eval.py  -  Owner: M5

Evaluation: direct LLM vs traditional RAG vs agentic RAG.

Part 1: load_test_questions() reads eval/test_questions.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from core.contracts import TestQuestion, from_dict

QUESTIONS_FILE = Path(__file__).with_name("test_questions.json")


def load_test_questions(path: Optional[Path] = None) -> list[TestQuestion]:
    """Read the test questions file and return a list of TestQuestion objects.
    Raises ValueError with a clear message if the file is broken."""
    path = Path(path) if path else QUESTIONS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Test questions file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Test questions file is not valid JSON: {exc}") from exc

    if not isinstance(data, list):
        raise ValueError("Test questions file must contain a list of questions")

    questions = []
    for i, item in enumerate(data):
        try:
            questions.append(from_dict(TestQuestion, item))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Question #{i + 1} is invalid: {exc}") from exc
    return questions



# ---------------------------------------------------------------------------
# Part 2: the 3 modes. Each one answers ONE question and returns a ChatResponse.
# ---------------------------------------------------------------------------

import time

from core.contracts import (AgentName, ChatResponse, EvalMode, Grade, Message,
                            RetrievalSettings, Route, RouteDecision, RunOutcome, Status,
                            ToolCall)
from core.llm import LLMClient, LLMError
from core.state import apply_result, new_state

DIRECT_SYSTEM = ("You are a helpful assistant. Answer the user's question about board and "
                 "card game rules briefly and accurately.")
NO_EVIDENCE_MSG = "I couldn't find enough information in the rulebooks to answer this."


def run_direct_llm(llm: LLMClient, question: str, history: list[Message],
                   session_id: str = "eval") -> ChatResponse:
    """Mode 1: ask the LLM directly. No documents, no citations."""
    start = time.perf_counter()
    tokens_before = llm.tokens_used
    msgs = [{"role": m.role, "content": m.content} for m in history[-6:]]
    try:
        text = llm.complete(user=question, system=DIRECT_SYSTEM, history=msgs).strip()
        outcome = RunOutcome.ANSWERED if text else RunOutcome.FAILED
    except LLMError as exc:
        text, outcome = f"LLM error: {exc}", RunOutcome.FAILED
    return ChatResponse(
        session_id=session_id, run_id="direct", outcome=outcome, text=text, citations=[],
        grounded=False, events=[], latency_ms=round((time.perf_counter() - start) * 1000, 1),
        agent_calls=1, retrieval_rounds=0, tokens_used=llm.tokens_used - tokens_before or None)


def run_traditional_rag(agents: dict, tools, question: str, history: list[Message],
                        settings: Optional[RetrievalSettings] = None,
                        session_id: str = "eval") -> ChatResponse:
    """Mode 2: one fixed pass: search -> rerank -> Generator. No Router, Planner,
    Rewriter, Grader or Verifier, and no retries."""
    start = time.perf_counter()
    settings = settings or RetrievalSettings()
    state = new_state(session_id, question, history, settings)
    # Fixed settings for the pipeline: the question is searched as typed.
    state.route = RouteDecision(route=Route.KNOWLEDGE, summary="traditional RAG")
    state.current_queries = [state.question]

    def finish(outcome: RunOutcome, text: str = "") -> ChatResponse:
        ans = state.answer if outcome == RunOutcome.ANSWERED else None
        return ChatResponse(
            session_id=session_id, run_id=state.run_id, outcome=outcome,
            text=ans.text if ans else (text or NO_EVIDENCE_MSG),
            citations=ans.citations if ans else [], grounded=bool(ans and ans.grounded),
            events=[], latency_ms=round((time.perf_counter() - start) * 1000, 1),
            agent_calls=state.agent_calls, retrieval_rounds=state.retrieval_round,
            tokens_used=state.total_tokens or None)

    for name in (AgentName.RETRIEVER, AgentName.RERANKER):
        result = agents[name].run(state)
        state.agent_calls += 1
        state.total_tokens += result.tokens_used or 0
        if not apply_result(state, result):
            return finish(RunOutcome.FAILED, f"{name.value} failed: {result.error}")

    if not state.evidence:
        return finish(RunOutcome.INSUFFICIENT_EVIDENCE)

    # No Grader in this mode: accept everything the Reranker kept.
    state.grade = Grade(sufficient=True,
                        accepted_chunk_ids=[sc.chunk.chunk_id for sc in state.evidence],
                        missing_information=[], summary="all evidence accepted")
    result = agents[AgentName.GENERATOR].run(state)
    state.agent_calls += 1
    state.total_tokens += result.tokens_used or 0
    if not apply_result(state, result):
        return finish(RunOutcome.FAILED, f"generator failed: {result.error}")
    return finish(RunOutcome.ANSWERED)


def run_agentic_rag(backend, question: str, session_id: str) -> ChatResponse:
    """Mode 3: the full system (Supervisor with all agents) through the backend."""
    return backend.ask(session_id, question)



# ---------------------------------------------------------------------------
# Part 3: run all questions in one mode, keeping follow-ups in the same session.
# ---------------------------------------------------------------------------

from typing import Callable

from core.contracts import QuestionType, new_id

# A runner answers one question: runner(question_text, history, session_id) -> ChatResponse
Runner = Callable[[str, list, str], ChatResponse]

# Free API keys allow only a few calls per minute (HTTP 429).
PAUSE_BETWEEN_QUESTIONS = 5.0      # seconds of calm between two questions
RETRY_WAITS = (20, 40, 60)         # seconds to wait before each retry after a 429


def _rate_limited(response: ChatResponse) -> bool:
    return response.outcome == RunOutcome.FAILED and "429" in (response.text or "")


def run_questions(questions: list[TestQuestion], runner: Runner) -> dict[str, ChatResponse]:
    """Run every question in order with ONE mode (runner).

    A normal question gets a fresh session and empty history.
    A follow-up continues the session of the question it follows, so the
    system can see the earlier turns. If a call fails with HTTP 429 it waits
    and retries (a normal question retries in a fresh session so the failed
    attempt does not pollute the history). Returns {question_id: ChatResponse}.
    """
    responses: dict[str, ChatResponse] = {}
    sessions: dict[str, str] = {}              # question id -> its session id
    histories: dict[str, list[Message]] = {}   # session id -> messages so far

    for q in questions:
        if q.type == QuestionType.FOLLOW_UP and q.follow_up_of in sessions:
            session_id = sessions[q.follow_up_of]
        else:
            session_id = new_id("eval_")
        history = list(histories.get(session_id, []))

        try:
            response = runner(q.question, history, session_id)
            for wait in RETRY_WAITS:
                if not _rate_limited(response):
                    break
                time.sleep(wait)
                if q.type != QuestionType.FOLLOW_UP:
                    session_id = new_id("eval_")
                response = runner(q.question, history, session_id)
        except Exception as exc:  # noqa: BLE001 - one broken question must not stop the run
            response = ChatResponse(
                session_id=session_id, run_id="error", outcome=RunOutcome.FAILED,
                text=f"Runner crashed: {type(exc).__name__}: {exc}", citations=[],
                grounded=False, events=[], latency_ms=0.0, agent_calls=0,
                retrieval_rounds=0)

        histories[session_id] = history + [
            Message(role="user", content=q.question),
            Message(role="assistant", content=response.text,
                    citations=response.citations, outcome=response.outcome)]
        sessions[q.id] = session_id
        responses[q.id] = response
        time.sleep(PAUSE_BETWEEN_QUESTIONS)
    return responses



# ---------------------------------------------------------------------------
# Part 4a: metrics computed in code (no LLM needed)
# ---------------------------------------------------------------------------

import re

from core.contracts import EvalCaseResult

_MARKER = re.compile(r"\[([A-Za-z0-9]+_[A-Za-z0-9_]+)\]")


def citation_validity(response: ChatResponse) -> Optional[float]:
    """Share of citations that are real: the chunk_id exists and its doc_name
    is not empty. Returns None when the answer has no citations."""
    if not response.citations:
        return None
    ok = sum(1 for c in response.citations if c.chunk_id and c.doc_name and c.excerpt)
    return ok / len(response.citations)


def cited_expected_doc(response: ChatResponse, question: TestQuestion) -> Optional[bool]:
    """Did the answer cite at least one of the expected documents?
    expected_doc_ids holds FILE NAMES (e.g. 'UNO.pdf'), so we compare doc_name.
    Returns None when the question expects no document."""
    if not question.expected_doc_ids:
        return None
    expected = {d.lower() for d in question.expected_doc_ids}
    return any(c.doc_name.lower() in expected for c in response.citations)


def correct_abstention(response: ChatResponse, question: TestQuestion) -> Optional[bool]:
    """For unanswerable / ambiguous questions: did the system refuse the right way?
    Returns None for normal questions."""
    if question.type not in (QuestionType.AMBIGUOUS, QuestionType.UNANSWERABLE):
        return None
    return response.outcome == question.expected_outcome


def build_case_result(question: TestQuestion, mode: EvalMode, response: ChatResponse,
                      correctness: float = 0.0, faithfulness: Optional[float] = None
                      ) -> EvalCaseResult:
    """Combine the response with the metrics into one EvalCaseResult."""
    is_direct = mode == EvalMode.DIRECT_LLM
    abstained = correct_abstention(response, question)

    if abstained is not None:                       # unanswerable / ambiguous
        passed = abstained
        reason = None if passed else (
            f"expected {question.expected_outcome.value}, got {response.outcome.value}")
        correctness = 1.0 if abstained else 0.0
    else:                                           # answerable
        passed = response.outcome == RunOutcome.ANSWERED and correctness >= 0.5
        reason = None
        if not passed:
            reason = (f"outcome {response.outcome.value}"
                      if response.outcome != RunOutcome.ANSWERED
                      else f"low correctness ({correctness:.2f})")

    return EvalCaseResult(
        question_id=question.id, mode=mode, answer_text=response.text,
        outcome=response.outcome, correctness=correctness,
        correct_abstention=abstained,
        faithfulness=None if is_direct else faithfulness,
        citation_validity=None if is_direct else citation_validity(response),
        latency_ms=response.latency_ms, agent_calls=response.agent_calls,
        retrieval_rounds=None if is_direct else response.retrieval_rounds,
        tokens_used=response.tokens_used, passed=passed, failure_reason=reason)



# ---------------------------------------------------------------------------
# Part 4b: LLM judge for correctness and faithfulness
# ---------------------------------------------------------------------------

from dataclasses import dataclass


@dataclass
class JudgeScore:
    score: float            # 0.0, 0.5 or 1.0
    reason: str = ""


CORRECTNESS_PROMPT = """You grade answers to questions about board and card game rules.
You get a question, a REFERENCE answer (the truth) and a CANDIDATE answer.

Rubric:
- 1.0: the candidate gives the same key facts as the reference (wording may differ).
- 0.5: the candidate is partly right: some key facts match, others are missing or wrong.
- 0.0: the candidate is wrong, contradicts the reference, or does not answer.
Compare facts only. Ignore style and length. Numbers must match.

Return JSON: {"score": 0.0 | 0.5 | 1.0, "reason": "one short sentence"}"""

FAITHFULNESS_PROMPT = """You check whether an answer is supported by the evidence.
You get an ANSWER and the EVIDENCE chunks it cites.

Rubric:
- 1.0: every factual claim in the answer is supported by the evidence.
- 0.5: most claims are supported, but at least one claim is not in the evidence.
- 0.0: the answer is mostly unsupported or contradicts the evidence.
Use ONLY the evidence, never your own knowledge.

Return JSON: {"score": 0.0 | 0.5 | 1.0, "reason": "one short sentence"}"""


@dataclass
class _JudgeReply:
    score: float
    reason: str = ""


def _judge(llm: LLMClient, system: str, user: str) -> JudgeScore:
    raw = None
    for wait in (0,) + tuple(RETRY_WAITS):
        if wait:
            time.sleep(wait)                      # rate limit (429): wait and try again
        try:
            raw = llm.complete_json(user, schema=_JudgeReply, system=system)
            break
        except Exception as exc:  # noqa: BLE001 - a broken judge call must not stop the run
            if "429" not in str(exc):
                return JudgeScore(0.0, f"judge failed: {type(exc).__name__}")
    if raw is None:
        return JudgeScore(0.0, "judge failed: rate limit (429)")
    score = min((0.0, 0.5, 1.0), key=lambda v: abs(v - float(raw.score)))   # snap to the rubric
    return JudgeScore(score, raw.reason)


def judge_correctness(llm: LLMClient, question: TestQuestion, response: ChatResponse) -> JudgeScore:
    """Compare the answer with the reference answer."""
    if not question.reference_answer:
        return JudgeScore(0.0, "no reference answer")
    user = (f"Question:\n{question.question}\n\n"
            f"REFERENCE answer:\n{question.reference_answer}\n\n"
            f"CANDIDATE answer:\n{response.text}")
    return _judge(llm, CORRECTNESS_PROMPT, user)


def judge_faithfulness(llm: LLMClient, response: ChatResponse, get_chunk) -> Optional[JudgeScore]:
    """Is the answer supported by the chunks it cites? None when there are no citations.
    get_chunk(chunk_id) -> Chunk or None (the backend's get_chunk)."""
    if not response.citations:
        return None
    blocks = []
    for c in response.citations:
        chunk = get_chunk(c.chunk_id)
        text = chunk.text if chunk else c.excerpt
        blocks.append(f"[{c.chunk_id}] ({c.doc_name})\n{' '.join(text.split())[:700]}")
    user = f"ANSWER:\n{response.text}\n\nEVIDENCE:\n" + "\n\n".join(blocks)
    return _judge(llm, FAITHFULNESS_PROMPT, user)



# ---------------------------------------------------------------------------
# Part 5: run_evaluation() - ties everything together
# ---------------------------------------------------------------------------

import json as _json
from datetime import datetime

from core.contracts import EvalReport, EvalSummary, to_dict

RESULTS_DIR = Path(__file__).with_name("results")


def _avg(values: list) -> Optional[float]:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def summarize(mode: EvalMode, cases: list[EvalCaseResult]) -> EvalSummary:
    """Average the case results of ONE mode."""
    abstention = [1.0 if c.correct_abstention else 0.0
                  for c in cases if c.correct_abstention is not None]
    tokens = [c.tokens_used for c in cases if c.tokens_used]
    return EvalSummary(
        mode=mode, num_questions=len(cases),
        avg_correctness=_avg([c.correctness for c in cases]) or 0.0,
        abstention_accuracy=_avg(abstention),
        avg_faithfulness=_avg([c.faithfulness for c in cases]),
        avg_citation_validity=_avg([c.citation_validity for c in cases]),
        avg_latency_ms=_avg([c.latency_ms for c in cases]) or 0.0,
        avg_agent_calls=_avg([c.agent_calls for c in cases]) or 0.0,
        avg_retrieval_rounds=_avg([c.retrieval_rounds for c in cases]),
        total_tokens=sum(tokens) if tokens else None)


def evaluate_mode(mode: EvalMode, questions: list[TestQuestion], runner: Runner,
                  judge_llm: LLMClient, get_chunk) -> list[EvalCaseResult]:
    """Run all questions with one mode and score every answer."""
    responses = run_questions(questions, runner)
    cases = []
    for q in questions:
        response = responses[q.id]
        correctness, faithfulness = 0.0, None
        if q.reference_answer and response.outcome == RunOutcome.ANSWERED:
            correctness = judge_correctness(judge_llm, q, response).score
        if mode != EvalMode.DIRECT_LLM:
            judged = judge_faithfulness(judge_llm, response, get_chunk)
            faithfulness = judged.score if judged else None
        cases.append(build_case_result(q, mode, response, correctness, faithfulness))
        time.sleep(PAUSE_BETWEEN_QUESTIONS)       # keep the judge calls under the rate limit
    return cases


def run_evaluation(modes: list[EvalMode], runners: dict[EvalMode, Runner], judge_llm: LLMClient,
                   get_chunk, model_name: str = "", questions: Optional[list[TestQuestion]] = None,
                   save: bool = True) -> EvalReport:
    """Evaluate each requested mode on the same questions and return one report.

    runners: {EvalMode: runner(question, history, session_id) -> ChatResponse}
    """
    questions = questions or load_test_questions()
    all_cases: list[EvalCaseResult] = []
    summaries: list[EvalSummary] = []
    for mode in modes:
        cases = evaluate_mode(mode, questions, runners[mode], judge_llm, get_chunk)
        all_cases.extend(cases)
        summaries.append(summarize(mode, cases))

    report = EvalReport(model_name=model_name or judge_llm.model,
                        summaries=summaries, cases=all_cases)
    if save:
        RESULTS_DIR.mkdir(exist_ok=True)
        name = datetime.now().strftime("report_%Y%m%d_%H%M%S.json")
        (RESULTS_DIR / name).write_text(_json.dumps(to_dict(report), indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    return report