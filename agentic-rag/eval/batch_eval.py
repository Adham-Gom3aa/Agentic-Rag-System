"""
eval/batch_eval.py

Batch evaluation with saved results. Runs the test questions in a background
thread, a few at the same time, and saves every answer to
eval/results/live_results.json as soon as it is finished.
gui/evaluation.py only starts jobs and reads results.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Optional

from core.contracts import (ChatResponse, EvalCaseResult, EvalMode, EvalReport, Message,
                            QuestionType, RunOutcome, from_dict, new_id, to_dict)
from core.llm import get_llm
from eval import run_eval as ev

RESULTS_FILE = ev.RESULTS_DIR / "live_results.json"


# ---------------------------------------------------------------------------
# Saved results
# ---------------------------------------------------------------------------

def _key(mode: EvalMode, question_id: str) -> str:
    return f"{mode.value}|{question_id}"


class ResultStore:
    """All saved answers, one entry per (mode, question). Thread-safe."""

    def __init__(self, path: Path = RESULTS_FILE) -> None:
        self.path = Path(path)
        self.lock = threading.Lock()
        self.data: dict = {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self.data = raw.get("results", {})
        except (FileNotFoundError, ValueError, OSError):
            pass

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps({"results": self.data}, indent=2, ensure_ascii=False),
                        encoding="utf-8")
        temp.replace(self.path)

    def save(self, mode, question_id, case, citations, model_name="") -> None:
        with self.lock:
            self.data[_key(mode, question_id)] = {
                "case": to_dict(case), "citations": citations, "model": model_name,
                "saved_at": datetime.now().isoformat(timespec="seconds")}
            self._write()

    def has(self, mode, question_id) -> bool:
        with self.lock:
            return _key(mode, question_id) in self.data

    def get_case(self, mode, question_id) -> Optional[EvalCaseResult]:
        with self.lock:
            row = self.data.get(_key(mode, question_id))
        if not row:
            return None
        try:
            return from_dict(EvalCaseResult, row["case"])
        except Exception:  # noqa: BLE001 - an unreadable row counts as "not run"
            return None

    def citations(self, mode, question_id) -> list:
        with self.lock:
            row = self.data.get(_key(mode, question_id)) or {}
        return row.get("citations", [])

    def clear(self) -> None:
        with self.lock:
            self.data = {}
            if self.path.exists():
                self.path.unlink()


# ---------------------------------------------------------------------------
# Runners (the 3 modes) and question chains
# ---------------------------------------------------------------------------

def build_runners(backend) -> dict:
    llm = get_llm()
    agents = backend.supervisor.agents
    tools = backend.tools
    settings = backend.get_settings()
    return {
        EvalMode.DIRECT_LLM:
            lambda q, history, sid: ev.run_direct_llm(llm, q, history, sid),
        EvalMode.TRADITIONAL_RAG:
            lambda q, history, sid: ev.run_traditional_rag(agents, tools, q, history, settings, sid),
        EvalMode.AGENTIC_RAG:
            lambda q, history, sid: ev.run_agentic_rag(backend, q, sid),
    }


def build_chains(questions: list) -> list:
    """Group each follow-up with the question it follows. Chains run in order,
    different chains run at the same time."""
    chains, chain_of = [], {}
    for q in questions:
        parent = q.follow_up_of if q.type == QuestionType.FOLLOW_UP else None
        if parent and parent in chain_of:
            chain = chain_of[parent]
        else:
            chain = []
            chains.append(chain)
        chain.append(q)
        chain_of[q.id] = chain
    return chains


def chain_for(questions: list, question_id: str) -> list:
    for chain in build_chains(questions):
        if any(q.id == question_id for q in chain):
            return chain
    return []


def plan_work(questions: list, modes: list, only_missing: bool) -> list:
    """List of (mode, chain, ids_to_save)."""
    work = []
    for mode in modes:
        for chain in build_chains(questions):
            ids = {q.id for q in chain if not (only_missing and JOB.store.has(mode, q.id))}
            if ids:
                work.append((mode, chain, ids))
    return work


def _citation_rows(response) -> list:
    rows = []
    for c in response.citations or []:
        rows.append({"doc_name": c.doc_name, "chunk_id": c.chunk_id,
                     "page": getattr(c, "page", None), "excerpt": (c.excerpt or "")[:300]})
    return rows


def _answer_one(q, mode, runner, session_id, history, judge_llm, get_chunk):
    """Answer one question. judge_llm=None means 'context only' (no scoring)."""
    try:
        response = runner(q.question, history, session_id)
        for wait in ev.RETRY_WAITS:
            if not ev._rate_limited(response):
                break
            time.sleep(wait)
            if q.type != QuestionType.FOLLOW_UP:
                session_id = new_id("eval_")
            response = runner(q.question, history, session_id)
    except Exception as exc:  # noqa: BLE001 - one broken question must not stop the run
        response = ChatResponse(
            session_id=session_id, run_id="error", outcome=RunOutcome.FAILED,
            text=f"Runner crashed: {type(exc).__name__}: {exc}", citations=[], grounded=False,
            events=[], latency_ms=0.0, agent_calls=0, retrieval_rounds=0)
    if judge_llm is None:
        return None, response, session_id

    correctness, faithfulness = 0.0, None
    try:
        if q.reference_answer and response.outcome == RunOutcome.ANSWERED:
            correctness = ev.judge_correctness(judge_llm, q, response).score
        if mode != EvalMode.DIRECT_LLM:
            judged = ev.judge_faithfulness(judge_llm, response, get_chunk)
            faithfulness = judged.score if judged else None
    except Exception:  # noqa: BLE001
        correctness, faithfulness = 0.0, None
    return ev.build_case_result(q, mode, response, correctness, faithfulness), response, session_id


# ---------------------------------------------------------------------------
# The background job (one for the whole app)
# ---------------------------------------------------------------------------

class EvalJob:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.store = ResultStore()
        self.running = False
        self.total = 0
        self.done = 0
        self.errors: list = []
        self.active: set = set()

    def active_lines(self) -> list:
        with self.lock:
            return sorted(self.active)

    def _set_active(self, label: str, on: bool) -> None:
        with self.lock:
            (self.active.add if on else self.active.discard)(label)

    def start(self, backend, work: list, batch_size: int) -> bool:
        """work: list of (mode, chain, ids_to_save). False if a run is already going."""
        with self.lock:
            if self.running or not work:
                return False
            self.running = True
            self.stop.clear()
            self.total = sum(len(ids) for _, _, ids in work)
            self.done = 0
            self.errors = []
            self.active = set()
        threading.Thread(target=self._main, args=(backend, work, max(1, int(batch_size))),
                         daemon=True).start()
        return True

    def _main(self, backend, work: list, batch_size: int) -> None:
        try:
            judge_llm = get_llm()
            runners = build_runners(backend)
            with ThreadPoolExecutor(max_workers=batch_size) as pool:
                futures = [pool.submit(self._run_chain, mode, chain, runners[mode], ids,
                                       judge_llm, backend.get_chunk)
                           for mode, chain, ids in work]
                for future in futures:
                    try:
                        future.result()
                    except Exception as exc:  # noqa: BLE001
                        self.errors.append(f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            self.errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            with self.lock:
                self.running = False
                self.active = set()

    def _run_chain(self, mode, chain, runner, ids, judge_llm, get_chunk) -> None:
        positions = [i for i, q in enumerate(chain) if q.id in ids]
        if not positions:
            return
        session_id, history = new_id("eval_"), []
        model_name = getattr(judge_llm, "model", "")
        # Questions before the last wanted one are asked again only for context
        # (a follow-up needs the earlier turns of its session).
        for q in chain[: positions[-1] + 1]:
            if self.stop.is_set():
                return
            save_it = q.id in ids
            label = f"{mode.value} / {q.id}" + ("" if save_it else " (context)")
            self._set_active(label, True)
            try:
                case, response, session_id = _answer_one(
                    q, mode, runner, session_id, history,
                    judge_llm if save_it else None, get_chunk)
            finally:
                self._set_active(label, False)
            history = history + [
                Message(role="user", content=q.question),
                Message(role="assistant", content=response.text,
                        citations=response.citations, outcome=response.outcome)]
            if save_it and case is not None:
                self.store.save(mode, q.id, case, _citation_rows(response), model_name)
                with self.lock:
                    self.done += 1


JOB = EvalJob()


# ---------------------------------------------------------------------------
# Report from the saved results
# ---------------------------------------------------------------------------

def build_report(questions: list, modes: list, store: ResultStore, model_name: str = "") -> EvalReport:
    cases, summaries = [], []
    for mode in modes:
        mode_cases = [c for c in (store.get_case(mode, q.id) for q in questions) if c is not None]
        if mode_cases:
            cases.extend(mode_cases)
            summaries.append(ev.summarize(mode, mode_cases))
    return EvalReport(model_name=model_name, summaries=summaries, cases=cases)


def save_report(report: EvalReport) -> Path:
    ev.RESULTS_DIR.mkdir(exist_ok=True)
    path = ev.RESULTS_DIR / datetime.now().strftime("report_%Y%m%d_%H%M%S.json")
    path.write_text(json.dumps(to_dict(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return path