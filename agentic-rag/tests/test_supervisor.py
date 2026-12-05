"""Supervisor tests with scripted fake agents - no LLM or index needed.
Run:  python -m pytest tests/test_supervisor.py -q"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.base_agent import AgentError, BaseAgent
from agents.supervisor import Supervisor
from core.contracts import (AgentName, Answer, Complexity, Grade, Plan, RerankResult,
                            RetrievalMode, RetrievalResult, RewriteResult, Route, RouteDecision,
                            RunOutcome, SubQuestion, Verdict, Verification)
from core.fakes import sample_citation, sample_scored_chunks
from core.llm import FakeLLM


class Scripted(BaseAgent):
    """Returns the next output from a list each time it runs (last one repeats)."""

    def __init__(self, name, outputs):
        super().__init__(llm=FakeLLM())
        self.name = name
        self.outputs = list(outputs)
        self.calls = 0

    def _run(self, state):
        self.calls += 1
        out = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        if isinstance(out, Exception):
            raise out
        return out, f"{self.name.value} ok"


def route(r, q=None):
    return RouteDecision(route=r, summary="r", clarification_question=q)


def grade(ok):
    return Grade(sufficient=ok, accepted_chunk_ids=["doc_uno_c0000"] if ok else [],
                 missing_information=[] if ok else ["stacking rule"])


def verdict(v):
    return Verification(verdict=v, reason="v")


CHUNKS = sample_scored_chunks("draw two")
ANSWER = Answer(text="No, Draw Two cards can't be stacked [doc_uno_c0000].",
                citations=[sample_citation(CHUNKS[0].chunk)], grounded=True)


def build(router, grader=(grade(True),), verifier=(verdict(Verdict.PASS),)):
    agents = {
        AgentName.ROUTER: Scripted(AgentName.ROUTER, router),
        AgentName.PLANNER: Scripted(AgentName.PLANNER, [Plan(
            complexity=Complexity.SIMPLE, subquestions=[SubQuestion(id="sq1", text="draw two stacking")],
            retrieval_plan="search uno", summary="simple")]),
        AgentName.REWRITER: Scripted(AgentName.REWRITER, [
            RewriteResult(queries=[f"uno draw two rule v{i}"]) for i in range(10)]),
        AgentName.RETRIEVER: Scripted(AgentName.RETRIEVER, [RetrievalResult(
            candidates=CHUNKS, queries_used=["q"], mode=RetrievalMode.HYBRID)]),
        AgentName.RERANKER: Scripted(AgentName.RERANKER, [RerankResult(evidence=CHUNKS[:3])]),
        AgentName.GRADER: Scripted(AgentName.GRADER, list(grader)),
        AgentName.GENERATOR: Scripted(AgentName.GENERATOR, [ANSWER]),
        AgentName.VERIFIER: Scripted(AgentName.VERIFIER, list(verifier)),
    }
    return Supervisor(agents), agents


def test_knowledge_happy_path():
    sup, a = build([route(Route.KNOWLEDGE)])
    r = sup.run("Can I stack Draw Two cards in UNO?")
    assert r.outcome == RunOutcome.ANSWERED and r.grounded and r.citations
    assert [e.agent for e in r.events] == [AgentName.ROUTER, AgentName.PLANNER, AgentName.RETRIEVER,
                                           AgentName.RERANKER, AgentName.GRADER,
                                           AgentName.GENERATOR, AgentName.VERIFIER]
    assert r.retrieval_rounds == 1 and a[AgentName.REWRITER].calls == 0


def test_clarify_stops():
    sup, a = build([route(Route.CLARIFY, "Which game do you mean?")])
    r = sup.run("What's the deadline?")
    assert r.outcome == RunOutcome.CLARIFICATION_NEEDED and r.text == "Which game do you mean?"
    assert len(r.events) == 1


def test_general_skips_retrieval():
    sup, a = build([route(Route.GENERAL)])
    r = sup.run("hi")
    assert r.outcome == RunOutcome.ANSWERED and a[AgentName.RETRIEVER].calls == 0


def test_insufficient_then_retry_succeeds():
    sup, a = build([route(Route.KNOWLEDGE)], grader=[grade(False), grade(True)])
    r = sup.run("Can I stack Draw Two?")
    assert r.outcome == RunOutcome.ANSWERED and r.retrieval_rounds == 2
    assert a[AgentName.REWRITER].calls == 1


def test_insufficient_until_limit():
    sup, a = build([route(Route.KNOWLEDGE)], grader=[grade(False)])
    r = sup.run("Who invented UNO's cafeteria?")
    assert r.outcome == RunOutcome.INSUFFICIENT_EVIDENCE and r.retrieval_rounds == 3
    assert a[AgentName.GENERATOR].calls == 0


def test_revise_then_pass():
    sup, a = build([route(Route.KNOWLEDGE)],
                   verifier=[verdict(Verdict.REVISE), verdict(Verdict.PASS)])
    r = sup.run("q")
    assert r.outcome == RunOutcome.ANSWERED and a[AgentName.GENERATOR].calls == 2


def test_revise_until_limit():
    sup, a = build([route(Route.KNOWLEDGE)], verifier=[verdict(Verdict.REVISE)])
    r = sup.run("q")
    assert r.outcome == RunOutcome.INSUFFICIENT_EVIDENCE and a[AgentName.GENERATOR].calls == 3


def test_retrieve_more_goes_back_to_search():
    sup, a = build([route(Route.KNOWLEDGE)],
                   verifier=[verdict(Verdict.RETRIEVE_MORE), verdict(Verdict.PASS)])
    r = sup.run("q")
    assert r.outcome == RunOutcome.ANSWERED and r.retrieval_rounds == 2


def test_agent_error_fails_cleanly():
    sup, a = build([AgentError("LLM down")])
    r = sup.run("q")
    assert r.outcome == RunOutcome.FAILED and "LLM down" in r.text


def test_empty_question():
    sup, _ = build([route(Route.KNOWLEDGE)])
    assert sup.run("   ").outcome == RunOutcome.CLARIFICATION_NEEDED


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok ", n)
