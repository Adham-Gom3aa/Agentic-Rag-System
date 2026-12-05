"""
agents/demo_agents.py  -  Owner: M1  (TEMPORARY)

Very simple stand-in agents so the whole app runs end-to-end before the
real agents are finished. They use no LLM and search only the sample
chunks in core/fakes.py.

app.py uses a demo agent ONLY when the real one is not ready yet
(the real class is missing from its file). Delete this file at the end.
"""

from __future__ import annotations

from agents.base_agent import AgentError, BaseAgent
from core.contracts import (AgentName, Answer, Complexity, Grade, Plan, RerankResult,
                            RetrievalMode, RetrievalResult, RewriteResult, Route, RouteDecision,
                            Status, SubQuestion, ToolCall, Verdict, Verification)
from core.fakes import fake_search_tools, sample_citation

_GREETINGS = {"hi", "hello", "hey", "thanks", "thank you", "salam", "مرحبا"}


class DemoRouter(BaseAgent):
    name = AgentName.ROUTER

    def _run(self, state):
        q = state.question.lower().strip(" ?!.")
        if q in _GREETINGS:
            return RouteDecision(Route.GENERAL, "Greeting, no documents needed"), "Route: general"
        if len(q.split()) <= 2:
            d = RouteDecision(Route.CLARIFY, "Too short to understand",
                              "Which game and which rule do you mean?")
            return d, "Route: clarify"
        return RouteDecision(Route.KNOWLEDGE, "Rules question"), "Route: knowledge"


class DemoPlanner(BaseAgent):
    name = AgentName.PLANNER

    def _run(self, state):
        plan = Plan(Complexity.SIMPLE, [SubQuestion("sq1", state.effective_question)],
                    "Search the question directly", "Simple question")
        return plan, "Simple question, 1 search"


class DemoRewriter(BaseAgent):
    name = AgentName.REWRITER

    def _run(self, state):
        base = state.effective_question
        tried = {q.lower() for q in state.queries_tried}
        for candidate in (base, f"{base} rules", f"{base} official rule"):
            if candidate.lower() not in tried:
                return RewriteResult(queries=[candidate]), f"New query: {candidate}"
        return RewriteResult(queries=[]), "No new queries left"


class DemoRetriever(BaseAgent):
    name = AgentName.RETRIEVER

    def _run(self, state):
        tools = self.tools or fake_search_tools()
        candidates = []
        for query in state.current_queries:
            result = tools.call(ToolCall("hybrid_search",
                                         {"query": query, "top_k": state.settings.candidate_k}))
            if result.status != Status.OK:
                raise AgentError(result.error or "search failed")
            candidates.extend(result.data)
        out = RetrievalResult(candidates, list(state.current_queries), RetrievalMode.HYBRID)
        return out, f"Found {len(candidates)} candidates"


class DemoReranker(BaseAgent):
    name = AgentName.RERANKER

    def _run(self, state):
        best = sorted(state.candidates, key=lambda c: c.score, reverse=True)[:state.settings.top_k]
        return RerankResult(best), f"Kept top {len(best)}"


class DemoGrader(BaseAgent):
    name = AgentName.GRADER

    def _run(self, state):
        good = [c.chunk.chunk_id for c in state.evidence if c.score >= 0.3]
        grade = Grade(bool(good), good, [] if good else ["No matching rule found"])
        return grade, "Evidence sufficient" if good else "Evidence insufficient"


class DemoGenerator(BaseAgent):
    name = AgentName.GENERATOR

    def _run(self, state):
        if state.route and state.route.route == Route.GENERAL:
            return Answer("Hi! Ask me about the rules of any game in the rulebooks.", [], False), \
                "General reply"
        accepted = set(state.grade.accepted_chunk_ids if state.grade else [])
        chunks = [c.chunk for c in state.evidence if c.chunk.chunk_id in accepted][:2]
        text = " ".join(f"{c.text} [{c.chunk_id}]" for c in chunks)
        return Answer(f"(Demo answer) {text}", [sample_citation(c) for c in chunks], True), \
            f"Answer from {len(chunks)} chunk(s)"


class DemoVerifier(BaseAgent):
    name = AgentName.VERIFIER

    def _run(self, state):
        return Verification(Verdict.PASS, "Demo verifier always passes"), "Verified"


DEMO_AGENTS = {
    AgentName.ROUTER: DemoRouter, AgentName.PLANNER: DemoPlanner,
    AgentName.REWRITER: DemoRewriter, AgentName.RETRIEVER: DemoRetriever,
    AgentName.RERANKER: DemoReranker, AgentName.GRADER: DemoGrader,
    AgentName.GENERATOR: DemoGenerator, AgentName.VERIFIER: DemoVerifier,
}
