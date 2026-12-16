"""
agents/retriever.py  -  Owner: M4
Retriever agent.

Runs every query in state.current_queries (or the question itself) through the
`hybrid_search` tool, merges the results (best score per chunk, also keeping the
candidates of earlier rounds) and returns up to settings.candidate_k candidates.

Reads : current_queries, effective_question, candidates, plan, settings
Returns: RetrievalResult(candidates, queries_used, mode, summary)
"""

from __future__ import annotations

from agents.base_agent import AgentError, BaseAgent
from core.contracts import AgentName, RetrievalResult, SharedState, Status, ToolCall


class Retriever(BaseAgent):
    name = AgentName.RETRIEVER

    def _run(self, state: SharedState) -> tuple[RetrievalResult, str]:
        if self.tools is None or not self.tools.has("hybrid_search"):
            raise AgentError("hybrid_search tool is not available")

        settings = state.settings
        queries = self._queries_to_run(state)
        subquestion_id = self._single_subquestion_id(state)

        best_by_chunk_id = {}
        for previous in state.candidates:
            best_by_chunk_id[previous.chunk.chunk_id] = previous

        found_this_round = 0
        for query in queries:
            call = ToolCall("hybrid_search", {"query": query, "top_k": settings.candidate_k})
            tool_result = self.tools.call(call)
            if tool_result.status != Status.OK:
                raise AgentError(f"search failed: {tool_result.error}")
            for scored in tool_result.data or []:
                if subquestion_id and scored.subquestion_id is None:
                    scored.subquestion_id = subquestion_id
                found_this_round += 1
                chunk_id = scored.chunk.chunk_id
                existing = best_by_chunk_id.get(chunk_id)
                if existing is None or scored.score > existing.score:
                    best_by_chunk_id[chunk_id] = scored

        candidates = list(best_by_chunk_id.values())
        candidates.sort(key=lambda scored: -scored.score)
        candidates = candidates[: settings.candidate_k]
        for rank_index, scored in enumerate(candidates):
            scored.rank = rank_index + 1

        summary = self._summary(queries, candidates, found_this_round)
        result = RetrievalResult(
            candidates=candidates,
            queries_used=queries,
            mode=settings.mode,
            summary=summary,
        )
        return result, summary

    @staticmethod
    def _queries_to_run(state: SharedState):
        queries = []
        for query in state.current_queries:
            if query.strip() and query not in queries:
                queries.append(query)
        if not queries:
            queries.append(state.effective_question)
        return queries

    @staticmethod
    def _single_subquestion_id(state: SharedState):
        if state.plan and len(state.plan.subquestions) == 1:
            return state.plan.subquestions[0].id
        return None

    @staticmethod
    def _summary(queries, candidates, found_this_round):
        if not candidates:
            return f"No matching passages for {len(queries)} quer{'y' if len(queries) == 1 else 'ies'}"
        document_names = []
        for scored in candidates:
            if scored.chunk.doc_name not in document_names:
                document_names.append(scored.chunk.doc_name)
        return (f"{len(candidates)} candidates from {len(document_names)} rulebook(s) "
                f"using {len(queries)} quer{'y' if len(queries) == 1 else 'ies'}")
