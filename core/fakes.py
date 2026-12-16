"""
core/fakes.py  -  Shared sample data so everyone can build and test
WITHOUT waiting for other members.

    from core.fakes import sample_state, sample_chunks, fake_search_tools

    state = sample_state("Can you stack +2 cards in UNO?")
    state.evidence = sample_scored_chunks()      # pretend Retriever + Reranker ran

When the real parts are ready, just stop using these. Owners can add more
samples here (keep them in the contract format).
"""

from __future__ import annotations

from core.contracts import (Chunk, Citation, Message, RetrievalSettings, ScoredChunk,
                            SharedState, ToolParam, ToolSpec)
from core.state import new_state
from core.tools import ToolRegistry

_SAMPLES = [
    ("doc_uno", "uno.pdf", 1, "Draw Two card: When you play this card, the next player must draw "
     "2 cards and miss their turn. This card may only be played on a matching color or on "
     "another Draw Two card."),
    ("doc_uno", "uno.pdf", 2, "Wild Draw Four card: This card lets you call the next color played "
     "and requires the next player to pick 4 cards from the DRAW pile and forfeit their turn. "
     "You may only play this card when you do not have a card in your hand that matches the "
     "color of the card previously played."),
    ("doc_uno", "uno.pdf", 2, "When you have one card left, you must yell UNO. Failure to do this "
     "results in you having to pick two cards from the DRAW pile."),
    ("doc_monopoly", "monopoly.pdf", 3, "If you land on an unowned property, you may buy it from "
     "the Bank. If you do not wish to buy it, the Bank auctions it to the highest bidder."),
    ("doc_monopoly", "monopoly.pdf", 4, "You go to Jail if you land on the Go to Jail space, draw "
     "a Go to Jail card, or roll doubles three times in a row on your turn."),
    ("doc_catan", "catan.pdf", 5, "If a 7 is rolled, every player with more than 7 resource cards "
     "must discard half of them. Then the player who rolled moves the robber."),
    ("doc_chess", "chess.pdf", 2, "Castling is a move of the king and either rook of the same "
     "colour along the player's first rank, counting as a single move of the king."),
    ("doc_scrabble", "scrabble.pdf", 1, "If you use all seven of your tiles in a single turn, you "
     "score a premium of 50 points after totaling your score for the turn."),
]


def sample_chunks() -> list[Chunk]:
    return [Chunk(chunk_id=f"{doc}_c{i:04d}", doc_id=doc, doc_name=name, text=text, page=page,
                  chunk_index=i)
            for i, (doc, name, page, text) in enumerate(_SAMPLES)]


def sample_scored_chunks(query: str = "") -> list[ScoredChunk]:
    """All sample chunks, scored by simple word overlap with the query."""
    words = set(query.lower().split())
    scored = []
    for chunk in sample_chunks():
        overlap = len(words & set(chunk.text.lower().split())) if words else 1
        scored.append(ScoredChunk(chunk=chunk, score=overlap / max(len(words), 1), query=query))
    scored.sort(key=lambda s: s.score, reverse=True)
    for rank, s in enumerate(scored, start=1):
        s.rank = rank
    return scored


def sample_citation(chunk: Chunk) -> Citation:
    return Citation(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, doc_name=chunk.doc_name,
                    page=chunk.page, excerpt=chunk.text[:200])


def sample_state(question: str = "Can you stack Draw Two cards in UNO?",
                 history: list[Message] | None = None) -> SharedState:
    return new_state("s_test", question, history or [], RetrievalSettings())


def fake_search_tools() -> ToolRegistry:
    """A registry with a fake 'hybrid_search' tool over the sample chunks.
    M4 replaces this with the real search."""
    registry = ToolRegistry()
    registry.register(
        ToolSpec(name="hybrid_search", description="Fake search over sample chunks",
                 params=[ToolParam("query", "str"), ToolParam("top_k", "int", required=False)]),
        lambda query, top_k=5: sample_scored_chunks(query)[:top_k],
    )
    return registry
