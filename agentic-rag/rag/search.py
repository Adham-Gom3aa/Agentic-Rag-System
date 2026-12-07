"""
rag/search.py  -  Owner: M4

Hand-written search over the VectorStore (no search libraries):
  - cosine similarity (zero-vector safe)
  - BM25 keyword scoring
  - fusion: reciprocal rank fusion (RRF) or min-max normalized weighted sum
  - build_tools(): ToolRegistry with `hybrid_search` (plus semantic_search, keyword_search)
"""

import math
import re
from typing import Callable, List, Optional

import numpy as np

from core.contracts import (
    FusionMethod,
    RetrievalMode,
    RetrievalSettings,
    ScoredChunk,
    ToolParam,
    ToolSpec,
)
from core.tools import ToolRegistry
from rag.vector_store import VectorStore

BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60

GENERIC_NAME_WORDS = {"rules", "rule", "game", "games", "instructions", "instruction",
                      "pdf", "classic", "card", "house", "official"}

STOP_WORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "is", "are", "was", "were",
    "be", "it", "its", "this", "that", "with", "for", "as", "by", "from", "do", "does", "can",
    "i", "you", "your", "my", "if", "what", "when", "how", "who", "which",
}


# ---------------------------------------------------------------------------
# Text and similarity
# ---------------------------------------------------------------------------
def simple_stem(word):
    """Strip a plural ending so 'trains' and 'train' match (cars -> car, queries -> query)."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text):
    """Lowercase words and numbers, without stop words, plurals removed."""
    tokens = []
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if token not in STOP_WORDS:
            tokens.append(simple_stem(token))
    return tokens
  
def distinctive_name_words(document_name):
    """The words of a file name that identify the game (Sorry!-Game.pdf -> ['sorry'])."""
    file_stem = document_name.rsplit(".", 1)[0]
    name_words = []
    for word in re.findall(r"[a-z0-9]+", file_stem.lower()):
        if word in STOP_WORDS:
            continue
        if word in GENERIC_NAME_WORDS:
            continue
        name_words.append(simple_stem(word))
    return name_words


def query_names_document(query_words, name_words):
    """True when the question mentions the game: all of a short name, or 2+ words of a long one."""
    if len(name_words) == 0:
        return False
    matched_count = 0
    for word in name_words:
        if word in query_words:
            matched_count += 1
    if len(name_words) <= 2:
        return matched_count == len(name_words)
    return matched_count >= 2


def cosine_similarity(vector_a, vector_b):
    """dot(a, b) / (|a| * |b|). Returns 0.0 if either vector is all zeros."""
    norm_a = float(np.sqrt(np.sum(vector_a * vector_a)))
    norm_b = float(np.sqrt(np.sum(vector_b * vector_b)))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vector_a, vector_b)) / (norm_a * norm_b)


def semantic_scores(query_vector, chunk_vectors):
    """Cosine similarity between the query and every chunk vector."""
    scores = []
    for chunk_vector in chunk_vectors:
        scores.append(cosine_similarity(query_vector, chunk_vector))
    return scores


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------
class Bm25Index:
    def __init__(self, texts):
        self.term_counts_per_chunk = []
        self.chunk_lengths = []
        self.document_frequency = {}

        for text in texts:
            term_counts = {}
            tokens = tokenize(text)
            for token in tokens:
                term_counts[token] = term_counts.get(token, 0) + 1
            self.term_counts_per_chunk.append(term_counts)
            self.chunk_lengths.append(len(tokens))
            for token in term_counts:
                self.document_frequency[token] = self.document_frequency.get(token, 0) + 1

        self.num_chunks = len(texts)
        if self.num_chunks > 0:
            self.average_length = sum(self.chunk_lengths) / self.num_chunks
        else:
            self.average_length = 0.0

    def inverse_document_frequency(self, term):
        containing = self.document_frequency.get(term, 0)
        return math.log(1.0 + (self.num_chunks - containing + 0.5) / (containing + 0.5))

    def score_all(self, query):
        """BM25 score of the query against every chunk (list in chunk order)."""
        query_terms = tokenize(query)
        scores = [0.0] * self.num_chunks
        if not query_terms or self.average_length == 0.0:
            return scores

        for position in range(self.num_chunks):
            term_counts = self.term_counts_per_chunk[position]
            length_ratio = self.chunk_lengths[position] / self.average_length
            total = 0.0
            for term in query_terms:
                count = term_counts.get(term, 0)
                if count == 0:
                    continue
                numerator = count * (BM25_K1 + 1.0)
                denominator = count + BM25_K1 * (1.0 - BM25_B + BM25_B * length_ratio)
                total += self.inverse_document_frequency(term) * numerator / denominator
            scores[position] = total
        return scores


# ---------------------------------------------------------------------------
# Ranking and fusion
# ---------------------------------------------------------------------------
def rank_positions(scores):
    """Chunk positions sorted from best to worst score (stable)."""
    positions = list(range(len(scores)))
    positions.sort(key=lambda position: -scores[position])
    return positions


def min_max_normalize(scores):
    if not scores:
        return []
    lowest = min(scores)
    highest = max(scores)
    spread = highest - lowest
    if spread == 0.0:
        return [0.0] * len(scores)
    return [(score - lowest) / spread for score in scores]


def fuse_rrf(semantic_list, keyword_list):
    """Reciprocal rank fusion. Only chunks with a real match in a list get its rank."""
    fused = [0.0] * len(semantic_list)
    for score_list in (semantic_list, keyword_list):
        ranked = rank_positions(score_list)
        for rank_index, position in enumerate(ranked):
            if score_list[position] <= 0.0:
                break
            fused[position] += 1.0 / (RRF_K + rank_index + 1)
    maximum_possible = 2.0 / (RRF_K + 1)
    return [value / maximum_possible for value in fused]


def fuse_normalized_sum(semantic_list, keyword_list, semantic_weight):
    semantic_normalized = min_max_normalize(semantic_list)
    keyword_normalized = min_max_normalize(keyword_list)
    fused = []
    for position in range(len(semantic_list)):
        value = semantic_weight * semantic_normalized[position]
        value += (1.0 - semantic_weight) * keyword_normalized[position]
        fused.append(value)
    return fused


# ---------------------------------------------------------------------------
# Searcher
# ---------------------------------------------------------------------------
class Searcher:
    def __init__(self, store: VectorStore):
        self.store = store
        self._bm25_index = None
        self._bm25_signature = None

    def _boost_named_documents(self, query, scores):
        """Lift every chunk of a rulebook whose game name appears in the question."""
        boosted_scores = list(scores)
        best_score = max(boosted_scores)
        if best_score <= 0:
            return boosted_scores
        query_words = set(tokenize(query))
        for position, chunk in enumerate(self.store.chunks):
            name_words = distinctive_name_words(chunk.doc_name)
            if query_names_document(query_words, name_words):
                boosted_scores[position] = boosted_scores[position] + best_score
        return boosted_scores

    def _bm25(self):
        signature = tuple(chunk.chunk_id for chunk in self.store.chunks)
        if self._bm25_index is None or signature != self._bm25_signature:
            texts = []
            for chunk in self.store.chunks:
                texts.append(chunk.text)
            self._bm25_index = Bm25Index(texts)
            self._bm25_signature = signature
        return self._bm25_index

    def search(
        self,
        query,
        top_k=5,
        mode=RetrievalMode.HYBRID,
        fusion=FusionMethod.RRF,
        semantic_weight=0.5,
        subquestion_id=None,
    ) -> List[ScoredChunk]:
        """Return up to top_k ScoredChunk, best first. Empty query or empty index -> []."""
        if not query or not query.strip():
            return []
        if self.store.is_empty() or top_k < 1:
            return []

        chunk_count = len(self.store.chunks)
        zero_scores = [0.0] * chunk_count

        semantic_list = zero_scores
        keyword_list = zero_scores
        if mode in (RetrievalMode.SEMANTIC, RetrievalMode.HYBRID):
            query_vector = self.store.embed_query(query)
            semantic_list = semantic_scores(query_vector, self.store.vectors)
        if mode in (RetrievalMode.KEYWORD, RetrievalMode.HYBRID):
            keyword_list = self._bm25().score_all(query)

        if mode == RetrievalMode.SEMANTIC:
            final_scores = semantic_list
        elif mode == RetrievalMode.KEYWORD:
            final_scores = keyword_list
        elif fusion == FusionMethod.NORMALIZED_SUM:
            final_scores = fuse_normalized_sum(semantic_list, keyword_list, semantic_weight)
        else:
            final_scores = fuse_rrf(semantic_list, keyword_list)

        final_scores = self._boost_named_documents(query, final_scores)

        results = []
        for rank_index, position in enumerate(rank_positions(final_scores)[:top_k]):
            results.append(ScoredChunk(
                chunk=self.store.chunks[position],
                score=float(final_scores[position]),
                semantic_score=float(semantic_list[position]),
                keyword_score=float(keyword_list[position]),
                rank=rank_index + 1,
                query=query,
                subquestion_id=subquestion_id,
            ))
        return results


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------
def build_tools(
    store: Optional[VectorStore] = None,
    get_settings: Optional[Callable[[], RetrievalSettings]] = None,
) -> ToolRegistry:
    """Registry with hybrid_search(query, top_k=None) -> list[ScoredChunk].

    store:        the backend's VectorStore (so uploads / removals are seen at once).
                  If None, the saved index in data/index is loaded.
    get_settings: returns the current RetrievalSettings (mode, fusion, weight, top_k).
    """
    if store is None:
        store = VectorStore()
        store.load()
    searcher = Searcher(store)

    def current_settings():
        if get_settings is not None:
            return get_settings()
        return RetrievalSettings()

    def hybrid_search(query, top_k=None):
        settings = current_settings()
        return searcher.search(
            query,
            top_k=top_k or settings.top_k,
            mode=settings.mode,
            fusion=settings.fusion,
            semantic_weight=settings.semantic_weight,
        )

    def semantic_search(query, top_k=None):
        settings = current_settings()
        return searcher.search(query, top_k=top_k or settings.top_k, mode=RetrievalMode.SEMANTIC)

    def keyword_search(query, top_k=None):
        settings = current_settings()
        return searcher.search(query, top_k=top_k or settings.top_k, mode=RetrievalMode.KEYWORD)

    parameters = [ToolParam("query", "str"), ToolParam("top_k", "int", required=False)]
    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="hybrid_search",
        description="Semantic + keyword search over the rulebooks (mode and fusion come from Settings)",
        params=parameters), hybrid_search)
    registry.register(ToolSpec(
        name="semantic_search",
        description="Embedding cosine-similarity search over the rulebooks",
        params=parameters), semantic_search)
    registry.register(ToolSpec(
        name="keyword_search",
        description="BM25 keyword search over the rulebooks",
        params=parameters), keyword_search)
    return registry