"""Hybrid dense/BM25 retrieval with reciprocal-rank fusion."""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256

from rank_bm25 import BM25Okapi

from ai_engine.rag.embeddings import EmbeddingService
from ai_engine.rag.vector_store import ChunkVectorStore, DocumentChunk
from backend.config import Settings, get_settings

_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "of",
        "on",
        "or",
        "our",
        "the",
        "to",
        "we",
        "what",
        "when",
        "where",
        "which",
        "with",
        "you",
        "your",
    }
)


@dataclass(frozen=True)
class RankedChunk:
    """A source chunk ranked by hybrid retrieval."""

    chunk: DocumentChunk
    score: float
    dense_score: float | None
    keyword_score: float


class Reranker:
    """Optional interface for injecting a cross-encoder or other reranker."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RankedChunk],
        limit: int,
    ) -> list[RankedChunk]: ...


class QueryProcessor:
    """Normalize user questions before embedding and keyword search."""

    @staticmethod
    def process(question: str) -> str:
        """Normalize Unicode and whitespace without changing query meaning."""

        if not isinstance(question, str):
            raise TypeError("Question must be a string.")
        normalized = unicodedata.normalize("NFC", question)
        normalized = re.sub(r"[\x00-\x1f\x7f]+", " ", normalized)
        normalized = " ".join(normalized.split())
        if not normalized:
            raise ValueError("Question cannot be empty.")
        if len(normalized) > 2000:
            raise ValueError("Question cannot exceed 2000 characters.")
        return normalized


class HybridRetriever:
    """Combine semantic and BM25 rankings using reciprocal-rank fusion."""

    def __init__(
        self,
        embeddings: EmbeddingService,
        vector_store: ChunkVectorStore,
        *,
        settings: Settings | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.settings = settings or get_settings()
        self.reranker = reranker

    def retrieve(self, question: str, top_k: int | None = None) -> list[RankedChunk]:
        """Return deduplicated, relevance-filtered hybrid results."""

        query = QueryProcessor.process(question)
        limit = top_k if top_k is not None else self.settings.top_k
        if not 1 <= limit <= 50:
            raise ValueError("Retrieval top_k must be between 1 and 50.")

        corpus = self.vector_store.list_chunks()
        if not corpus:
            return []

        candidate_limit = min(max(limit * 3, limit), 150)
        vector = self.embeddings.embed_query(query)
        dense_matches = self.vector_store.search(vector, candidate_limit)
        query_terms = _tokenize(query)
        keyword_ranks, keyword_scores = _keyword_search(
            corpus,
            query_terms,
            candidate_limit,
        )

        chunks_by_id = {chunk.point_id: chunk for chunk in corpus}
        dense_ranks: dict[str, int] = {}
        dense_scores: dict[str, float] = {}
        for rank, match in enumerate(dense_matches, start=1):
            chunk_id = match.chunk.point_id
            chunks_by_id[chunk_id] = match.chunk
            dense_ranks[chunk_id] = rank
            dense_scores[chunk_id] = match.score

        fused_scores: dict[str, float] = {}
        rank_constant = self.settings.rrf_constant
        for chunk_id, rank in dense_ranks.items():
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (
                1.0 / (rank_constant + rank)
            )
        for chunk_id, rank in keyword_ranks.items():
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (
                1.0 / (rank_constant + rank)
            )

        candidates = [
            RankedChunk(
                chunk=chunks_by_id[chunk_id],
                score=score,
                dense_score=dense_scores.get(chunk_id),
                keyword_score=keyword_scores.get(chunk_id, 0.0),
            )
            for chunk_id, score in fused_scores.items()
            if dense_scores.get(chunk_id, -1.0) >= self.settings.min_dense_score
            or keyword_scores.get(chunk_id, 0.0) > 0.0
        ]
        candidates.sort(key=lambda result: result.score, reverse=True)

        unique: list[RankedChunk] = []
        seen_text: set[str] = set()
        for candidate in candidates:
            normalized = " ".join(candidate.chunk.text.casefold().split())
            text_hash = sha256(normalized.encode("utf-8")).hexdigest()
            if text_hash in seen_text:
                continue
            seen_text.add(text_hash)
            unique.append(candidate)

        if self.reranker is not None:
            unique = self.reranker.rerank(
                query,
                unique,
                min(limit, self.settings.rerank_top_k),
            )
        return unique[:limit]


def _keyword_search(
    corpus: Sequence[DocumentChunk],
    query_terms: list[str],
    limit: int,
) -> tuple[dict[str, int], dict[str, float]]:
    """Return BM25 ranks and positive lexical scores keyed by point UUID."""

    if not query_terms:
        return {}, {}
    tokenized_corpus = [_tokenize(chunk.text) for chunk in corpus]
    if not any(tokenized_corpus):
        return {}, {}
    model = BM25Okapi(tokenized_corpus)
    scores = model.get_scores(query_terms)
    ranked_indices = sorted(
        range(len(corpus)),
        key=lambda index: scores[index],
        reverse=True,
    )
    ranks: dict[str, int] = {}
    positive_scores: dict[str, float] = {}
    rank = 0
    for index in ranked_indices:
        score = float(scores[index])
        if score <= 0:
            continue
        rank += 1
        chunk_id = corpus[index].point_id
        ranks[chunk_id] = rank
        positive_scores[chunk_id] = score
        if rank >= limit:
            break
    return ranks, positive_scores


def _tokenize(text: str) -> list[str]:
    """Tokenize English words and omit common terms that add no relevance."""

    return [
        term
        for term in re.findall(r"[a-z0-9]+", text.casefold())
        if len(term) > 1 and term not in _STOP_WORDS
    ]
