from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from rank_bm25 import BM25Okapi

from legallens.chunker import DocumentChunk
from legallens.vector_store import PolicyVectorStore


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass(frozen=True)
class RankedHit:
    chunk_id: str
    document_name: str
    page_number: int
    text: str
    score: float


RerankFn = Callable[[str, list[RankedHit]], list[RankedHit]]


def default_overlap_reranker(query: str, hits: list[RankedHit]) -> list[RankedHit]:
    """Deterministic offline reranker combining RRF score with exact query-term coverage."""
    q_tokens = set(_tokenize(query))
    if not q_tokens:
        return hits

    rescored: list[RankedHit] = []
    for hit in hits:
        doc_tokens = set(_tokenize(hit.text))
        coverage = len(q_tokens & doc_tokens) / len(q_tokens)
        new_score = round((0.6 * hit.score) + (0.4 * coverage), 6)
        rescored.append(
            RankedHit(
                chunk_id=hit.chunk_id,
                document_name=hit.document_name,
                page_number=hit.page_number,
                text=hit.text,
                score=new_score,
            )
        )
    return sorted(rescored, key=lambda h: h.score, reverse=True)


class HybridPolicyRetriever:
    def __init__(
        self,
        chunks: list[DocumentChunk],
        vector_store: PolicyVectorStore,
        rrf_k: int = 60,
        reranker_fn: RerankFn = default_overlap_reranker,
    ) -> None:
        self._chunks_by_id: dict[str, DocumentChunk] = {c.chunk_id: c for c in chunks}
        self._chunk_list: list[DocumentChunk] = list(chunks)
        self._vector_store = vector_store
        self._rrf_k = rrf_k
        self._reranker_fn = reranker_fn

        tokenized_corpus = [_tokenize(c.text) for c in self._chunk_list]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def search_dense(self, query: str, top_k: int = 5) -> list[RankedHit]:
        hits = self._vector_store.query(query, top_k=top_k)
        return [
            RankedHit(
                chunk_id=h.chunk_id,
                document_name=h.document_name,
                page_number=h.page_number,
                text=h.text,
                score=round(1.0 / (1.0 + h.distance), 6),
            )
            for h in hits
        ]

    def search_bm25(self, query: str, top_k: int = 5) -> list[RankedHit]:
        if not self._bm25 or not self._chunk_list:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        scored_pairs = sorted(
            zip(self._chunk_list, scores),
            key=lambda pair: pair[1],
            reverse=True,
        )[:top_k]
        return [
            RankedHit(
                chunk_id=chunk.chunk_id,
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                text=chunk.text,
                score=round(float(score), 6),
            )
            for chunk, score in scored_pairs
            if score > 0
        ]

    def search_hybrid(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 10,
        use_reranker: bool = True,
    ) -> list[RankedHit]:
        dense_hits = self.search_dense(query, top_k=candidate_k)
        bm25_hits = self.search_bm25(query, top_k=candidate_k)

        rrf_scores: dict[str, float] = {}
        for rank, hit in enumerate(dense_hits, start=1):
            rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + (1.0 / (self._rrf_k + rank))
        for rank, hit in enumerate(bm25_hits, start=1):
            rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + (1.0 / (self._rrf_k + rank))

        fused: list[RankedHit] = []
        for cid, score in sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True):
            chunk = self._chunks_by_id[cid]
            fused.append(
                RankedHit(
                    chunk_id=chunk.chunk_id,
                    document_name=chunk.document_name,
                    page_number=chunk.page_number,
                    text=chunk.text,
                    score=round(score, 6),
                )
            )

        if use_reranker:
            fused = self._reranker_fn(query, fused)

        return fused[:top_k]