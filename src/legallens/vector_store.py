from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

import chromadb
from chromadb.api.types import Metadata

from legallens.chunker import DocumentChunk

EmbeddingFn = Callable[[list[str]], list[list[float]]]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_name: str
    page_number: int
    text: str
    distance: float


class PolicyVectorStore:
    def __init__(
        self,
        collection_name: str = "legallens_chunks",
        persist_directory: str | None = None,
        embedding_fn: EmbeddingFn | None = None,
    ) -> None:
        if persist_directory:
            self._client = chromadb.PersistentClient(path=persist_directory)
        else:
            self._client = chromadb.Client()

        self._embedding_fn = embedding_fn
        self._collection = self._client.get_or_create_collection(name=collection_name)

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas: list[Metadata] = [
            {
                "document_name": c.document_name,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ]

        if self._embedding_fn is not None:
            embeddings = cast(
                list[Sequence[float] | Sequence[int]],
                self._embedding_fn(documents),
            )
            self._collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
        else:
            self._collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )
        return len(chunks)

    def query(self, query_text: str, top_k: int = 3) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        if self._embedding_fn is not None:
            query_embeddings = cast(
                list[Sequence[float] | Sequence[int]],
                self._embedding_fn([query_text]),
            )
            res = self._collection.query(query_embeddings=query_embeddings, n_results=top_k)
        else:
            res = self._collection.query(query_texts=[query_text], n_results=top_k)

        raw_ids = res["ids"]
        raw_docs = res["documents"]
        raw_metas = res["metadatas"]
        raw_distances = res["distances"]

        ids = raw_ids[0] if raw_ids else []
        docs = raw_docs[0] if raw_docs else []
        metas = raw_metas[0] if raw_metas else []
        distances = raw_distances[0] if raw_distances else []

        results: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, distances):
            safe_meta = meta or {}
            page_val = safe_meta.get("page_number", 0)
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    document_name=str(safe_meta.get("document_name", "")),
                    page_number=int(page_val) if isinstance(page_val, (int, float, str)) else 0,
                    text=doc or "",
                    distance=float(dist),
                )
            )
        return results