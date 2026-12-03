from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from legallens.chunker import DocumentChunk, chunk_page_text, extract_pdf_pages
from legallens.hybrid_retriever import HybridPolicyRetriever
from legallens.rag_pipeline import answer_with_grounding
from legallens.vector_store import EmbeddingFn, PolicyVectorStore

logger = logging.getLogger("legallens.api")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


class CitationOut(BaseModel):
    document_name: str
    page_number: int
    chunk_id: str
    excerpt: str


class QueryResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    has_sufficient_evidence: bool
    citations: list[CitationOut]
    injection_warnings: list[str]
    latency_ms: float


class UploadResponse(BaseModel):
    request_id: str
    filename: str
    chunks_indexed: int


def create_app(
    collection_name: str = "legallens_api",
    embedding_fn: EmbeddingFn | None = None,
) -> FastAPI:
    app = FastAPI(title="LegalLens API", version="0.1.0")
    store = PolicyVectorStore(collection_name=collection_name, embedding_fn=embedding_fn)
    indexed_chunks: list[DocumentChunk] = []

    @app.middleware("http")
    async def add_request_id_and_timing(request: Request, call_next: Callable):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Latency-Ms"] = str(elapsed_ms)
        logger.info("%s %s -> %s (%.2f ms) [%s]", request.method, request.url.path, response.status_code, elapsed_ms, request_id)
        return response

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "indexed_chunks": len(indexed_chunks)}

    @app.post("/upload", response_model=UploadResponse)
    async def upload_document(request: Request, file: UploadFile = File(...)) -> UploadResponse:
        filename = file.filename or ""
        ext = Path(filename).suffix.lower()
        if ext not in {".txt", ".pdf"}:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}. Only .txt and .pdf are supported.")

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        new_chunks: list[DocumentChunk] = []
        if ext == ".txt":
            text = raw_bytes.decode("utf-8", errors="replace")
            new_chunks = chunk_page_text(filename, page_number=1, text=text)
        elif ext == ".pdf":
            with NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
                tmp.write(raw_bytes)
                tmp.flush()
                pages = extract_pdf_pages(Path(tmp.name))
            for page_num, page_text in pages:
                new_chunks.extend(chunk_page_text(filename, page_number=page_num, text=page_text))

        if not new_chunks:
            raise HTTPException(status_code=400, detail="No readable text could be extracted from file.")

        store.add_chunks(new_chunks)
        indexed_chunks.extend(new_chunks)
        return UploadResponse(
            request_id=request.state.request_id,
            filename=filename,
            chunks_indexed=len(new_chunks),
        )

    @app.post("/query", response_model=QueryResponse)
    def query_documents(request: Request, payload: QueryRequest) -> QueryResponse:
        if not indexed_chunks:
            raise HTTPException(status_code=400, detail="No documents uploaded yet. Upload a .txt or .pdf first.")

        start = time.perf_counter()
        retriever = HybridPolicyRetriever(chunks=indexed_chunks, vector_store=store)
        result = answer_with_grounding(payload.question, retriever=retriever, top_k=payload.top_k)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        return QueryResponse(
            request_id=request.state.request_id,
            question=result.question,
            answer=result.answer,
            has_sufficient_evidence=result.has_sufficient_evidence,
            citations=[
                CitationOut(
                    document_name=c.document_name,
                    page_number=c.page_number,
                    chunk_id=c.chunk_id,
                    excerpt=c.excerpt,
                )
                for c in result.citations
            ],
            injection_warnings=result.injection_warnings,
            latency_ms=latency_ms,
        )

    return app


app = create_app()