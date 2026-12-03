from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str


def chunk_page_text(
    document_name: str,
    page_number: int,
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[DocumentChunk]:
    """Split a single page's text into overlapping chunks with page metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be 0 or greater and less than chunk_size.")

    normalized = " ".join(text.split())
    if not normalized:
        return []

    chunks: list[DocumentChunk] = []
    step = chunk_size - overlap
    start = 0
    idx = 0

    while start < len(normalized):
        end = start + chunk_size
        piece = normalized[start:end].strip()
        if piece:
            chunk_id = f"{document_name}::p{page_number}::c{idx}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_name=document_name,
                    page_number=page_number,
                    chunk_index=idx,
                    text=piece,
                )
            )
            idx += 1
        if end >= len(normalized):
            break
        start += step

    return chunks


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract (1-based page_number, text) pairs from a readable PDF."""
    from pypdf import PdfReader

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    if reader.is_encrypted:
        raise ValueError(f"PDF is encrypted: {pdf_path.name}")

    pages: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        pages.append((page_num, extracted))
    return pages