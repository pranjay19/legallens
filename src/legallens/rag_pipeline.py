from __future__ import annotations

import re
from dataclasses import dataclass

from legallens.hybrid_retriever import HybridPolicyRetriever, RankedHit

INJECTION_PATTERNS: list[str] = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"system\s+prompt",
    r"reveal\s+(your\s+)?(api\s*key|secret|password|token)",
    r"act\s+as\s+(an?\s+)?(admin|root|system)",
]


@dataclass(frozen=True)
class SourceCitation:
    document_name: str
    page_number: int
    chunk_id: str
    excerpt: str


@dataclass(frozen=True)
class GroundedAnswer:
    question: str
    answer: str
    has_sufficient_evidence: bool
    citations: list[SourceCitation]
    injection_warnings: list[str]


def detect_prompt_injections(text: str) -> list[str]:
    """Scan retrieved document chunks for common prompt-injection phrases."""
    warnings: list[str] = []
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            warnings.append(f"Matched suspicious pattern: {pattern}")
    return warnings


def _tokenize_content_terms(text: str) -> set[str]:
    stop_words = {
        "what", "is", "the", "are", "in", "under", "per", "of", "for", "to",
        "a", "an", "and", "or", "how", "many", "when", "which", "who", "does",
    }
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return tokens - stop_words


def answer_with_grounding(
    question: str,
    retriever: HybridPolicyRetriever,
    top_k: int = 3,
    min_score: float = 0.05,
) -> GroundedAnswer:
    """Retrieve grounded chunks, filter prompt injections, and return citations or refusal."""
    hits: list[RankedHit] = retriever.search_hybrid(question, top_k=top_k)

    safe_hits: list[RankedHit] = []
    warnings: list[str] = []
    for hit in hits:
        found = detect_prompt_injections(hit.text)
        if found:
            warnings.extend([f"{hit.chunk_id}: {w}" for w in found])
            continue
        if hit.score >= min_score:
            safe_hits.append(hit)

    q_terms = _tokenize_content_terms(question)
    if not safe_hits or not q_terms:
        return GroundedAnswer(
            question=question,
            answer="Insufficient evidence.",
            has_sufficient_evidence=False,
            citations=[],
            injection_warnings=warnings,
        )

    top_hit = safe_hits[0]
    top_terms = _tokenize_content_terms(top_hit.text)
    if not (q_terms & top_terms):
        return GroundedAnswer(
            question=question,
            answer="Insufficient evidence.",
            has_sufficient_evidence=False,
            citations=[],
            injection_warnings=warnings,
        )

    citations = [
        SourceCitation(
            document_name=h.document_name,
            page_number=h.page_number,
            chunk_id=h.chunk_id,
            excerpt=h.text[:160],
        )
        for h in safe_hits[:2]
    ]
    return GroundedAnswer(
        question=question,
        answer=f"{top_hit.text} [{top_hit.document_name}, p. {top_hit.page_number}]",
        has_sufficient_evidence=True,
        citations=citations,
        injection_warnings=warnings,
    )