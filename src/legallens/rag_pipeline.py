from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from legallens.hybrid_retriever import HybridPolicyRetriever, RankedHit

if TYPE_CHECKING:
    from legallens.llm_client import ResilientLLMClient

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


STOP_WORDS: set[str] = {
    "a", "about", "after", "all", "allow", "allowed", "an", "and", "any", "are",
    "as", "at", "be", "been", "being", "before", "between", "by", "can", "clause",
    "company", "could", "cover", "covered", "covers", "did", "do", "document",
    "documents", "does", "during", "employee", "employees", "explain", "for",
    "from", "get", "give", "had", "has", "have", "how", "if", "in", "include",
    "included", "includes", "into", "is", "it", "its", "long", "many", "may", "me",
    "might", "much", "must", "my", "no", "not", "of", "on", "or", "our",
    "over", "per", "please", "policies", "policy", "provide", "provided",
    "provides", "regarding", "require", "required", "requirement", "requirements",
    "rule", "rules", "section", "should", "some", "staff", "tell", "that",
    "the", "their", "there", "these", "this", "those", "to", "under", "was",
    "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "worker", "workers", "workplace", "would", "your",
}


def _normalize_token(token: str) -> str:
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokenize_content_terms(text: str) -> set[str]:
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {
        _normalize_token(tok)
        for tok in raw_tokens
        if tok not in STOP_WORDS and _normalize_token(tok) not in STOP_WORDS
    }


def _is_insufficient_evidence_response(text: str) -> bool:
    normalized = text.strip().rstrip(".").lower()
    return normalized == "insufficient evidence" or normalized.startswith("insufficient evidence")


def _refusal(question: str, warnings: list[str]) -> GroundedAnswer:
    return GroundedAnswer(
        question=question,
        answer="Insufficient evidence.",
        has_sufficient_evidence=False,
        citations=[],
        injection_warnings=warnings,
    )


def answer_with_grounding(
    question: str,
    retriever: HybridPolicyRetriever,
    top_k: int = 3,
    min_score: float = 0.05,
    min_term_overlap: float = 0.65,
    llm_client: ResilientLLMClient | None = None,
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
        return _refusal(question, warnings)

    sufficient_hits = [
        hit
        for hit in safe_hits
        if (len(q_terms & _tokenize_content_terms(hit.text)) / len(q_terms)) >= min_term_overlap
    ]
    if not sufficient_hits:
        return _refusal(question, warnings)

    top_hit = sufficient_hits[0]
    citations = [
        SourceCitation(
            document_name=h.document_name,
            page_number=h.page_number,
            chunk_id=h.chunk_id,
            excerpt=h.text[:160],
        )
        for h in sufficient_hits[:2]
    ]

    if llm_client is not None:
        from legallens.llm_client import build_grounded_prompt

        context_passages = [
            f"[{h.document_name}, p. {h.page_number}] {h.text}" for h in sufficient_hits[:2]
        ]
        prompt = build_grounded_prompt(question, context_passages)
        llm_resp = llm_client.generate(prompt)
        if llm_resp.ok and llm_resp.text is not None:
            if _is_insufficient_evidence_response(llm_resp.text):
                return _refusal(question, warnings)
            return GroundedAnswer(
                question=question,
                answer=llm_resp.text.strip(),
                has_sufficient_evidence=True,
                citations=citations,
                injection_warnings=warnings,
            )

    return GroundedAnswer(
        question=question,
        answer=f"{top_hit.text} [{top_hit.document_name}, p. {top_hit.page_number}]",
        has_sufficient_evidence=True,
        citations=citations,
        injection_warnings=warnings,
    )