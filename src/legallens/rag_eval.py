from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from legallens.chunker import DocumentChunk
from legallens.hybrid_retriever import HybridPolicyRetriever, RankedHit
from legallens.vector_store import PolicyVectorStore


@dataclass(frozen=True)
class EvalQuestion:
    question_id: str
    question: str
    relevant_chunk_ids: set[str]


def compute_retrieval_metrics(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> dict[str, float]:
    """Compute Recall@K, Precision@K, Hit@K, and Reciprocal Rank for one query."""
    if k <= 0:
        raise ValueError("k must be greater than 0.")
    if not relevant_ids:
        raise ValueError("relevant_ids must contain at least one chunk ID.")

    top_k_ids = retrieved_ids[:k]
    hits = [cid for cid in top_k_ids if cid in relevant_ids]

    recall_at_k = len(hits) / len(relevant_ids)
    precision_at_k = len(hits) / k
    hit_at_k = 1.0 if hits else 0.0

    reciprocal_rank = 0.0
    for rank, cid in enumerate(top_k_ids, start=1):
        if cid in relevant_ids:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "recall_at_k": recall_at_k,
        "precision_at_k": precision_at_k,
        "hit_at_k": hit_at_k,
        "mrr": reciprocal_rank,
    }


def evaluate_retriever(
    questions: list[EvalQuestion],
    search_fn: Callable[[str, int], list[RankedHit]],
    k: int = 3,
) -> dict[str, float]:
    """Average retrieval metrics across an entire evaluation question set."""
    if not questions:
        raise ValueError("questions list cannot be empty.")

    totals = {"recall_at_k": 0.0, "precision_at_k": 0.0, "hit_at_k": 0.0, "mrr": 0.0}
    for item in questions:
        results = search_fn(item.question, k)
        retrieved_ids = [r.chunk_id for r in results]
        scores = compute_retrieval_metrics(retrieved_ids, item.relevant_chunk_ids, k=k)
        for metric_name, val in scores.items():
            totals[metric_name] += val

    n = len(questions)
    return {
        "num_questions": float(n),
        "k": float(k),
        "recall_at_k": round(totals["recall_at_k"] / n, 4),
        "precision_at_k": round(totals["precision_at_k"] / n, 4),
        "hit_at_k": round(totals["hit_at_k"] / n, 4),
        "mrr": round(totals["mrr"] / n, 4),
    }


def build_default_30_question_benchmark() -> tuple[list[DocumentChunk], list[EvalQuestion]]:
    """Build a deterministic 30-clause legal corpus and 30 evaluation questions."""
    clause_specs = [
        ("contract.pdf", 1, "Clause 101: Standard employee probation period is 90 calendar days.", "What is the probation period in Clause 101?"),
        ("contract.pdf", 2, "Clause 102: Written notice of termination is 4 weeks for full-time staff.", "How many weeks notice is required under Clause 102?"),
        ("contract.pdf", 3, "Clause 103: Severance pay equals 2 weeks base salary per completed year.", "What is the severance pay formula in Clause 103?"),
        ("contract.pdf", 4, "Clause 104: Confidential information must be protected for 5 years post-exit.", "How long does confidentiality last under Clause 104?"),
        ("contract.pdf", 5, "Clause 105: Non-solicitation restrictions apply within Victoria for 6 months.", "What is the Clause 105 non-solicitation duration?"),
        ("contract.pdf", 6, "Clause 106: Intellectual property created during work hours belongs to the employer.", "Who owns work IP under Clause 106?"),
        ("contract.pdf", 7, "Clause 107: Annual salary reviews occur each July based on performance.", "When do salary reviews occur in Clause 107?"),
        ("contract.pdf", 8, "Clause 108: Overtime requires prior written manager approval.", "What approval is needed for overtime in Clause 108?"),
        ("contract.pdf", 9, "Clause 109: Superannuation contributions follow the Australian statutory rate.", "How is superannuation set in Clause 109?"),
        ("contract.pdf", 10, "Clause 110: Governing law for this agreement is Victoria, Australia.", "Which jurisdiction governs Clause 110?"),
        ("privacy.pdf", 1, "Section 201: Personal data is encrypted at rest using AES-256.", "What encryption standard is specified in Section 201?"),
        ("privacy.pdf", 2, "Section 202: Customer records are hosted in Sydney data centres.", "Where are customer records hosted per Section 202?"),
        ("privacy.pdf", 3, "Section 203: Data breach notifications must be sent within 72 hours.", "What is the breach notification window in Section 203?"),
        ("privacy.pdf", 4, "Section 204: Access logs are retained for 365 days for audit compliance.", "How long are access logs kept under Section 204?"),
        ("privacy.pdf", 5, "Section 205: Users may request data deletion under Australian Privacy Principles.", "How can users request deletion in Section 205?"),
        ("privacy.pdf", 6, "Section 206: Multi-factor authentication is mandatory for all production accounts.", "Where is MFA required according to Section 206?"),
        ("privacy.pdf", 7, "Section 207: Third-party subprocessors require a signed Data Processing Addendum.", "What agreement is required for subprocessors in Section 207?"),
        ("privacy.pdf", 8, "Section 208: Anonymized telemetry may be used to improve retrieval quality.", "How is anonymized telemetry used in Section 208?"),
        ("privacy.pdf", 9, "Section 209: Payment card numbers are never stored in application databases.", "Are card numbers stored in the database per Section 209?"),
        ("privacy.pdf", 10, "Section 210: Privacy Officer inquiries receive a response within 5 business days.", "What is the Privacy Officer SLA in Section 210?"),
        ("leave.pdf", 1, "Policy 301: Full-time employees accrue 20 days of paid annual leave per year.", "How many annual leave days accrue in Policy 301?"),
        ("leave.pdf", 2, "Policy 302: Personal and carer leave accrues at 10 days per year.", "What is the personal leave accrual in Policy 302?"),
        ("leave.pdf", 3, "Policy 303: Medical certificates are required for sick leave exceeding 2 consecutive days.", "When is a medical certificate needed under Policy 303?"),
        ("leave.pdf", 4, "Policy 304: Parental leave provides 16 weeks paid leave after 12 months service.", "How much paid parental leave is offered in Policy 304?"),
        ("leave.pdf", 5, "Policy 305: Compassionate leave grants up to 3 days per qualifying occasion.", "How many days of compassionate leave exist in Policy 305?"),
        ("leave.pdf", 6, "Policy 306: Study leave offers 5 paid exam days per calendar year.", "How many study leave days are allowed in Policy 306?"),
        ("leave.pdf", 7, "Policy 307: Long service leave follows Victorian statutory entitlements.", "How is long service leave governed in Policy 307?"),
        ("leave.pdf", 8, "Policy 308: Public holidays in Melbourne follow the Victorian gazetted calendar.", "Which public holiday calendar applies in Policy 308?"),
        ("leave.pdf", 9, "Policy 309: Unpaid leave requests over 2 weeks require HR director sign-off.", "Who approves unpaid leave over 2 weeks in Policy 309?"),
        ("leave.pdf", 10, "Policy 310: Unused annual leave balances above 30 days require a leave plan.", "What triggers a leave plan under Policy 310?"),
    ]

    chunks: list[DocumentChunk] = []
    questions: list[EvalQuestion] = []
    for idx, (doc_name, page_num, text, q_text) in enumerate(clause_specs, start=1):
        cid = f"{doc_name}::p{page_num}::c0"
        chunks.append(DocumentChunk(cid, doc_name, page_num, 0, text))
        questions.append(EvalQuestion(f"Q{idx:02d}", q_text, {cid}))

    return chunks, questions


def run_benchmark_comparison(k: int = 3) -> dict[str, dict[str, float]]:
    """Compare Dense-only vs. Hybrid (RRF) vs. Hybrid + Reranker on the 30-question set."""
    chunks, questions = build_default_30_question_benchmark()

    def domain_embed(texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            vecs.append([
                1.0 if ("clause" in low or "contract" in low or "notice" in low) else 0.0,
                1.0 if ("section" in low or "privacy" in low or "data" in low) else 0.0,
                1.0 if ("policy" in low or "leave" in low) else 0.0,
            ])
        return vecs

    store = PolicyVectorStore(collection_name="benchmark_30q", embedding_fn=domain_embed)
    store.add_chunks(chunks)
    retriever = HybridPolicyRetriever(chunks=chunks, vector_store=store)

    return {
        "dense_only": evaluate_retriever(questions, retriever.search_dense, k=k),
        "hybrid_rrf": evaluate_retriever(
            questions, lambda q, top_k: retriever.search_hybrid(q, top_k=top_k, use_reranker=False), k=k
        ),
        "hybrid_rerank": evaluate_retriever(
            questions, lambda q, top_k: retriever.search_hybrid(q, top_k=top_k, use_reranker=True), k=k
        ),
    }