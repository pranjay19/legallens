from legallens.chunker import DocumentChunk
from legallens.hybrid_retriever import HybridPolicyRetriever
from legallens.vector_store import PolicyVectorStore


def simple_embed(texts: list[str]) -> list[list[float]]:
    vecs: list[list[float]] = []
    for t in texts:
        low = t.lower()
        vecs.append([
            1.0 if "termination" in low or "notice" in low else 0.0,
            1.0 if "privacy" in low else 0.0,
        ])
    return vecs


def test_hybrid_rrf_boosts_exact_clause_code_over_dense_only():
    chunks = [
        DocumentChunk("doc.pdf::p1::c0", "doc.pdf", 1, 0, "General termination notice rules for employees."),
        DocumentChunk("doc.pdf::p4::c0", "doc.pdf", 4, 0, "Clause 42B governs executive termination notice and severance."),
        DocumentChunk("doc.pdf::p7::c0", "doc.pdf", 7, 0, "Privacy obligations under Australian Privacy Principles."),
    ]
    store = PolicyVectorStore(collection_name="hybrid_test", embedding_fn=simple_embed)
    store.add_chunks(chunks)

    retriever = HybridPolicyRetriever(chunks=chunks, vector_store=store)
    results = retriever.search_hybrid("What does Clause 42B say about termination?", top_k=2)

    assert len(results) == 2
    assert results[0].chunk_id == "doc.pdf::p4::c0"
    assert results[0].page_number == 4