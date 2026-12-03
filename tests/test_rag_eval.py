from legallens.rag_eval import (
    compute_retrieval_metrics,
    run_benchmark_comparison,
)


def test_compute_retrieval_metrics_math():
    metrics = compute_retrieval_metrics(
        retrieved_ids=["c1", "c2", "c3"],
        relevant_ids={"c2", "c4"},
        k=3,
    )
    assert metrics["recall_at_k"] == 0.5
    assert round(metrics["precision_at_k"], 4) == 0.3333
    assert metrics["hit_at_k"] == 1.0
    assert metrics["mrr"] == 0.5


def test_30_question_benchmark_shows_hybrid_rerank_gain():
    report = run_benchmark_comparison(k=3)

    assert report["dense_only"]["num_questions"] == 30.0
    assert report["hybrid_rerank"]["mrr"] > report["dense_only"]["mrr"]
    assert report["hybrid_rerank"]["recall_at_k"] >= report["hybrid_rrf"]["recall_at_k"]