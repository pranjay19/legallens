import numpy as np
import pandas as pd
import pytest

from legallens.log_cleaner import (
    clean_eval_logs,
    compute_cosine_similarity,
    summarize_by_feedback,
)


def test_clean_eval_logs_handles_nulls_duplicates_and_outliers():
    raw = pd.DataFrame(
        {
            "query_id": ["Q1", "Q1", None, "Q2", "Q3"],
            "latency_ms": [200, 200, 180, 9999, 400],
            "retrieval_score": [0.8, 0.8, 0.5, 0.9, 0.6],
            "faithfulness_score": [0.9, 0.9, 0.7, 1.0, np.nan],
            "user_feedback": ["THUMBS UP", "THUMBS UP", "Neutral", "Thumbs Down", "  thumbs up "],
        }
    )

    cleaned = clean_eval_logs(raw)

    assert len(cleaned) == 2
    assert list(cleaned["query_id"]) == ["Q1", "Q3"]
    assert list(cleaned["user_feedback"]) == ["Thumbs Up", "Thumbs Up"]
    assert "combined_score" in cleaned.columns


def test_summarize_by_feedback_returns_expected_columns():
    cleaned = pd.DataFrame(
        {
            "query_id": ["Q1", "Q2", "Q3"],
            "latency_ms": [200.0, 400.0, 600.0],
            "combined_score": [0.86, 0.80, 0.60],
            "user_feedback": ["Thumbs Up", "Thumbs Up", "Thumbs Down"],
        }
    )

    summary = summarize_by_feedback(cleaned)
    assert len(summary) == 2
    thumbs_up = summary[summary["user_feedback"] == "Thumbs Up"].iloc[0]
    assert thumbs_up["query_count"] == 2
    assert thumbs_up["mean_latency_ms"] == 300.0


def test_compute_cosine_similarity_matches_expected_angles():
    docs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    query = np.array([1.0, 0.0])

    scores = compute_cosine_similarity(docs, query)
    assert np.allclose(scores, np.array([1.0, 0.0, 0.70710678]))


def test_compute_cosine_similarity_raises_on_zero_vector():
    docs = np.array([[1.0, 0.0]])
    with pytest.raises(ValueError, match="Zero-norm"):
        compute_cosine_similarity(docs, np.array([0.0, 0.0]))