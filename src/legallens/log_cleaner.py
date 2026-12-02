from __future__ import annotations

import numpy as np
import pandas as pd


def clean_eval_logs(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw LegalLens evaluation logs and compute weighted quality scores."""
    if raw_df.empty:
        return raw_df.copy()

    # 1. Drop rows missing a query_id and remove exact duplicates
    df = raw_df.dropna(subset=["query_id"]).drop_duplicates().copy()

    # 2. Impute missing faithfulness_score values using the column median
    if df["faithfulness_score"].notnull().any():
        median_faithfulness = df["faithfulness_score"].median()
        df["faithfulness_score"] = df["faithfulness_score"].fillna(median_faithfulness)

    # 3. Filter out missing latencies and timeout outliers (> 3000 ms)
    valid_latency = df["latency_ms"].notnull() & (df["latency_ms"] <= 3000)
    df = df[valid_latency].copy()

    # 4. Vectorised NumPy weighted score (40% retrieval + 60% faithfulness)
    retrieval_arr = df["retrieval_score"].to_numpy(dtype=float)
    faithfulness_arr = df["faithfulness_score"].to_numpy(dtype=float)
    df["combined_score"] = np.round((retrieval_arr * 0.4) + (faithfulness_arr * 0.6), 4)

    # 5. Standardise user_feedback text casing and fill missing labels
    df["user_feedback"] = (
        df["user_feedback"]
        .fillna("Unrated")
        .astype(str)
        .str.strip()
        .str.title()
    )
    return df


def summarize_by_feedback(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate latency and quality metrics grouped by standardized user feedback."""
    return (
        cleaned_df.groupby("user_feedback", as_index=False)
        .agg(
            query_count=("query_id", "count"),
            mean_latency_ms=("latency_ms", "mean"),
            median_latency_ms=("latency_ms", "median"),
            std_latency_ms=("latency_ms", "std"),
            mean_combined_score=("combined_score", "mean"),
        )
        .round(2)
    )


def compute_cosine_similarity(doc_embeddings: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a (N, D) document matrix and a (D,) query vector."""
    doc_norms = np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
    query_norm = np.linalg.norm(query_vec)
    if query_norm == 0 or np.any(doc_norms == 0):
        raise ValueError("Zero-norm vectors cannot be normalized for cosine similarity.")
    return (doc_embeddings / doc_norms) @ (query_vec / query_norm)