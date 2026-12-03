from __future__ import annotations

import os
import pandas as pd
from sqlalchemy import Engine, create_engine, text

DEFAULT_DB_URL = "postgresql+psycopg://pranjay@localhost:5432/legallens_eval"


def get_engine(db_url: str | None = None) -> Engine:
    url = db_url or os.getenv("DATABASE_URL", DEFAULT_DB_URL)
    return create_engine(url)


def load_cleaned_logs(df: pd.DataFrame, engine: Engine) -> int:
    """Append a cleaned evaluation DataFrame into the eval_logs table."""
    if df.empty:
        return 0
    df.to_sql("eval_logs", engine, if_exists="append", index=False)
    return len(df)


def fetch_prompt_leaderboard(engine: Engine) -> list[dict]:
    """Run a CTE summary query comparing average faithfulness and latency per prompt."""
    query = text(
        """
        WITH prompt_summary AS (
            SELECT prompt_id,
                   COUNT(*) AS query_count,
                   ROUND(AVG(latency_ms), 1) AS avg_latency_ms,
                   ROUND(AVG(faithfulness_score), 3) AS avg_faithfulness
            FROM eval_logs
            GROUP BY prompt_id
        )
        SELECT p.prompt_version,
               ps.query_count,
               ps.avg_latency_ms,
               ps.avg_faithfulness
        FROM prompt_summary ps
        INNER JOIN prompts p ON ps.prompt_id = p.prompt_id
        ORDER BY ps.avg_faithfulness DESC
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(query).mappings().all()
        return [dict(row) for row in rows]

def log_query_event(
    engine: Engine,
    query_id: str,
    prompt_id: int,
    latency_ms: int,
    retrieval_score: float | None = None,
    faithfulness_score: float | None = None,
    combined_score: float | None = None,
    user_feedback: str = "Unrated",
) -> None:
    """Insert a single query evaluation/latency record into eval_logs."""
    insert_sql = text(
        """
        INSERT INTO eval_logs (
            query_id,
            prompt_id,
            latency_ms,
            retrieval_score,
            faithfulness_score,
            combined_score,
            user_feedback
        )
        VALUES (
            :query_id,
            :prompt_id,
            :latency_ms,
            :retrieval_score,
            :faithfulness_score,
            :combined_score,
            :user_feedback
        )
        """
    )
    with engine.begin() as conn:
        conn.execute(
            insert_sql,
            {
                "query_id": query_id,
                "prompt_id": prompt_id,
                "latency_ms": latency_ms,
                "retrieval_score": retrieval_score,
                "faithfulness_score": faithfulness_score,
                "combined_score": combined_score,
                "user_feedback": user_feedback,
            },
        )