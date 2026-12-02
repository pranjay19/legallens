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