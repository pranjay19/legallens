import pandas as pd
from sqlalchemy import create_engine, text

from legallens.db import fetch_prompt_leaderboard, load_cleaned_logs


def test_load_cleaned_logs_and_fetch_leaderboard_offline():
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE prompts (
                    prompt_id INTEGER PRIMARY KEY,
                    prompt_version TEXT NOT NULL UNIQUE
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE eval_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id TEXT NOT NULL,
                    prompt_id INTEGER NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    retrieval_score REAL,
                    faithfulness_score REAL,
                    combined_score REAL,
                    user_feedback TEXT
                )
                """
            )
        )
        conn.execute(
            text("INSERT INTO prompts (prompt_id, prompt_version) VALUES (1, 'v1'), (2, 'v2')")
        )

    sample_df = pd.DataFrame(
        {
            "query_id": ["Q1", "Q2"],
            "prompt_id": [1, 2],
            "latency_ms": [250, 180],
            "retrieval_score": [0.8, 0.9],
            "faithfulness_score": [0.85, 0.95],
            "combined_score": [0.83, 0.93],
            "user_feedback": ["Thumbs Up", "Thumbs Up"],
        }
    )

    inserted = load_cleaned_logs(sample_df, engine)
    assert inserted == 2

    leaderboard = fetch_prompt_leaderboard(engine)
    assert len(leaderboard) == 2
    assert leaderboard[0]["prompt_version"] == "v2"
    assert leaderboard[0]["avg_faithfulness"] == 0.95

from legallens.db import log_query_event


def test_log_query_event_inserts_row_offline():
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE eval_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id TEXT NOT NULL,
                    prompt_id INTEGER NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    retrieval_score REAL,
                    faithfulness_score REAL,
                    combined_score REAL,
                    user_feedback TEXT
                )
                """
            )
        )

    log_query_event(
        engine=engine,
        query_id="Q_LIVE_1",
        prompt_id=1,
        latency_ms=145,
        retrieval_score=0.9,
        faithfulness_score=0.95,
        combined_score=0.93,
        user_feedback="Thumbs Up",
    )

    with engine.connect() as conn:
        row = conn.execute(text("SELECT query_id, latency_ms FROM eval_logs")).one()
        assert row.query_id == "Q_LIVE_1"
        assert row.latency_ms == 145