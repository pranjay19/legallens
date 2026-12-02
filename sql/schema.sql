CREATE TABLE IF NOT EXISTS prompts (
    prompt_id SERIAL PRIMARY KEY,
    prompt_version VARCHAR(32) NOT NULL UNIQUE,
    description TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS eval_logs (
    log_id SERIAL PRIMARY KEY,
    query_id VARCHAR(32) NOT NULL,
    prompt_id INTEGER NOT NULL REFERENCES prompts(prompt_id) ON DELETE RESTRICT,
    latency_ms INTEGER NOT NULL CHECK (latency_ms >= 0),
    retrieval_score NUMERIC(4, 3) CHECK (retrieval_score BETWEEN 0 AND 1),
    faithfulness_score NUMERIC(4, 3) CHECK (faithfulness_score BETWEEN 0 AND 1),
    combined_score NUMERIC(5, 4) CHECK (combined_score BETWEEN 0 AND 1),
    user_feedback VARCHAR(32) NOT NULL DEFAULT 'Unrated',
    logged_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_eval_logs_prompt_id ON eval_logs(prompt_id);
CREATE INDEX IF NOT EXISTS idx_eval_logs_query_id ON eval_logs(query_id);