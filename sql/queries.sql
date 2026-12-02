-- 1. Basic filtering & sorting: slowest recent queries under 3s timeout
SELECT query_id, prompt_id, latency_ms, combined_score, user_feedback
FROM eval_logs
WHERE latency_ms <= 3000
ORDER BY latency_ms DESC
LIMIT 10;

-- 2. Aggregation with GROUP BY & HAVING: feedback breakdown for categories with 2+ queries
SELECT user_feedback,
       COUNT(*) AS total_queries,
       ROUND(AVG(latency_ms), 1) AS avg_latency_ms,
       ROUND(AVG(combined_score), 3) AS avg_combined_score
FROM eval_logs
GROUP BY user_feedback
HAVING COUNT(*) >= 2
ORDER BY avg_combined_score DESC;

-- 3. INNER JOIN: attach prompt version names to every logged query
SELECT e.query_id,
       p.prompt_version,
       e.latency_ms,
       e.faithfulness_score,
       e.user_feedback
FROM eval_logs e
INNER JOIN prompts p ON e.prompt_id = p.prompt_id
ORDER BY e.logged_at DESC;

-- 4. LEFT JOIN: find prompt versions that have zero logged evaluations yet
SELECT p.prompt_id,
       p.prompt_version,
       COUNT(e.log_id) AS logged_queries
FROM prompts p
LEFT JOIN eval_logs e ON p.prompt_id = e.prompt_id
GROUP BY p.prompt_id, p.prompt_version
ORDER BY logged_queries ASC;

-- 5. Self-join: compare pairs of runs for the exact same query_id across prompt versions
SELECT a.query_id,
       a.prompt_id AS prompt_a,
       b.prompt_id AS prompt_b,
       a.combined_score AS score_a,
       b.combined_score AS score_b,
       (b.combined_score - a.combined_score) AS score_delta
FROM eval_logs a
INNER JOIN eval_logs b
    ON a.query_id = b.query_id
   AND a.prompt_id < b.prompt_id;

-- 6. Subquery: find queries whose faithfulness beat the overall system average
SELECT query_id, prompt_id, faithfulness_score, latency_ms
FROM eval_logs
WHERE faithfulness_score > (
    SELECT AVG(faithfulness_score) FROM eval_logs
)
ORDER BY faithfulness_score DESC;

-- 7. CTE #1: summarize per-prompt performance and join back to prompt metadata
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
ORDER BY ps.avg_faithfulness DESC;

-- 8. CTE #2: identify high-latency outliers (> 1.5x prompt median)
WITH prompt_medians AS (
    SELECT prompt_id,
           PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY latency_ms) AS median_latency
    FROM eval_logs
    GROUP BY prompt_id
)
SELECT e.query_id,
       e.prompt_id,
       e.latency_ms,
       pm.median_latency
FROM eval_logs e
INNER JOIN prompt_medians pm ON e.prompt_id = pm.prompt_id
WHERE e.latency_ms > pm.median_latency * 1.5;

-- 9. Window Function #1 (ROW_NUMBER / RANK): rank slowest queries within each prompt version
SELECT query_id,
       prompt_id,
       latency_ms,
       ROW_NUMBER() OVER (PARTITION BY prompt_id ORDER BY latency_ms DESC) AS slowest_rank,
       RANK() OVER (PARTITION BY prompt_id ORDER BY combined_score DESC) AS quality_rank
FROM eval_logs;

-- 10. Window Function #2 (Moving Average & LAG): track rolling latency trend per prompt
SELECT log_id,
       query_id,
       prompt_id,
       latency_ms,
       LAG(latency_ms) OVER (PARTITION BY prompt_id ORDER BY log_id) AS prev_latency_ms,
       ROUND(AVG(latency_ms) OVER (
           PARTITION BY prompt_id
           ORDER BY log_id
           ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
       ), 1) AS rolling_3_avg_latency
FROM eval_logs;