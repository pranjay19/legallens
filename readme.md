# LegalLens — Grounded Legal & Policy Document Q&A

LegalLens is a Python and FastAPI system for answering questions over legal and policy documents with page citations, refusing unsupported queries with `"Insufficient evidence."`, and flagging prompt-injection attempts inside retrieved passages. It also includes a Streamlit interface, PostgreSQL evaluation/query logging, a bounded human-in-the-loop triage agent, and a scikit-learn baseline query classifier.

## Architecture & Key Features

- **Ingestion & Chunking (`src/legallens/chunker.py`):** Extracts text per page from PDFs and splits text into overlapping chunks while preserving `document_name` and `page_number` metadata.
- **Vector & Hybrid Retrieval (`src/legallens/vector_store.py`, `src/legallens/hybrid_retriever.py`):** Indexes chunks in ChromaDB and combines dense retrieval with BM25 lexical search via Reciprocal Rank Fusion (RRF) and reranking.
- **Grounded Answering & Guardrails (`src/legallens/rag_pipeline.py`):** Scans retrieved chunks for prompt-injection patterns, checks evidence sufficiency, returns page citations, or answers `"Insufficient evidence."` when support is missing.
- **Structured Outputs & Tool Calling (`src/legallens/llm_client.py`, `src/legallens/schemas.py`):** Wraps LLM calls with environment-based credentials, retry/backoff handling, token/cost tracking, Pydantic schema validation with repair retries, and bounded tool execution.
- **Evaluation & Analytics (`src/legallens/rag_eval.py`, `src/legallens/log_cleaner.py`, `src/legallens/db.py`, `sql/`):** Cleans evaluation logs with Pandas/NumPy, stores schemas and query events in PostgreSQL, and benchmarks retrieval metrics (`Recall@K`, `Precision@K`, `Hit@K`, `MRR`).
- **API, UI, Agent & ML Baseline (`src/legallens/api.py`, `app/streamlit_app.py`, `src/legallens/agent.py`, `src/legallens/classifier.py`):** Exposes `/health`, `/upload`, and `/query` endpoints with `X-Request-ID` and `X-Latency-Ms` headers, connects to Streamlit over HTTP, enforces step caps and human approval on escalations, and trains a TF-IDF + Logistic Regression query classifier.

## 30-Question Retrieval Benchmark (`k = 3`)

| Retrieval Mode      | Recall@3 | Precision@3 | Hit@3  | MRR    |
| ------------------- | -------- | ----------- | ------ | ------ |
| Dense Only          | 0.3000   | 0.1000      | 0.3000 | 0.1833 |
| Hybrid (BM25 + RRF) | 0.9333   | 0.3111      | 0.9333 | 0.6278 |
| Hybrid + Rerank     | 1.0000   | 0.3333      | 1.0000 | 1.0000 |

## Setup & Running Locally

1. **Clone and create a virtual environment:**
   ```bash
   git clone [https://github.com/pranjay19/legallens.git](https://github.com/pranjay19/legallens.git)
   cd legallens
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
