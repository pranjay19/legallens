from fastapi.testclient import TestClient

from legallens.api import create_app


def deterministic_embed(texts: list[str]) -> list[list[float]]:
    vecs: list[list[float]] = []
    for t in texts:
        low = t.lower()
        vecs.append([
            1.0 if ("notice" in low or "termination" in low) else 0.0,
            1.0 if ("leave" in low) else 0.0,
        ])
    return vecs


def test_health_upload_and_query_end_to_end():
    app = create_app(collection_name="api_test_ok", embedding_fn=deterministic_embed)
    client = TestClient(app)

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"
    assert "X-Request-ID" in health_res.headers

    upload_res = client.post(
        "/upload",
        files={"file": ("policy.txt", b"Termination requires 4 weeks written notice.", "text/plain")},
    )
    assert upload_res.status_code == 200
    assert upload_res.json()["chunks_indexed"] == 1

    query_res = client.post("/query", json={"question": "What is the termination notice?", "top_k": 2})
    assert query_res.status_code == 200
    body = query_res.json()
    assert body["has_sufficient_evidence"] is True
    assert "policy.txt, p. 1" in body["answer"]
    assert len(body["citations"]) == 1


def test_upload_rejects_unsupported_extension_and_empty_query_returns_422():
    app = create_app(collection_name="api_test_err", embedding_fn=deterministic_embed)
    client = TestClient(app)

    bad_upload = client.post(
        "/upload",
        files={"file": ("notes.docx", b"fake content", "application/octet-stream")},
    )
    assert bad_upload.status_code == 400
    assert "Unsupported file type" in bad_upload.json()["detail"]

    bad_query = client.post("/query", json={"question": "hi"})
    assert bad_query.status_code == 422


def test_query_refuses_unanswered_relocation_question_without_citations():
    app = create_app(collection_name="api_test_refusal", embedding_fn=deterministic_embed)
    client = TestClient(app)

    policy_text = (
        b"ACME AUSTRALIA PTY LTD WORKPLACE EMPLOYMENT POLICY.\n"
        b"Full-time employees accrue 20 days of paid annual leave per year.\n"
        b"Standard termination notice is 30 days written notice."
    )
    upload_res = client.post(
        "/upload",
        files={"file": ("sample_policy.txt", policy_text, "text/plain")},
    )
    assert upload_res.status_code == 200

    refusal_res = client.post(
        "/query",
        json={"question": "What is the international relocation policy?", "top_k": 3},
    )
    assert refusal_res.status_code == 200
    body = refusal_res.json()
    assert body["has_sufficient_evidence"] is False
    assert body["answer"] == "Insufficient evidence."
    assert body["citations"] == []