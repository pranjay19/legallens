from legallens.llm_client import (
    LLMAuthError,
    LLMTransientError,
    ResilientLLMClient,
    build_grounded_prompt,
)


def test_missing_api_key_fails_gracefully_without_network(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    client = ResilientLLMClient()

    resp = client.generate("What is the notice period?")
    assert resp.ok is False
    assert resp.error_type == "missing_api_key"
    assert resp.text is None


def test_bad_api_key_does_not_retry():
    calls = {"count": 0}

    def fake_auth_fail(**kwargs):
        calls["count"] += 1
        raise LLMAuthError("HTTP 401: Unauthorized")

    client = ResilientLLMClient(api_key="sk-bad-key", max_retries=3, transport_fn=fake_auth_fail)
    resp = client.generate("Test prompt")

    assert resp.ok is False
    assert resp.error_type == "auth_error"
    assert calls["count"] == 1


def test_transient_timeout_retries_and_succeeds():
    attempts = {"count": 0}

    def flaky_transport(**kwargs):
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise LLMTransientError("Timeout on first try")
        return {
            "choices": [{"message": {"content": "30 days notice [policy.pdf, p. 2]."}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 15},
        }

    client = ResilientLLMClient(
        api_key="sk-valid-test",
        max_retries=2,
        base_delay=0.01,
        transport_fn=flaky_transport,
    )
    prompt = build_grounded_prompt("Notice period?", ["Clause 4: 30 days notice."])
    resp = client.generate(prompt)

    assert resp.ok is True
    assert attempts["count"] == 2
    assert resp.text is not None
    assert "30 days notice" in resp.text
    assert resp.prompt_tokens == 120
    assert resp.estimated_cost_usd > 0


def test_exhausted_timeouts_return_structured_error_without_crashing():
    def always_timeout(**kwargs):
        raise LLMTransientError("Read timed out")

    client = ResilientLLMClient(
        api_key="sk-valid-test",
        max_retries=2,
        base_delay=0.01,
        transport_fn=always_timeout,
    )
    resp = client.generate("Any question")

    assert resp.ok is False
    assert resp.error_type == "timeout_or_rate_limit"
    assert resp.error_message is not None
    assert "Failed after 3 attempts" in resp.error_message