import json
import pytest

from legallens.llm_client import ResilientLLMClient
from legallens.schemas import (
    PolicySummary,
    execute_tool_call,
    summarize_with_validation,
)


def test_summarize_with_validation_repairs_invalid_output_on_retry():
    attempts = {"count": 0}

    def flaky_json_transport(**kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            # First response is broken JSON / missing required fields
            bad_reply = '{"summary": "Too short", "confidence": 1.5}'
            return {
                "choices": [{"message": {"content": bad_reply}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            }

        # Second response fixes the schema after receiving the validation error
        valid_reply = json.dumps(
            {
                "summary": "Employees must provide 4 weeks written notice prior to resignation.",
                "key_obligations": ["Give 4 weeks written notice"],
                "citations": [
                    {
                        "document_name": "employment_contract.pdf",
                        "page_number": 3,
                        "quote": "Notice of termination shall be four (4) weeks in writing.",
                    }
                ],
                "confidence": 0.94,
            }
        )
        return {
            "choices": [{"message": {"content": valid_reply}}],
            "usage": {"prompt_tokens": 90, "completion_tokens": 45},
        }

    client = ResilientLLMClient(api_key="sk-test-key", transport_fn=flaky_json_transport)
    result = summarize_with_validation(client, "Clause 8: Notice of termination shall be four (4) weeks.")

    assert isinstance(result, PolicySummary)
    assert attempts["count"] == 2
    assert result.citations[0].page_number == 3
    assert result.confidence == 0.94


def test_summarize_with_validation_raises_when_repairs_exhausted():
    def always_invalid_transport(**kwargs):
        return {
            "choices": [{"message": {"content": "Not valid JSON at all!"}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 5},
        }

    client = ResilientLLMClient(api_key="sk-test-key", transport_fn=always_invalid_transport)
    with pytest.raises(ValueError, match="Failed to produce valid PolicySummary"):
        summarize_with_validation(client, "Sample legal text", max_repair_attempts=1)


def test_execute_tool_call_handles_valid_and_invalid_requests():
    ok_res = execute_tool_call(
        "lookup_clause_metadata",
        '{"document_name": "employment_contract.pdf"}',
    )
    assert ok_res["ok"] is True
    assert ok_res["result"]["jurisdiction"] == "Victoria, Australia"

    unknown_res = execute_tool_call("delete_all_files", "{}")
    assert unknown_res["ok"] is False
    assert "Unknown tool" in unknown_res["error"]

    bad_json_res = execute_tool_call("lookup_clause_metadata", "{bad-json")
    assert bad_json_res["ok"] is False