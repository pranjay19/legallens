from __future__ import annotations

import json
from typing import Any, Callable
from pydantic import BaseModel, Field, ValidationError

from legallens.llm_client import ResilientLLMClient


class Citation(BaseModel):
    document_name: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    quote: str = Field(..., min_length=1)


class PolicySummary(BaseModel):
    summary: str = Field(..., min_length=10)
    key_obligations: list[str] = Field(..., min_length=1)
    citations: list[Citation] = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)


JSON_SYSTEM_PROMPT = """You are a legal document summariser for LegalLens.
Return ONLY valid JSON matching this exact schema (no markdown fences, no extra prose):
{
  "summary": "concise grounded summary (at least 10 chars)",
  "key_obligations": ["obligation 1", "obligation 2"],
  "citations": [{"document_name": "file.pdf", "page_number": 1, "quote": "exact text"}],
  "confidence": 0.95
}
"""


def _strip_code_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def summarize_with_validation(
    client: ResilientLLMClient,
    document_text: str,
    max_repair_attempts: int = 2,
) -> PolicySummary:
    """Request structured JSON summary from LLM and auto-repair invalid JSON up to max attempts."""
    prompt = f"Summarise the following legal policy text into the required JSON schema:\n\n{document_text}"
    last_error = "Unknown validation failure"

    for attempt in range(max_repair_attempts + 1):
        resp = client.generate(user_prompt=prompt, system_prompt=JSON_SYSTEM_PROMPT, temperature=0.0)
        if not resp.ok or not resp.text:
            raise RuntimeError(f"LLM call failed ({resp.error_type}): {resp.error_message}")

        cleaned_json = _strip_code_fences(resp.text)
        try:
            data = json.loads(cleaned_json)
            return PolicySummary.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)
            if attempt == max_repair_attempts:
                break
            prompt = (
                "Your previous output failed JSON/schema validation.\n"
                f"Invalid output:\n{resp.text}\n\n"
                f"Validation error:\n{last_error}\n\n"
                "Return ONLY corrected, valid JSON matching the schema."
            )

    raise ValueError(f"Failed to produce valid PolicySummary after {max_repair_attempts + 1} attempts: {last_error}")


# --- Basic Tool Calling Schema & Executor ---

CLAUSE_LOOKUP_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "lookup_clause_metadata",
        "description": "Look up governing law and effective date metadata for a legal document.",
        "parameters": {
            "type": "object",
            "properties": {
                "document_name": {"type": "string", "description": "Exact filename of the document"},
            },
            "required": ["document_name"],
        },
    },
}

MOCK_METADATA_STORE: dict[str, dict[str, str]] = {
    "employment_contract.pdf": {"effective_date": "2026-07-01", "jurisdiction": "Victoria, Australia"},
    "privacy_policy.pdf": {"effective_date": "2026-01-15", "jurisdiction": "Australia (APP)"},
}


def lookup_clause_metadata(document_name: str) -> dict[str, str]:
    if not document_name or not isinstance(document_name, str):
        raise ValueError("document_name must be a non-empty string.")
    record = MOCK_METADATA_STORE.get(document_name)
    if not record:
        return {"document_name": document_name, "status": "not_found"}
    return {"document_name": document_name, "status": "found", **record}


TOOL_REGISTRY: dict[str, Callable[..., dict[str, str]]] = {
    "lookup_clause_metadata": lookup_clause_metadata,
}


def execute_tool_call(tool_name: str, arguments_json: str) -> dict[str, Any]:
    """Validate arguments and execute a registered tool, returning a structured tool result."""
    if tool_name not in TOOL_REGISTRY:
        return {"ok": False, "tool": tool_name, "error": f"Unknown tool: {tool_name}"}

    try:
        args = json.loads(arguments_json)
        if not isinstance(args, dict):
            raise ValueError("Tool arguments must decode to a JSON object.")
        result = TOOL_REGISTRY[tool_name](**args)
        return {"ok": True, "tool": tool_name, "result": result}
    except Exception as exc:
        return {"ok": False, "tool": tool_name, "error": str(exc)}