from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

DEFAULT_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"


class LLMAuthError(Exception):
    """Raised when an API key is missing or rejected (HTTP 401/403)."""


class LLMTransientError(Exception):
    """Raised on network timeouts, rate limits (HTTP 429), or server errors (5xx)."""


@dataclass(frozen=True)
class LLMResponse:
    ok: bool
    text: str | None
    model: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    error_type: str | None = None
    error_message: str | None = None


SYSTEM_PROMPT = """You are a grounded legal and policy document assistant for LegalLens.
Follow these rules strictly:
1. Answer using ONLY facts present in the provided context passages.
2. Cite the document name and page number for every claim.
3. If the context does not contain enough evidence, reply exactly: "Insufficient evidence."
"""


def build_grounded_prompt(question: str, context_chunks: list[str]) -> str:
    joined_context = "\n\n---\n\n".join(context_chunks)
    return f"Context Passages:\n{joined_context}\n\nUser Question: {question}"


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    input_rate_per_1m: float = 0.15,
    output_rate_per_1m: float = 0.60,
) -> float:
    cost = (prompt_tokens / 1_000_000) * input_rate_per_1m + (
        completion_tokens / 1_000_000
    ) * output_rate_per_1m
    return round(cost, 6)


def default_http_transport(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    timeout_s: float,
    base_url: str = DEFAULT_OPENROUTER_URL,
) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    referer = os.getenv("OPENROUTER_SITE_URL", "").strip()
    title = os.getenv("OPENROUTER_APP_NAME", "LegalLens").strip()
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-Title"] = title

    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in {401, 403}:
            raise LLMAuthError(f"HTTP {exc.code}: Invalid or unauthorized API key.") from exc
        if exc.code == 429 or exc.code >= 500:
            raise LLMTransientError(f"HTTP {exc.code}: Transient upstream failure.") from exc
        raise
    except TimeoutError as exc:
        raise LLMTransientError(f"Request timed out after {timeout_s}s.") from exc


class ResilientLLMClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        max_retries: int = 3,
        base_delay: float = 0.5,
        timeout_s: float = 15.0,
        transport_fn: Callable[..., dict] = default_http_transport,
    ) -> None:
        env_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("LLM_API_KEY") or ""
        self.api_key = (api_key if api_key is not None else env_key).strip()

        env_model = os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL).strip() or DEFAULT_OPENROUTER_MODEL
        self.model = (model if model is not None else env_model).strip()

        env_url = os.getenv("OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_URL).strip() or DEFAULT_OPENROUTER_URL
        self.base_url = (base_url if base_url is not None else env_url).strip()

        self.max_retries = max_retries
        self.base_delay = base_delay
        self.timeout_s = timeout_s
        self.transport_fn = transport_fn

    def generate(
        self,
        user_prompt: str,
        system_prompt: str = SYSTEM_PROMPT,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> LLMResponse:
        if not self.api_key or self.api_key == "your_api_key_here":
            return LLMResponse(
                ok=False,
                text=None,
                model=self.model,
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
                error_type="missing_api_key",
                error_message="OPENROUTER_API_KEY or LLM_API_KEY is missing or still set to placeholder value.",
            )

        for attempt in range(self.max_retries + 1):
            try:
                try:
                    raw = self.transport_fn(
                        api_key=self.api_key,
                        model=self.model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout_s=self.timeout_s,
                        base_url=self.base_url,
                    )
                except TypeError:
                    raw = self.transport_fn(
                        api_key=self.api_key,
                        model=self.model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout_s=self.timeout_s,
                    )

                text = raw["choices"][0]["message"]["content"]
                usage = raw.get("usage", {})
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", 0))
                return LLMResponse(
                    ok=True,
                    text=text,
                    model=self.model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    estimated_cost_usd=estimate_cost_usd(prompt_tokens, completion_tokens),
                )
            except LLMAuthError as exc:
                return LLMResponse(
                    ok=False,
                    text=None,
                    model=self.model,
                    prompt_tokens=0,
                    completion_tokens=0,
                    estimated_cost_usd=0.0,
                    error_type="auth_error",
                    error_message=str(exc),
                )
            except LLMTransientError as exc:
                if attempt == self.max_retries:
                    return LLMResponse(
                        ok=False,
                        text=None,
                        model=self.model,
                        prompt_tokens=0,
                        completion_tokens=0,
                        estimated_cost_usd=0.0,
                        error_type="timeout_or_rate_limit",
                        error_message=f"Failed after {self.max_retries + 1} attempts: {exc}",
                    )
                time.sleep(self.base_delay * (2**attempt))

        return LLMResponse(
            ok=False,
            text=None,
            model=self.model,
            prompt_tokens=0,
            completion_tokens=0,
            estimated_cost_usd=0.0,
            error_type="unknown_error",
            error_message="Exhausted retry loop unexpectedly.",
        )