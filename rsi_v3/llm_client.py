"""Standalone OpenAI-compatible HTTPS LLM client for Ascend RSI v3.

Reads OPENMLE_LLM_BASE_URL and OPENMLE_LLM_API_KEY strictly from environment variables;
never persists credentials to disk or logs. Includes automatic empty-thinking fallback.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlsplit

DEFAULT_MODEL = "volcengine/deepseek-v4.1-flash"


def resolve_base_url() -> str:
    base = os.environ.get("OPENMLE_LLM_BASE_URL", "").strip().rstrip("/")
    if not base:
        raise RuntimeError("Set OPENMLE_LLM_BASE_URL to the HTTPS API base including /v1")
    url = urlsplit(base)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or any(c.isspace() for c in base)
    ):
        raise ValueError("Invalid OPENMLE_LLM_BASE_URL")
    return base


def chat_completion(
    messages: list[dict[str, str]],
    model: str = DEFAULT_MODEL,
    *,
    max_tokens: int = 10240,
    temperature: float = 0.3,
    timeout: int = 240,
    disable_thinking: bool = True,
) -> tuple[str, dict[str, int]]:
    """Invoke OpenAI-compatible /chat/completions endpoint and return (content, token_usage)."""
    key = os.environ.get("OPENMLE_LLM_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing OPENMLE_LLM_API_KEY in environment")
    endpoint = resolve_base_url() + "/chat/completions"

    def _call(no_think: bool, tok_cap: int) -> tuple[str, dict[str, int]]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": tok_cap,
            "temperature": temperature,
        }
        if no_think:
            body["thinking"] = {"type": "disabled"}
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"LLM gateway HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM gateway unreachable: {exc.reason}") from None

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise ValueError("LLM response missing choices")
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "\n".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in content
            )
        usage_raw = data.get("usage") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens") or 0),
            "completion_tokens": int(usage_raw.get("completion_tokens") or 0),
            "total_tokens": int(usage_raw.get("total_tokens") or 0),
        }
        return str(content).strip(), usage

    content, usage = _call(disable_thinking, max_tokens)
    if not content and not disable_thinking:
        # Volcengine thinking mode can exhaust all tokens in reasoning_content -> auto fallback
        content2, usage2 = _call(True, min(max_tokens, 10240))
        merged = {k: usage.get(k, 0) + usage2.get(k, 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        if content2:
            return content2, merged
    if not content:
        raise ValueError("LLM response returned empty content")
    return content, usage
