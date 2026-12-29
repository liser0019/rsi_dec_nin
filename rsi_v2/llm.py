"""HTTPS OpenAI-compatible LLM gateway client for rsi_v2 (default: volcengine/deepseek-v4.1-flash).

Never persists API keys to disk or logs. Reads OPENMLE_LLM_BASE_URL and OPENMLE_LLM_API_KEY from env.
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
    max_tokens: int = 4096,
    temperature: float = 0.3,
    timeout: int = 120,
    disable_thinking: bool = True,
) -> tuple[str, dict[str, int]]:
    """Invoke OpenAI-compatible /chat/completions endpoint and return (content, token_usage)."""
    key = os.environ.get("OPENMLE_LLM_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing OPENMLE_LLM_API_KEY in environment")
    endpoint = resolve_base_url() + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if disable_thinking:
        body["thinking"] = {"type": "disabled"}

    req = urllib.request.Request(
        endpoint,
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    req.add_unredirected_header("Authorization", "Bearer " + key)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"LLM gateway HTTP {int(exc.code)}") from None
    except Exception as exc:
        raise RuntimeError(f"LLM gateway request failed: {type(exc).__name__}") from None

    content = data["choices"][0]["message"]["content"]
    if not isinstance(content, str) or key in content:
        raise ValueError("Invalid or unsafe LLM response content")
    raw_usage = data.get("usage") or {}
    usage = {
        k: int(raw_usage[k])
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance(raw_usage.get(k), int) and raw_usage[k] >= 0
    }
    return content.strip(), usage
