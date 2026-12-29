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
    else:
        body["thinking"] = {"type": "enabled"}

    def _send(payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            endpoint,
            json.dumps(payload).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        req.add_unredirected_header("Authorization", "Bearer " + key)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)

    try:
        data = _send(body)
    except urllib.error.HTTPError as exc:
        if int(exc.code) == 400 and "thinking" in body:
            # Graceful fallback for models/gateways that reject explicit thinking parameter
            body_fallback = {k: v for k, v in body.items() if k != "thinking"}
            try:
                data = _send(body_fallback)
            except urllib.error.HTTPError as exc2:
                raise RuntimeError(f"LLM gateway HTTP {int(exc2.code)}") from None
            except Exception as exc2:
                raise RuntimeError(f"LLM gateway request failed: {type(exc2).__name__}") from None
        else:
            raise RuntimeError(f"LLM gateway HTTP {int(exc.code)}") from None
    except Exception as exc:
        raise RuntimeError(f"LLM gateway request failed: {type(exc).__name__}") from None

    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    # Auto-fallback when reasoning_content exhausts max_tokens and leaves content empty
    if (not isinstance(content, str) or not content.strip()) and not disable_thinking:
        body_no_think = dict(body, thinking={"type": "disabled"})
        try:
            data = _send(body_no_think)
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            disable_thinking = True
        except Exception:
            pass
    if not isinstance(content, str) or not content.strip() or key in content:
        raise ValueError("Invalid or unsafe LLM response content")
    raw_usage = data.get("usage") or {}
    usage = {
        k: int(raw_usage[k])
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance(raw_usage.get(k), int) and raw_usage[k] >= 0
    }
    if not disable_thinking and msg.get("reasoning_content"):
        usage["thinking_chars"] = len(str(msg["reasoning_content"]))
    return content.strip(), usage
