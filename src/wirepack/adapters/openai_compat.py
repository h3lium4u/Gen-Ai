"""Thin adapter for OpenAI-compatible endpoints (OpenAI, Azure, Groq, Ollama, vLLM)."""

from __future__ import annotations

from typing import Any

from wirepack.run import _coerce_usage
from wirepack.types import PromptResult, UsageRecord


def extract_usage(response: Any) -> UsageRecord:
    """Extract UsageRecord from an OpenAI-compatible SDK object or raw response dict.

    Reads ``usage.prompt_tokens_details.cached_tokens`` (as well as top-level
    ``cached_tokens``) across both dicts and SDK response objects.
    """
    if isinstance(response, dict):
        usage = response.get("usage")
        if not usage:
            x_groq = response.get("x_groq")
            if isinstance(x_groq, dict):
                usage = x_groq.get("usage")
        if not usage:
            return UsageRecord(
                prompt_tokens=0, completion_tokens=0, total_tokens=0, cached_tokens=None
            )
        return _coerce_usage(usage)
    usage_obj = getattr(response, "usage", None)
    if usage_obj is None:
        return UsageRecord(prompt_tokens=0, completion_tokens=0, total_tokens=0, cached_tokens=None)
    return _coerce_usage(usage_obj)


def extract_text(response: Any) -> str:
    """Extract assistant message text from an OpenAI-compatible SDK object or dict."""
    if isinstance(response, dict):
        choices = response.get("choices") or []
        if not choices:
            return ""
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message") or {}
            if isinstance(msg, dict):
                return str(msg.get("content") or "")
            return str(first.get("text") or "")
        return ""

    choices_obj = getattr(response, "choices", None)
    if not choices_obj:
        return ""
    first_obj = choices_obj[0]
    msg_obj = getattr(first_obj, "message", None)
    if msg_obj is not None:
        content = getattr(msg_obj, "content", None)
        return str(content) if content is not None else ""
    text = getattr(first_obj, "text", None)
    return str(text) if text is not None else ""


def build_chat_kwargs(
    prompt: PromptResult,
    *,
    model: str,
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build standard chat.completions kwargs preserving static-first message ordering."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": list(prompt.messages),
    }
    if extra_params:
        payload.update(extra_params)
    return payload
