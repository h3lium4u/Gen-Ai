"""Thin adapter for SAP AI Core (`sap-ai-sdk-gen`), contract-tested via mocks."""

from __future__ import annotations

from typing import Any

from wirepack.run import _coerce_usage
from wirepack.types import PromptResult, UsageRecord


def _get_nested(obj: Any, *path: str) -> Any:
    cur = obj
    for key in path:
        if cur is None:
            return None
        cur = cur.get(key) if isinstance(cur, dict) else getattr(cur, key, None)
    return cur


def extract_usage(response: Any) -> UsageRecord:
    """Extract UsageRecord from a sap-ai-sdk-gen orchestration or LLM response.

    Gracefully returns ``cached_tokens=None`` when the gateway omits cache metrics.
    """
    candidates = (
        _get_nested(response, "orchestration_result", "usage"),
        _get_nested(response, "module_results", "llm", "usage"),
        _get_nested(response, "usage"),
        _get_nested(response, "token_usage"),
    )
    for cand in candidates:
        if cand is not None:
            return _coerce_usage(cand)
    return UsageRecord(prompt_tokens=0, completion_tokens=0, total_tokens=0, cached_tokens=None)


def extract_text(response: Any) -> str:
    """Extract generated text from a sap-ai-sdk-gen orchestration or LLM response."""
    if hasattr(response, "get_content") and callable(response.get_content):
        content = response.get_content()
        return str(content) if content is not None else ""

    choice_containers = (
        _get_nested(response, "orchestration_result", "choices"),
        _get_nested(response, "module_results", "llm", "choices"),
        _get_nested(response, "choices"),
    )
    for choices in choice_containers:
        if choices:
            first = choices[0]
            content = _get_nested(first, "message", "content")
            if content is not None:
                return str(content)
    return ""


def to_sap_messages(prompt: PromptResult) -> list[dict[str, str]]:
    """Convert PromptResult into simple role/content dicts compatible with SAP AI SDK."""
    messages: list[dict[str, str]] = []
    for msg in prompt.messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, list):
            text_parts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and "text" in part
            ]
            messages.append({"role": role, "content": "\n".join(text_parts)})
        else:
            messages.append({"role": role, "content": str(content)})
    return messages
