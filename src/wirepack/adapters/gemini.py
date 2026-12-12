"""Thin adapter for Google Gemini ``generateContent`` responses and ``usageMetadata``."""

from __future__ import annotations

from typing import Any

from wirepack.run import _coerce_usage, _get_field
from wirepack.types import UsageRecord


def extract_usage(response: Any) -> UsageRecord:
    """Extract UsageRecord from a Gemini SDK object or raw ``generateContent`` JSON dict."""
    return _coerce_usage(response)


def extract_text(response: Any) -> str:
    """Extract generated text from a Gemini SDK object or raw ``generateContent`` JSON dict."""
    direct_text = _get_field(response, "text")
    if isinstance(direct_text, str) and direct_text:
        return direct_text

    candidates = _get_field(response, "candidates")
    if not candidates:
        return ""
    first = candidates[0]
    content = _get_field(first, "content")
    if content is None:
        return ""
    parts = _get_field(content, "parts")
    if not parts:
        return ""
    texts: list[str] = []
    for part in parts:
        if _get_field(part, "thought") is True:
            continue
        t = _get_field(part, "text")
        if isinstance(t, str):
            texts.append(t)
    return "".join(texts)
