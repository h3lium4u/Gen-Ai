"""Automatic Prompt-Cache Architect: static/dynamic partitioning and cache-break linter."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any, Literal

from wirepack.codec.input import serialize_json
from wirepack.types import (
    CacheLintWarning,
    DefaultCharTokenizer,
    PromptResult,
    ProviderKind,
    ShapedPayload,
    Tokenizer,
)

_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}\b"
)
_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_EPOCH_TS_RE = re.compile(r"\b1[6-9]\d{8}(?:\d{3})?\b")
_DYNAMIC_KEYS = frozenset(
    {
        "session_id",
        "sessionid",
        "request_id",
        "requestid",
        "trace_id",
        "traceid",
        "correlation_id",
        "timestamp",
        "created_at",
        "updated_at",
        "nonce",
        "uuid",
    }
)


def _canonicalize_block(block: Any) -> str:
    if block is None:
        return ""
    if isinstance(block, str):
        return block
    if isinstance(block, (dict, list, tuple)):
        try:
            return serialize_json(block, sort_keys=True)
        except Exception:
            return json.dumps(block, sort_keys=True, separators=(",", ":"), default=str)
    return str(block)


def _format_dynamic_block(block: Any) -> str:
    if block is None:
        return ""
    if isinstance(block, str):
        return block
    if isinstance(block, (dict, list, tuple)):
        try:
            return serialize_json(block, sort_keys=False)
        except Exception:
            return json.dumps(block, separators=(",", ":"), default=str)
    return str(block)


def _scan_text_for_dynamic(text: str, block_index: int, out: list[CacheLintWarning]) -> None:
    if m := _UUID_RE.search(text):
        out.append(
            CacheLintWarning(
                code="STATIC_UUID",
                message=(
                    "UUID detected inside static_blocks; "
                    "move to dynamic_blocks to preserve prompt cache."
                ),
                block_index=block_index,
                sample=m.group(0),
            )
        )
    if m := _ISO_TS_RE.search(text):
        out.append(
            CacheLintWarning(
                code="STATIC_TIMESTAMP",
                message=(
                    "ISO timestamp detected inside static_blocks; "
                    "move to dynamic_blocks to preserve prompt cache."
                ),
                block_index=block_index,
                sample=m.group(0),
            )
        )
    if m := _EPOCH_TS_RE.search(text):
        out.append(
            CacheLintWarning(
                code="STATIC_EPOCH_TS",
                message=(
                    "Unix epoch timestamp detected inside static_blocks; "
                    "move to dynamic_blocks."
                ),
                block_index=block_index,
                sample=m.group(0),
            )
        )


def _scan_node(node: Any, block_index: int, out: list[CacheLintWarning]) -> None:
    if isinstance(node, set):
        out.append(
            CacheLintWarning(
                code="NON_DETERMINISTIC_TYPE",
                message="Python set in static_blocks has unstable iteration order.",
                block_index=block_index,
            )
        )
        for item in node:
            _scan_node(item, block_index, out)
        return
    if isinstance(node, str):
        _scan_text_for_dynamic(node, block_index, out)
        return
    if isinstance(node, int) and not isinstance(node, bool):
        if _EPOCH_TS_RE.fullmatch(str(node)):
            out.append(
                CacheLintWarning(
                    code="STATIC_EPOCH_TS",
                    message=(
                        "Unix epoch integer detected inside static_blocks; "
                        "move to dynamic_blocks."
                    ),
                    block_index=block_index,
                    sample=str(node),
                )
            )
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            _scan_node(item, block_index, out)
        return
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(k, str) and k.lower() in _DYNAMIC_KEYS:
                out.append(
                    CacheLintWarning(
                        code="STATIC_DYNAMIC_KEY",
                        message=(
                            f"Dynamic key {k!r} found inside static_blocks; "
                            "move to dynamic_blocks."
                        ),
                        block_index=block_index,
                        sample=k,
                    )
                )
            _scan_node(v, block_index, out)


def lint_static_blocks(static_blocks: Sequence[Any]) -> list[CacheLintWarning]:
    """Inspect static prompt blocks for dynamic values that would break prompt caching."""
    warnings: list[CacheLintWarning] = []
    for idx, block in enumerate(static_blocks):
        if block is None or block == "":
            continue
        _scan_node(block, idx, warnings)
    return warnings


def _build_provider_messages(
    static_prefix: str,
    dynamic_suffix: str,
    provider: ProviderKind,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if static_prefix:
        if provider == "anthropic":
            messages.append(
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": static_prefix,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                }
            )
        else:
            messages.append({"role": "system", "content": static_prefix})
    if dynamic_suffix:
        messages.append({"role": "user", "content": dynamic_suffix})
    return messages


def assemble_prompt(
    *,
    static_blocks: Sequence[Any] = (),
    dynamic_blocks: Sequence[Any] = (),
    provider: ProviderKind = "generic",
    tokenizer: Tokenizer | None = None,
    lint: bool = True,
    shaped: ShapedPayload | None = None,
    format_hint: str | None = None,
    hint_placement: Literal["dynamic", "static"] = "dynamic",
) -> PromptResult:
    """Partition static and dynamic blocks into a byte-stable cache-friendly prompt."""
    tok = tokenizer or DefaultCharTokenizer()
    effective_hint = (
        format_hint if format_hint is not None else (shaped.format_hint if shaped else None)
    )
    eff_static = list(static_blocks)
    eff_dynamic = list(dynamic_blocks)
    if effective_hint:
        if hint_placement == "static":
            eff_static.append(effective_hint)
        else:
            eff_dynamic.insert(0, effective_hint)

    warnings = lint_static_blocks(eff_static) if lint else []

    static_parts = [part for b in eff_static if (part := _canonicalize_block(b))]
    dynamic_parts = [part for b in eff_dynamic if (part := _format_dynamic_block(b))]

    static_prefix = "\n\n".join(static_parts)
    dynamic_suffix = "\n\n".join(dynamic_parts)
    prefix_hash = hashlib.sha256(static_prefix.encode("utf-8")).hexdigest()

    static_tokens = tok.count_tokens(static_prefix)
    dynamic_tokens = tok.count_tokens(dynamic_suffix)
    total_tokens = static_tokens + dynamic_tokens
    ratio = (static_tokens / total_tokens) if total_tokens > 0 else 0.0

    messages = _build_provider_messages(static_prefix, dynamic_suffix, provider)

    return PromptResult(
        static_prefix=static_prefix,
        dynamic_suffix=dynamic_suffix,
        messages=messages,
        prefix_hash=prefix_hash,
        static_prefix_ratio=ratio,
        warnings=warnings,
        provider=provider,
    )


class PromptBuilder:
    """Ergonomic builder for assembling cache-stable prompts across turns."""

    def __init__(
        self,
        *,
        static_blocks: Sequence[Any] = (),
        provider: ProviderKind = "generic",
        tokenizer: Tokenizer | None = None,
        lint: bool = True,
    ) -> None:
        self._static_blocks = list(static_blocks)
        self._provider: ProviderKind = provider
        self._tokenizer = tokenizer or DefaultCharTokenizer()
        self._lint = lint

    def add_static(self, block: Any) -> PromptBuilder:
        """Append a static block to the frozen prefix."""
        self._static_blocks.append(block)
        return self

    def build(
        self,
        dynamic_blocks: Sequence[Any] = (),
        *,
        shaped: ShapedPayload | None = None,
        format_hint: str | None = None,
        hint_placement: Literal["dynamic", "static"] = "dynamic",
    ) -> PromptResult:
        """Build a PromptResult combining frozen static prefix with dynamic suffix."""
        return assemble_prompt(
            static_blocks=self._static_blocks,
            dynamic_blocks=dynamic_blocks,
            provider=self._provider,
            tokenizer=self._tokenizer,
            lint=self._lint,
            shaped=shaped,
            format_hint=format_hint,
            hint_placement=hint_placement,
        )
