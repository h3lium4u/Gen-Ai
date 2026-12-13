"""Automatic Prompt-Cache Architect: static/dynamic partitioning and cache-break linter."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Collection, Sequence
from datetime import date as _date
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
_BARE_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_CURRENT_DATE_CTX_RE = re.compile(
    r"\b(?:today|now|current|as\s+of|date)\b", re.IGNORECASE
)
_CODE_SPAN_RE = re.compile(r"```[\s\S]*?```|`[^`\n]+`")
_PLACEHOLDER_UUIDS = frozenset(
    {
        "00000000-0000-0000-0000-000000000000",
        "123e4567-e89b-12d3-a456-426614174000",
    }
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


def _in_spans(pos: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(s <= pos and end <= e for s, e in spans)


def _overlaps_spans(pos: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(pos < e and s < end for s, e in spans)


def _is_allowed_sample(sample: str, compiled_patterns: list[re.Pattern[str]]) -> bool:
    return any(p.search(sample) is not None for p in compiled_patterns)


def _scan_text_for_dynamic(
    text: str,
    block_index: int,
    out: list[CacheLintWarning],
    *,
    compiled_allow: list[re.Pattern[str]] = (),  # type: ignore[assignment]
) -> None:
    code_spans = [(m.start(), m.end()) for m in _CODE_SPAN_RE.finditer(text)]
    allow_list = list(compiled_allow)

    for m in _UUID_RE.finditer(text):
        sample = m.group(0)
        if sample.lower() in _PLACEHOLDER_UUIDS:
            continue
        if _in_spans(m.start(), m.end(), code_spans):
            continue
        if _is_allowed_sample(sample, allow_list):
            continue
        out.append(
            CacheLintWarning(
                code="STATIC_UUID",
                message=(
                    "UUID detected inside static_blocks; "
                    "move to dynamic_blocks to preserve prompt cache."
                ),
                block_index=block_index,
                sample=sample,
            )
        )
        break

    iso_spans: list[tuple[int, int]] = []
    warned_ts = False
    for m in _ISO_TS_RE.finditer(text):
        iso_spans.append((m.start(), m.end()))
        if not warned_ts and not _is_allowed_sample(m.group(0), allow_list):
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
            warned_ts = True

    warned_date = False
    warned_cur_date = False
    for m in _BARE_DATE_RE.finditer(text):
        if _overlaps_spans(m.start(), m.end(), iso_spans):
            continue
        sample = m.group(0)
        if _is_allowed_sample(sample, allow_list):
            continue
        try:
            _date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            continue
        line_start = text.rfind("\n", 0, m.start()) + 1
        ctx_window = text[max(line_start, m.start() - 24) : m.start()]
        if _CURRENT_DATE_CTX_RE.search(ctx_window):
            if not warned_cur_date:
                out.append(
                    CacheLintWarning(
                        code="STATIC_CURRENT_DATE",
                        message=(
                            "Current/reference bare date detected inside static_blocks; "
                            "move to dynamic_blocks to preserve prompt cache."
                        ),
                        block_index=block_index,
                        sample=sample,
                    )
                )
                warned_cur_date = True
        elif not warned_date:
            out.append(
                CacheLintWarning(
                    code="STATIC_DATE",
                    message=(
                        "Bare YYYY-MM-DD date detected inside static_blocks; "
                        "verify it is not dynamic session/current date."
                    ),
                    block_index=block_index,
                    sample=sample,
                )
            )
            warned_date = True

    for m in _EPOCH_TS_RE.finditer(text):
        if _is_allowed_sample(m.group(0), allow_list):
            continue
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
        break


def _scan_node(
    node: Any,
    block_index: int,
    out: list[CacheLintWarning],
    *,
    compiled_allow: list[re.Pattern[str]],
) -> None:
    if isinstance(node, set):
        out.append(
            CacheLintWarning(
                code="NON_DETERMINISTIC_TYPE",
                message="Python set in static_blocks has unstable iteration order.",
                block_index=block_index,
            )
        )
        for item in node:
            _scan_node(item, block_index, out, compiled_allow=compiled_allow)
        return
    if isinstance(node, str):
        _scan_text_for_dynamic(node, block_index, out, compiled_allow=compiled_allow)
        return
    if isinstance(node, int) and not isinstance(node, bool):
        s_node = str(node)
        if _EPOCH_TS_RE.fullmatch(s_node) and not _is_allowed_sample(s_node, compiled_allow):
            out.append(
                CacheLintWarning(
                    code="STATIC_EPOCH_TS",
                    message=(
                        "Unix epoch integer detected inside static_blocks; "
                        "move to dynamic_blocks."
                    ),
                    block_index=block_index,
                    sample=s_node,
                )
            )
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            _scan_node(item, block_index, out, compiled_allow=compiled_allow)
        return
    if isinstance(node, dict):
        for k, v in node.items():
            if (
                isinstance(k, str)
                and k.lower() in _DYNAMIC_KEYS
                and not _is_allowed_sample(k, compiled_allow)
            ):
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
            _scan_node(v, block_index, out, compiled_allow=compiled_allow)


def lint_static_blocks(
    static_blocks: Sequence[Any],
    *,
    lint_ignore: Collection[str] | None = None,
    allow_patterns: Sequence[str] = (),
) -> list[CacheLintWarning]:
    """Inspect static prompt blocks for dynamic values that would break prompt caching."""
    compiled_allow: list[re.Pattern[str]] = []
    for pat in allow_patterns:
        try:
            compiled_allow.append(re.compile(pat))
        except re.error:
            compiled_allow.append(re.compile(re.escape(pat)))

    raw_warnings: list[CacheLintWarning] = []
    for idx, block in enumerate(static_blocks):
        if block is None or block == "":
            continue
        _scan_node(block, idx, raw_warnings, compiled_allow=compiled_allow)

    if lint_ignore:
        ignore_set = set(lint_ignore)
        return [w for w in raw_warnings if w.code not in ignore_set]
    return raw_warnings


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
    lint_ignore: Collection[str] | None = None,
    allow_patterns: Sequence[str] = (),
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

    warnings = (
        lint_static_blocks(
            eff_static,
            lint_ignore=lint_ignore,
            allow_patterns=allow_patterns,
        )
        if lint
        else []
    )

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
        lint_ignore: Collection[str] | None = None,
        allow_patterns: Sequence[str] = (),
    ) -> None:
        self._static_blocks = list(static_blocks)
        self._provider: ProviderKind = provider
        self._tokenizer = tokenizer or DefaultCharTokenizer()
        self._lint = lint
        self._lint_ignore = set(lint_ignore) if lint_ignore is not None else None
        self._allow_patterns = tuple(allow_patterns)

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
        lint_ignore: Collection[str] | None = None,
        allow_patterns: Sequence[str] = (),
    ) -> PromptResult:
        """Build a PromptResult combining frozen static prefix with dynamic suffix."""
        eff_ignore = lint_ignore if lint_ignore is not None else self._lint_ignore
        eff_allow = allow_patterns if allow_patterns else self._allow_patterns
        return assemble_prompt(
            static_blocks=self._static_blocks,
            dynamic_blocks=dynamic_blocks,
            provider=self._provider,
            tokenizer=self._tokenizer,
            lint=self._lint,
            lint_ignore=eff_ignore,
            allow_patterns=eff_allow,
            shaped=shaped,
            format_hint=format_hint,
            hint_placement=hint_placement,
        )
