from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

TriState = Literal["true", "false", "unknown"]
ShapeKind = Literal["tabular", "compact_json", "passthrough"]
OutputMode = Literal["full", "delta", "read"]
ProviderKind = Literal["generic", "openai", "anthropic", "gemini"]
IdField = str | Sequence[str]

INT64_JS_MAX = 2**53 - 1
DEFAULT_MAX_VERIFY_BYTES = 512 * 1024


class WirepackError(Exception):
    """Base exception for all wirepack errors."""


class BudgetExceededError(WirepackError):
    """Raised fail-closed when a hard Run budget cap is exceeded."""

    def __init__(self, limit_name: str, limit: int, observed: int) -> None:
        self.limit_name = limit_name
        self.limit = limit
        self.observed = observed
        super().__init__(
            f"Hard budget cap exceeded for {limit_name}: observed {observed} > limit {limit}"
        )


class RehydrationError(WirepackError):
    """Raised when strict=True rehydration cannot parse or restore LLM output."""


@runtime_checkable
class Tokenizer(Protocol):
    """Protocol for pluggable token estimators."""

    @property
    def name(self) -> str:
        """Human-readable name clearly identifying the estimator."""
        ...

    def count_tokens(self, text: str) -> int:
        """Return estimated token count for text."""
        ...


@dataclass(frozen=True)
class DefaultCharTokenizer:
    """Lightweight deterministic character/BPE-approximation token estimator."""

    chars_per_token: float = 4.0
    name: str = "estimated:char_bpe_approx"

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        # Ceiling division by chars_per_token without importing float ambiguity
        if self.chars_per_token == 4.0:
            return (len(text) + 3) // 4
        return max(1, int((len(text) + self.chars_per_token - 1) // self.chars_per_token))


@dataclass(frozen=True)
class PaginationInfo:
    """Explicit tri-state pagination envelope extracted from API payloads."""

    truncated: TriState = "unknown"
    total: int | None = None
    next_token: str | None = None
    source_key: str | None = None


@dataclass(frozen=True)
class FieldContract:
    """Type and formatting contract captured from original payload values."""

    kind: Literal["str", "int", "dec_str", "dec", "bool", "null", "any"]
    leading_zeros: bool = False
    int64_protected: bool = False
    fixed_width: int | None = None
    decimal_scale: int | None = None


@dataclass
class ShapedPayload:
    """Result of shaping an input payload for LLM consumption and re-hydration."""

    payload: Any
    raw_payload: Any
    cleaned_payload: Any
    shape: ShapeKind
    legend: str = ""
    key_map: dict[str, str] = field(default_factory=dict)
    reverse_key_map: dict[str, str] = field(default_factory=dict)
    focus_fields: tuple[str, ...] | None = None
    parked_fields: Any = None
    field_contracts: dict[str, FieldContract] = field(default_factory=dict)
    date_reverse_map: dict[str, str] = field(default_factory=dict)
    pagination: PaginationInfo = field(default_factory=PaginationInfo)
    raw_chars: int = 0
    shaped_chars: int = 0
    verified: bool = False
    verification_skipped: bool = False
    fallback_used: bool = False
    fallback_reason: str | None = None
    shadow: bool = False
    id_field: IdField | None = None
    run_id: str | None = None
    payload_shape: Literal["dict", "list", "other"] = "other"
    format_hint: str | None = None
    kept_envelopes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheLintWarning:
    """Diagnostic emitted when a static prompt block contains dynamic anti-patterns."""

    code: str
    message: str
    block_index: int
    sample: str | None = None


@dataclass
class PromptResult:
    """Partitioned prompt with deterministic static prefix and provider hints."""

    static_prefix: str
    dynamic_suffix: str
    messages: list[dict[str, Any]]
    prefix_hash: str
    static_prefix_ratio: float
    warnings: list[CacheLintWarning] = field(default_factory=list)
    provider: ProviderKind = "generic"


@dataclass(frozen=True)
class UsageRecord:
    """Actual provider-billed usage record reported by an LLM endpoint."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cached_tokens: int | None = None
    source: Literal["provider"] = "provider"
