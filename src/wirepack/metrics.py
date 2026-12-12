"""Structured telemetry and honest estimated-vs-provider metrics for Run."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from wirepack.types import CacheLintWarning


@dataclass(frozen=True)
class EstimatedSavings:
    """Client-side estimated token metrics (explicitly labeled estimated)."""

    tokenizer: str
    raw_input_tokens: int
    shaped_input_tokens: int
    input_tokens_saved: int
    raw_output_tokens: int
    shaped_output_tokens: int
    output_tokens_saved: int
    label: str = "estimated"


@dataclass(frozen=True)
class ProviderUsageSummary:
    """Actual provider-billed token usage aggregated from LLM responses."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cached_tokens: int | None
    usage_events: int
    source: str = "provider"


@dataclass(frozen=True)
class LatencyBreakdown:
    """Wall-clock milliseconds split across API tools, LLM calls, and wirepack codecs."""

    api_ms: float
    llm_ms: float
    codec_ms: float


@dataclass(frozen=True)
class DedupSummary:
    """Intra-run read deduplication and write invalidation metrics."""

    read_calls: int
    dedup_hits: int
    dedup_misses: int
    shadow_duplicate_reads: int
    cache_invalidations: int


@dataclass(frozen=True)
class RunReport:
    """Complete deterministic telemetry snapshot for a Run / AsyncRun."""

    session_id: str | None
    run_id: str
    shadow: bool
    turns: int
    tool_calls: int
    estimated: EstimatedSavings
    provider_usage: ProviderUsageSummary
    latency_ms: LatencyBreakdown
    dedup: DedupSummary
    fallback_count: int
    verification_skipped_count: int
    prefix_hash: str | None = None
    static_prefix_ratio: float | None = None
    cache_warnings: list[CacheLintWarning] = field(default_factory=list)
    unrecognized_usage_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize RunReport to a JSON-friendly dictionary."""
        return asdict(self)
