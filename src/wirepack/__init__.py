"""wirepack: Zero-dependency GenAI wire compaction and prompt-cache optimization."""

from __future__ import annotations

from wirepack.cache.prefix import PromptBuilder, assemble_prompt, lint_static_blocks
from wirepack.codec.input import parse_json, serialize_json, shape_input, strip_wire_clutter
from wirepack.codec.output import (
    OutputKeyMap,
    RehydrateResult,
    build_key_map,
    build_output_instruction,
    compact_keys,
    expand_keys,
    rehydrate,
    rehydrate_detailed,
)
from wirepack.metrics import (
    DedupSummary,
    EstimatedSavings,
    LatencyBreakdown,
    ProviderUsageSummary,
    RunReport,
)
from wirepack.run import AsyncRun, Run
from wirepack.sieve import filter_where, group_summary, project_fields, top_k
from wirepack.types import (
    BudgetExceededError,
    CacheLintWarning,
    DefaultCharTokenizer,
    FieldContract,
    PaginationInfo,
    PromptResult,
    RehydrationError,
    ShapedPayload,
    Tokenizer,
    TriState,
    UsageRecord,
    WirepackError,
)

__version__ = "0.1.1"

__all__ = [
    "AsyncRun",
    "BudgetExceededError",
    "CacheLintWarning",
    "DedupSummary",
    "DefaultCharTokenizer",
    "EstimatedSavings",
    "FieldContract",
    "LatencyBreakdown",
    "OutputKeyMap",
    "PaginationInfo",
    "PromptBuilder",
    "PromptResult",
    "ProviderUsageSummary",
    "RehydrateResult",
    "RehydrationError",
    "Run",
    "RunReport",
    "ShapedPayload",
    "Tokenizer",
    "TriState",
    "UsageRecord",
    "WirepackError",
    "__version__",
    "assemble_prompt",
    "build_key_map",
    "build_output_instruction",
    "compact_keys",
    "expand_keys",
    "filter_where",
    "group_summary",
    "lint_static_blocks",
    "parse_json",
    "project_fields",
    "rehydrate",
    "rehydrate_detailed",
    "serialize_json",
    "shape_input",
    "strip_wire_clutter",
    "top_k",
]
