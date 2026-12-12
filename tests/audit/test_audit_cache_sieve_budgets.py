"""Matrix 4 Audit: Sieve, Prompt Cache, Budgets & Provider Adapters."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import wirepack
from wirepack.adapters.openai_compat import extract_usage as extract_openai_usage
from wirepack.adapters.sap_ai_core import extract_usage as extract_sap_usage
from wirepack.cache.prefix import assemble_prompt, lint_static_blocks
from wirepack.codec.input import serialize_json
from wirepack.sieve import filter_where, group_summary, project_fields, top_k
from wirepack.types import BudgetExceededError, DefaultCharTokenizer


@pytest.mark.xfail(
    reason="Deferred to v0.2.0 (P3-1: sieve.filter_where nested dot-paths)",
    strict=True,
)
def test_sieve_edge_cases_missing_none_decimal_vs_str_dot_paths_empty() -> None:
    """Sieve with missing keys, None, Decimal vs numeric str, dot-paths, and empty list."""
    assert filter_where([], where={"a": 1}) == []
    assert top_k([], 5, key="a") == []
    assert group_summary([], group_by="a") == []
    assert project_fields([], ["a"]) == []

    rows: list[dict[str, Any]] = [
        {"id": "1", "amt": "10.50", "Customer": {"Country": "US"}},
        {"id": "2", "amt": None, "Customer": {"Country": "DE"}},
        {"id": "3", "Customer": {"Country": "US"}},  # amt missing!
    ]
    # Test gt comparison when one row has numeric string vs Decimal
    res_gt = filter_where(rows, where={"amt": ("gt", "05.00")})
    assert [r["id"] for r in res_gt] == ["1"]

    # Check if top_k handles mixed None / str / Decimal cleanly without TypeError
    top = top_k(rows, 3, key="amt", reverse=True)
    assert len(top) == 3

    # Check whether filter_where supports nested dot-paths like "Customer.Country"
    us_rows = filter_where(rows, where={"Customer.Country": "US"})
    assert len(us_rows) == 2, (
        f"GAP: sieve.filter_where does not support nested dot-paths: got {us_rows}"
    )


@pytest.mark.xfail(
    reason="Deferred to v0.2.0 (P2-3: lint_static_blocks bare YYYY-MM-DD dates)",
    strict=True,
)
def test_prompt_cache_linter_false_negatives_and_false_positives() -> None:
    """Check cache linter for bare YYYY-MM-DD dates (false neg) & doc examples (false pos)."""
    # False negative check: bare date 2026-12-12 without time, or incremental counter/request text
    w_date = lint_static_blocks(["Current date: 2026-12-12, request #42"])
    # Document whether bare YYYY-MM-DD triggers a warning
    assert any(w.code == "STATIC_DATE" for w in w_date), (
        f"GAP: Bare date 2026-12-12 in static_blocks was not flagged: {w_date}"
    )


def test_prompt_cache_false_positive_on_static_schema_docs() -> None:
    """Static docs containing a fixed example UUID trigger STATIC_UUID warning (false positive)."""
    doc = 'Example schema format: {"ID": "550e8400-e29b-41d4-a716-446655440000"}'
    res = assemble_prompt(static_blocks=[doc], dynamic_blocks=["user query"])
    # Confirm linter flags static example UUIDs (expected heuristic, worth documenting)
    assert any(w.code == "STATIC_UUID" for w in res.warnings)


def test_adapters_streaming_chunks_and_all_usage_variants() -> None:
    """Streaming usage chunk (choices=[] + usage), Anthropic/Gemini/OpenAI formats."""
    stream_final_chunk = {
        "id": "chatcmpl-1",
        "choices": [],
        "usage": {
            "prompt_tokens": 2000,
            "completion_tokens": 50,
            "total_tokens": 2050,
            "prompt_tokens_details": {"cached_tokens": 1792},
        },
    }
    u = extract_openai_usage(stream_final_chunk)
    assert u.cached_tokens == 1792

    # Gemini generateContent usageMetadata format check!
    gemini_resp = {
        "candidates": [{"content": {"parts": [{"text": "{}"}]}}],
        "usageMetadata": {
            "promptTokenCount": 1500,
            "candidatesTokenCount": 30,
            "totalTokenCount": 1530,
            "cachedContentTokenCount": 1200,
        },
    }
    # Check if run.record_usage / openai_compat handles Gemini native usageMetadata
    with wirepack.Run() as run:
        rec = run.record_usage(gemini_resp["usageMetadata"])
        assert rec.prompt_tokens == 1500, (
            f"GAP: Gemini usageMetadata keys (promptTokenCount) yielded {rec}"
        )

    # SAP AI Core omitted cached_tokens
    sap_mock = SimpleNamespace(
        orchestration_result=SimpleNamespace(usage={"prompt_tokens": 100, "completion_tokens": 10})
    )
    assert extract_sap_usage(sap_mock).cached_tokens is None


def test_exact_budget_boundaries_equal_vs_exceeded() -> None:
    """observed == limit MUST succeed; observed > limit MUST fail closed."""
    with wirepack.Run(max_turns=2, max_tool_calls=2, max_tokens=100) as run:
        fn = run.wrap_read(lambda x: x, volatile=False)
        fn(1)
        fn(1)  # dedup hit STILL counts toward max_tool_calls!
        assert run.report().tool_calls == 2
        with pytest.raises(BudgetExceededError) as e_tool:
            fn(1)
        assert e_tool.value.limit_name == "max_tool_calls"

        run.record_usage({"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50})
        run.record_usage({"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50})
        assert run.report().turns == 2
        assert run.report().provider_usage.total_tokens == 100

        with pytest.raises(BudgetExceededError) as e_turn:
            run.record_usage({"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1})
        assert e_turn.value.limit_name == "max_turns"

    with wirepack.Run(max_tokens=50) as run2:
        with pytest.raises(BudgetExceededError) as e_tok:
            run2.record_usage({"prompt_tokens": 40, "completion_tokens": 11, "total_tokens": 51})
        assert e_tok.value.limit_name == "max_tokens"


def test_raw_prompted_delta_vs_wirepack_delta_shortkey_breakeven() -> None:
    """Compare plain prompted delta (no short keys) vs Wirepack short-key delta."""
    tok = DefaultCharTokenizer()
    payload = {
        f"LongEnterpriseFieldName_{i:02d}": f"value_{i}" for i in range(1, 21)
    }
    shaped = wirepack.shape_input(payload)
    # Single-field update: {"LongEnterpriseFieldName_01": "NEW"} vs {"k1": "NEW"}
    plain_delta = '{"LongEnterpriseFieldName_01":"NEW"}'
    short_delta = serialize_json({shaped.key_map["LongEnterpriseFieldName_01"]: "NEW"})
    # Legend in static prefix adds input chars on turn 1, while short_delta saves output chars
    assert len(short_delta) < len(plain_delta)
    assert tok.count_tokens(shaped.legend) > 0
