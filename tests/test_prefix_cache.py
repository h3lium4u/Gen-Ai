from __future__ import annotations

from wirepack.cache.prefix import PromptBuilder, assemble_prompt, lint_static_blocks


def test_randomized_dict_key_order_yields_identical_prefix_hash() -> None:
    schema_a = {
        "zebra": {"nested_b": 2, "nested_a": 1},
        "alpha": "first",
        "middle": ["x", "y"],
    }
    schema_b = {
        "middle": ["x", "y"],
        "alpha": "first",
        "zebra": {"nested_a": 1, "nested_b": 2},
    }

    p1 = assemble_prompt(
        static_blocks=["System prompt", schema_a],
        dynamic_blocks=[{"session_id": "s1", "msg": "hi"}],
    )
    p2 = assemble_prompt(
        static_blocks=["System prompt", schema_b],
        dynamic_blocks=[{"session_id": "s2", "msg": "bye"}],
    )
    assert p1.static_prefix == p2.static_prefix
    assert p1.prefix_hash == p2.prefix_hash
    assert 0.0 < p1.static_prefix_ratio < 1.0
    assert p1.warnings == []


def test_cache_break_linter_detects_uuid_timestamp_and_session_id() -> None:
    p = assemble_prompt(
        static_blocks=[
            "Request 550e8400-e29b-41d4-a716-446655440000 at 2024-05-01T12:00:00Z",
            {"session_id": "sess-999", "epoch": 1700000000},
        ],
        dynamic_blocks=["user question"],
    )
    codes = {w.code for w in p.warnings}
    assert "STATIC_UUID" in codes
    assert "STATIC_TIMESTAMP" in codes
    assert "STATIC_DYNAMIC_KEY" in codes
    assert "STATIC_EPOCH_TS" in codes


def test_provider_anthropic_cache_control_and_builder() -> None:
    builder = PromptBuilder(
        static_blocks=["Frozen instructions"],
        provider="anthropic",
    )
    res = builder.build(dynamic_blocks=["Current query"])
    sys_msg = res.messages[0]
    assert sys_msg["role"] == "system"
    assert sys_msg["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert res.messages[1] == {"role": "user", "content": "Current query"}


def test_lint_static_blocks_detects_non_deterministic_set() -> None:
    warnings = lint_static_blocks([{"bad_set": {1, 2, 3}}])
    assert any(w.code == "NON_DETERMINISTIC_TYPE" for w in warnings)
