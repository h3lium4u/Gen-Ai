"""Suite 1: Regression tests for the 4 deferred v0.1.x backlog items (P2-1, P2-3, P3-1, P3-2)."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import wirepack
from wirepack.cache.prefix import PromptBuilder, assemble_prompt, lint_static_blocks
from wirepack.codec.input import shape_input, strip_wire_clutter
from wirepack.codec.output import build_key_map
from wirepack.sieve import filter_where, group_summary, top_k


def test_p2_1_append_only_pinned_key_map_rollout() -> None:
    """Adding AA_NewField and ZZ_Custom keeps pinned aliases, legend prefix, and retired slots."""
    base = {
        "CustomerName": "Acme Corp",
        "OrderIdentifier": "001",
        "PlantLocation": "1010",
        "ProcessStatus": "OPEN",
    }
    km1 = build_key_map(base, force=True)
    snap = km1.snapshot()
    assert snap["CustomerName"] == "k1"

    # Rollout: insert AA_NewField (before C), retire PlantLocation, append ZZ_CustomField
    rolled = {
        "AA_NewField": "new_early",
        "CustomerName": "Acme Corp",
        "OrderIdentifier": "001",
        "ProcessStatus": "OPEN",
        "ZZ_CustomField": "extra",
    }
    km2 = build_key_map(rolled, force=True, previous=snap)
    assert km2.key_map["CustomerName"] == "k1"
    assert km2.key_map["OrderIdentifier"] == "k2"
    assert km2.key_map["ProcessStatus"] == "k4"
    # k3 (PlantLocation) is retired and MUST NOT be reused
    assert "k3" not in km2.reverse_key_map
    assert km2.key_map["AA_NewField"] == "k5"
    assert km2.key_map["ZZ_CustomField"] == "k6"

    # Without retirement: new_legend MUST start byte-identical with old_legend
    additive = dict(base)
    additive["AA_NewField"] = "early"
    additive["ZZ_CustomField"] = "late"
    km_add = build_key_map(additive, force=True, pinned_key_map=snap)
    assert km_add.legend.startswith(km1.legend)

    # Same prefix_hash contribution for unchanged blocks via shape_input(pinned_key_map=...)
    s1 = shape_input([base] * 3)
    s2 = shape_input([additive] * 3, pinned_key_map=s1.key_map)
    assert s2.key_map["CustomerName"] == s1.key_map["CustomerName"]
    assert s2.legend.startswith(s1.legend)


def test_p2_3_bare_date_linter_code_span_uuid_and_ignores() -> None:
    """Validate bare YYYY-MM-DD warnings, invalid date ignore, code-span & placeholder UUIDs."""
    # 1. Contextual current date vs generic date vs invalid date + full ISO no-double-warn
    w_cur = lint_static_blocks(["Current date: 2026-12-12, see 2026-99-99"])
    assert [w.code for w in w_cur] == ["STATIC_CURRENT_DATE"]
    assert w_cur[0].sample == "2026-12-12"

    w_gen = lint_static_blocks(["Released 2023-01-05 for schema v1"])
    assert [w.code for w in w_gen] == ["STATIC_DATE"]

    w_iso = lint_static_blocks(["Created at 2026-12-12T10:20:30Z"])
    assert [w.code for w in w_iso] == ["STATIC_TIMESTAMP"]

    # 2. Placeholder UUIDs & fenced/inline code spans suppressed; real prose UUID flagged
    static_doc = (
        "Example nil UUID 00000000-0000-0000-0000-000000000000 and RFC "
        "123e4567-e89b-12d3-a456-426614174000.\n"
        "Inline code `550e8400-e29b-41d4-a716-446655440000` and fenced:\n"
        "```json\n{\"id\": \"6ba7b810-9dad-11d1-80b4-00c04fd430c8\"}\n```"
    )
    assert lint_static_blocks([static_doc]) == []

    real_uuid = "Active session 7c9e6679-7425-40de-944b-e07fc1f90ae7"
    assert [w.code for w in lint_static_blocks([real_uuid])] == ["STATIC_UUID"]

    # 3. lint_ignore & allow_patterns wired through assemble_prompt, PromptBuilder, and Run
    p_ign = assemble_prompt(
        static_blocks=["Released 2023-01-05"],
        dynamic_blocks=["q"],
        lint_ignore={"STATIC_DATE"},
    )
    assert p_ign.warnings == []

    pb = PromptBuilder(
        static_blocks=["Tenant UUID 7c9e6679-7425-40de-944b-e07fc1f90ae7"],
        allow_patterns=[r"7c9e6679-.*"],
    )
    assert pb.build(["q"]).warnings == []

    with wirepack.Run() as run:
        pr = run.build_prompt(
            static_blocks=["Today is 2026-12-12"],
            dynamic_blocks=["hi"],
            lint_ignore=("STATIC_CURRENT_DATE",),
        )
        assert pr.warnings == []


def test_p3_1_sieve_dot_paths_list_index_literal_priority_and_missing_sentinel() -> None:
    """Test nested dict dot-paths, ASCII list indices, literal priority, and missing != None."""
    rows: list[dict[str, Any]] = [
        {
            "id": "1",
            "Customer": {"Country": "US", "Tier": "GOLD"},
            "Items": [{"Qty": Decimal("2.00")}, {"Qty": Decimal("5.00")}],
            "a.b": "literal_wins",
            "a": {"b": "nested_loses"},
            "opt": None,
        },
        {
            "id": "2",
            "Customer": {"Country": "DE", "Tier": "SILVER"},
            "Items": [{"Qty": Decimal("10.00")}],
            # "opt" is deliberately missing!
        },
        {
            "id": "3",
            "Customer": {"Country": "US", "Tier": "GOLD"},
            "Items": [],
            "opt": None,
        },
    ]

    # Literal dotted key beats nested dict traversal
    assert [r["id"] for r in filter_where(rows, where={"a.b": "literal_wins"})] == ["1"]

    # List index resolution
    assert [r["id"] for r in filter_where(rows, where={"Items.1.Qty": Decimal("5")})] == ["1"]

    # Missing sentinel MUST NEVER match None
    opt_none = filter_where(rows, where={"opt": None})
    assert [r["id"] for r in opt_none] == ["1", "3"]

    # top_k and group_summary with nested dot-paths + Decimal preservation
    top_items = top_k(rows, 2, key="Items.0.Qty", reverse=True)
    assert top_items[0]["id"] == "2"

    grouped = group_summary(
        rows,
        group_by="Customer.Country",
        aggregations={"sum_first": ("sum", "Items.0.Qty"), "cnt": ("count", "opt")},
    )
    by_country = {g["Customer.Country"]: g for g in grouped}
    assert by_country["US"]["sum_first"] == Decimal("2.00")
    assert by_country["DE"]["sum_first"] == Decimal("10.00")
    # Row 2 missing "opt", rows 1 & 3 have "opt": None -> count == 0
    assert by_country["US"]["cnt"] == 0


def test_p3_2_rest_multi_list_honest_pagination() -> None:
    """Multi-list REST envelopes use convention/items_key and stay unknown when ambiguous."""
    # 1. Convention key ("items") beats second list ("facets")
    _, p1 = strip_wire_clutter(
        {"items": [{"a": 1}], "facets": [{"k": "f"}, {"k": "g"}], "total": 5}
    )
    assert p1.truncated == "true"
    assert p1.source_key == "items"

    # 2. Ambiguous non-convention multi-list stays "unknown" without explicit items_key
    ambig = {"orders": [{"a": 1}], "customers": [{"b": 2}], "total": 5}
    _, p2 = strip_wire_clutter(ambig)
    assert p2.truncated == "unknown"
    assert p2.source_key is None

    # 3. Explicit items_key resolves ambiguity cleanly
    _, p3 = strip_wire_clutter(ambig, items_key="orders")
    assert p3.truncated == "true"
    assert p3.source_key == "orders"

    # 4. Contradictory two convention keys ("items" and "records") -> stay "unknown"
    _, p4 = strip_wire_clutter({"items": [{"a": 1}], "records": [{"b": 2}], "total": 5})
    assert p4.truncated == "unknown"

    # 5. row_count > total MUST stay "unknown" rather than falsely claiming "false"
    _, p5 = strip_wire_clutter({"items": [{"a": 1}, {"a": 2}, {"a": 3}], "total": 2})
    assert p5.truncated == "unknown"
