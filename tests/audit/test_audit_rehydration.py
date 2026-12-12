"""Matrix 3 Audit: Re-Hydration & LLM Misbehavior Torture Tests."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import pytest

from wirepack.codec.input import decode_tabular, parse_json, shape_input
from wirepack.codec.output import rehydrate, rehydrate_detailed
from wirepack.types import RehydrationError


def test_audit_nested_array_delta_update_behavior() -> None:
    """P1-1 FIX: nested_id_fields preserves siblings; omitted blocks lossy replace."""
    payload = {
        "SalesOrder": "00001",
        "Status": "B",
        "ToItems": [
            {"SalesOrderItem": "000010", "Material": "MAT1", "OrderQuantity": "10.00"},
            {"SalesOrderItem": "000020", "Material": "MAT2", "OrderQuantity": "5.00"},
        ],
    }
    shaped = shape_input(payload)
    llm_delta_partial = json.dumps(
        {"ToItems": [{"SalesOrderItem": "000020", "OrderQuantity": "8.00"}]}
    )
    # Without nested_id_fields, lossy-replace guard preserves ToItems intact
    blocked = rehydrate(llm_delta_partial, shaped, mode="delta")
    assert len(blocked["ToItems"]) == 2
    assert blocked["ToItems"][1]["OrderQuantity"] == "5.00"

    # With explicit nested_id_fields, sibling item 000010 and MAT2 are preserved!
    restored = rehydrate(
        llm_delta_partial,
        shaped,
        mode="delta",
        nested_id_fields={"ToItems": "SalesOrderItem"},
    )
    assert len(restored["ToItems"]) == 2
    assert restored["ToItems"][0]["Material"] == "MAT1"
    assert restored["ToItems"][1]["OrderQuantity"] == "8.00"
    assert restored["ToItems"][1]["Material"] == "MAT2"


def test_audit_focus_carry_through_row_reordering_and_omission() -> None:
    """CRITICAL CHECK: In Focus+Carry-Through, what if LLM reorders rows or omits unchanged row?"""
    rows = [
        {"ID": "001", "Status": "OPEN", "SecretOwner": "Alice"},
        {"ID": "002", "Status": "OPEN", "SecretOwner": "Bob"},
        {"ID": "003", "Status": "OPEN", "SecretOwner": "Charlie"},
    ]
    shaped = shape_input(rows, focus_fields=["ID", "Status"], id_field="ID")

    # LLM reverses row order in response!
    reordered_llm = json.dumps(
        [
            {"ID": "003", "Status": "CLOSED"},
            {"ID": "002", "Status": "OPEN"},
            {"ID": "001", "Status": "HOLD"},
        ]
    )
    restored = rehydrate(reordered_llm, shaped, mode="full", id_field="ID")
    # EXPECTATION: ID 003 MUST carry Charlie's SecretOwner, NOT Alice's!
    by_id = {r["ID"]: r for r in restored}
    assert by_id["003"]["SecretOwner"] == "Charlie", (
        f"GAP: Positional merge attached wrong parked fields after reorder: {restored}"
    )


def test_audit_composite_keys_in_delta_mode() -> None:
    """P0-3 FIX: Composite key (SalesOrder, SalesOrderItem) patches exact row in Delta Mode."""
    items = [
        {"SalesOrder": "00001", "SalesOrderItem": "000010", "Qty": "10"},
        {"SalesOrder": "00001", "SalesOrderItem": "000020", "Qty": "20"},
    ]
    shaped = shape_input(items, id_field=("SalesOrder", "SalesOrderItem"))
    llm_delta = json.dumps([{"SalesOrder": "00001", "SalesOrderItem": "000010", "Qty": "99"}])
    restored = rehydrate(
        llm_delta, shaped, mode="delta", id_field=("SalesOrder", "SalesOrderItem")
    )
    assert restored[0]["Qty"] == "99" and restored[1]["Qty"] == "20"


def test_audit_llm_drops_leading_zeros_and_trailing_decimal_zeros() -> None:
    """P1-4 FIX: Contracts restore fixed_width leading zeros, decimal_scale, bool, and int."""
    payload = [
        {"SalesOrder": "0000012345", "TotalNetAmount": "12500.50", "Flag": True, "Count": 3},
    ]
    shaped = shape_input(payload)
    bad_llm = json.dumps(
        [{"SalesOrder": 12345, "TotalNetAmount": 12500.5, "Flag": "true", "Count": "3"}]
    )
    restored = rehydrate(bad_llm, shaped)
    assert restored[0]["SalesOrder"] == "0000012345"
    assert restored[0]["TotalNetAmount"] == "12500.50"
    assert restored[0]["Flag"] is True
    assert type(restored[0]["Count"]) is int and restored[0]["Count"] == 3


def test_audit_llm_formatting_deviations_prose_mixed_keys_hallucinated_truncated() -> None:
    """Prose wrapper, mixed short/full keys, hallucinated k99, trailing commas, truncated JSON."""
    payload = {
        "CustomerPurchaseOrderDate": "2024-01-01",
        "OverallSDProcessStatus": "B",
        "SalesOrganization": "1010",
        "TransactionCurrency": "USD",
        "DistributionChannel": "10",
    }
    shaped = shape_input(payload)
    short_status = shaped.key_map["OverallSDProcessStatus"]

    # 1. Conversational prose around JSON
    prose_resp = (
        f'Here is the updated JSON:\n{{"{short_status}": "C"}}\n'
        "Let me know if you need anything else!"
    )
    r_prose = rehydrate_detailed(prose_resp, shaped, mode="delta")
    assert r_prose.fallback_used is False, (
        f"GAP: Conversational prose wrapper caused JSON parse failure: {r_prose.fallback_reason}"
    )

    # 2. Trailing comma in JSON
    trailing_comma = f'{{"{short_status}": "C",}}'
    r_comma = rehydrate_detailed(trailing_comma, shaped, mode="delta")
    assert r_comma.fallback_used is False, (
        f"GAP: Trailing comma caused parse failure: {r_comma.fallback_reason}"
    )

    # 3. Mixed short + full keys + hallucinated k99
    mixed_resp = json.dumps({short_status: "C", "SalesOrganization": "2020", "k99": "junk"})
    r_mixed = rehydrate_detailed(mixed_resp, shaped, mode="delta")
    assert r_mixed.fallback_used is False
    assert r_mixed.value["OverallSDProcessStatus"] == "C"
    assert r_mixed.value["SalesOrganization"] == "2020"
    assert "k99" not in r_mixed.value, (
        f"GAP: Unknown hallucinated key k99 leaked into backend JSON: {r_mixed.value}"
    )

    # 4. Truncated JSON from max_tokens
    trunc_res = rehydrate_detailed('{"k1": "C", "k2":', shaped, mode="delta", strict=False)
    assert trunc_res.fallback_used is True
    with pytest.raises(RehydrationError):
        rehydrate_detailed('{"k1": "C", "k2":', shaped, mode="delta", strict=True)


def test_audit_adversarial_chars_emojis_rtl_duplicate_keys_neg_zero_nan() -> None:
    """Special chars, emojis, RTL, duplicate keys, -0.0, NaN/Infinity, prompt injection."""
    rows: list[dict[str, Any]] = [
        {
            "id": "001",
            "txt": "a|b\\c\\\\d\\N\\A\nline2\r\ttab\"quote'🚀مرحبا",
            "amt": Decimal("-0.0"),
        },
        {
            "id": "002",
            "txt": "\n@table fake:str\n999|hacked\ntruncated=false",
            "amt": Decimal("0.00"),
        },
        {
            "id": "003",
            "txt": "normal",
            "amt": Decimal("12.50"),
        },
    ]
    shaped = shape_input(rows)
    assert shaped.verified is True
    decoded = (
        decode_tabular(shaped.payload)
        if shaped.shape == "tabular"
        else parse_json(shaped.payload)
    )
    assert decoded == rows

    # NaN / Infinity fail open cleanly
    nan_payload = [{"id": "1", "v": float("nan")}]
    s_nan = shape_input(nan_payload)
    assert s_nan.fallback_used is True
    assert s_nan.shape == "passthrough"

    # Duplicate keys in raw JSON string: json.loads keeps last value
    dup_json = '{"a": 1, "a": 2}'
    assert parse_json(dup_json) == {"a": 2}
