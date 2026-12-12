from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from wirepack.codec.input import parse_json, shape_input, strip_wire_clutter
from wirepack.codec.output import (
    build_key_map,
    build_output_instruction,
    compact_keys,
    expand_keys,
    rehydrate,
    rehydrate_detailed,
)
from wirepack.types import RehydrationError

FIXTURES = Path(__file__).parent / "fixtures"


def test_deterministic_short_key_mapping_across_shuffled_orders() -> None:
    d1 = {
        "SalesOrganization": "1010",
        "CustomerPurchaseOrderDate": "2024-01-01",
        "OverallSDProcessStatus": "B",
        "TransactionCurrency": "USD",
        "DistributionChannel": "10",
        "IncotermsClassification": "FOB",
    }
    d2 = {k: d1[k] for k in reversed(list(d1.keys()))}

    km1 = build_key_map(d1)
    km2 = build_key_map(d2)
    assert km1.key_map == km2.key_map
    assert km1.legend == km2.legend
    assert km1.skipped_by_breakeven is False
    # Alphabetically first key gets k1
    assert km1.key_map["CustomerPurchaseOrderDate"] == "k1"


def test_alias_collision_avoidance() -> None:
    sample = {
        "k1": "existing",
        "CustomerPurchaseOrderDate": "2024-01-01",
        "OverallSDProcessStatus": "A",
        "SalesOrganization": "1010",
        "TransactionCurrency": "USD",
        "DistributionChannel": "10",
    }
    km = build_key_map(sample, force=True)
    # "k1" already exists in original keys, so aliases skip "k1"
    assert "k1" not in km.reverse_key_map
    assert set(km.key_map.values()).isdisjoint(set(sample.keys()))


def test_tiny_two_field_payload_trips_breakeven_guard() -> None:
    tiny = {"id": "1", "ok": True}
    km = build_key_map(tiny)
    assert km.skipped_by_breakeven is True
    assert km.key_map == {}
    assert km.legend == ""

    tiny2 = {"status": "OPEN", "qty": 2}
    km2 = build_key_map(tiny2)
    assert km2.skipped_by_breakeven is True
    assert km2.key_map == {}


def test_focus_carry_through_with_extra_custom_fields_and_types() -> None:
    raw = parse_json((FIXTURES / "odata_v2_sales_order.json").read_text(encoding="utf-8"))
    for idx in range(1, 11):
        raw["d"]["results"][0][f"ZZ_Custom{idx}"] = f"custom-{idx}"
        raw["d"]["results"][1][f"ZZ_Custom{idx}"] = f"custom2-{idx}"

    shaped = shape_input(
        raw,
        focus_fields=["SalesOrder", "TotalNetAmount", "OverallSDProcessStatus"],
    )
    # Simulate LLM returning compact JSON (using shaped.key_map if active)
    llm_rows = [
        {
            "SalesOrder": "0000012345",
            "TotalNetAmount": "12500.50",
            "OverallSDProcessStatus": "C",
        },
        {
            "SalesOrder": "0000012346",
            "TotalNetAmount": "450.00",
            "OverallSDProcessStatus": "B",
        },
    ]
    compact_llm = compact_keys(llm_rows, shaped.key_map)
    llm_text = f"```json\n{json.dumps(compact_llm)}\n```"

    restored = rehydrate(llm_text, shaped)
    assert isinstance(restored, list)
    assert len(restored) == 2
    assert restored[0]["SalesOrder"] == "0000012345"
    assert isinstance(restored[0]["SalesOrder"], str)
    assert restored[0]["TotalNetAmount"] == "12500.50"
    assert restored[0]["OverallSDProcessStatus"] == "C"
    # All 10 unexpected custom fields and other 70+ ERP fields preserved!
    assert restored[0]["ZZ_Custom10"] == "custom-10"
    assert restored[1]["ZZ_Custom1"] == "custom2-1"
    assert restored[0]["DeliveryBlockReason"] is None
    assert restored[0]["SDDocumentReason"] == ""


def test_delta_mode_dict_and_list_patching() -> None:
    raw = parse_json((FIXTURES / "rest_hateoas_orders.json").read_text(encoding="utf-8"))
    cleaned, _ = strip_wire_clutter(raw)
    orders = cleaned["orders"]
    shaped = shape_input(orders, id_field="order_id")

    # LLM returns delta keyed by order_id using short keys when active
    delta_payload = {
        "00000991": {"status": "APPROVED", "failure_reason": "CLEARED"},
        "00000993": {"status": "RETRY", "memo": None},
    }
    compact_delta = {k: compact_keys(v, shaped.key_map) for k, v in delta_payload.items()}
    restored = rehydrate(json.dumps(compact_delta), shaped, mode="delta")

    assert restored[0]["order_id"] == "00000991"
    assert restored[0]["status"] == "APPROVED"
    assert restored[0]["failure_reason"] == "CLEARED"
    assert restored[0]["amount"] == "12.50"  # untouched preserved
    assert restored[0]["sequence_num"] == 9007199254740995
    assert restored[2]["status"] == "RETRY"
    assert restored[2]["memo"] is None  # explicit null applied
    assert "failure_reason" not in restored[2]  # absent stays absent!


def test_rehydrate_decimal_leading_zero_and_date_reverse() -> None:
    payload = [
        {
            "SalesOrder": "0000012345",
            "Amount": "12.50",
            "Fee": Decimal("1.25"),
            "Created": "/Date(1700000000000+0120)/",
        },
        {
            "SalesOrder": "0000012346",
            "Amount": "0.000",
            "Fee": Decimal("0.50"),
            "Created": "/Date(1700086400000)/",
        },
        {
            "SalesOrder": "0000012347",
            "Amount": "-199.95",
            "Fee": Decimal("2.00"),
            "Created": "/Date(1700086400000)/",
        },
    ]
    shaped = shape_input(payload, normalize_dates=True)
    iso_date = next(iter(shaped.date_reverse_map.keys()))
    orig_date = shaped.date_reverse_map[iso_date]

    llm_out = json.dumps(
        [
            {"SalesOrder": "0000012345", "Amount": "12.50", "Fee": 1.25, "Created": iso_date},
        ]
    )
    restored = rehydrate(llm_out, shaped)
    assert restored[0]["SalesOrder"] == "0000012345"
    assert isinstance(restored[0]["SalesOrder"], str)
    assert restored[0]["Amount"] == "12.50"
    assert isinstance(restored[0]["Fee"], Decimal)
    assert restored[0]["Fee"] == Decimal("1.25")
    assert restored[0]["Created"] == orig_date


def test_rehydrate_fail_open_vs_strict() -> None:
    res = rehydrate_detailed("not valid json {{{", strict=False)
    assert res.fallback_used is True
    assert res.value == "not valid json {{{"

    with pytest.raises(RehydrationError):
        rehydrate_detailed("not valid json {{{", strict=True)


def test_expand_keys_and_instruction_builder() -> None:
    km = build_key_map(
        {
            "CustomerPurchaseOrderDate": "2024-01-01",
            "OverallSDProcessStatus": "A",
            "SalesOrganization": "1010",
            "TransactionCurrency": "USD",
            "DistributionChannel": "10",
        }
    )
    instr = build_output_instruction(km, mode="delta", id_field="SalesOrder")
    assert "KEYMAP:" in instr
    assert "SalesOrder" in instr
    obj: dict[str, Any] = {km.key_map["SalesOrganization"]: "1010"}
    assert expand_keys(obj, km.reverse_key_map) == {"SalesOrganization": "1010"}
