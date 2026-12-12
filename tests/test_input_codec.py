from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from wirepack.codec.input import (
    decode_tabular,
    parse_json,
    shape_input,
    strip_wire_clutter,
)
from wirepack.codec.schema import (
    extract_fields_from_csn,
    extract_fields_from_json_schema,
    extract_fields_from_sample,
    inspect_shape,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _load_fixture(name: str) -> Any:
    return parse_json((FIXTURES / name).read_text(encoding="utf-8"))


def test_odata_v2_wire_stripper_and_pagination() -> None:
    raw = _load_fixture("odata_v2_sales_order.json")
    cleaned, pagination = strip_wire_clutter(raw)
    assert isinstance(cleaned, list)
    assert len(cleaned) == 2
    assert "__metadata" not in cleaned[0]
    assert "to_Partner" not in cleaned[0]  # deferred stub removed
    assert isinstance(cleaned[0]["ToItems"], list)
    assert "__metadata" not in cleaned[0]["ToItems"][0]
    assert pagination.truncated == "true"
    assert pagination.total == 4
    assert pagination.next_token is not None


def test_odata_v4_wire_stripper_etag_toggle() -> None:
    raw = _load_fixture("odata_v4_cap_service.json")
    cleaned_default, pag = strip_wire_clutter(raw)
    assert isinstance(cleaned_default, list)
    assert len(cleaned_default) == 3
    assert "@odata.etag" not in cleaned_default[0]
    assert "@odata.type" not in cleaned_default[0]
    assert "@odata.id" not in cleaned_default[0]["Customer"]
    assert pag.truncated == "false"
    assert pag.total == 3

    cleaned_etag, _ = strip_wire_clutter(raw, keep_etag=True)
    assert cleaned_etag[0]["@odata.etag"] == 'W/"etag-101"'


def test_pagination_never_falsely_claims_false() -> None:
    _, pag = strip_wire_clutter({"items": [{"id": "1"}, {"id": "2"}]})
    assert pag.truncated == "unknown"
    assert pag.total is None


def test_wide_80_column_falls_back_from_tabular_to_compact_json() -> None:
    raw = _load_fixture("odata_v2_sales_order.json")
    # Build 4 flat wide rows (80 cols) so min_table_rows=3 is satisfied
    cleaned, _ = strip_wire_clutter(raw)
    flat_rows = []
    for i in range(4):
        row = {k: v for k, v in cleaned[i % 2].items() if k != "ToItems"}
        flat_rows.append(row)
    analysis = inspect_shape(flat_rows)
    assert analysis.shape == "compact_json"
    assert analysis.col_count > 15

    shaped = shape_input(flat_rows)
    assert shaped.shape == "compact_json"
    assert shaped.verified is True
    assert shaped.fallback_used is False


def test_narrow_uniform_rest_uses_tabular_and_preserves_types() -> None:
    raw = _load_fixture("rest_hateoas_orders.json")
    # Extract orders list (4 uniform scalar rows, <= 15 cols after stripping _links)
    cleaned, _ = strip_wire_clutter(raw)
    rows = cleaned["orders"]
    shaped = shape_input(rows)
    assert shaped.shape == "tabular"
    assert shaped.verified is True
    decoded = decode_tabular(shaped.payload)
    assert decoded[0]["order_id"] == "00000991"
    assert isinstance(decoded[0]["order_id"], str)
    assert decoded[0]["external_txn_id"] == "9007199254740993"
    assert decoded[0]["sequence_num"] == 9007199254740995
    assert isinstance(decoded[0]["sequence_num"], int)
    assert decoded[0]["amount"] == "12.50"
    assert decoded[0]["fee"] == Decimal("1.25")
    assert decoded[0]["memo"] == ""
    assert decoded[0]["failure_reason"] is None
    assert "failure_reason" not in decoded[2]  # absent stays absent!


def test_adversarial_strings_tabular_roundtrip() -> None:
    raw = (FIXTURES / "adversarial_strings.json").read_text(encoding="utf-8")
    shaped = shape_input(raw)
    assert shaped.shape == "tabular"
    assert shaped.verified is True
    assert shaped.fallback_used is False
    decoded = decode_tabular(shaped.payload)
    expected = parse_json(raw)
    assert decoded == expected


def test_odata_v2_date_normalization_reversible() -> None:
    payload = {
        "d": {
            "results": [
                {"ID": "1", "Created": "/Date(1700000000000+0120)/", "Dur": "P1DT2H30M"},
                {"ID": "2", "Created": "/Date(1700086400000)/", "Dur": "PT45M"},
                {"ID": "3", "Created": "/Date(-62135596800000)/", "Dur": "P2W"},
            ]
        }
    }
    shaped = shape_input(payload, normalize_dates=True)
    assert shaped.shape == "tabular"
    assert shaped.verified is True
    assert "/Date(" not in shaped.payload
    assert "2023-11-" in shaped.payload
    assert shaped.date_reverse_map["dur:1d 2h 30m"] == "P1DT2H30M"
    assert any(v == "/Date(1700000000000+0120)/" for v in shaped.date_reverse_map.values())


def test_dynamic_extra_fields_zero_config_and_focus_carry_through() -> None:
    raw = _load_fixture("odata_v2_sales_order.json")
    # Add 10 unexpected custom fields
    for idx in range(1, 11):
        raw["d"]["results"][0][f"ZZ_Custom{idx}"] = f"val-{idx}"
        raw["d"]["results"][1][f"ZZ_Custom{idx}"] = f"val2-{idx}"

    zero_cfg = shape_input(raw)
    assert zero_cfg.verified is True
    assert "ZZ_Custom10" in zero_cfg.payload

    focused = shape_input(
        raw,
        focus_fields=["SalesOrder", "TotalNetAmount", "OverallSDProcessStatus"],
    )
    assert focused.verified is True
    assert "ZZ_Custom10" not in focused.payload
    assert isinstance(focused.parked_fields, list)
    assert focused.parked_fields[0]["ZZ_Custom10"] == "val-10"
    assert focused.parked_fields[1]["ZZ_Custom1"] == "val2-1"


def test_oversized_payload_skips_verification_without_fallback() -> None:
    rows = [{"id": f"{i:05d}", "note": "x" * 200} for i in range(50)]
    shaped = shape_input(rows, max_verify_bytes=512)
    assert shaped.shape == "tabular"
    assert shaped.verification_skipped is True
    assert shaped.verified is False
    assert shaped.fallback_used is False


def test_fail_open_on_unsupported_type() -> None:
    bad_payload = {"bad_set": {1, 2, 3}, "ok": "hello"}
    shaped = shape_input(bad_payload)
    assert shaped.fallback_used is True
    assert shaped.shape == "passthrough"
    assert shaped.payload is bad_payload


def test_non_json_passthrough() -> None:
    text = "plain unstructured log line"
    shaped = shape_input(text)
    assert shaped.shape == "passthrough"
    assert shaped.payload == text


def test_schema_extractors_csn_and_json_schema() -> None:
    csn = json.loads((FIXTURES / "sample_csn.json").read_text(encoding="utf-8"))
    extracted = extract_fields_from_csn(csn, "OrderService.Orders")
    assert "OrderService.Orders" in extracted
    assert extracted["OrderService.Orders"]["totalAmount"]["type"] == "cds.Decimal"
    assert extracted["OrderService.Orders"]["ID"]["key"] is True

    jschema = {
        "type": "object",
        "properties": {
            "orderId": {"type": "string"},
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
                },
            },
        },
    }
    jfields = extract_fields_from_json_schema(jschema)
    assert jfields == {"items": "array", "orderId": "string", "qty": "integer", "sku": "string"}
    assert extract_fields_from_sample({"b": 1, "a": {"c": 2}}) == ["a", "b", "c"]
