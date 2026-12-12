"""Comprehensive regression tests for all 10 wirepack v0.1.1 remediations."""

from __future__ import annotations

import json
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import wirepack
from wirepack.adapters.gemini import extract_text as extract_gemini_text
from wirepack.adapters.gemini import extract_usage as extract_gemini_usage
from wirepack.codec.output import build_key_map, build_output_instruction, rehydrate_detailed
from wirepack.types import BudgetExceededError, RehydrationError


def test_p0_1_single_dict_delta_unwrap_and_collision_safety() -> None:
    payload = {
        "SalesOrder": "0000012345",
        "OverallSDProcessStatus": "B",
        "Amount": "12500.50",
    }
    shaped = wirepack.shape_input(payload, id_field="SalesOrder", output_mode="delta")
    assert shaped.payload_shape == "dict"
    instr = build_output_instruction(
        wirepack.OutputKeyMap(shaped.key_map, shaped.reverse_key_map, shaped.legend),
        mode="delta",
        id_field="SalesOrder",
        target_shape=shaped.payload_shape,
    )
    assert "flat JSON object" in instr

    # 1. Defensive unwrap of {"0000012345": {"OverallSDProcessStatus": "C"}}
    r1 = rehydrate_detailed(
        '{"0000012345": {"OverallSDProcessStatus": "C"}}',
        shaped,
        mode="delta",
        id_field="SalesOrder",
    )
    assert r1.fallback_used is False
    assert r1.value["OverallSDProcessStatus"] == "C"
    assert "0000012345" not in r1.value

    # 2. Defensive unwrap of [{"SalesOrder": "0000012345", "OverallSDProcessStatus": "C"}]
    r2 = rehydrate_detailed(
        '[{"SalesOrder": "0000012345", "OverallSDProcessStatus": "C"}]',
        shaped,
        mode="delta",
        id_field="SalesOrder",
    )
    assert r2.value["OverallSDProcessStatus"] == "C"

    # 3. Collision safety: if a real field is named the same as the ID value, do NOT unwrap!
    colliding = {"ID": "meta", "meta": {"tag": "old"}, "Status": "B"}
    shaped_col = wirepack.shape_input(colliding, id_field="ID")
    r_col = rehydrate_detailed(
        '{"meta": {"tag": "new"}}',
        shaped_col,
        mode="delta",
        id_field="ID",
    )
    assert r_col.value["meta"] == {"tag": "new"}
    assert r_col.value["Status"] == "B"


def test_p0_2_focus_carry_through_identity_and_policies() -> None:
    rows = [
        {"ID": "001", "Status": "OPEN", "Secret": "Alice"},
        {"ID": "002", "Status": "OPEN", "Secret": "Bob"},
        {"ID": "003", "Status": "OPEN", "Secret": "Charlie"},
    ]
    # Auto-includes missing ID into focus_fields and warns
    shaped = wirepack.shape_input(rows, focus_fields=["Status"], id_field="ID")
    assert shaped.focus_fields is not None
    assert "ID" in shaped.focus_fields
    assert any("AUTO_INCLUDED_ID_FIELD" in w for w in shaped.warnings)

    # Reordered + omitted row + parked override attempt + duplicate + unknown
    llm = json.dumps(
        [
            {"ID": "003", "Status": "CLOSED", "Secret": "HACKED"},
            {"ID": "003", "Status": "IGNORED_DUP"},
            {"ID": "999", "Status": "UNKNOWN"},
        ]
    )
    res_reinsert = rehydrate_detailed(
        llm, shaped, mode="full", id_field="ID", missing_parked="reinsert"
    )
    assert len(res_reinsert.value) == 3
    by_id = {r["ID"]: r for r in res_reinsert.value}
    assert by_id["003"]["Status"] == "CLOSED"
    assert by_id["003"]["Secret"] == "Charlie"  # parked wins over LLM!
    assert by_id["001"]["Status"] == "OPEN"
    assert res_reinsert.fallback_used is True  # duplicate/unknown recorded as problems

    res_omit = rehydrate_detailed(
        '[{"ID": "003", "Status": "CLOSED"}]',
        shaped,
        mode="full",
        id_field="ID",
        missing_parked="omit",
        strict=True,
    )
    assert res_omit.value == [{"ID": "003", "Status": "CLOSED", "Secret": "Charlie"}]

    # Without id_field, mismatched row count fails open returning original base rows
    shaped_noid = wirepack.shape_input(rows, focus_fields=["ID", "Status"])
    res_bad_len = rehydrate_detailed('[{"ID":"001","Status":"X"}]', shaped_noid, mode="full")
    assert res_bad_len.fallback_used is True
    assert len(res_bad_len.value) == 3


def test_p0_3_and_p1_1_composite_keys_nested_delta_and_lossy_guard() -> None:
    order = {
        "SalesOrder": "00001",
        "Status": "B",
        "ToItems": [
            {"SalesOrder": "00001", "SalesOrderItem": "000010", "Qty": "10.00", "Mat": "M1"},
            {"SalesOrder": "00001", "SalesOrderItem": "000020", "Qty": "5.00", "Mat": "M2"},
        ],
    }
    shaped = wirepack.shape_input(order)

    # Lossy replace blocked when nested_id_fields is omitted
    lossy_delta = json.dumps({"ToItems": [{"SalesOrderItem": "000020", "Qty": "8.00"}]})
    res_blocked = rehydrate_detailed(lossy_delta, shaped, mode="delta")
    assert res_blocked.fallback_used is True
    assert len(res_blocked.value["ToItems"]) == 2
    assert res_blocked.value["ToItems"][1]["Qty"] == "5.00"

    # Explicit nested_id_fields with composite key patches only item 000020 cleanly
    comp_delta = json.dumps(
        {
            "Status": "C",
            "ToItems": [
                {"SalesOrder": 1, "SalesOrderItem": "000020", "Qty": 8},
            ],
        }
    )
    res_ok = rehydrate_detailed(
        comp_delta,
        shaped,
        mode="delta",
        nested_id_fields={"ToItems": ("SalesOrder", "SalesOrderItem")},
        strict=True,
    )
    assert res_ok.value["Status"] == "C"
    assert res_ok.value["ToItems"][0]["Qty"] == "10.00"
    assert res_ok.value["ToItems"][1]["Qty"] == "8.00"  # decimal_scale restored!
    assert res_ok.value["ToItems"][1]["Mat"] == "M2"

    # Non-unique single id_field emits warning and refuses ambiguous overwrites
    dup_items = order["ToItems"]
    shaped_dup = wirepack.shape_input(dup_items, id_field="SalesOrder")
    assert any("ID_FIELD_NOT_UNIQUE" in w for w in shaped_dup.warnings)
    res_dup = rehydrate_detailed(
        '[{"SalesOrder":"00001","Qty":"99.00"}]',
        shaped_dup,
        mode="delta",
        id_field="SalesOrder",
    )
    assert res_dup.fallback_used is True
    assert res_dup.value[0]["Qty"] == "10.00"
    assert res_dup.value[1]["Qty"] == "5.00"


def test_p1_2_gemini_anthropic_openai_usage_and_budget_guard() -> None:
    # Gemini native dict with thoughts + cachedContentTokenCount
    gem_resp = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "thinking...", "thought": True},
                        {"text": '{"ok": true}'},
                    ]
                }
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 1200,
            "candidatesTokenCount": 40,
            "thoughtsTokenCount": 60,
            "totalTokenCount": 1300,
            "cachedContentTokenCount": 1000,
        },
    }
    assert extract_gemini_text(gem_resp) == '{"ok": true}'
    u_gem = extract_gemini_usage(gem_resp)
    assert u_gem.prompt_tokens == 1200
    assert u_gem.completion_tokens == 100  # 40 + 60
    assert u_gem.total_tokens == 1300
    assert u_gem.cached_tokens == 1000

    # OpenAI reasoning_tokens must NOT be double-counted on top of completion_tokens
    oai_obj = SimpleNamespace(
        prompt_tokens=200,
        completion_tokens=150,
        total_tokens=350,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=100),
        prompt_tokens_details=SimpleNamespace(cached_tokens=128),
    )
    with wirepack.Run() as run:
        r_oai = run.record_usage(oai_obj)
        assert r_oai.completion_tokens == 150
        assert r_oai.cached_tokens == 128

        # Anthropic cache_creation_input_tokens must NOT count as cached_tokens
        r_ant = run.record_usage(
            {
                "input_tokens": 500,
                "output_tokens": 25,
                "cache_creation_input_tokens": 400,
                "cache_read_input_tokens": 100,
            }
        )
        assert r_ant.cached_tokens == 100

        # Unrecognized usage increments counter when max_tokens is None
        run.record_usage({"unknown_field": True})
        assert run.report().unrecognized_usage_calls == 1

    # Unrecognized usage fails closed when max_tokens is configured
    with wirepack.Run(max_tokens=1000) as capped_run, pytest.raises(BudgetExceededError):
        capped_run.record_usage({"unknown_field": True})


def test_p1_3_json_extraction_trailing_commas_and_unknown_keys() -> None:
    payload = {
        "SalesOrder": "00001",
        "OverallSDProcessStatus": "B",
        "HeaderText": "Keep",
    }
    shaped = wirepack.shape_input(payload)

    # Embedded JSON inside prose + trailing comma + escaped quote/comma inside string!
    messy = (
        "Sure {} here is the result:\n"
        "```json\n"
        '{"OverallSDProcessStatus": "C", "HeaderText": "a, } \\"b\\", ]", "k99": "junk",}\n'
        "```\nHope that helps!"
    )
    res = rehydrate_detailed(messy, shaped, mode="delta", unknown_keys="aliases")
    assert res.fallback_used is False
    assert res.value["OverallSDProcessStatus"] == "C"
    assert res.value["HeaderText"] == 'a, } "b", ]'
    assert "k99" not in res.value
    assert "k99" in res.dropped_keys

    # Unknown alias fails under strict=True
    with pytest.raises(RehydrationError):
        rehydrate_detailed('{"k99": "junk"}', shaped, mode="delta", strict=True)

    # Reject NaN / Infinity
    res_nan = rehydrate_detailed('{"OverallSDProcessStatus": NaN}', shaped, mode="delta")
    assert res_nan.fallback_used is True


def test_p1_4_contracts_bool_int_leading_zeros_decimal_and_opt_out() -> None:
    rows = [
        {"Code": "000010", "Amount": "12500.50", "Flag": True, "Count": 3},
        {"Code": "000020", "Amount": "0.00", "Flag": False, "Count": 4},
    ]
    shaped = wirepack.shape_input(rows)
    llm = json.dumps(
        [{"Code": 10, "Amount": 12500.5, "Flag": "True", "Count": "3"}]
    )
    restored = wirepack.rehydrate(llm, shaped)
    assert restored[0]["Code"] == "000010"
    assert restored[0]["Amount"] == "12500.50"
    assert restored[0]["Flag"] is True
    assert type(restored[0]["Count"]) is int and restored[0]["Count"] == 3

    # Integral Decimal passed as Python object also coerces cleanly to int
    restored_dec = wirepack.rehydrate(
        [{"Code": 10, "Amount": Decimal("12500.5"), "Flag": "false", "Count": Decimal("7")}],
        shaped,
    )
    assert type(restored_dec[0]["Count"]) is int and restored_dec[0]["Count"] == 7
    assert restored_dec[0]["Flag"] is False

    # Higher precision is never rounded; "1" does not coerce to bool; bool never becomes int
    llm2 = json.dumps(
        [{"Code": "000010", "Amount": "12500.505", "Flag": "1", "Count": True}]
    )
    restored2 = wirepack.rehydrate(llm2, shaped)
    assert restored2[0]["Amount"] == "12500.505"
    assert restored2[0]["Flag"] == "1"
    assert restored2[0]["Count"] is True

    # Opt-out recover_contracts=False leaves raw LLM types intact
    raw_res = wirepack.rehydrate(
        '[{"Code": 10, "Amount": 12500.5, "Flag": "true"}]',
        shaped,
        recover_contracts=False,
    )
    assert raw_res[0]["Code"] == 10
    assert raw_res[0]["Flag"] == "true"


def test_p1_5_p2_2_p2_4_breakeven_envelopes_and_table_hint() -> None:
    # P1-5: Single-dict 22-field 1-call delta skips legend; cached 10-call delta activates
    wide_single = {f"EnterpriseLongFieldName_{i:02d}": f"v{i}" for i in range(1, 23)}
    km_1 = build_key_map(wide_single, mode="delta", expected_calls=1)
    assert km_1.skipped_by_breakeven is True
    km_10 = build_key_map(
        wide_single, mode="delta", expected_calls=10, cached_read_factor=0.1
    )
    assert km_10.skipped_by_breakeven is False

    # P2-2: Non-empty RETURN / errors preserved under focus_fields; empty stayed parked
    sap_ok = {"SalesOrder": "1", "Status": "A", "RETURN": [], "errors": None}
    sh_ok = wirepack.shape_input(sap_ok, focus_fields=["SalesOrder", "Status"])
    assert sh_ok.kept_envelopes == ()
    assert "RETURN" not in sh_ok.payload

    sap_err = {
        "SalesOrder": "1",
        "Status": "E",
        "RETURN": [{"TYPE": "E", "MESSAGE": "Blocked"}],
    }
    sh_err = wirepack.shape_input(sap_err, focus_fields=["SalesOrder", "Status"])
    assert sh_err.kept_envelopes == ("RETURN",)
    assert "Blocked" in sh_err.payload

    sh_disabled = wirepack.shape_input(
        sap_err, focus_fields=["SalesOrder", "Status"], always_include_keys=[]
    )
    assert sh_disabled.kept_envelopes == ()
    assert "Blocked" not in sh_disabled.payload

    # P2-4: format_hint set on tabular without mutating payload; dynamic placement preserves hash
    rows = [{"id": f"{i:04d}", "status": "OPEN", "amt": "12.50"} for i in range(10)]
    sh_tab = wirepack.shape_input(rows)
    assert sh_tab.shape == "tabular"
    assert sh_tab.format_hint is not None
    assert sh_tab.payload.startswith("@table ")

    p_tab = wirepack.assemble_prompt(
        static_blocks=["Sys"], dynamic_blocks=[sh_tab.payload], shaped=sh_tab
    )
    p_json = wirepack.assemble_prompt(static_blocks=["Sys"], dynamic_blocks=["{}"])
    assert p_tab.prefix_hash == p_json.prefix_hash
    assert sh_tab.format_hint in p_tab.dynamic_suffix


@given(
    item_num=st.integers(min_value=1, max_value=999),
    new_qty=st.decimals(min_value=Decimal("0.0"), max_value=Decimal("999.9"), places=1),
    flag=st.booleans(),
)
@settings(max_examples=40)
def test_hypothesis_composite_delta_contracts_and_prose(
    item_num: int,
    new_qty: Decimal,
    flag: bool,
) -> None:
    padded_item = f"{item_num:06d}"
    payload: dict[str, Any] = {
        "SalesOrder": "00001",
        "Approved": False,
        "Items": [
            {"SalesOrder": "00001", "Item": padded_item, "Qty": "10.00"},
            {"SalesOrder": "00001", "Item": "009999", "Qty": "20.00"},
        ],
    }
    shaped = wirepack.shape_input(payload)
    messy_delta = (
        "Updated:\n```json\n"
        + json.dumps(
            {
                "Approved": "true" if flag else "false",
                "Items": [{"SalesOrder": 1, "Item": item_num, "Qty": str(new_qty)}],
            }
        )
        + "\n```"
    )
    restored = wirepack.rehydrate(
        messy_delta,
        shaped,
        mode="delta",
        nested_id_fields={"Items": ("SalesOrder", "Item")},
        strict=True,
    )
    assert restored["Approved"] is flag
    assert restored["Items"][0]["Item"] == padded_item
    assert restored["Items"][0]["Qty"] == f"{new_qty:.2f}"
    assert restored["Items"][1]["Item"] == "009999"
    assert restored["Items"][1]["Qty"] == "20.00"
