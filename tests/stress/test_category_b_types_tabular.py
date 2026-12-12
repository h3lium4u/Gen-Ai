"""Category B3 & B4 Stress Tests: Type-Contract Torture & Tabular/Envelope Boundaries."""

from __future__ import annotations

import json
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import wirepack
from wirepack.codec.input import decode_tabular, shape_input
from wirepack.codec.output import build_key_map, rehydrate_detailed
from wirepack.codec.schema import collect_field_contracts
from wirepack.types import RehydrationError

# ---------------------------------------------------------------------------
# B3: Hostile LLM Misbehavior & Type-Contract Torture
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_llm", ["{}", '"ok"', "42", "true", "null"])
def test_b3_wrong_root_type_for_list_base(bad_llm: str) -> None:
    """Base is list, LLM returns non-list root -> fail-open or RehydrationError, never crash."""
    rows = [{"ID": "1", "Status": "OPEN"}, {"ID": "2", "Status": "OPEN"}]
    shaped = wirepack.shape_input(rows, focus_fields=["ID", "Status"], id_field="ID")
    res_open = rehydrate_detailed(bad_llm, shaped, mode="full", id_field="ID", strict=False)
    # Wait: base is list, LLM returned {} or scalar! Should NOT silently return {} or 42 as valid!
    assert isinstance(res_open.value, list) or res_open.fallback_used is True, (
        f"BUG: Wrong root type {bad_llm!r} for list base was accepted without fallback: {res_open}"
    )


@pytest.mark.parametrize("bad_llm", ["[]", '"ok"', "42", "true", "null"])
def test_b3_wrong_root_type_for_dict_base(bad_llm: str) -> None:
    """Base is dict, LLM returns list/scalar -> fail-open or RehydrationError, never crash."""
    base = {"ID": "1", "Status": "OPEN", "Note": "keep"}
    shaped = wirepack.shape_input(base, id_field="ID")
    res_open = rehydrate_detailed(bad_llm, shaped, mode="delta", id_field="ID", strict=False)
    assert isinstance(res_open.value, dict) or res_open.fallback_used is True, (
        f"BUG: Wrong root type {bad_llm!r} for dict base was accepted without fallback: {res_open}"
    )


def test_b3_real_key_named_k1_and_mixed_alias_full_keys() -> None:
    """Schema literally has 'k1' and 'k2' columns; unknown_keys='aliases' must NOT drop real k1!"""
    payload = {
        "k1": "legit_1",
        "k2": "legit_2",
        "LongEnterpriseFieldA": "a",
        "LongEnterpriseFieldB": "b",
        "LongEnterpriseFieldC": "c",
    }
    km = build_key_map(payload, force=True)
    assert "k1" not in km.reverse_key_map and "k2" not in km.reverse_key_map

    shaped = wirepack.shape_input(payload)
    k_a = shaped.key_map["LongEnterpriseFieldA"]
    # Mix short alias + full key + real k1 + hallucinated k99
    llm = json.dumps(
        {
            "k1": "updated_legit_1",
            k_a: "updated_a",
            "LongEnterpriseFieldB": "updated_b",
            "k99": "junk",
        }
    )
    res = rehydrate_detailed(llm, shaped, mode="delta", unknown_keys="aliases")
    assert res.value["k1"] == "updated_legit_1"
    assert res.value["LongEnterpriseFieldA"] == "updated_a"
    assert res.value["LongEnterpriseFieldB"] == "updated_b"
    assert "k99" not in res.value

    # What if LLM emits BOTH short alias AND full expanded key in same dict?
    both_llm = json.dumps({k_a: "from_alias", "LongEnterpriseFieldA": "from_full"})
    res_both = rehydrate_detailed(both_llm, shaped, mode="delta")
    assert res_both.value["LongEnterpriseFieldA"] in ("from_alias", "from_full")


def test_b3_type_contract_boundary_mines() -> None:
    """bool vs int, dec_str precision/commas/exponents, leading zeros edge cases, Int64."""
    base = [
        {
            "Code": "0000000010",
            "Amt": "12500.50",
            "Flag": True,
            "Qty": 5,
            "Big": 2**63 - 1,
        },
        {
            "Code": "0000000020",
            "Amt": "0.00",
            "Flag": False,
            "Qty": 6,
            "Big": -(2**63),
        },
    ]
    shaped = wirepack.shape_input(base)

    # 1. bool for int/str/dec_str must never become 1 or "True"
    res_bools = rehydrate_detailed(
        [{"Code": True, "Amt": True, "Flag": "1", "Qty": True, "Big": False}],
        shaped,
    )
    assert res_bools.value[0]["Code"] is True
    assert res_bools.value[0]["Amt"] is True
    assert res_bools.value[0]["Flag"] == "1"  # "1" not coerced to bool
    assert res_bools.value[0]["Qty"] is True  # bool not coerced to int
    assert res_bools.value[0]["Big"] is False

    # 2. High precision never rounded; comma decimal untouched; scientific notation safe
    res_dec = rehydrate_detailed(
        json.dumps(
            [
                {"Code": 0, "Amt": "12500.505", "Big": str(2**100)},
            ]
        ),
        shaped,
    )
    assert res_dec.value[0]["Code"] == "0000000000"
    assert res_dec.value[0]["Amt"] == "12500.505"
    assert res_dec.value[0]["Big"] == 2**100

    res_comma = rehydrate_detailed('[{"Amt": "12,500.50"}]', shaped)
    assert res_comma.value[0]["Amt"] == "12,500.50"

    # 3. Negative int, over-length, alphanumeric, empty string, None for fixed_width
    for val, expected in [
        (-123, "-123"),
        ("123456789012", "123456789012"),
        ("00A12", "00A12"),
        ("", ""),
        (None, None),
    ]:
        r = rehydrate_detailed([{"Code": val}], shaped)
        assert r.value[0]["Code"] == expected

    # 4. Conflicting widths / scales disable recovery cleanly
    conflicting = [
        {"Code": "001", "Amt": "12.50"},
        {"Code": "0001", "Amt": "12.500"},
    ]
    contracts = collect_field_contracts(conflicting)
    assert contracts["Code"].fixed_width is None
    assert contracts["Amt"].decimal_scale is None


def test_b3_duplicate_flood_and_unknown_rows() -> None:
    """50 duplicate rows, 0 rows, 20 invented IDs in full vs delta modes."""
    base = [
        {"ID": "001", "Status": "OPEN", "Secret": "S1"},
        {"ID": "002", "Status": "OPEN", "Secret": "S2"},
        {"ID": "003", "Status": "OPEN", "Secret": "S3"},
    ]
    shaped = wirepack.shape_input(base, focus_fields=["ID", "Status"], id_field="ID")

    # 50 duplicates in full mode
    dups = [{"ID": "001", "Status": f"X{i}"} for i in range(50)]
    r_dups = rehydrate_detailed(json.dumps(dups), shaped, mode="full", id_field="ID")
    assert len(r_dups.value) == 3
    assert r_dups.value[0]["Status"] == "X0"  # first wins
    assert r_dups.fallback_used is True

    # 0 rows in full mode
    r_empty_reinsert = rehydrate_detailed("[]", shaped, mode="full", missing_parked="reinsert")
    assert len(r_empty_reinsert.value) == 3
    r_empty_omit = rehydrate_detailed("[]", shaped, mode="full", missing_parked="omit")
    assert r_empty_omit.value == []

    # 20 invented IDs in delta mode
    invented = [{"ID": f"9{i:02d}", "Status": "NEW"} for i in range(20)]
    r_drop = rehydrate_detailed(json.dumps(invented), shaped, mode="delta", unknown_delta="drop")
    assert len(r_drop.value) == 3 and r_drop.fallback_used is True
    r_ins = rehydrate_detailed(json.dumps(invented), shaped, mode="delta", unknown_delta="insert")
    assert len(r_ins.value) == 23


# ---------------------------------------------------------------------------
# B4: Tabular Escaping, Shape Cliffs & Error Envelopes
# ---------------------------------------------------------------------------


@given(
    cell=st.sampled_from(
        [
            "\\N",
            "\\A",
            "\\\\N",
            "\\\\A",
            "|",
            "\\|",
            "\\\\|",
            "\n",
            "\r\n",
            "\t",
            "@table a:str|b:str\nfake|row",
            "truncated=false",
            "",
        ]
    ),
    extra=st.text(max_size=40),
)
@settings(max_examples=60)
def test_b4_hypothesis_hostile_tabular_cells(cell: str, extra: str) -> None:
    rows = [
        {"id": "0001", "txt": cell, "note": extra, "amt": "12.50"},
        {"id": "0002", "txt": extra + cell, "note": None, "amt": "0.00"},
        {"id": "0003", "txt": "ok", "note": "", "amt": "-1.25"},
        {"id": "0004", "txt": cell + "\n" + cell, "amt": "9.99"},
    ]
    shaped = shape_input(rows)
    assert shaped.shape == "tabular"
    assert shaped.verified is True
    decoded = decode_tabular(shaped.payload)
    assert decoded == rows


def test_b4_shape_boundary_cliffs_and_5000_row_scale() -> None:
    """2 vs 3 rows, 15 vs 16 cols, small-gain tabular skip, and 5000-row CPU budget."""
    r2 = [{"id": f"{i}", "status": "OPEN", "note": "long_text_" * 5} for i in range(2)]
    assert shape_input(r2).shape == "compact_json"

    r3 = [{"id": f"{i}", "status": "OPEN", "note": "long_text_" * 5} for i in range(3)]
    assert shape_input(r3).shape == "tabular"

    c15 = [{f"col_{c:02d}": "val" for c in range(15)} for _ in range(4)]
    assert shape_input(c15).shape == "tabular"

    c16 = [{f"col_{c:02d}": "val" for c in range(16)} for _ in range(4)]
    assert shape_input(c16).shape == "compact_json"

    # Tiny 3-row table where compact_json beats tabular + hint must stay compact_json
    tiny_3 = [{"a": 1, "b": 2}, {"a": 3, "b": 4}, {"a": 5, "b": 6}]
    assert shape_input(tiny_3).shape == "compact_json"

    # 5,000-row payload (> 512 KB DEFAULT_MAX_VERIFY_BYTES)
    big_5000 = [
        {"id": f"{i:05d}", "status": "OPEN", "desc": f"Order line description {i:05d} " * 4}
        for i in range(5000)
    ]
    t0 = time.perf_counter()
    sh_big = shape_input(big_5000)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert sh_big.verification_skipped is True
    assert sh_big.verified is False
    assert sh_big.fallback_used is False
    assert elapsed_ms < 500.0


def test_b4_error_envelope_edge_cases() -> None:
    """Empty RETURN/None/{} stays parked; non-empty stays visible; override works."""
    for empty_val in ([], None, {}, ""):
        sh = shape_input(
            {"ID": "1", "RETURN": empty_val, "errors": empty_val},
            focus_fields=["ID"],
        )
        assert sh.kept_envelopes == ()

    sh_mixed = shape_input(
        {"ID": "1", "BapiRet2": [{"TYPE": "W", "MESSAGE": "Check date"}], "ZZ_ERR": "custom"},
        focus_fields=["ID"],
    )
    assert sh_mixed.kept_envelopes == ("BapiRet2",)
    assert "Check date" in sh_mixed.payload
    assert "custom" not in sh_mixed.payload

    sh_custom = shape_input(
        {"ID": "1", "BapiRet2": [{"MESSAGE": "Check"}], "ZZ_ERR": "custom"},
        focus_fields=["ID"],
        always_include_keys=["ZZ_ERR"],
    )
    assert sh_custom.kept_envelopes == ("ZZ_ERR",)
    assert "custom" in sh_custom.payload
    assert "Check" not in sh_custom.payload

    with pytest.raises(RehydrationError):
        rehydrate_detailed("not json", sh_custom, strict=True)
