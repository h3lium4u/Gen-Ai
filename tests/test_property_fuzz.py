from __future__ import annotations

from decimal import Decimal
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from wirepack.codec.input import decode_tabular, parse_json, shape_input


@given(
    leading_id=st.from_regex(r"0{1,6}[0-9]{1,8}", fullmatch=True),
    dec_str=st.from_regex(r"-?[0-9]{1,6}\.[0-9]{2,4}", fullmatch=True),
    big_int=st.integers(min_value=2**53 + 1, max_value=2**62),
    text_val=st.text(max_size=80),
)
@settings(max_examples=80)
def test_hypothesis_tabular_type_and_string_fidelity(
    leading_id: str,
    dec_str: str,
    big_int: int,
    text_val: str,
) -> None:
    rows: list[dict[str, Any]] = [
        {
            "id": leading_id,
            "amt": dec_str,
            "big_num": big_int,
            "big_str": str(big_int),
            "txt": text_val,
            "dec_num": Decimal("12.50"),
            "flag": True,
        },
        {
            "id": "0002",
            "amt": "0.00",
            "big_num": big_int + 1,
            "big_str": str(big_int + 1),
            "txt": "",
            "dec_num": Decimal("-1.05"),
            "flag": False,
        },
        {
            "id": "0003",
            "amt": "99.99",
            "big_num": big_int + 2,
            "big_str": str(big_int + 2),
            "txt": None,
            "dec_num": Decimal("0.000"),
            # flag intentionally absent here
        },
    ]
    shaped = shape_input(rows)
    assert shaped.shape == "tabular"
    assert shaped.verified is True
    assert shaped.fallback_used is False

    decoded = decode_tabular(shaped.payload)
    assert decoded[0]["id"] == leading_id
    assert isinstance(decoded[0]["id"], str)
    assert decoded[0]["amt"] == dec_str
    assert isinstance(decoded[0]["amt"], str)
    assert decoded[0]["big_num"] == big_int
    assert isinstance(decoded[0]["big_num"], int)
    assert decoded[0]["big_str"] == str(big_int)
    assert isinstance(decoded[0]["big_str"], str)
    assert decoded[0]["txt"] == text_val
    assert decoded[1]["txt"] == ""
    assert decoded[2]["txt"] is None
    assert "flag" not in decoded[2]
    assert str(decoded[2]["dec_num"]) == "0.000"


@given(
    mixed_val=st.one_of(st.integers(min_value=0, max_value=100), st.text(min_size=1, max_size=10)),
)
@settings(max_examples=40)
def test_hypothesis_mixed_column_falls_back_to_compact_json(mixed_val: int | str) -> None:
    rows = [
        {"k": 123},
        {"k": "abc"},
        {"k": mixed_val},
    ]
    shaped = shape_input(rows)
    assert shaped.shape == "compact_json"
    assert shaped.verified is True
    assert parse_json(shaped.payload) == rows
