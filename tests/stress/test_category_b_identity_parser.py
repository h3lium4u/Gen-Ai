"""Category B1 & B2 Stress Tests: Identity Nightmares & Hostile JSON Parser Torture."""

from __future__ import annotations

import time
from decimal import Decimal
from typing import Any

import pytest

import wirepack
from wirepack.codec._identity import identity_str, index_rows, norm_id_fields, row_key
from wirepack.codec.output import rehydrate_detailed
from wirepack.types import RehydrationError

# ---------------------------------------------------------------------------
# B1: Identity & Key Nightmares
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rows",
    [
        [{"ID": "007", "v": 1}, {"ID": "7", "v": 2}],
        [{"ID": 7, "v": 1}, {"ID": Decimal("7.00"), "v": 2}],
        [{"ID": True, "v": 1}, {"ID": "true", "v": 2}],
    ],
)
def test_b1_cross_type_identity_collisions_refuse_overwrite(rows: list[dict[str, Any]]) -> None:
    """Cross-type equivalent IDs must be detected as ambiguous duplicates, never overwritten."""
    unique, dups = index_rows(rows, ("ID",))
    assert unique == {}
    assert len(dups) == 1

    shaped = wirepack.shape_input(rows, id_field="ID")
    assert any("ID_FIELD_NOT_UNIQUE" in w for w in shaped.warnings)

    res = rehydrate_detailed('{"7": {"v": 99}}', shaped, mode="delta", id_field="ID")
    assert res.fallback_used is True
    assert res.value[0]["v"] == 1 and res.value[1]["v"] == 2


def test_b1_weird_id_values_never_crash() -> None:
    """Weird scalar/non-finite/container ID values fail gracefully."""
    weird_vals: list[Any] = [
        None,
        "",
        "   ",
        "-0",
        "+007",
        Decimal("-0.00"),
        Decimal("1E+5"),
        Decimal("NaN"),
        Decimal("Infinity"),
        {"nested": 1},
        [1, 2],
    ]
    for val in weird_vals:
        _ = identity_str(val)
        _ = row_key({"ID": val}, ("ID",))

    rows = [{"ID": v, "x": i} for i, v in enumerate(weird_vals)]
    shaped = wirepack.shape_input(rows, id_field="ID")
    # None/NaN/Infinity/containers make shape_input fail-open cleanly or handle gracefully
    res = rehydrate_detailed("[]", shaped, mode="full", id_field="ID", strict=False)
    assert isinstance(res.value, (list, str))


def test_b1_single_dict_collision_and_wrong_id_array_wrapper() -> None:
    """Legitimate real field named like the ID must NOT be unwrapped; wrong ID must NOT patch."""
    colliding = {
        "SalesOrder": "0000012345",
        "0000012345": {"Note": "real"},
        "Status": "B",
    }
    shaped = wirepack.shape_input(colliding, id_field="SalesOrder")
    res = rehydrate_detailed(
        '{"0000012345": {"Note": "edited"}}',
        shaped,
        mode="delta",
        id_field="SalesOrder",
    )
    assert res.value["0000012345"] == {"Note": "edited"}
    assert res.value["Status"] == "B"

    # Single-dict base receiving 1-element array with WRONG ID must NOT overwrite base
    single = {"SalesOrder": "0000012345", "Status": "B"}
    sh_single = wirepack.shape_input(single, id_field="SalesOrder")
    res_wrong = rehydrate_detailed(
        '[{"SalesOrder": "9999999999", "Status": "C"}]',
        sh_single,
        mode="delta",
        id_field="SalesOrder",
    )
    # Wait: if expanded is a list and base is a dict, it must NOT overwrite Status to "C"!
    assert res_wrong.value["Status"] if isinstance(res_wrong.value, dict) else "B" == "B"
    # Even stricter: if LLM sent wrong ID list on a dict delta, it should NOT silently become a list
    # replacing the dict! Let's assert exact failure if list leaks through as dict replacement!
    assert isinstance(res_wrong.value, dict) and res_wrong.value["Status"] == "B", (
        f"BUG: Wrong-ID array delta replaced single dict base with list: {res_wrong.value}"
    )


def test_b1_circular_structures_and_degenerate_collections() -> None:
    """Self-referential dict/list must fail open cleanly (never uncaught RecursionError)."""
    circ_dict: dict[str, Any] = {"a": 1}
    circ_dict["self"] = circ_dict
    sh_d = wirepack.shape_input(circ_dict)
    assert sh_d.fallback_used is True
    assert sh_d.shape == "passthrough"

    circ_list: list[Any] = [1]
    circ_list.append(circ_list)
    sh_l = wirepack.shape_input(circ_list)
    assert sh_l.fallback_used is True
    assert sh_l.shape == "passthrough"

    # Shared non-circular DAG reference MUST succeed cleanly
    shared = {"ID": "1", "Status": "OPEN"}
    dag = [shared, shared]
    sh_dag = wirepack.shape_input(dag)
    assert sh_dag.fallback_used is False
    assert sh_dag.verified is True

    # Degenerate collections
    for deg in ([], {}, [{}], [None, 1, "x", {"ID": "1"}]):
        sh = wirepack.shape_input(deg)
        assert sh.fallback_used is False

    # focus_fields=[]
    sh_empty_focus = wirepack.shape_input({"a": 1, "b": 2}, focus_fields=[])
    assert sh_empty_focus.verified is True

    # Empty or duplicate composite id_field raises ValueError cleanly
    with pytest.raises(ValueError):
        norm_id_fields([])
    with pytest.raises(ValueError):
        norm_id_fields(["ID", "ID"])


# ---------------------------------------------------------------------------
# B2: Hostile JSON & Parser Torture
# ---------------------------------------------------------------------------


def test_b2_tricky_prose_multiple_fences_and_unclosed_braces() -> None:
    """Largest valid container wins; unclosed prose braces and invalid earlier fences skipped."""
    payload = {"SalesOrder": "001", "Status": "B", "Note": "old"}
    shaped = wirepack.shape_input(payload)

    # 1. Tiny stray {} and {"hint": 1} before real large JSON
    text1 = 'Note {} and {"hint": 1} before real output: {"Status": "C", "Note": "updated"}'
    r1 = rehydrate_detailed(text1, shaped, mode="delta")
    assert r1.value["Status"] == "C"
    assert r1.value["Note"] == "updated"

    # 2. Unclosed '{' in prose before real JSON
    text2 = 'Warning: if {foo is open, use {"Status": "C", "Note": "ok"}'
    r2 = rehydrate_detailed(text2, shaped, mode="delta")
    assert r2.value["Status"] == "C"

    # 3. Fence #1 is invalid example; Fence #2 is valid JSON
    text3 = (
        "Example invalid:\n```json\n{bad: not json}\n```\n"
        "Actual result:\n```json\n{\"Status\": \"C\"}\n```"
    )
    r3 = rehydrate_detailed(text3, shaped, mode="delta")
    assert r3.value["Status"] == "C"


def test_b2_string_escape_and_trailing_comma_mines() -> None:
    """Strings containing ,} ,] \\" \\\\" and literal ```json paired with real trailing commas."""
    payload = {"a": [1], "b": {"c": "old"}, "fence": "old"}
    shaped = wirepack.shape_input(payload)
    tricky = (
        '{"a": [1, 2, ], '
        '"b": {"c": "x,}, \\"q\\", \\\\\\"r\\", ][", }, '
        '"fence": "see ```json inside string", }'
    )
    res = rehydrate_detailed(tricky, shaped, mode="delta", strict=True)
    assert res.value["a"] == [1, 2]
    assert res.value["b"]["c"] == 'x,}, "q", \\"r", ]['
    assert res.value["fence"] == "see ```json inside string"


@pytest.mark.parametrize(
    "bad_text",
    [
        '{"Status": NaN}',
        '{"Status": Infinity}',
        '{"Status": -Infinity}',
        "{'Status': 'C'}",
        '{"Status": "C',
        "",
        "   \n\t  ",
        "42",
    ],
)
def test_b2_hostile_nonstandard_inputs_fail_open_and_strict(bad_text: str) -> None:
    payload = {"SalesOrder": "001", "Status": "B"}
    shaped = wirepack.shape_input(payload)
    res_open = rehydrate_detailed(bad_text, shaped, mode="delta", strict=False)
    assert res_open.fallback_used is True
    with pytest.raises(RehydrationError):
        rehydrate_detailed(bad_text, shaped, mode="delta", strict=True)


def test_b2_bom_null_bytes_rtl_and_emoji_strings() -> None:
    """UTF-8 BOM + escaped \\u0000 + RTL/emojis parses; raw unescaped \\x00 fails open."""
    payload = {"Status": "B", "Note": "x"}
    shaped = wirepack.shape_input(payload)
    bom_text = '\ufeff{"Status": "C", "Note": "hi\\u0000\u202e🚀"}'
    res = rehydrate_detailed(bom_text, shaped, mode="delta", strict=True)
    assert res.fallback_used is False
    assert any(n.startswith("bom_stripped") for n in res.notes)
    assert res.value["Status"] == "C"
    assert "\x00\u202e🚀" in res.value["Note"]

    raw_ctrl = '{"Status": "C", "Note": "hi\x00"}'
    res_ctrl = rehydrate_detailed(raw_ctrl, shaped, mode="delta", strict=False)
    assert res_ctrl.fallback_used is True
    with pytest.raises(RehydrationError):
        rehydrate_detailed(raw_ctrl, shaped, mode="delta", strict=True)


def test_b2_dos_depth_size_and_broken_starts_bounds() -> None:
    """300-level nesting, 2.5 MB prose, and 100 broken '{' chars stay bounded (< 200 ms)."""
    payload = {"Status": "B"}
    shaped = wirepack.shape_input(payload)

    # 300-level deep JSON (Python json.loads handles ~1000, balanced scanner stack handles 300)
    deep_str = '{"a":' * 300 + "1" + "}" * 300
    t0 = time.perf_counter()
    res_deep = rehydrate_detailed(deep_str, shaped, strict=False)
    assert (time.perf_counter() - t0) < 0.2
    assert isinstance(res_deep.value, dict)

    # 2.5 MB prose with JSON at the end (> max_len=2_000_000)
    huge_prose = ("x" * 2_500_000) + '{"Status": "C"}'
    t1 = time.perf_counter()
    res_huge = rehydrate_detailed(huge_prose, shaped, mode="delta", strict=False)
    assert (time.perf_counter() - t1) < 0.5
    assert isinstance(res_huge.value, (dict, str))

    # 100 broken '{' chars before valid JSON (> max_starts=32)
    many_broken = ("{broken " * 100) + '{"Status": "C"}'
    t2 = time.perf_counter()
    res_many = rehydrate_detailed(many_broken, shaped, mode="delta", strict=False)
    assert (time.perf_counter() - t2) < 0.2
    # Note: because max_starts=32 stops scanning before index 800, this tests boundedness!
    assert isinstance(res_many.value, (dict, str))
