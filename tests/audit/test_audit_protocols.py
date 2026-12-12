"""Matrix 2 Audit: API Protocols, Payload Shapes & Schema Drift."""

from __future__ import annotations

import time

from wirepack.cache.prefix import assemble_prompt
from wirepack.codec.input import decode_tabular, parse_json, shape_input, strip_wire_clutter
from wirepack.codec.output import rehydrate


def test_odata_deep_expand_empty_results_and_null_nav() -> None:
    """Deep $expand (Header -> ToItems -> ToScheduleLines), empty results, null nav."""
    payload = {
        "d": {
            "results": [
                {
                    "__metadata": {"type": "SRV.Header"},
                    "SalesOrder": "00001",
                    "ToPartner": None,
                    "ToItems": {
                        "results": [
                            {
                                "__metadata": {"type": "SRV.Item"},
                                "SalesOrder": "00001",
                                "SalesOrderItem": "000010",
                                "ToScheduleLines": {"results": []},
                            }
                        ]
                    },
                }
            ]
        }
    }
    cleaned, pag = strip_wire_clutter(payload)
    assert pag.truncated == "unknown"  # no __count or __next
    assert cleaned[0]["ToPartner"] is None
    assert cleaned[0]["ToItems"][0]["ToScheduleLines"] == []

    shaped = shape_input(payload)
    assert shaped.verified is True
    assert shaped.fallback_used is False


def test_odata_v4_etag_preservation_in_delta_and_focus() -> None:
    """Verify @odata.etag is preserved when keep_etag=True across shape & rehydrate."""
    payload = {
        "@odata.context": "$metadata#Orders",
        "value": [
            {"@odata.etag": 'W/"101"', "ID": "1", "Status": "OPEN", "Note": "x"},
            {"@odata.etag": 'W/"102"', "ID": "2", "Status": "HOLD", "Note": "y"},
        ],
    }
    shaped = shape_input(
        payload,
        focus_fields=["ID", "Status"],
        keep_etag=True,
        id_field="ID",
    )
    assert "@odata.etag" not in shaped.payload  # parked because not in focus_fields
    restored = rehydrate('{"1":{"Status":"CLOSED"}}', shaped, mode="delta", id_field="ID")
    assert restored[0]["@odata.etag"] == 'W/"101"'
    assert restored[0]["Status"] == "CLOSED"


def test_odata_v2_negative_epoch_and_iso_duration_roundtrip() -> None:
    """Test negative /Date(-62135596800000)/ and ISO duration PT12H30M00S."""
    payload = [
        {"ID": "1", "D": "/Date(-62135596800000)/", "Dur": "PT12H30M00S"},
        {"ID": "2", "D": "/Date(1700000000000+0120)/", "Dur": "P1Y2M3DT4H5M6.5S"},
        {"ID": "3", "D": "/Date(1700000000000-0300)/", "Dur": "PT0S"},
    ]
    shaped = shape_input(payload, normalize_dates=True)
    assert shaped.verified is True
    assert shaped.fallback_used is False
    # Ensure reverse map covers all 6 values cleanly
    assert len(shaped.date_reverse_map) == 6
    decoded = (
        decode_tabular(shaped.payload)
        if shaped.shape == "tabular"
        else parse_json(shaped.payload)
    )
    restored = rehydrate(decoded, shaped)
    assert restored == payload


def test_graphql_200_with_both_data_and_errors() -> None:
    """GraphQL 200 OK with BOTH data and errors must never strip errors."""
    gql = {
        "data": {"order": {"id": "001", "status": "OPEN"}},
        "errors": [{"message": "Partial auth failure", "path": ["order", "creditLimit"]}],
    }
    shaped = shape_input(gql)
    assert shaped.verified is True
    parsed = parse_json(shaped.payload)
    assert "errors" in parsed
    assert parsed["errors"][0]["message"] == "Partial auth failure"


def test_rest_pagination_variants_tristate() -> None:
    """Verify next_cursor, has_more, total_count, and unpaginated arrays."""
    _, p1 = strip_wire_clutter({"items": [{"a": 1}], "next_cursor": "abc"})
    assert p1.truncated == "true"

    _, p2 = strip_wire_clutter({"items": [{"a": 1}], "has_more": False})
    assert p2.truncated == "false"

    _, p3 = strip_wire_clutter({"items": [{"a": 1}, {"a": 2}], "total_count": 5})
    assert p3.truncated == "true"
    assert p3.total == 5

    _, p4 = strip_wire_clutter([{"a": 1}, {"a": 2}])
    assert p4.truncated == "unknown"

    # EDGE CASE AUDIT: What if total=2 and there are TWO lists in the dict (e.g. items + facets)?
    _, p5 = strip_wire_clutter({"items": [{"a": 1}], "facets": [{"f": "x"}], "total": 5})
    # Audit check: does truncated stay "unknown" or detect row_count < total?
    assert p5.total == 5
    # Document actual behavior if p5.truncated == "unknown" when multiple lists exist!
    assert p5.truncated in ("true", "unknown")


def test_non_json_html_xml_empty_none_handling() -> None:
    """Non-JSON plain text, HTML 502, XML/SOAP, empty strings, None, [], {}."""
    for sample in (
        "plain error text",
        "<html><body><h1>502 Bad Gateway</h1></body></html>",
        "<soap:Envelope><soap:Body/></soap:Envelope>",
        "",
        None,
        [],
        {},
    ):
        shaped = shape_input(sample)
        assert shaped.fallback_used is False


def test_sap_bapiret2_error_envelope_with_focus_fields() -> None:
    """P2-2 FIX: Non-empty BAPIRET2/RETURN error tables stay visible under focus_fields."""
    sap_resp = {
        "d": {
            "SalesOrder": "00001",
            "Status": "B",
            "RETURN": [
                {"TYPE": "E", "ID": "V1", "NUMBER": "042", "MESSAGE": "Material blocked"}
            ],
        }
    }
    shaped = shape_input(sap_resp, focus_fields=["SalesOrder", "Status"])
    assert "Material blocked" in shaped.payload
    assert shaped.kept_envelopes == ("RETURN",)


def test_schema_drift_aa_new_field_breaks_prefix_hash() -> None:
    """Deferred v0.2.0 (P2-1): Inserting AA_NewField shifts k1..kN and changes hash."""
    base = {"Customer": "Acme", "OrderID": "1", "Plant": "1010", "Status": "OPEN"}
    drifted = {
        "AA_NewField": "val",
        "Customer": "Acme",
        "OrderID": "1",
        "Plant": "1010",
        "Status": "OPEN",
    }
    s1 = shape_input(base)
    s2 = shape_input(drifted)
    # Key assignments shift when AA_NewField is inserted before Customer
    assert s1.key_map["Customer"] != s2.key_map["Customer"]
    p1 = assemble_prompt(static_blocks=["Sys", s1.legend], dynamic_blocks=["q"])
    p2 = assemble_prompt(static_blocks=["Sys", s2.legend], dynamic_blocks=["q"])
    assert p1.prefix_hash != p2.prefix_hash


def test_scale_wide_120_cols_1000_rows_and_2mb_cap() -> None:
    """Wide 120-col, 1,000-row tabular, and >2 MB payload CPU time check."""
    wide = [{f"Field_{c:03d}": f"val_{r}_{c}" for c in range(120)} for r in range(5)]
    s_wide = shape_input(wide)
    assert s_wide.shape == "compact_json"
    assert s_wide.verified is True

    rows_1000 = [{"id": f"{i:05d}", "amt": "12.50", "status": "OPEN"} for i in range(1000)]
    t0 = time.perf_counter()
    s_1000 = shape_input(rows_1000)
    ms_1000 = (time.perf_counter() - t0) * 1000.0
    assert s_1000.shape == "tabular"
    assert s_1000.verified is True
    assert ms_1000 < 1000.0

    # > 2 MB payload exceeds default 512 KB max_verify_bytes
    big_rows = [
        {"id": f"{i:06d}", "blob": "X" * 2100}
        for i in range(1100)
    ]  # ~2.3 MB
    t1 = time.perf_counter()
    s_big = shape_input(big_rows)
    ms_big = (time.perf_counter() - t1) * 1000.0
    assert s_big.verification_skipped is True
    assert s_big.verified is False
    assert s_big.fallback_used is False
    assert ms_big < 2000.0
