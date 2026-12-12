"""Category A Stress Tests: Complex Possible Multi-Feature Enterprise Scenarios."""

from __future__ import annotations

import copy
import json
import random
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

import wirepack
from wirepack.cache.prefix import PromptBuilder
from wirepack.codec.output import build_key_map, rehydrate_detailed
from wirepack.types import BudgetExceededError


def _make_80col_odata_item_rows() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for idx, item_no in enumerate(("000010", "000020", "000030"), start=1):
        rec: dict[str, Any] = {
            "__metadata": {"type": "API_SALES_ORDER_SRV.A_SalesOrderItemType"},
            "SalesOrder": "0000012345",
            "SalesOrderItem": item_no,
            "NetAmount": "12500.50" if idx == 1 else "0.000",
            "PricingDate": "/Date(1700000000000+0120)/",
            "IsConfirmed": False,
            "SecretMargin": f"MARGIN-{idx}",
            "RETURN": [{"TYPE": "E", "MESSAGE": "Credit hold"}] if idx == 1 else [],
        }
        for c in range(1, 74):
            rec[f"ZZ_Attr_{c:02d}"] = f"val_{idx}_{c}"
        rows.append(rec)
    return {"d": {"__count": "3", "results": rows}}


def test_a1_full_enterprise_pipeline_combo_and_immutability() -> None:
    """80-col OData V2 + composite keys + Decimal + Date + RETURN + focus + PromptBuilder."""
    raw = _make_80col_odata_item_rows()
    snapshot = copy.deepcopy(raw)

    with wirepack.Run(session_id="ent-combo-1") as run:
        # Deliberately omit SalesOrderItem from focus_fields to verify auto-injection
        shaped = run.shape_input(
            raw,
            focus_fields=["SalesOrder", "NetAmount", "PricingDate", "IsConfirmed"],
            id_field=("SalesOrder", "SalesOrderItem"),
            normalize_dates=True,
        )
        assert shaped.focus_fields is not None
        assert "SalesOrderItem" in shaped.focus_fields
        assert "RETURN" in shaped.kept_envelopes
        assert any("AUTO_INCLUDED_ID_FIELD" in w for w in shaped.warnings)

        # PromptBuilder dynamic placement keeps prefix_hash independent of shaped format_hint
        pb = PromptBuilder(static_blocks=["Update order items.", shaped.legend])
        prompt = pb.build(dynamic_blocks=[shaped.payload], shaped=shaped, hint_placement="dynamic")
        assert prompt.prefix_hash

        # Reversed row order + prose + trailing comma + k99 + stripped zeros + stringified bool
        k_so = shaped.key_map.get("SalesOrder", "SalesOrder")
        k_item = shaped.key_map.get("SalesOrderItem", "SalesOrderItem")
        k_amt = shaped.key_map.get("NetAmount", "NetAmount")
        k_date = shaped.key_map.get("PricingDate", "PricingDate")
        k_conf = shaped.key_map.get("IsConfirmed", "IsConfirmed")

        iso_date = next(iter(shaped.date_reverse_map.keys()))
        llm_rows = [
            {
                k_so: 12345,
                k_item: 20,
                k_amt: Decimal("0"),
                k_date: iso_date,
                k_conf: "true",
                "k99": "hallucinated",
            },
            {
                k_so: 12345,
                k_item: 10,
                k_amt: Decimal("12500.5"),
                k_date: iso_date,
                k_conf: "true",
                "SecretMargin": "TAMPERED",
            },
        ]
        messy_resp = (
            "Here is the updated array:\n```json\n"
            + wirepack.serialize_json(llm_rows).rstrip("]")
            + ",]\n```\nDone!"
        )
        res = rehydrate_detailed(
            messy_resp,
            shaped,
            mode="full",
            id_field=("SalesOrder", "SalesOrderItem"),
            missing_parked="reinsert",
        )
        restored = res.value

    assert raw == snapshot  # Never mutated in-place
    assert len(restored) == 3
    by_item = {r["SalesOrderItem"]: r for r in restored}
    assert "000010" in by_item and "000020" in by_item and "000030" in by_item
    assert by_item["000010"]["SalesOrder"] == "0000012345"
    assert by_item["000010"]["IsConfirmed"] is True
    assert by_item["000010"]["PricingDate"] == "/Date(1700000000000+0120)/"
    assert by_item["000010"]["SecretMargin"] == "MARGIN-1"  # parked authoritative
    assert by_item["000010"]["RETURN"] == [{"TYPE": "E", "MESSAGE": "Credit hold"}]
    assert by_item["000020"]["SecretMargin"] == "MARGIN-2"
    assert "k99" not in by_item["000020"]
    # Note: row 1 has "12500.50" (scale 2) and rows 2,3 have "0.000" (scale 3) -> conflicting scale!
    assert by_item["000010"]["NetAmount"] in ("12500.5", "12500.50")


def test_a2_deep_3level_nested_hierarchy_delta_and_guard() -> None:
    """Header -> ToItems -> ToScheduleLines 3-level delta patching + lossy-replace guard."""
    order = {
        "SalesOrder": "00001",
        "Status": "B",
        "ToItems": [
            {
                "SalesOrderItem": "000010",
                "Material": "MAT1",
                "ToScheduleLines": [
                    {"ScheduleLine": "0001", "ConfirmedQty": "5.00"},
                    {"ScheduleLine": "0002", "ConfirmedQty": "5.00"},
                ],
            },
            {
                "SalesOrderItem": "000020",
                "Material": "MAT2",
                "ToScheduleLines": [
                    {"ScheduleLine": "0001", "ConfirmedQty": "10.00"},
                ],
            },
        ],
    }
    shaped = wirepack.shape_input(order)
    delta = json.dumps(
        {
            "ToItems": [
                {
                    "SalesOrderItem": "000010",
                    "ToScheduleLines": [
                        {"ScheduleLine": "0002", "ConfirmedQty": "9.00"},
                    ],
                }
            ]
        }
    )

    # Without nested_id_fields -> lossy-replace guard blocks deletion of item 000020
    blocked = rehydrate_detailed(delta, shaped, mode="delta")
    assert blocked.fallback_used is True
    assert len(blocked.value["ToItems"]) == 2
    assert blocked.value["ToItems"][0]["ToScheduleLines"][1]["ConfirmedQty"] == "5.00"

    # With nested_id_fields for both levels -> exact 3-level merge preserving all siblings
    ok = rehydrate_detailed(
        delta,
        shaped,
        mode="delta",
        nested_id_fields={
            "ToItems": "SalesOrderItem",
            "ToScheduleLines": "ScheduleLine",
        },
        strict=True,
    )
    assert len(ok.value["ToItems"]) == 2
    assert ok.value["ToItems"][1]["Material"] == "MAT2"
    lines_10 = ok.value["ToItems"][0]["ToScheduleLines"]
    assert len(lines_10) == 2
    assert lines_10[0]["ConfirmedQty"] == "5.00"
    assert lines_10[1]["ConfirmedQty"] == "9.00"


def test_a3_agentic_loop_mid_write_exception_and_shadow_parity() -> None:
    """wrap_read/wrap_write mid-write exception invalidation + shadow=True zero mutation."""
    read_seq = 0
    vol_seq = 0

    def read_ref(k: str) -> dict[str, Any]:
        nonlocal read_seq
        read_seq += 1
        return {"k": k, "ver": read_seq}

    def read_vol(k: str) -> dict[str, Any]:
        nonlocal vol_seq
        vol_seq += 1
        return {"k": k, "vol": vol_seq}

    def write_crash(k: str) -> None:
        raise OSError(f"BAPI commit timeout on {k}")

    with wirepack.Run(session_id="loop-1") as run:
        r_ref = run.wrap_read(read_ref, volatile=False)
        r_vol = run.wrap_read(read_vol, volatile=True)
        w_err = run.wrap_write(write_crash)

        assert r_ref("A")["ver"] == 1
        assert r_ref("A")["ver"] == 1
        assert r_vol("A")["vol"] == 1
        assert r_vol("A")["vol"] == 2
        with pytest.raises(OSError):
            w_err("A")
        # Cache MUST be invalidated even though write raised!
        assert r_ref("A")["ver"] == 2
        assert run.report().dedup.cache_invalidations == 1

    # Shadow parity check
    raw_in = [
        {"ID": "001", "Status": "OPEN", "Extra": "X" * 50},
        {"ID": "002", "Status": "HOLD", "Extra": "Y" * 50},
        {"ID": "003", "Status": "OPEN", "Extra": "Z" * 50},
    ]
    snap = copy.deepcopy(raw_in)
    with wirepack.Run(session_id="shadow-loop", shadow=True) as srun:
        sr = srun.wrap_read(read_ref, volatile=False)
        v1 = sr("B")
        v2 = sr("B")
        assert v1["ver"] != v2["ver"]  # shadow never suppresses reads
        sh = srun.shape_input(raw_in, focus_fields=["ID", "Status"])
        assert sh.payload is raw_in
        assert raw_in == snap
        rep = srun.report()
        assert rep.dedup.shadow_duplicate_reads == 1
        assert rep.estimated.input_tokens_saved > 0


def test_a4_multi_provider_usage_and_budget_enforcement() -> None:
    """OpenAI dict/obj, Anthropic, Gemini camelCase/snake_case, SAP AI Core, and budget caps."""
    with wirepack.Run(max_tokens=5000) as run:
        # 1. OpenAI dict (reasoning_tokens must NOT double-count completion_tokens)
        u1 = run.record_usage(
            {
                "prompt_tokens": 200,
                "completion_tokens": 100,
                "total_tokens": 300,
                "prompt_tokens_details": {"cached_tokens": 150},
                "completion_tokens_details": {"reasoning_tokens": 80},
            }
        )
        assert u1.completion_tokens == 100 and u1.cached_tokens == 150

        # 2. OpenAI SDK object
        u2 = run.record_usage(
            SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150,
                prompt_tokens_details=SimpleNamespace(cached_tokens=64),
            )
        )
        assert u2.total_tokens == 150 and u2.cached_tokens == 64

        # 3. Anthropic dict (cache_creation_input_tokens must NOT count as cached_tokens)
        u3 = run.record_usage(
            {
                "input_tokens": 400,
                "output_tokens": 30,
                "cache_creation_input_tokens": 300,
                "cache_read_input_tokens": 100,
            }
        )
        assert u3.cached_tokens == 100 and u3.total_tokens == 430

        # 4. Gemini REST camelCase
        u4 = run.record_usage(
            {
                "usageMetadata": {
                    "promptTokenCount": 500,
                    "candidatesTokenCount": 20,
                    "thoughtsTokenCount": 80,
                    "totalTokenCount": 600,
                    "cachedContentTokenCount": 400,
                }
            }
        )
        assert u4.completion_tokens == 100 and u4.cached_tokens == 400

        # 5. Gemini google-genai SDK snake_case object
        u5 = run.record_usage(
            SimpleNamespace(
                usage_metadata=SimpleNamespace(
                    prompt_token_count=300,
                    candidates_token_count=25,
                    thoughts_token_count=25,
                    total_token_count=350,
                    cached_content_token_count=200,
                )
            )
        )
        assert u5.completion_tokens == 50 and u5.cached_tokens == 200

        # 6. SAP AI Core (omitted cached_tokens)
        u6 = run.record_usage({"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120})
        assert u6.cached_tokens is None

        rep = run.report()
        assert rep.provider_usage.total_tokens == 1950
        assert rep.provider_usage.cached_tokens == 914

    # Gemini thinking run exceeding max_tokens fails closed
    with wirepack.Run(max_tokens=100) as r_cap, pytest.raises(BudgetExceededError):
        r_cap.record_usage(
            {"promptTokenCount": 60, "candidatesTokenCount": 20, "thoughtsTokenCount": 30}
        )

    # Unrecognized usage fails closed when max_tokens configured
    with wirepack.Run(max_tokens=100) as r_unk, pytest.raises(BudgetExceededError):
        r_unk.record_usage({"weird_tokens": 10})


def test_a5_breakeven_matrix_and_prefix_hash_stability() -> None:
    """Sweep build_key_map() + verify PromptBuilder stability across dict orders and shapes."""
    sample_22 = {f"EnterpriseLongFieldName_{i:02d}": f"v{i}" for i in range(1, 23)}
    assert build_key_map(sample_22, expected_rows=1, mode="full").skipped_by_breakeven is False
    assert build_key_map(sample_22, expected_rows=50, mode="full").skipped_by_breakeven is False
    assert (
        build_key_map(
            sample_22, expected_rows=1, mode="delta", expected_calls=1
        ).skipped_by_breakeven
        is True
    )
    assert (
        build_key_map(
            sample_22,
            expected_rows=1,
            mode="delta",
            expected_calls=20,
            cached_read_factor=0.1,
        ).skipped_by_breakeven
        is False
    )
    assert (
        build_key_map(
            sample_22,
            expected_rows=1,
            mode="delta",
            editable_fields=["EnterpriseLongFieldName_01"],
            expected_changed_fields=1,
            expected_calls=1,
        ).skipped_by_breakeven
        is True
    )

    # Randomized dict key orders produce identical prefix_hash
    keys = list(sample_22.keys())
    rng = random.Random(42)
    hashes = set()
    for _ in range(10):
        shuffled_keys = keys[:]
        rng.shuffle(shuffled_keys)
        reordered = {k: sample_22[k] for k in shuffled_keys}
        p = PromptBuilder(static_blocks=["Sys", reordered]).build(dynamic_blocks=["q"])
        hashes.add(p.prefix_hash)
    assert len(hashes) == 1

    # Mixed tabular vs compact_json with hint_placement="dynamic" share exact prefix_hash
    tab_rows = [{"id": f"{i:04d}", "status": "OPEN", "amt": "10.50"} for i in range(10)]
    sh_tab = wirepack.shape_input(tab_rows)
    sh_obj = wirepack.shape_input({"id": "0001", "nested": {"a": 1}})
    assert sh_tab.shape == "tabular" and sh_obj.shape == "compact_json"
    p_tab = wirepack.assemble_prompt(
        static_blocks=["System"], dynamic_blocks=[sh_tab.payload], shaped=sh_tab
    )
    p_obj = wirepack.assemble_prompt(
        static_blocks=["System"], dynamic_blocks=[sh_obj.payload], shaped=sh_obj
    )
    assert p_tab.prefix_hash == p_obj.prefix_hash
