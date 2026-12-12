"""Matrix 1 Audit: Multi-Flow Architecture Simulation (5 topologies)."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from typing import Any

import pytest

import wirepack
from wirepack.cache.prefix import PromptBuilder
from wirepack.sieve import filter_where


def test_flow1_middleware_roundtrip_zero_config_and_focus() -> None:
    """UI -> CAPM/Middleware -> GenAI -> Middleware -> Backend."""
    backend_payload = {
        "d": {
            "__count": "2",
            "results": [
                {
                    "__metadata": {"type": "SRV.Order"},
                    "SalesOrder": "0000012345",
                    "TotalNetAmount": "12500.50",
                    "OverallSDProcessStatus": "B",
                    "DeliveryBlockReason": None,
                    "SDDocumentReason": "",
                    "ZZ_CustomField": "KEEP_ME",
                },
                {
                    "__metadata": {"type": "SRV.Order"},
                    "SalesOrder": "0000012346",
                    "TotalNetAmount": "450.00",
                    "OverallSDProcessStatus": "A",
                    "DeliveryBlockReason": "01",
                    "SDDocumentReason": "R1",
                    "ZZ_CustomField": "KEEP_ME_2",
                },
            ],
        }
    }

    with wirepack.Run(session_id="mw-1") as run:
        shaped = run.shape_input(
            backend_payload,
            focus_fields=["SalesOrder", "OverallSDProcessStatus"],
            id_field="SalesOrder",
        )
        prompt = run.build_prompt(
            static_blocks=["Update status.", shaped.legend],
            dynamic_blocks=[{"data": shaped.payload}],
        )
        assert "KEEP_ME" not in prompt.dynamic_suffix
        # Simulated LLM delta
        llm_delta = {"0000012345": {"OverallSDProcessStatus": "C"}}
        compact_delta = {
            k: wirepack.compact_keys(v, shaped.key_map) for k, v in llm_delta.items()
        }
        restored = run.rehydrate(
            json.dumps(compact_delta),
            shaped,
            mode="delta",
            id_field="SalesOrder",
        )

    assert restored[0]["SalesOrder"] == "0000012345"
    assert restored[0]["TotalNetAmount"] == "12500.50"
    assert restored[0]["OverallSDProcessStatus"] == "C"
    assert restored[0]["DeliveryBlockReason"] is None
    assert restored[0]["SDDocumentReason"] == ""
    assert restored[0]["ZZ_CustomField"] == "KEEP_ME"
    assert restored[1]["OverallSDProcessStatus"] == "A"


def test_flow2_agentic_tool_loop_volatile_and_exception_on_write() -> None:
    """UI -> GenAI -> Read/Write Tools -> Backend (including write raising exception)."""
    static_calls = 0
    volatile_calls = 0

    def read_catalog(code: str) -> dict[str, str]:
        nonlocal static_calls
        static_calls += 1
        return {"code": code, "desc": f"Catalog-{code}"}

    def read_live_status(order_id: str) -> dict[str, Any]:
        nonlocal volatile_calls
        volatile_calls += 1
        return {"order_id": order_id, "seq": volatile_calls}

    def failing_write(order_id: str) -> None:
        raise RuntimeError(f"ABAP lock failed for {order_id}")

    with wirepack.Run(session_id="agent-1") as run:
        r_cat = run.wrap_read(read_catalog, volatile=False)
        r_stat = run.wrap_read(read_live_status, volatile=True)
        w_fail = run.wrap_write(failing_write)

        assert r_cat("MAT1") == {"code": "MAT1", "desc": "Catalog-MAT1"}
        assert r_cat("MAT1") == {"code": "MAT1", "desc": "Catalog-MAT1"}
        assert static_calls == 1

        assert r_stat("001")["seq"] == 1
        assert r_stat("001")["seq"] == 2
        assert volatile_calls == 2

        with pytest.raises(RuntimeError, match="ABAP lock failed"):
            w_fail("001")

        # Even if write failed, cache MUST be invalidated (finally block)
        assert r_cat("MAT1")["code"] == "MAT1"
        assert static_calls == 2
        assert run.report().dedup.cache_invalidations == 1


async def test_flow3_mixed_sync_async_crash_isolation() -> None:
    """Crash in one Run must never corrupt concurrent Run or AsyncRun instances."""

    def sync_worker(i: int) -> str:
        with wirepack.Run(session_id=f"sync-{i}") as run:
            shaped = run.shape_input({"ID": f"00{i}", "Secret": f"S-{i}"}, focus_fields=["ID"])
            if i == 2:
                raise ValueError("Simulated mid-run crash")
            out = run.rehydrate(json.dumps({"ID": f"00{i}"}), shaped)
            return str(out["Secret"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(sync_worker, i) for i in range(6)]
        results: list[str] = []
        crashed = 0
        for f in futs:
            try:
                results.append(f.result())
            except ValueError:
                crashed += 1
        assert crashed == 1
        assert sorted(results) == ["S-0", "S-1", "S-3", "S-4", "S-5"]

    async def async_worker(i: int) -> str:
        async with wirepack.AsyncRun(session_id=f"async-{i}") as run:
            fn = run.wrap_read(lambda x: {"x": x, "u": i}, volatile=False)
            v1 = await asyncio.to_thread(fn, "k")
            v2 = await asyncio.to_thread(fn, "k")
            assert v1 == v2
            assert run.report().dedup.dedup_hits == 1
            if i == 1:
                raise RuntimeError("Async crash")
            return f"ok-{i}"

    res = await asyncio.gather(*(async_worker(i) for i in range(4)), return_exceptions=True)
    assert sum(1 for r in res if isinstance(r, RuntimeError)) == 1
    assert [r for r in res if not isinstance(r, BaseException)] == ["ok-0", "ok-2", "ok-3"]


def test_flow4_partial_adoption_and_shadow_zero_mutation() -> None:
    """Read-only sieve + shape_input, standalone PromptBuilder, and shadow=True zero mutation."""
    rows = [
        {"id": "001", "status": "OPEN", "amount": Decimal("10.50")},
        {"id": "002", "status": "CLOSED", "amount": Decimal("20.00")},
        {"id": "003", "status": "OPEN", "amount": Decimal("30.00")},
        {"id": "004", "status": "OPEN", "amount": Decimal("40.00")},
    ]
    open_rows = filter_where(rows, where={"status": "OPEN"})
    assert len(open_rows) == 3

    pb = PromptBuilder(static_blocks=["Summarize open orders."])
    prompt_res = pb.build(dynamic_blocks=[open_rows])
    assert prompt_res.warnings == []

    # shadow=True must not mutate input, prompt, tool call, or output
    raw_input = {"d": {"results": rows}}
    snapshot = json.loads(json.dumps(rows, default=str))
    tool_calls = 0

    def fetch_ref() -> dict[str, str]:
        nonlocal tool_calls
        tool_calls += 1
        return {"ref": "val"}

    with wirepack.Run(session_id="shadow-check", shadow=True) as run:
        wrapped = run.wrap_read(fetch_ref, volatile=False)
        assert wrapped() == {"ref": "val"}
        assert wrapped() == {"ref": "val"}
        assert tool_calls == 2

        shaped = run.shape_input(raw_input, focus_fields=["id", "status"])
        assert shaped.payload is raw_input
        assert shaped.shape == "passthrough"

        # Verify raw_input was never mutated
        assert [r["id"] for r in raw_input["d"]["results"]] == [s["id"] for s in snapshot]

        rehydrated = run.rehydrate('{"summary": "3 open"}', shaped)
        assert rehydrated == {"summary": "3 open"}
        rep = run.report()
        assert rep.shadow is True
        assert rep.dedup.shadow_duplicate_reads == 1
        assert rep.dedup.dedup_hits == 0


def test_flow5_non_ai_bypass_no_global_side_effects() -> None:
    """Confirm wirepack leaves unrelated dicts/functions untouched."""
    direct_payload = {"SalesOrder": "00001", "Amount": "10.00"}
    copy_before = dict(direct_payload)
    # Simply importing and running a Run on another payload has zero side effect
    with wirepack.Run() as run:
        run.shape_input({"a": 1, "b": 2})
    assert direct_payload == copy_before
