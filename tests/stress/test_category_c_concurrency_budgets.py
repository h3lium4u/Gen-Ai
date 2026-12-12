"""Category C Stress Tests: Concurrency, Lifecycle, Immutability & Budget Torture."""

from __future__ import annotations

import asyncio
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

import wirepack
from wirepack.sieve import filter_where, group_summary, project_fields, top_k
from wirepack.types import BudgetExceededError


def test_c1_use_after_close_lifecycle() -> None:
    """Exiting Run/AsyncRun clears caches & parked fields cleanly without crashing."""
    with wirepack.Run(session_id="closed-test") as run:
        fn = run.wrap_read(lambda x: {"x": x}, volatile=False)
        fn("a")
        shaped = run.shape_input({"ID": "1", "Secret": "S"}, focus_fields=["ID"])
        assert shaped.parked_fields == {"Secret": "S"}

    # After __exit__, parked_fields cleared and report() still works
    assert shaped.parked_fields is None
    rep = run.report()
    assert rep.dedup.read_calls == 1

    # Calling methods after close does not deadlock or raise unexpected errors
    sh2 = run.shape_input({"ID": "2"})
    assert sh2.verified is True
    assert run.build_prompt(static_blocks=["Sys"], dynamic_blocks=["q"]).prefix_hash
    assert run.rehydrate('{"ID": "2"}', sh2) == {"ID": "2"}


def test_c2_cross_run_shaped_payload_handoff() -> None:
    """Shape in Run A, close Run A, rehydrate in Run B: check counter isolation & parked state."""
    with wirepack.Run(session_id="run-A") as run_a:
        shaped = run_a.shape_input({"ID": "001", "Secret": "Alice"}, focus_fields=["ID"])
        assert shaped.parked_fields == {"Secret": "Alice"}

    # Note: Run A's close() cleared shaped.parked_fields!
    # Check what happens when handed to Run B after Run A closed:
    with wirepack.Run(session_id="run-B") as run_b:
        restored = run_b.rehydrate('{"ID": "001"}', shaped, mode="delta", id_field="ID")
        # In delta mode, shaped.cleaned_payload still preserves Secret!
        assert restored["Secret"] == "Alice"
        assert run_b.report().session_id == "run-B"
        assert run_b.report().provider_usage.total_tokens == 0


async def test_c3_high_contention_24_threads_and_48_async_tasks() -> None:
    """24 threads + 48 concurrent asyncio tasks with deliberate crashes and zero leakage."""

    def thread_worker(tid: int) -> str:
        with wirepack.Run(session_id=f"t-{tid}") as run:
            r_fn = run.wrap_read(lambda k: {"tid": tid, "k": k}, volatile=False)
            w_fn = run.wrap_write(lambda: "ok")
            assert r_fn("X")["tid"] == tid
            assert r_fn("X")["tid"] == tid
            w_fn()
            assert r_fn("X")["tid"] == tid
            sh = run.shape_input(
                {"ID": f"{tid:04d}", "Private": f"priv-t-{tid}"},
                focus_fields=["ID"],
                id_field="ID",
            )
            if tid % 2 == 0:
                raise RuntimeError(f"Deliberate thread crash {tid}")
            out = run.rehydrate(json.dumps({"ID": f"{tid:04d}"}), sh, mode="full", id_field="ID")
            assert out["Private"] == f"priv-t-{tid}"
            return str(out["Private"])

    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(thread_worker, i) for i in range(24)]
        ok_t: list[str] = []
        err_t = 0
        for f in futs:
            try:
                ok_t.append(f.result())
            except RuntimeError:
                err_t += 1
        assert err_t == 12
        assert len(ok_t) == 12

    async def async_worker(aid: int) -> str:
        async with wirepack.AsyncRun(session_id=f"a-{aid}") as run:
            fn = run.wrap_read(lambda k: {"aid": aid, "k": k}, volatile=False)
            v1 = await asyncio.to_thread(fn, "K")
            v2 = await asyncio.to_thread(fn, "K")
            assert v1["aid"] == aid and v2["aid"] == aid
            sh = run.shape_input(
                {"ID": f"{aid:04d}", "Private": f"priv-a-{aid}"},
                focus_fields=["ID"],
                id_field="ID",
            )
            if aid % 2 == 0:
                raise ValueError(f"Deliberate async crash {aid}")
            out = run.rehydrate(json.dumps({"ID": f"{aid:04d}"}), sh, mode="full", id_field="ID")
            assert out["Private"] == f"priv-a-{aid}"
            return str(out["Private"])

    res = await asyncio.gather(*(async_worker(i) for i in range(48)), return_exceptions=True)
    assert sum(1 for r in res if isinstance(r, ValueError)) == 24
    assert sum(1 for r in res if isinstance(r, str)) == 24


def test_c4_reentrancy_rlock_and_unhashable_tool_args() -> None:
    """Nested wrap_read -> mark_write -> wrap_read (RLock) + unhashable/custom args."""

    class CustomObj:
        def __repr__(self) -> str:
            return "<CustomObj>"

    with wirepack.Run() as run:
        inner_calls = 0

        def inner(d: dict[str, Any]) -> dict[str, Any]:
            nonlocal inner_calls
            inner_calls += 1
            return {"seen": d, "calls": inner_calls}

        r_inner = run.wrap_read(inner, volatile=False)

        def outer(arg_set: set[int], obj: CustomObj) -> dict[str, Any]:
            v1 = r_inner({"s": sorted(arg_set), "o": obj})
            run.mark_write()
            v2 = r_inner({"s": sorted(arg_set), "o": obj})
            return {"v1": v1, "v2": v2}

        r_outer = run.wrap_read(outer, volatile=False)
        res = r_outer({3, 1, 2}, CustomObj())
        assert res["v1"]["calls"] == 1
        assert res["v2"]["calls"] == 2  # mark_write invalidated inner inside outer without deadlock


def test_c5_budget_boundary_torture() -> None:
    """Zero/negative caps, exact equality vs +1, bool/negative token counts."""
    with wirepack.Run(max_turns=0) as r0, pytest.raises(BudgetExceededError):
        r0.record_turn()

    with wirepack.Run(max_tool_calls=0) as r1:
        fn = r1.wrap_read(lambda: 1)
        with pytest.raises(BudgetExceededError):
            fn()

    with wirepack.Run(max_tokens=0) as r2:
        r2.record_usage({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        with pytest.raises(BudgetExceededError):
            r2.record_usage({"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1})

    # bool token counts must NOT be accepted as valid int usage!
    with wirepack.Run(max_tokens=100) as r_bool, pytest.raises(BudgetExceededError):
        r_bool.record_usage({"prompt_tokens": True})

    # Negative cap & negative token counts check
    with wirepack.Run(max_tokens=-1) as r_neg, pytest.raises(BudgetExceededError):
        r_neg.record_usage({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})

    with wirepack.Run(max_tokens=100) as r_neg_tok:
        with pytest.raises(BudgetExceededError):
            r_neg_tok.record_usage({"prompt_tokens": -100, "total_tokens": -100})
        assert r_neg_tok.report().unrecognized_usage_calls == 1

    with wirepack.Run(max_tokens=None) as r_neg_open:
        rec = r_neg_open.record_usage({"prompt_tokens": -100, "total_tokens": -100})
        assert rec.total_tokens == 0
        rep_open = r_neg_open.report()
        assert rep_open.unrecognized_usage_calls == 1
        assert rep_open.provider_usage.total_tokens == 0

    with (
        wirepack.Run(max_tokens=100) as r_neg_rec,
        pytest.raises(BudgetExceededError),
    ):
        r_neg_rec.record_usage(
            wirepack.UsageRecord(prompt_tokens=-5, completion_tokens=0, total_tokens=-5)
        )


def test_c6_deep_immutability_invariant_across_all_apis() -> None:
    """Every core API must leave caller-owned structures completely unmutated."""
    raw = {
        "d": {
            "__count": "2",
            "results": [
                {"__metadata": {"t": "X"}, "ID": "001", "Amt": "12.50", "Nested": {"a": [1, 2]}},
                {"__metadata": {"t": "X"}, "ID": "002", "Amt": "20.00", "Nested": {"a": [3, 4]}},
            ],
        }
    }
    snap = copy.deepcopy(raw)

    cleaned, _ = wirepack.strip_wire_clutter(raw)
    assert raw == snap

    rows_snap = copy.deepcopy(cleaned)
    _ = filter_where(cleaned, where={"ID": "001"})
    _ = top_k(cleaned, 1, key="Amt")
    _ = group_summary(cleaned, "ID", {"s": ("sum", "Amt")})
    _ = project_fields(cleaned, ["ID"])
    assert cleaned == rows_snap

    sh = wirepack.shape_input(raw, focus_fields=["ID", "Amt"], id_field="ID")
    assert raw == snap

    _ = wirepack.assemble_prompt(
        static_blocks=["Sys", sh.legend], dynamic_blocks=[raw], shaped=sh
    )
    assert raw == snap

    _ = wirepack.rehydrate('[{"ID": "001", "Amt": "99.00"}]', sh, mode="full", id_field="ID")
    _ = wirepack.rehydrate("not json", sh, mode="delta", strict=False)
    assert raw == snap
