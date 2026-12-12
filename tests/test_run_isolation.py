from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

import wirepack


def test_threadpool_isolation_no_cross_run_leakage() -> None:
    def _worker(user_id: str, amount: str) -> tuple[str, dict[str, str], int]:
        calls = 0

        def read_ref(code: str) -> dict[str, str]:
            nonlocal calls
            calls += 1
            return {"user": user_id, "code": code, "secret": f"secret-{user_id}"}

        with wirepack.Run(session_id=f"sess-{user_id}", max_turns=5) as run:
            wrapped = run.wrap_read(read_ref, volatile=False)
            r1 = wrapped("C1")
            r2 = wrapped("C1")  # dedup hit inside THIS run only
            assert r1 == r2
            assert calls == 1

            payload = {
                "SalesOrder": f"000{user_id}",
                "Amount": amount,
                "SecretTag": f"tag-{user_id}",
            }
            shaped = run.shape_input(payload, focus_fields=["SalesOrder", "Amount"])
            prompt = run.build_prompt(
                static_blocks=["System"],
                dynamic_blocks=[{"data": shaped.payload}],
            )
            assert f"tag-{user_id}" not in prompt.dynamic_suffix
            run.record_usage({"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30})
            restored = run.rehydrate(
                json.dumps({"SalesOrder": f"000{user_id}", "Amount": amount}),
                shaped,
            )
            rep = run.report()
            assert rep.dedup.dedup_hits == 1
            return user_id, restored, rep.provider_usage.total_tokens

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_worker, str(i), f"{i}.50") for i in range(1, 13)]
        results = [f.result() for f in futures]

    for uid, restored, total_tok in results:
        assert restored["SecretTag"] == f"tag-{uid}"
        assert restored["SalesOrder"] == f"000{uid}"
        assert total_tok == 30


async def test_asyncio_gather_and_to_thread_isolation() -> None:
    async def _async_worker(idx: int) -> tuple[int, dict[str, str]]:
        calls = 0

        async def async_lookup(key: str) -> dict[str, str]:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.001)
            return {"idx": str(idx), "key": key}

        def blocking_helper(v: str) -> dict[str, str]:
            return {"idx": str(idx), "v": v}

        async with wirepack.AsyncRun(session_id=f"async-{idx}") as run:
            r_fn = run.wrap_read(async_lookup, volatile=False)
            b_fn = run.wrap_read(blocking_helper, volatile=False)

            res1 = await r_fn("K")
            res2 = await r_fn("K")
            assert res1 == res2
            assert calls == 1

            t1 = await asyncio.to_thread(b_fn, "X")
            t2 = await asyncio.to_thread(b_fn, "X")
            assert t1 == t2
            assert run.report().dedup.dedup_hits == 2

            shaped = run.shape_input(
                {"ID": f"00{idx}", "Private": f"priv-{idx}"},
                focus_fields=["ID"],
            )
            restored = run.rehydrate(json.dumps({"ID": f"00{idx}"}), shaped)
            return idx, restored

    outputs = await asyncio.gather(*(_async_worker(i) for i in range(8)))
    for idx, restored in outputs:
        assert restored["Private"] == f"priv-{idx}"
        assert restored["ID"] == f"00{idx}"


def test_mark_write_and_wrap_write_invalidate_cache() -> None:
    counter = 0

    def read_item(item_id: str) -> dict[str, int]:
        nonlocal counter
        counter += 1
        return {"id": int(item_id), "version": counter}

    def write_item(item_id: str) -> str:
        return f"updated-{item_id}"

    with wirepack.Run() as run:
        r = run.wrap_read(read_item, volatile=False)
        w = run.wrap_write(write_item)

        assert r("1")["version"] == 1
        assert r("1")["version"] == 1  # cached
        assert counter == 1

        w("1")  # invalidates read cache immediately
        assert r("1")["version"] == 2
        assert counter == 2

        run.mark_write()
        assert r("1")["version"] == 3
        assert counter == 3
        assert run.report().dedup.cache_invalidations == 2


def test_shadow_mode_passes_raw_and_tracks_estimates() -> None:
    calls = 0

    def read_ref() -> str:
        nonlocal calls
        calls += 1
        return "ref"

    raw_payload = {
        "d": {
            "results": [
                {"ID": "0001", "Status": "OPEN", "Extra": "heavy" * 10},
                {"ID": "0002", "Status": "OPEN", "Extra": "heavy" * 10},
                {"ID": "0003", "Status": "HOLD", "Extra": "heavy" * 10},
            ]
        }
    }

    with wirepack.Run(session_id="shadow-1", shadow=True) as run:
        r = run.wrap_read(read_ref, volatile=False)
        r()
        r()
        assert calls == 2  # shadow never suppresses real reads

        shaped = run.shape_input(raw_payload, focus_fields=["ID", "Status"])
        assert shaped.payload == raw_payload  # unmodified original passed through
        assert shaped.shape == "passthrough"
        run.record_usage({"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120})
        rep = run.report()
        assert rep.shadow is True
        assert rep.dedup.shadow_duplicate_reads == 1
        assert rep.estimated.input_tokens_saved > 0
        assert rep.provider_usage.cached_tokens is None
        assert rep.provider_usage.total_tokens == 120


def test_budget_caps_fail_closed() -> None:
    with wirepack.Run(max_turns=1) as run:
        run.record_usage({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
        with pytest.raises(wirepack.BudgetExceededError) as exc_info:
            run.record_usage({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
        assert exc_info.value.limit_name == "max_turns"

    with wirepack.Run(max_tool_calls=2) as run:
        fn = run.wrap_read(lambda x: x, volatile=True)
        fn(1)
        fn(2)
        with pytest.raises(wirepack.BudgetExceededError) as exc_info2:
            fn(3)
        assert exc_info2.value.limit_name == "max_tool_calls"

    with wirepack.Run(max_tokens=50) as run:
        run.record_usage({"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30})
        with pytest.raises(wirepack.BudgetExceededError) as exc_info3:
            run.record_usage({"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30})
        assert exc_info3.value.limit_name == "max_tokens"
