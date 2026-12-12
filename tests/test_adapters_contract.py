from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from wirepack.adapters.odata import (
    csn_to_focus_fields,
    extract_odata_envelope,
    inspect_csn_entity,
)
from wirepack.adapters.openai_compat import build_chat_kwargs
from wirepack.adapters.openai_compat import extract_text as extract_openai_text
from wirepack.adapters.openai_compat import extract_usage as extract_openai_usage
from wirepack.adapters.sap_ai_core import extract_text as extract_sap_text
from wirepack.adapters.sap_ai_core import extract_usage as extract_sap_usage
from wirepack.adapters.sap_ai_core import to_sap_messages
from wirepack.bench import SuiteResult, format_benchmark_table
from wirepack.cache.prefix import assemble_prompt
from wirepack.cli import main as cli_main

FIXTURES = Path(__file__).parent / "fixtures"


def test_openai_compat_sdk_object_and_dict_contracts() -> None:
    prompt = assemble_prompt(static_blocks=["Sys"], dynamic_blocks=["User"], provider="openai")
    kwargs = build_chat_kwargs(prompt, model="gpt-4o-mini", extra_params={"temperature": 0})
    assert kwargs["model"] == "gpt-4o-mini"
    assert kwargs["messages"][0]["role"] == "system"

    dict_resp = {
        "choices": [{"message": {"content": '{"k1": "OK"}'}}],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 15,
            "total_tokens": 135,
            "cached_tokens": None,
            "prompt_tokens_details": {"cached_tokens": 80},
        },
    }
    assert extract_openai_text(dict_resp) == '{"k1": "OK"}'
    u1 = extract_openai_usage(dict_resp)
    assert u1.prompt_tokens == 120
    assert u1.cached_tokens == 80

    sdk_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))],
        usage=SimpleNamespace(
            prompt_tokens=1500,
            completion_tokens=10,
            total_tokens=1510,
            prompt_tokens_details=SimpleNamespace(cached_tokens=1280),
        ),
    )
    assert extract_openai_text(sdk_resp) == "hello"
    u2 = extract_openai_usage(sdk_resp)
    assert u2.total_tokens == 1510
    assert u2.cached_tokens == 1280


def test_sap_ai_core_mock_contracts_omit_cached_tokens_gracefully() -> None:
    prompt = assemble_prompt(static_blocks=["Sys"], dynamic_blocks=["Dyn"], provider="anthropic")
    sap_msgs = to_sap_messages(prompt)
    assert sap_msgs == [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Dyn"},
    ]

    mock_orch_resp = SimpleNamespace(
        orchestration_result=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"status":"OK"}'))],
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=25, total_tokens=225),
        )
    )
    assert extract_sap_text(mock_orch_resp) == '{"status":"OK"}'
    usage = extract_sap_usage(mock_orch_resp)
    assert usage.prompt_tokens == 200
    assert usage.completion_tokens == 25
    assert usage.total_tokens == 225
    assert usage.cached_tokens is None


def test_odata_csn_adapter_and_cli() -> None:
    csn_path = FIXTURES / "sample_csn.json"
    entities = inspect_csn_entity(csn_path, entity_name="OrderService.Orders")
    assert entities["OrderService.Orders"]["totalAmount"]["edm_type"] == "Edm.Decimal"
    assert entities["OrderService.Orders"]["sequenceId"]["edm_type"] == "Edm.Int64"

    focus = csn_to_focus_fields(csn_path, "OrderService.Orders")
    assert "Customer" not in focus
    assert "orderNumber" in focus

    v4_raw = json.loads((FIXTURES / "odata_v4_cap_service.json").read_text(encoding="utf-8"))
    cleaned, pag = extract_odata_envelope(v4_raw)
    assert len(cleaned) == 3
    assert pag.truncated == "false"

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main(["inspect-csn", str(csn_path), "--entity", "OrderService.Orders"])
    assert rc == 0
    assert "Edm.Decimal" in buf.getvalue()

    buf_bench = io.StringIO()
    with redirect_stdout(buf_bench):
        rc_b = cli_main(["bench"])
    assert rc_b == 0
    out_b = buf_bench.getvalue()
    assert "OData V2 80-Col (Zero-Config)" in out_b
    assert "OData V2 80-Col (Focus + Carry-Through)" in out_b
    assert "2-Call Prompt-Cache Sub-Benchmark" in out_b
    assert "100.0%" in out_b

    live_table = format_benchmark_table(
        [
            SuiteResult(
                name="SuiteA",
                raw_in_chars=100,
                wire_in_chars=50,
                raw_in_tokens=25,
                wire_in_tokens=13,
                raw_out_chars=100,
                wire_out_chars=20,
                raw_out_tokens=25,
                wire_out_tokens=5,
                static_prefix_pct=50.0,
                rehydrate_accuracy_pct=100.0,
                cpu_overhead_ms=1.0,
                shape_used="tabular",
                raw_live_prompt_tokens=100,
                raw_live_completion_tokens=80,
                raw_live_total_tokens=180,
                raw_live_wall_ms=1000.0,
                raw_live_accuracy_pct=98.8,
                wire_live_prompt_tokens=50,
                wire_live_completion_tokens=20,
                wire_live_total_tokens=70,
                wire_live_cached_tokens=None,
                wire_live_wall_ms=300.0,
            ),
            SuiteResult(
                name="SuiteB",
                raw_in_chars=100,
                wire_in_chars=50,
                raw_in_tokens=25,
                wire_in_tokens=13,
                raw_out_chars=100,
                wire_out_chars=20,
                raw_out_tokens=25,
                wire_out_tokens=5,
                static_prefix_pct=50.0,
                rehydrate_accuracy_pct=100.0,
                cpu_overhead_ms=1.0,
                shape_used="compact_json",
                raw_live_note="Limit (OTPM/TPM)",
                wire_live_prompt_tokens=50,
                wire_live_completion_tokens=20,
                wire_live_total_tokens=70,
                wire_live_wall_ms=250.0,
            ),
        ]
    )
    assert "98.8% vs 100.0%" in live_table
    assert "Limit (OTPM/TPM) -> 50" in live_table
