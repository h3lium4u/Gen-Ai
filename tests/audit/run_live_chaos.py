"""Live Chaos & Adversarial Stress Harness for wirepack (Gemini Flash + Groq).

Reads GEMINI_API_KEY and GROQ_API_KEY strictly from environment variables.
Never prints or writes API keys.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

import wirepack
from wirepack.adapters.openai_compat import build_chat_kwargs, extract_text, extract_usage
from wirepack.bench import run_benchmark_suites, run_prompt_cache_benchmark
from wirepack.codec.input import serialize_json
from wirepack.codec.output import build_output_instruction


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "wirepack-chaos/0.1", **headers},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    data["_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return dict(data)


def run_gemini_chaos(gemini_key: str) -> dict[str, Any]:
    """Test Gemini Flash models (OpenAI-compat + native cachedContentTokenCount + chaos cases)."""
    results: dict[str, Any] = {}
    oai_url = "https://generativelanguage.googleapis.com/v1beta/openai"

    # Run A/B suite on gemini-3.5-flash-lite (we already captured gemini-3.5-flash above!)
    for model in ("gemini-3.5-flash-lite", "gemini-3.8-flash"):
        print(f"--- Running A/B on {model} ---", flush=True)
        try:
            suites = run_benchmark_suites(
                live_openai_url=oai_url,
                model=model,
                api_key=gemini_key,
            )
            results[f"ab_{model}"] = [
                {
                    "suite": s.name,
                    "raw_tok": s.raw_live_total_tokens,
                    "wire_tok": s.wire_live_total_tokens,
                    "raw_acc": s.raw_live_accuracy_pct,
                    "wire_acc": s.rehydrate_accuracy_pct,
                    "raw_ms": s.raw_live_wall_ms,
                    "wire_ms": s.wire_live_wall_ms,
                    "raw_note": s.raw_live_note,
                }
                for s in suites
            ]
            print(json.dumps(results[f"ab_{model}"], indent=2), flush=True)
        except Exception as exc:
            results[f"ab_{model}_err"] = str(exc)
            print(f"{model} err: {exc}", flush=True)

    # Test 2-call Prompt Cache on Gemini 3.5 Flash & 3.5 Flash-Lite (OpenAI-compat + native)
    for cache_model in ("gemini-3.5-flash", "gemini-3.5-flash-lite"):
        print(f"--- Running OAI cache bench on {cache_model} ---", flush=True)
        try:
            cache_oai = run_prompt_cache_benchmark(
                live_openai_url=oai_url,
                model=cache_model,
                api_key=gemini_key,
            )
            results[f"oai_cache_{cache_model}"] = [vars(c) for c in cache_oai]
            print(json.dumps(results[f"oai_cache_{cache_model}"], indent=2), flush=True)
        except Exception as exc:
            results[f"oai_cache_{cache_model}_err"] = str(exc)
            print(f"cache {cache_model} err: {exc}", flush=True)

    # Native Gemini generateContent 2-call implicit prefix cache + usageMetadata test
    static_pad = ("SAP OrderService.Orders schema rule and ISO lookup entry. " * 220).strip()
    native_url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent"
        f"?key={gemini_key}"
    )
    native_calls: list[dict[str, Any]] = []
    for idx in (1, 2):
        try:
            resp = _post_json(
                native_url,
                {
                    "systemInstruction": {"parts": [{"text": static_pad}]},
                    "contents": [
                        {"role": "user", "parts": [{"text": f"Return JSON: {{\"call\": {idx}}}"}]}
                    ],
                    "generationConfig": {"temperature": 0},
                },
                {},
            )
            um = resp.get("usageMetadata", {})
            native_calls.append(
                {
                    "call": idx,
                    "wall_ms": resp.get("_wall_ms"),
                    "usageMetadata": um,
                }
            )
        except Exception as exc:
            native_calls.append({"call": idx, "err": str(exc)})
    results["gemini_native_cache"] = native_calls

    # Diagnose OData V2 80-Col (Zero-Config) failure on gemini-3.5-flash
    from wirepack.bench import _build_odata_v2_80col_payload

    with wirepack.Run(session_id="diag-80col") as run_diag:
        v2_raw = _build_odata_v2_80col_payload()
        shaped_v2 = run_diag.shape_input(v2_raw, focus_fields=None, id_field="SalesOrder")
        instr_v2 = build_output_instruction(
            wirepack.OutputKeyMap(shaped_v2.key_map, shaped_v2.reverse_key_map, shaped_v2.legend),
            mode="delta",
            id_field="SalesOrder",
        )
        updates_v2 = {
            "0000012341": {"OverallSDProcessStatus": "C"},
            "0000012342": {"OverallSDProcessStatus": "C"},
        }
        prompt_v2 = run_diag.build_prompt(
            static_blocks=[
                "You are an enterprise API automation assistant. "
                "Update the requested order status deterministically and return JSON only.",
                instr_v2,
            ],
            dynamic_blocks=[
                {
                    "instruction": f"Set status per {json.dumps(updates_v2)}",
                    "data": shaped_v2.payload,
                }
            ],
        )
        try:
            resp_v2 = _post_json(
                f"{oai_url}/chat/completions",
                build_chat_kwargs(
                    prompt_v2,
                    model="gemini-3.5-flash",
                    extra_params={"temperature": 0, "max_tokens": 512},
                ),
                {"Authorization": f"Bearer {gemini_key}"},
            )
            results["diag_80col_zero_config"] = {
                "finish_reason": resp_v2.get("choices", [{}])[0].get("finish_reason"),
                "raw_text": extract_text(resp_v2),
                "usage": resp_v2.get("usage"),
            }
        except Exception as exc:
            results["diag_80col_zero_config_err"] = str(exc)

    # Adversarial chaos test on gemini-3.5-flash: leading zeros, adversarial chars, row reorder risk
    chaos_rows = [
        {"ID": "0000012345", "Amt": "12500.50", "Note": "pipe|back\\slash\nnewline", "Status": "B"},
        {"ID": "0000012346", "Amt": "0.000", "Note": "normal", "Status": "B"},
        {"ID": "0000012347", "Amt": "-199.95", "Note": "\\N|\\A|fake", "Status": "A"},
    ]
    with wirepack.Run(session_id="chaos-gem") as run:
        shaped = run.shape_input(chaos_rows, focus_fields=["ID", "Amt", "Status"], id_field="ID")
        instr = build_output_instruction(
            wirepack.OutputKeyMap(shaped.key_map, shaped.reverse_key_map, shaped.legend),
            mode="full",
            id_field="ID",
        )
        prompt = run.build_prompt(
            static_blocks=[
                "Return ALL 3 rows sorted descending by ID with Status='C' for 0000012345.",
                instr,
            ],
            dynamic_blocks=[shaped.payload],
        )
        try:
            resp = _post_json(
                f"{oai_url}/chat/completions",
                build_chat_kwargs(
                    prompt, model="gemini-3.5-flash", extra_params={"temperature": 0}
                ),
                {"Authorization": f"Bearer {gemini_key}"},
            )
            txt = extract_text(resp)
            rehyd = run.rehydrate(txt, shaped, mode="full", id_field="ID")
            results["gemini_chaos_reorder"] = {
                "raw_llm_text": txt,
                "rehydrated": rehyd,
            }
        except Exception as exc:
            results["gemini_chaos_reorder_err"] = str(exc)

    return results


def run_groq_chaos(groq_key: str) -> dict[str, Any]:
    """Run adversarial Plain-Prompted-Delta vs Wirepack-ShortKey-Delta on Groq."""
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        f"EnterpriseLongFieldName_{i:02d}": f"val_{i}" for i in range(1, 21)
    }
    payload["SalesOrder"] = "0000012345"
    payload["OverallSDProcessStatus"] = "B"

    out: dict[str, Any] = {}
    for model, extra in (
        ("openai/gpt-oss-120b", {"reasoning_effort": "low"}),
        ("qwen/qwen3.8-27b", {}),
    ):
        try:
            # 1. Plain Prompted Delta (no short keys, no wirepack)
            plain_resp = _post_json(
                url,
                {
                    "model": model,
                    "temperature": 0,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Return ONLY a JSON object with ONLY the modified field(s).",
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Set OverallSDProcessStatus to 'C':\n{serialize_json(payload)}"
                            ),
                        },
                    ],
                    **extra,
                },
                {"Authorization": f"Bearer {groq_key}"},
            )
            # 2. Wirepack Short-Key Delta
            with wirepack.Run() as run:
                shaped = run.shape_input(payload, id_field="SalesOrder")
                instr = build_output_instruction(
                    wirepack.OutputKeyMap(shaped.key_map, shaped.reverse_key_map, shaped.legend),
                    mode="delta",
                    id_field="SalesOrder",
                )
                prompt = run.build_prompt(
                    static_blocks=[instr],
                    dynamic_blocks=[f"Set OverallSDProcessStatus to 'C':\n{shaped.payload}"],
                )
                wire_resp = _post_json(
                    url,
                    build_chat_kwargs(
                        prompt, model=model, extra_params={"temperature": 0, **extra}
                    ),
                    {"Authorization": f"Bearer {groq_key}"},
                )
                rehyd = run.rehydrate(extract_text(wire_resp), shaped, mode="delta")
            out[model] = {
                "plain_delta_usage": extract_usage(plain_resp).__dict__,
                "plain_delta_text": extract_text(plain_resp),
                "wire_delta_usage": extract_usage(wire_resp).__dict__,
                "wire_delta_text": extract_text(wire_resp),
                "rehydrated_status": rehyd.get("OverallSDProcessStatus")
                if isinstance(rehyd, dict)
                else None,
            }
        except Exception as exc:
            out[f"{model}_err"] = str(exc)
    return out


if __name__ == "__main__":
    summary: dict[str, Any] = {}
    gem = os.environ.get("GEMINI_API_KEY")
    grq = os.environ.get("GROQ_API_KEY")
    if gem:
        summary["gemini"] = run_gemini_chaos(gem)
    if grq:
        summary["groq"] = run_groq_chaos(grq)
    print(json.dumps(summary, indent=2, default=str))
