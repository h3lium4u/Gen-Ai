"""Fast targeted live chaos diagnostics for Gemini 3.5 Flash / Flash-Lite."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Any

import wirepack
from wirepack.adapters.openai_compat import build_chat_kwargs, extract_text
from wirepack.bench import _build_odata_v2_80col_payload, run_prompt_cache_benchmark
from wirepack.codec.output import build_output_instruction


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "wirepack-chaos/0.1", **headers},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=35) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    data["_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return dict(data)


def main() -> None:
    key = os.environ["GEMINI_API_KEY"]
    oai_url = "https://generativelanguage.googleapis.com/v1beta/openai"

    # 1. Diagnose OData V2 80-Col (Zero-Config) failure on gemini-3.5-flash
    print("=== 1. DIAG 80-COL ZERO-CONFIG (gemini-3.5-flash) ===", flush=True)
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
                {"Authorization": f"Bearer {key}"},
            )
            print(
                json.dumps(
                    {
                        "finish_reason": resp_v2.get("choices", [{}])[0].get("finish_reason"),
                        "raw_text": extract_text(resp_v2),
                        "usage": resp_v2.get("usage"),
                    },
                    indent=2,
                ),
                flush=True,
            )
        except Exception as exc:
            print(f"diag err: {exc}", flush=True)

    # 2. Row reorder chaos test on gemini-3.5-flash-lite
    print("=== 2. CHAOS REORDER (gemini-3.5-flash-lite) ===", flush=True)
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
                    prompt, model="gemini-3.5-flash-lite", extra_params={"temperature": 0}
                ),
                {"Authorization": f"Bearer {key}"},
            )
            txt = extract_text(resp)
            rehyd = run.rehydrate(txt, shaped, mode="full", id_field="ID")
            print(
                json.dumps({"raw_llm_text": txt, "rehydrated": rehyd}, indent=2, default=str),
                flush=True,
            )
        except Exception as exc:
            print(f"reorder err: {exc}", flush=True)

    # 3. Native Gemini generateContent 2-call cache test (gemini-3.5-flash-lite)
    print("=== 3. GEMINI NATIVE CACHE (gemini-3.5-flash-lite) ===", flush=True)
    static_pad = ("SAP OrderService.Orders schema rule and ISO lookup entry. " * 220).strip()
    native_url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-3.5-flash-lite:generateContent?key={key}"
    )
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
            print(
                json.dumps(
                    {
                        "call": idx,
                        "wall_ms": resp.get("_wall_ms"),
                        "usageMetadata": resp.get("usageMetadata"),
                    },
                    indent=2,
                ),
                flush=True,
            )
        except Exception as exc:
            print(f"native {idx} err: {exc}", flush=True)

    # 4. OAI cache bench on gemini-3.5-flash-lite
    print("=== 4. OAI CACHE BENCH (gemini-3.5-flash-lite) ===", flush=True)
    try:
        cache_oai = run_prompt_cache_benchmark(
            live_openai_url=oai_url,
            model="gemini-3.5-flash-lite",
            api_key=key,
        )
        print(json.dumps([vars(c) for c in cache_oai], indent=2), flush=True)
    except Exception as exc:
        print(f"oai cache err: {exc}", flush=True)


if __name__ == "__main__":
    main()
