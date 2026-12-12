"""Reproducible offline + live A/B and prompt-cache benchmark suite for wirepack."""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import wirepack
from wirepack.adapters.openai_compat import build_chat_kwargs, extract_text, extract_usage
from wirepack.cache.prefix import PromptBuilder
from wirepack.codec.input import parse_json, serialize_json, strip_wire_clutter
from wirepack.codec.output import _strip_code_fence, build_output_instruction, compact_keys
from wirepack.types import DefaultCharTokenizer

_RETRY_IN_RE = re.compile(
    r"try again in\s+(?:(\d+)m)?(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SuiteResult:
    """Measured offline + optional live A/B metrics for one benchmark suite."""

    name: str
    raw_in_chars: int
    wire_in_chars: int
    raw_in_tokens: int
    wire_in_tokens: int
    raw_out_chars: int
    wire_out_chars: int
    raw_out_tokens: int
    wire_out_tokens: int
    static_prefix_pct: float
    rehydrate_accuracy_pct: float
    cpu_overhead_ms: float
    shape_used: str
    # Live A/B provider-billed metrics (None in offline mode)
    raw_live_prompt_tokens: int | None = None
    raw_live_completion_tokens: int | None = None
    raw_live_total_tokens: int | None = None
    raw_live_wall_ms: float | None = None
    raw_live_accuracy_pct: float | None = None
    raw_live_note: str | None = None
    wire_live_prompt_tokens: int | None = None
    wire_live_completion_tokens: int | None = None
    wire_live_total_tokens: int | None = None
    wire_live_cached_tokens: int | None = None
    wire_live_wall_ms: float | None = None
    wire_live_note: str | None = None


@dataclass(frozen=True)
class CacheCallMetric:
    """Single call telemetry in the 2-call prompt-cache sub-benchmark."""

    strategy: str
    call_index: int
    prefix_hash: str
    static_prefix_ratio: float
    est_prompt_tokens: int
    live_prompt_tokens: int | None = None
    live_cached_tokens: int | None = None
    cache_hit_pct: float | None = None
    wall_ms: float | None = None


def _build_odata_v2_80col_payload() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for idx in range(1, 5):
        order_no = f"000001234{idx}"
        rec: dict[str, Any] = {
            "__metadata": {
                "id": f"https://erp.example.com/sap/opu/odata/sap/API_SALES_ORDER_SRV/A_SalesOrder('{order_no}')",
                "uri": f"https://erp.example.com/sap/opu/odata/sap/API_SALES_ORDER_SRV/A_SalesOrder('{order_no}')",
                "type": "API_SALES_ORDER_SRV.A_SalesOrderType",
            },
            "SalesOrder": order_no,
            "SalesOrderType": "OR",
            "SalesOrganization": "1010",
            "DistributionChannel": "10",
            "OrganizationDivision": "00",
            "SalesGroup": "100",
            "SalesOffice": "1000",
            "SalesDistrict": f"US000{idx}",
            "SoldToParty": f"001000456{idx}",
            "PurchaseOrderByCustomer": f"PO-99887{idx}",
            "CustomerPurchaseOrderType": "EDI",
            "CustomerPurchaseOrderDate": "/Date(1700000000000+0120)/",
            "SalesOrderDate": "/Date(1700086400000)/",
            "TotalNetAmount": "12500.50",
            "TransactionCurrency": "USD",
            "SDDocumentReason": "",
            "PricingDate": "/Date(1700000000000+0000)/",
            "RequestedDeliveryDate": "/Date(1700604800000+0120)/",
            "ShippingCondition": "01",
            "CompleteDeliveryIsDefined": False,
            "DeliveryBlockReason": None,
            "BillingDocumentDate": None,
            "IncotermsClassification": "FOB",
            "IncotermsLocation1": "NEW YORK",
            "CustomerPaymentTerms": "NT30",
            "PaymentMethod": "T",
            "AccountingDocExternalReference": f"EXT-0009{idx}",
            "OverallSDProcessStatus": "B",
            "TotalCreditCheckStatus": "A",
            "OverallDeliveryStatus": "A",
            "OverallBillingStatus": "A",
            "OverallSDDocumentRejectionSts": "A",
            "CreatedByUser": "SAP_INT_01",
            "CreationDate": "/Date(1699913600000)/",
            "LastChangeDate": "/Date(1700000000000)/",
            "LastChangeDateTime": "/Date(1700000000000+0000)/",
            "HeaderBillingBlockReason": "",
            "CustomerGroup": "01",
            "SalesOrderApprovalReason": None,
            "ControllingArea": "A000",
            "ProfitCenter": "PC-1010",
            "CostCenter": "CC-2020",
            "BusinessArea": "BA01",
            "CompanyCode": "1010",
            "FiscalYear": "2024",
            "ExchangeRateDate": "/Date(1700000000000)/",
            "CustomerPriceGroup": "02",
            "PriceListType": "01",
            "TaxDepartureCountry": "US",
            "VATRegistration": "US123456789",
            "ShippingType": "01",
            "ReceivingPoint": "RP-01",
            "Route": "R00001",
            "OrderCombinationIsAllowed": True,
            "DeliveryPriority": "02",
            "NetAmount": "12000.00",
            "TaxAmount": "500.50",
            "FreightAmount": "0.000",
            "DiscountAmount": "-199.95",
            "GrossWeight": "420.500",
            "NetWeight": "400.000",
            "WeightUnit": "KG",
            "Volume": "12.50",
            "VolumeUnit": "M3",
            "CreditControlArea": "CCA1",
            "ReferenceSDDocument": "0000008811",
            "ReferenceSDDocumentCategory": "B",
            "CorrespncExternalReference": "CORR-01",
            "AssignmentReference": "ASSIGN-42",
            "BillingCompanyCode": "1010",
            "AlternativeTaxClassification": "1",
            "HeaderText": "Deliver to dock 4",
            "InternalNote": "Priority account",
            "Language": "EN",
            "CountryKey": "US",
            "Region": "NY",
            "PostalCode": "10001",
            "CityName": "New York",
            "StreetName": "5th Ave",
            "HouseNumber": "350",
            "to_Partner": {
                "__deferred": {
                    "uri": f"https://erp.example.com/sap/opu/odata/sap/API_SALES_ORDER_SRV/A_SalesOrder('{order_no}')/to_Partner"
                }
            },
            "ToItems": {
                "results": [
                    {
                        "__metadata": {"type": "API_SALES_ORDER_SRV.A_SalesOrderItemType"},
                        "SalesOrder": order_no,
                        "SalesOrderItem": "000010",
                        "Material": "000000000000100234",
                        "RequestedQuantity": "10.000",
                        "NetAmount": "6000.00",
                        "Plant": "1010",
                    }
                ]
            },
        }
        rows.append(rec)
    return {
        "d": {
            "__count": "4",
            "__next": "https://erp.example.com/sap/opu/odata/sap/API_SALES_ORDER_SRV/A_SalesOrder?$skiptoken=4",
            "results": rows,
        }
    }


def _build_cap_odata_v4_payload() -> dict[str, Any]:
    return {
        "@odata.context": "$metadata#Orders(Customer(),Items())",
        "@odata.metadataEtag": 'W/"2024-01-15T10:00:00Z"',
        "@odata.count": 4,
        "value": [
            {
                "@odata.etag": f'W/"etag-{i}"',
                "@odata.type": "#OrderService.Orders",
                "ID": f"ord-000{i}",
                "orderNumber": f"0000100{i}",
                "status": "OPEN" if i % 2 else "HOLD",
                "totalAmount": "149.95",
                "currency_code": "EUR",
                "createdAt": "2024-05-01T08:30:00Z",
                "notes": "",
                "cancelReason": None if i % 2 else "CREDIT_CHECK",
                "Customer": {
                    "@odata.id": f"Customers('cust-0{i}')",
                    "ID": f"cust-0{i}",
                    "name": f"Acme Logistics {i}",
                    "tier": "GOLD",
                },
                "Items": [
                    {"ID": f"item-{i}", "sku": f"00{i}0", "quantity": i * 2, "unitPrice": "49.98"}
                ],
            }
            for i in range(1, 5)
        ],
    }


def _build_rest_orders_payload() -> list[dict[str, Any]]:
    return [
        {
            "order_id": f"0000099{i}",
            "external_txn_id": str(9007199254740993 + i),
            "account_code": f"00{i}0",
            "status": "PENDING" if i % 2 else "SETTLED",
            "amount": "12.50" if i % 2 else "-199.95",
            "currency": "USD" if i % 2 else "EUR",
            "memo": "" if i == 1 else (None if i == 2 else "Manual review"),
            "priority": i,
            "flagged": bool(i % 2),
            "_links": {
                "self": {"href": f"/api/v1/orders/0000099{i}"},
                "cancel": {"href": f"/api/v1/orders/0000099{i}/cancel"},
            },
        }
        for i in range(1, 9)
    ]


def _deep_match_count(expected: Any, actual: Any) -> tuple[int, int]:
    """Return (matched_leaf_fields, total_leaf_fields) comparing exact values and types."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        matched = 0
        total = 0
        all_keys = set(expected.keys()) | set(actual.keys())
        for k in all_keys:
            if k not in expected or k not in actual:
                total += 1
                continue
            m, t = _deep_match_count(expected[k], actual[k])
            matched += m
            total += t
        return matched, total
    if isinstance(expected, list) and isinstance(actual, list):
        matched = 0
        total = 0
        max_len = max(len(expected), len(actual))
        for i in range(max_len):
            if i >= len(expected) or i >= len(actual):
                total += 1
                continue
            m, t = _deep_match_count(expected[i], actual[i])
            matched += m
            total += t
        return matched, total
    is_eq = type(expected) is type(actual) and expected == actual
    return (1 if is_eq else 0), 1


def _build_single_dict_22col_payload() -> dict[str, Any]:
    rec: dict[str, Any] = {
        f"EnterpriseLongFieldName_{i:02d}": f"val_{i}" for i in range(1, 21)
    }
    rec["SalesOrder"] = "0000012345"
    rec["OverallSDProcessStatus"] = "B"
    return rec


def _extract_finish_reason(raw_resp: dict[str, Any]) -> str | None:
    choices = raw_resp.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        fr = choices[0].get("finish_reason")
        return str(fr) if fr is not None else None
    return None


def _call_live_openai(
    url: str,
    model: str,
    api_key: str | None,
    messages: list[dict[str, Any]],
    *,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    max_retries: int = 8,
) -> tuple[str, int, int, int, int | None, float, str | None]:
    endpoint = url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": f"wirepack-bench/{wirepack.__version__}",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
            wall_ms = (time.perf_counter() - t0) * 1000.0
            text = extract_text(raw_resp)
            usage = extract_usage(raw_resp)
            finish_reason = _extract_finish_reason(raw_resp)
            return (
                text,
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
                usage.cached_tokens,
                wall_ms,
                finish_reason,
            )
        except urllib.error.HTTPError as exc:
            last_err = exc
            err_body = exc.read().decode("utf-8", errors="ignore")
            if exc.code != 429 or attempt >= max_retries or "Request too large" in err_body:
                raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc
            wait_s = 15.0
            if m := _RETRY_IN_RE.search(err_body):
                mins = float(m.group(1) or 0.0)
                secs = float(m.group(2))
                wait_s = mins * 60.0 + secs + 1.0
            elif retry_after := exc.headers.get("Retry-After"):
                with contextlib.suppress(ValueError):
                    wait_s = float(retry_after) + 0.5
            time.sleep(min(wait_s, 90.0))
    raise RuntimeError(f"Live OpenAI request failed after retries: {last_err}")


def _parse_raw_llm_json(text: str) -> Any:
    cleaned = _strip_code_fence(text)
    try:
        return parse_json(cleaned)
    except Exception:
        return None


def run_benchmark_suites(
    *,
    live_openai_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    reasoning_effort: str | None = None,
) -> list[SuiteResult]:
    """Execute the 4 benchmark suites offline or live A/B against an OpenAI-compatible API."""
    tok = DefaultCharTokenizer()
    system_prompt = (
        "You are an enterprise API automation assistant. "
        "Update the requested order status deterministically and return JSON only."
    )

    suites: list[tuple[str, Any, list[str] | None, str, dict[str, Any], bool]] = [
        (
            "OData V2 80-Col (Zero-Config)",
            _build_odata_v2_80col_payload(),
            None,
            "SalesOrder",
            {
                "0000012341": {"OverallSDProcessStatus": "C"},
                "0000012342": {"OverallSDProcessStatus": "C"},
            },
            False,
        ),
        (
            "OData V2 80-Col (Focus + Carry-Through)",
            _build_odata_v2_80col_payload(),
            ["SalesOrder", "TotalNetAmount", "OverallSDProcessStatus"],
            "SalesOrder",
            {
                "0000012341": {"OverallSDProcessStatus": "C"},
                "0000012342": {"OverallSDProcessStatus": "C"},
            },
            False,
        ),
        (
            "CAP OData V4 ($expand)",
            _build_cap_odata_v4_payload(),
            ["ID", "orderNumber", "status", "totalAmount", "Customer"],
            "ID",
            {
                "ord-0001": {"status": "APPROVED"},
                "ord-0002": {"status": "APPROVED"},
            },
            False,
        ),
        (
            "Generic REST Order List",
            _build_rest_orders_payload(),
            None,
            "order_id",
            {
                "00000991": {"status": "APPROVED"},
                "00000992": {"status": "REVIEW"},
            },
            False,
        ),
        (
            "Single-Dict Delta (Plain vs Wirepack)",
            _build_single_dict_22col_payload(),
            None,
            "SalesOrder",
            {"OverallSDProcessStatus": "C"},
            True,
        ),
    ]

    results: list[SuiteResult] = []
    for name, raw_payload, focus_fields, id_field, delta_updates, plain_delta_raw in suites:
        raw_json_str = serialize_json(raw_payload)
        cleaned_full, _ = strip_wire_clutter(raw_payload)

        expected_full = copy.deepcopy(cleaned_full)
        if isinstance(expected_full, list):
            for rec in expected_full:
                rec_id = str(rec.get(id_field, ""))
                if rec_id in delta_updates:
                    rec.update(delta_updates[rec_id])
        elif isinstance(expected_full, dict):
            expected_full.update(delta_updates)
        raw_out_str = serialize_json(
            delta_updates if plain_delta_raw else expected_full
        )
        expected_typed = parse_json(serialize_json(expected_full))

        # Optional Raw JSON Baseline Live Call
        raw_p_tok: int | None = None
        raw_c_tok: int | None = None
        raw_t_tok: int | None = None
        raw_wall: float | None = None
        raw_acc: float | None = None
        raw_note: str | None = None

        if live_openai_url and model:
            if plain_delta_raw:
                raw_sys = (
                    "You are an enterprise API automation assistant. "
                    "Return ONLY a flat JSON object with ONLY the modified field(s)."
                )
            else:
                raw_sys = (
                    "You are an enterprise API automation assistant. "
                    "Given the raw API JSON payload, return ONLY the complete updated JSON "
                    "array of business records preserving every business field, exact "
                    "string/number formatting, leading zeros, and nulls "
                    "(omit protocol clutter keys like __metadata, __deferred, "
                    "@odata.*, _links)."
                )
            raw_messages = [
                {"role": "system", "content": raw_sys},
                {
                    "role": "user",
                    "content": (
                        f"Update records per {json.dumps(delta_updates)}:\n\n{raw_json_str}"
                    ),
                },
            ]
            try:
                raw_fr: str | None = None
                try:
                    (
                        raw_llm_text,
                        raw_p_tok,
                        raw_c_tok,
                        raw_t_tok,
                        _,
                        raw_wall,
                        raw_fr,
                    ) = _call_live_openai(
                        live_openai_url,
                        model,
                        api_key,
                        raw_messages,
                        reasoning_effort=reasoning_effort,
                    )
                except RuntimeError as exc_otpm:
                    if "OTPM" in str(exc_otpm) and len(raw_out_str) < 2800:
                        (
                            raw_llm_text,
                            raw_p_tok,
                            raw_c_tok,
                            raw_t_tok,
                            _,
                            raw_wall,
                            raw_fr,
                        ) = _call_live_openai(
                            live_openai_url,
                            model,
                            api_key,
                            raw_messages,
                            reasoning_effort=reasoning_effort,
                            max_tokens=950,
                        )
                    else:
                        raise
                raw_parsed = _parse_raw_llm_json(raw_llm_text)
                if raw_parsed is not None:
                    if plain_delta_raw and isinstance(raw_parsed, dict) and isinstance(
                        cleaned_full, dict
                    ):
                        patched_raw = copy.deepcopy(cleaned_full)
                        patched_raw.update(raw_parsed)
                        m_raw, t_raw = _deep_match_count(expected_typed, patched_raw)
                    else:
                        m_raw, t_raw = _deep_match_count(expected_typed, raw_parsed)
                    raw_acc = round((m_raw / t_raw * 100.0) if t_raw > 0 else 100.0, 1)
                else:
                    raw_acc = 0.0
                    if raw_fr in ("length", "MAX_TOKENS"):
                        raw_note = "Truncated (max_tokens)"
            except RuntimeError as exc:
                raw_note = "Limit (OTPM/TPM)" if "429" in str(exc) else "HTTP Error"

        # Wirepack Execution
        with wirepack.Run(session_id="bench-session") as run:
            shaped = run.shape_input(
                raw_payload,
                focus_fields=focus_fields,
                id_field=id_field,
                output_mode="delta",
            )
            instr = build_output_instruction(
                wirepack.OutputKeyMap(
                    key_map=shaped.key_map,
                    reverse_key_map=shaped.reverse_key_map,
                    legend=shaped.legend,
                ),
                mode="delta",
                id_field=id_field,
                target_shape=shaped.payload_shape,
            )
            prompt = run.build_prompt(
                static_blocks=[system_prompt, instr],
                dynamic_blocks=[
                    {
                        "instruction": f"Set status per {json.dumps(delta_updates)}",
                        "data": shaped.payload,
                    }
                ],
                shaped=shaped,
            )

            if isinstance(cleaned_full, dict):
                compact_delta: Any = compact_keys(delta_updates, shaped.key_map)
            else:
                compact_delta = {
                    rec_id: compact_keys(patch, shaped.key_map)
                    for rec_id, patch in delta_updates.items()
                }
            simulated_out_str = serialize_json(compact_delta)

            wire_p_tok: int | None = None
            wire_c_tok: int | None = None
            wire_t_tok: int | None = None
            wire_cached: int | None = None
            wire_wall: float | None = None
            wire_note: str | None = None
            wire_fr: str | None = None

            if live_openai_url and model:
                (
                    llm_out_str,
                    wire_p_tok,
                    wire_c_tok,
                    wire_t_tok,
                    wire_cached,
                    wire_wall,
                    wire_fr,
                ) = _call_live_openai(
                    live_openai_url,
                    model,
                    api_key,
                    build_chat_kwargs(prompt, model=model)["messages"],
                    reasoning_effort=reasoning_effort,
                    max_tokens=2048,
                )
            else:
                llm_out_str = simulated_out_str

            rehydrated = run.rehydrate(llm_out_str, shaped, mode="delta", id_field=id_field)
            cpu_ms = run.report().latency_ms.codec_ms

        matched, total = _deep_match_count(expected_typed, rehydrated)
        accuracy = (matched / total * 100.0) if total > 0 else 100.0
        if wire_fr in ("length", "MAX_TOKENS") and accuracy < 100.0:
            wire_note = "Truncated (max_tokens)"

        wire_in_str = (
            shaped.payload if isinstance(shaped.payload, str) else serialize_json(shaped.payload)
        )
        results.append(
            SuiteResult(
                name=name,
                raw_in_chars=len(raw_json_str),
                wire_in_chars=len(wire_in_str),
                raw_in_tokens=tok.count_tokens(raw_json_str),
                wire_in_tokens=tok.count_tokens(wire_in_str),
                raw_out_chars=len(raw_out_str),
                wire_out_chars=len(llm_out_str),
                raw_out_tokens=tok.count_tokens(raw_out_str),
                wire_out_tokens=tok.count_tokens(llm_out_str),
                static_prefix_pct=round(prompt.static_prefix_ratio * 100.0, 1),
                rehydrate_accuracy_pct=round(accuracy, 1),
                cpu_overhead_ms=round(cpu_ms, 3),
                shape_used=shaped.shape,
                raw_live_prompt_tokens=raw_p_tok,
                raw_live_completion_tokens=raw_c_tok,
                raw_live_total_tokens=raw_t_tok,
                raw_live_wall_ms=round(raw_wall, 1) if raw_wall is not None else None,
                raw_live_accuracy_pct=raw_acc,
                raw_live_note=raw_note,
                wire_live_prompt_tokens=wire_p_tok,
                wire_live_completion_tokens=wire_c_tok,
                wire_live_total_tokens=wire_t_tok,
                wire_live_cached_tokens=wire_cached,
                wire_live_wall_ms=round(wire_wall, 1) if wire_wall is not None else None,
                wire_live_note=wire_note,
            )
        )
    return results


def run_prompt_cache_benchmark(
    *,
    live_openai_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    reasoning_effort: str | None = None,
) -> list[CacheCallMetric]:
    """Run a 2-call prompt-cache sub-benchmark (>1,200-token static prefix)."""
    tok = DefaultCharTokenizer()
    static_instructions = (
        "You are a deterministic SAP CAPM & ERP Order Validation Engine.\n"
        "Always validate currency codes, payment terms, shipping conditions, "
        "and return JSON strictly conforming to the entity schema below.\n"
    )
    # Build >1,400-token deterministic schema & lookup reference block
    static_schema: dict[str, Any] = {
        "entity": "API_SALES_ORDER_SRV.A_SalesOrder",
        "key_fields": ["SalesOrder", "SalesOrderItem"],
        "lookup_tables": {
            "TransactionCurrency": {
                f"CUR_{i:02d}": f"ISO-4217 Settlement Currency Code {i:02d} (Active)"
                for i in range(1, 35)
            },
            "OverallSDProcessStatus": {
                "A": "Not yet processed",
                "B": "Partially processed",
                "C": "Completely processed",
            },
            "IncotermsClassification": {
                f"INC_{i:02d}": f"International Commercial Term Rule {i:02d} Standard"
                for i in range(1, 35)
            },
        },
        "field_contracts": {
            f"Field_{i:03d}": {
                "edm_type": "Edm.String" if i % 2 else "Edm.Decimal",
                "nullable": bool(i % 3 == 0),
                "description": f"Enterprise ERP field validation contract number {i:03d}",
            }
            for i in range(1, 55)
        },
    }

    metrics: list[CacheCallMetric] = []
    queries = [
        ("sess-alpha-1", "2026-12-12T10:00:01Z", '{"SalesOrder":"0000012341","Status":"B"}'),
        ("sess-beta-2", "2026-12-12T10:00:09Z", '{"SalesOrder":"0000012342","Status":"A"}'),
    ]

    # Strategy 1: Naive Dynamic-First (session_id & timestamp placed BEFORE static schema)
    naive_schema_str = json.dumps(static_schema, separators=(",", ":"))
    for idx, (sid, ts, query) in enumerate(queries, start=1):
        naive_sys = (
            f"session_id={sid} request_ts={ts}\n\n{static_instructions}\n{naive_schema_str}"
        )
        naive_msgs = [
            {"role": "system", "content": naive_sys},
            {"role": "user", "content": f"Validate and return {{\"ok\":true}} for {query}"},
        ]
        # Naive prefix changes every call because dynamic metadata precedes static block
        naive_hash = f"naive-mutated-{idx}"
        est_tok = tok.count_tokens(naive_sys + query)
        live_p: int | None = None
        live_c: int | None = None
        hit_pct: float | None = None
        wall_ms: float | None = None
        if live_openai_url and model:
            _, live_p, _, _, live_c, wall_ms, _ = _call_live_openai(
                live_openai_url,
                model,
                api_key,
                naive_msgs,
                reasoning_effort=reasoning_effort,
                max_tokens=128,
            )
            if live_p and live_c is not None:
                hit_pct = round(live_c / live_p * 100.0, 1)
        metrics.append(
            CacheCallMetric(
                strategy="Naive (Dynamic-First)",
                call_index=idx,
                prefix_hash=naive_hash,
                static_prefix_ratio=0.0,
                est_prompt_tokens=est_tok,
                live_prompt_tokens=live_p,
                live_cached_tokens=live_c,
                cache_hit_pct=hit_pct,
                wall_ms=round(wall_ms, 1) if wall_ms is not None else None,
            )
        )

    # Strategy 2: wirepack.PromptBuilder Static-First (byte-identical canonical prefix)
    builder = PromptBuilder(static_blocks=[static_instructions, static_schema])
    for idx, (sid, ts, query) in enumerate(queries, start=1):
        prompt = builder.build(
            dynamic_blocks=[
                {"session_id": sid, "request_ts": ts},
                f"Validate and return {{\"ok\":true}} for {query}",
            ]
        )
        est_tok = tok.count_tokens(prompt.static_prefix + prompt.dynamic_suffix)
        live_p = None
        live_c = None
        hit_pct = None
        wall_ms = None
        if live_openai_url and model:
            _, live_p, _, _, live_c, wall_ms, _ = _call_live_openai(
                live_openai_url,
                model,
                api_key,
                build_chat_kwargs(prompt, model=model)["messages"],
                reasoning_effort=reasoning_effort,
                max_tokens=128,
            )
            if live_p and live_c is not None:
                hit_pct = round(live_c / live_p * 100.0, 1)
        metrics.append(
            CacheCallMetric(
                strategy="wirepack.PromptBuilder (Static-First)",
                call_index=idx,
                prefix_hash=prompt.prefix_hash[:12],
                static_prefix_ratio=round(prompt.static_prefix_ratio * 100.0, 1),
                est_prompt_tokens=est_tok,
                live_prompt_tokens=live_p,
                live_cached_tokens=live_c,
                cache_hit_pct=hit_pct,
                wall_ms=round(wall_ms, 1) if wall_ms is not None else None,
            )
        )

    return metrics


def _pct_delta(raw_val: float | int | None, wire_val: float | int | None) -> str:
    if raw_val is None or wire_val is None or raw_val == 0:
        return "-"
    delta = (wire_val - raw_val) / raw_val * 100.0
    return f"{delta:+.1f}%"


def format_benchmark_table(results: Sequence[SuiteResult]) -> str:
    """Format offline or live A/B benchmark results into a clean markdown table."""
    has_live = any(r.wire_live_prompt_tokens is not None for r in results)
    if not has_live:
        lines = [
            "| Suite | Shape | Raw In -> Wire In (Chars / Est. Tok) | "
            "Raw Out -> Wire Out (Chars / Est. Tok) | Static Prefix % | "
            "Rehydrate Match | CPU (ms) |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in results:
            in_red = _pct_delta(r.raw_in_chars, r.wire_in_chars)
            out_red = _pct_delta(r.raw_out_chars, r.wire_out_chars)
            lines.append(
                f"| {r.name} | `{r.shape_used}` | "
                f"{r.raw_in_chars} -> {r.wire_in_chars} ({in_red}) / "
                f"{r.raw_in_tokens} -> {r.wire_in_tokens} | "
                f"{r.raw_out_chars} -> {r.wire_out_chars} ({out_red}) / "
                f"{r.raw_out_tokens} -> {r.wire_out_tokens} | "
                f"{r.static_prefix_pct:.1f}% | "
                f"{r.rehydrate_accuracy_pct:.1f}% | "
                f"{r.cpu_overhead_ms:.3f} |"
            )
        return "\n".join(lines)

    lines = [
        "| Suite | Shape | Prompt Tok (Raw -> Wire) | Completion Tok (Raw -> Wire) | "
        "Total Tok (Raw -> Wire) | Wall ms (Raw -> Wire) | Accuracy (Raw vs Wire) | "
        "Codec CPU (ms) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        if r.raw_live_note is not None:
            wire_acc_str = r.wire_live_note or f"{r.rehydrate_accuracy_pct:.1f}%"
            lines.append(
                f"| {r.name} | `{r.shape_used}` | "
                f"{r.raw_live_note} -> {r.wire_live_prompt_tokens} | "
                f"{r.raw_live_note} -> {r.wire_live_completion_tokens} | "
                f"{r.raw_live_note} -> {r.wire_live_total_tokens} | "
                f"- -> {r.wire_live_wall_ms} | "
                f"{r.raw_live_note} vs {wire_acc_str} | "
                f"{r.cpu_overhead_ms:.3f} |"
            )
            continue
        p_delta = _pct_delta(r.raw_live_prompt_tokens, r.wire_live_prompt_tokens)
        c_delta = _pct_delta(r.raw_live_completion_tokens, r.wire_live_completion_tokens)
        t_delta = _pct_delta(r.raw_live_total_tokens, r.wire_live_total_tokens)
        w_delta = _pct_delta(r.raw_live_wall_ms, r.wire_live_wall_ms)
        wire_acc_str = r.wire_live_note or f"{r.rehydrate_accuracy_pct:.1f}%"
        lines.append(
            f"| {r.name} | `{r.shape_used}` | "
            f"{r.raw_live_prompt_tokens} -> {r.wire_live_prompt_tokens} ({p_delta}) | "
            f"{r.raw_live_completion_tokens} -> {r.wire_live_completion_tokens} ({c_delta}) | "
            f"{r.raw_live_total_tokens} -> {r.wire_live_total_tokens} ({t_delta}) | "
            f"{r.raw_live_wall_ms} -> {r.wire_live_wall_ms} ({w_delta}) | "
            f"{r.raw_live_accuracy_pct}% vs {wire_acc_str} | "
            f"{r.cpu_overhead_ms:.3f} |"
        )
    return "\n".join(lines)


def format_cache_table(metrics: Sequence[CacheCallMetric]) -> str:
    """Format the 2-call prompt-cache sub-benchmark into a markdown table."""
    lines = [
        "| Strategy | Call | Prefix Hash | Static Ratio | Est. Tok | "
        "Provider Prompt Tok | Provider `cached_tokens` | Cache Hit % | Wall (ms) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in metrics:
        cached_str = (
            str(m.live_cached_tokens) if m.live_cached_tokens is not None else "N/A (omitted)"
        )
        hit_str = f"{m.cache_hit_pct:.1f}%" if m.cache_hit_pct is not None else "N/A"
        lines.append(
            f"| {m.strategy} | #{m.call_index} | `{m.prefix_hash}` | "
            f"{m.static_prefix_ratio:.1f}% | {m.est_prompt_tokens} | "
            f"{m.live_prompt_tokens if m.live_prompt_tokens is not None else '-'} | "
            f"{cached_str} | {hit_str} | "
            f"{m.wall_ms if m.wall_ms is not None else '-'} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running wirepack benchmarks."""
    parser = argparse.ArgumentParser(description="Run wirepack Raw vs Wirepack benchmarks.")
    parser.add_argument(
        "--live-openai-url",
        default=None,
        help="Optional OpenAI-compatible base URL (e.g. http://localhost:11434/v1).",
    )
    parser.add_argument("--model", default=None, help="Model name for live OpenAI-compatible run.")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key for live run.")
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["low", "medium", "high", "none"],
        help="Optional reasoning_effort parameter for reasoning models (e.g. gpt-oss-120b).",
    )
    parser.add_argument(
        "--skip-cache-bench",
        action="store_true",
        help="Skip the 2-call >1,200-token prompt-cache sub-benchmark.",
    )
    args = parser.parse_args(argv)

    if args.live_openai_url and not args.model:
        parser.error("--model is required when --live-openai-url is provided.")

    results = run_benchmark_suites(
        live_openai_url=args.live_openai_url,
        model=args.model,
        api_key=args.api_key,
        reasoning_effort=args.reasoning_effort,
    )
    mode_label = (
        f"Live A/B OpenAI-compatible ({args.live_openai_url}, model={args.model}"
        + (f", reasoning_effort={args.reasoning_effort}" if args.reasoning_effort else "")
        + ")"
        if args.live_openai_url
        else "Offline Deterministic Benchmark (estimates via DefaultCharTokenizer)"
    )
    sys.stdout.write(f"wirepack v{wirepack.__version__} — {mode_label}\n\n")
    sys.stdout.write(format_benchmark_table(results) + "\n")

    if not args.skip_cache_bench:
        cache_metrics = run_prompt_cache_benchmark(
            live_openai_url=args.live_openai_url,
            model=args.model,
            api_key=args.api_key,
            reasoning_effort=args.reasoning_effort,
        )
        sys.stdout.write("\n### 2-Call Prompt-Cache Sub-Benchmark (>1,200-token static prefix)\n\n")
        sys.stdout.write(format_cache_table(cache_metrics) + "\n")
    return 0
