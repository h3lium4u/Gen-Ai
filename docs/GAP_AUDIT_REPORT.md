# `wirepack` v0.1.0 Adversarial QA & Chaos Audit Report

**Audit Scope:** `src/wirepack/` (unmodified per audit rules), `tests/`, `benchmarks/run_bench.py`, and live LLM endpoints (Google Gemini `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.8-flash` and Groq `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`).
**Reproducible Harnesses:** [tests/audit/](../tests/audit/test_audit_flows.py) (`test_audit_flows.py`, `test_audit_protocols.py`, `test_audit_rehydration.py`, `test_audit_cache_sieve_budgets.py`, `run_live_chaos.py`, `run_gemini_diag.py`).

---

## 1. Executive Scorecard

### Offline Adversarial Suite (`uv run pytest tests/audit -v`)
- **Total Automated Scenarios Executed:** 26 (`18 passed`, `8 failed` reproducing confirmed gaps)
- **Additional Live Chaos Scenarios Executed:** 10 across Gemini Flash & Groq (uncovering 3 live-LLM findings)

| Severity | Count | Summary |
|---|---|---|
| **P0 — Data Corruption / Silent Wrong Output** | **3** | Single-dict `id_field` delta silently ignored (`rehydrate` leaves field unchanged); Focus+Carry-Through positional merge cross-wires private fields on row reorder/omission; Composite key `id_field` collision overwrites wrong line item in Delta Mode |
| **P1 — Broken Contract / Parsing / Accuracy Loss** | **5** | Nested array deltas overwrite sibling items; Gemini native `usageMetadata` zeroes out `RunReport`; prose-wrapped / trailing-comma LLM JSON triggers fallback + hallucinated `k99` keys leak through; LLM string-for-bool / dropped leading-zero / scale recovery gaps; `build_key_map()` single-turn delta legend bloat (`bench.py` `max_tokens=512` thinking truncation on `gemini-3.5-flash`) |
| **P2 — Cost / Cache / Safety Regression** | **4** | Alphabetical `AA_NewField` schema drift shifts `k1..kN` and breaks `prefix_hash`; `focus_fields` can hide `BAPIRET2` error arrays from the LLM; `lint_static_blocks()` misses bare `YYYY-MM-DD` dates (and flags static doc example UUIDs); `@table` lacks format instructions causing `gemini-3.5-flash-lite` to return `[]` |
| **P3 — Ergonomics / Missing Feature** | **2** | `sieve.filter_where()` lacks nested dot-path support (`Customer.Country`); `strip_wire_clutter()` leaves `truncated="unknown"` when REST root dict contains 2+ lists alongside `total` |

---

## 2. Detailed Findings (Sorted P0 -> P3)

### [P0-1] Single-Dict `id_field` Delta Patch Silently Drops Updates (Confirmed Live on Groq `gpt-oss-120b` & `qwen3.8-27b`)
- **Location:** [src/wirepack/codec/output.py](../src/wirepack/codec/output.py#L174-L179), [src/wirepack/codec/output.py](../src/wirepack/codec/output.py#L392-L396)
- **Description:** `build_output_instruction(..., mode="delta", id_field="SalesOrder")` tells the LLM to return a JSON delta keyed by `SalesOrder`, even when the input payload is a **single `dict`** (not a `list`). Live LLMs (`openai/gpt-oss-120b` and `qwen/qwen3.8-27b`) return `{"0000012345": {"k21": "C"}}`. In `rehydrate_detailed()`, `base` is a `dict`, so `_apply_delta_dict(base, expanded)` adds a bogus `"0000012345"` sub-dict to `base` and leaves `base["OverallSDProcessStatus"]` unchanged as `"B"`.
- **Minimal Repro & Observed vs. Expected:**
  - Input: `{"SalesOrder": "0000012345", "OverallSDProcessStatus": "B", ...}` with `id_field="SalesOrder"`.
  - Live LLM output (`gpt-oss-120b`): `{"0000012345": {"k21": "C"}}`.
  - Observed: `restored["OverallSDProcessStatus"] == "B"`.
  - Expected: `restored["OverallSDProcessStatus"] == "C"` (and no bogus `"0000012345"` key).
- **Production Impact:** Silent no-op updates on single-entity CAPM/REST PATCH workflows (`GET /Orders('00001')` -> GenAI -> `PATCH`).
- **Fix Recommendation:** In `rehydrate_detailed()`, when `isinstance(base, dict)` and `isinstance(expanded, dict)` and `eff_id_field` is set, if `len(expanded) == 1` and `str(base.get(eff_id_field)) in expanded` and `isinstance(expanded[str(base.get(eff_id_field))], dict)`, unwrap that inner patch dict before calling `_apply_delta_dict()`.

### [P0-2] Focus + Carry-Through Positional Merge Cross-Wires Private Fields on Row Reorder or Omission
- **Location:** [src/wirepack/codec/output.py](../src/wirepack/codec/output.py#L260-L268), [tests/audit/test_audit_rehydration.py](../tests/audit/test_audit_rehydration.py#L38-L59)
- **Description:** `_merge_parked_list()` merges `base_parked[idx]` with `llm_list[idx]` strictly by array index, ignoring `id_field`. If the LLM sorts, filters, or omits an unchanged row, row `0`'s parked fields are attached to whatever record the LLM placed at index `0`.
- **Minimal Repro & Observed vs. Expected:**
  - Input: `[{"ID": "001", "SecretOwner": "Alice"}, {"ID": "002", "SecretOwner": "Bob"}, {"ID": "003", "SecretOwner": "Charlie"}]` with `focus_fields=["ID", "Status"], id_field="ID"`.
  - LLM returns reversed list starting with `{"ID": "003", "Status": "CLOSED"}`.
  - Observed: `restored[0]` is `{"SecretOwner": "Alice", "ID": "003", "Status": "CLOSED"}`.
  - Expected: `ID: "003"` must retain `SecretOwner: "Charlie"`.
- **Production Impact:** Cross-record PII/tenant/financial corruption when an LLM reorders or filters a list in `mode="full"`.
- **Fix Recommendation:** When `id_field` is provided (or unique ID match exists), index `base_parked` + focused IDs by `id_field` in `_merge_parked_list()` before falling back to positional index; drop or flag unmatched rows when `strict=True`.

### [P0-3] Composite Keys Overwrite Wrong Line Item in Delta Mode
- **Location:** [src/wirepack/codec/output.py](../src/wirepack/codec/output.py#L291-L331), [tests/audit/test_audit_rehydration.py](../tests/audit/test_audit_rehydration.py#L62-L76)
- **Description:** `_apply_delta_list()` builds `by_id[str(item[id_field])] = idx`, which overwrites earlier indices whenever `id_field` is not unique (e.g., SAP line items sharing `SalesOrder="00001"` differentiated by `SalesOrderItem="000010"` vs `"000020"`).
- **Minimal Repro & Observed vs. Expected:**
  - Input: `[{"SalesOrder": "00001", "SalesOrderItem": "000010", "Qty": "10"}, {"SalesOrder": "00001", "SalesOrderItem": "000020", "Qty": "20"}]` with `id_field="SalesOrder"`.
  - Delta: `[{"SalesOrder": "00001", "SalesOrderItem": "000010", "Qty": "99"}]`.
  - Observed: `restored[0]["Qty"] == "10"` and `restored[1] == {"SalesOrder": "00001", "SalesOrderItem": "000010", "Qty": "99"}` (item 2 corrupted!).
  - Expected: `restored[0]["Qty"] == "99"` and `restored[1]["SalesOrderItem"] == "000020", "Qty": "20"`.
- **Production Impact:** Silent line-item overwrite on SAP Sales Order Items, Purchase Order Items, and CAP draft entities (`ID` + `IsActiveEntity`).
- **Fix Recommendation:** Support `id_field: str | Sequence[str]` (composite key tuples, e.g., `("SalesOrder", "SalesOrderItem")`) and match patches on all key components.

---

### [P1-1] Nested Array Deltas Overwrite Sibling Items
- **Location:** [src/wirepack/codec/output.py](../src/wirepack/codec/output.py#L271-L278), [tests/audit/test_audit_rehydration.py](../tests/audit/test_audit_rehydration.py#L14-L35)
- **Description:** `_apply_delta_dict()` merges nested `dict`s recursively, but replaces nested `list`s wholesale (`result[k] = copy.deepcopy(v)`). Updating one nested item (`ToItems[1].OrderQuantity`) deletes sibling item `000010` and strips `Material` from `000020`.
- **Observed vs. Expected:** `len(restored["ToItems"])` dropped from `2` to `1`.
- **Fix Recommendation:** Support nested key-matching or `_index` list patching inside `_apply_delta_dict()` when both `result[k]` and `v` are lists of dicts (opt-in via `nested_id_fields` or matching key fields like `SalesOrderItem` / `ID` / `_index`).

### [P1-2] Gemini Native `usageMetadata` Zeroes Out `RunReport.provider_usage`
- **Location:** [src/wirepack/run.py](../src/wirepack/run.py#L58-L91), [tests/audit/test_audit_cache_sieve_budgets.py](../tests/audit/test_audit_cache_sieve_budgets.py#L78-L94)
- **Description:** `_coerce_usage()` checks `prompt_tokens`/`input_tokens` and `completion_tokens`/`output_tokens`, ignoring Google Gemini's native `generateContent` `usageMetadata` keys (`promptTokenCount`, `candidatesTokenCount`, `totalTokenCount`, `cachedContentTokenCount`).
- **Observed vs. Expected:** `record_usage({"promptTokenCount": 1500, ...})` returned `UsageRecord(prompt_tokens=0, completion_tokens=0, total_tokens=0, cached_tokens=None)`.
- **Fix Recommendation:** Extend `_coerce_usage()` and `_extract_cached_tokens()` to fall back to `promptTokenCount`, `candidatesTokenCount`, `totalTokenCount`, and `cachedContentTokenCount`, and add `src/wirepack/adapters/gemini.py` (or helper in `run.py`).

### [P1-3] Prose-Wrapped / Trailing-Comma JSON Fails Parsing & Hallucinated `k99` Keys Leak Through
- **Location:** [src/wirepack/codec/output.py](../src/wirepack/codec/output.py#L190-L194), [tests/audit/test_audit_rehydration.py](../tests/audit/test_audit_rehydration.py#L97-L137)
- **Description:** `_strip_code_fence()` fails when an LLM wraps JSON in conversational text (`"Here is the updated JSON:\n{...}\nLet me know!"`) or emits a trailing comma (`{"k3": "C",}`). Additionally, unknown hallucinated keys (`"k99"`) pass into the final backend payload untouched.
- **Fix Recommendation:** Extract the outermost balanced `{...}` or `[...]` JSON substring when direct `json.loads` fails, optionally strip trailing commas before `}`/`]`, and add an optional `drop_unknown_keys=False` / `allow_hallucinated_keys` guard in `rehydrate_detailed()`.

### [P1-4] LLM Type Corruption (`"true"` -> `bool`, Dropped Leading Zeros, Dropped Decimal Scale)
- **Location:** [src/wirepack/codec/output.py](../src/wirepack/codec/output.py#L209-L245), [tests/audit/test_audit_rehydration.py](../tests/audit/test_audit_rehydration.py#L79-L95)
- **Description:** `_apply_field_contracts()` coerces non-string values back to `str` for `str`/`dec_str` contracts, but does **not** coerce `"true"`/`"false"` back to `bool` for `kind == "bool"`, does not coerce numeric strings back to `int` for `kind == "int"`, and cannot recover lost leading zeros (`12345` -> `"0000012345"`) or lost `.50` trailing zeros (`12500.5` -> `"12500.50"`) without consulting original `cleaned_payload` values/lengths.
- **Fix Recommendation:** Coerce `"true"`/`"false"` strings to `bool` when `contract.kind == "bool"`, coerce integer strings when `contract.kind == "int"`, and when `contract.leading_zeros=True` and numeric values match original `cleaned_payload` (or fixed width), restore exact zero-padded formatting.

### [P1-5] Single-Turn Delta Legend Overhead Exceeds Savings + `bench.py` `max_tokens=512` Thinking Truncation
- **Location:** [src/wirepack/codec/output.py](../src/wirepack/codec/output.py#L116-L123), [src/wirepack/bench.py](../src/wirepack/bench.py#L519-L523)
- **Description:**
  1. In `run_live_chaos.py`, on a single-record 1-field delta edit of a 22-field dict, **Plain Prompted Delta** used `301` tokens (`qwen/qwen3.8-27b`) / `374` tokens (`gpt-oss-120b`), while **Wirepack Short-Key Delta** used `545` / `725` tokens because `build_key_map()` assumes all 22 keys appear in the output even when `mode="delta"` only outputs 1 key.
  2. In `bench.py`, `max_tokens=512` caused `gemini-3.5-flash` (a thinking model) to exhaust its completion budget on `OData V2 80-Col (Zero-Config)` (`wire_acc: 0.0%`), whereas `gemini-3.5-flash-lite` achieved `100.0%` (`4,226` total tokens vs `9,159` raw).
- **Fix Recommendation:** Pass `mode="delta"` (or `expected_output_fields`) into `build_key_map()` so uncached 1-turn deltas skip the `KEYMAP:` legend when only 1–3 fields change; in `bench.py`, raise `max_tokens` to `2048` when running thinking models unless `--reasoning-effort` is set.

---

### [P2-1] Alphabetical `AA_NewField` Schema Drift Shifts `k1..kN` and Breaks `prefix_hash`
- **Location:** [src/wirepack/codec/output.py](../src/wirepack/codec/output.py#L87-L103), [tests/audit/test_audit_protocols.py](../tests/audit/test_audit_protocols.py#L140-L157)
- **Description:** Adding `AA_NewField` shifts `Customer` from `k1` to `k2` and changes `PromptResult.prefix_hash`, busting warm prompt caches after schema rollouts.
- **Fix Recommendation:** Support an optional `base_key_map` / `pinned_key_map` parameter so existing keys retain their aliases and newly discovered fields (`AA_NewField`, `ZZ_Custom*`) append to `k{N+1}..`.

### [P2-2] `focus_fields` Can Hide `BAPIRET2` / `RETURN` Error Envelopes
- **Location:** [src/wirepack/codec/input.py](../src/wirepack/codec/input.py#L696-L698), [tests/audit/test_audit_protocols.py](../tests/audit/test_audit_protocols.py#L121-L137)
- **Description:** If a caller sets `focus_fields=["SalesOrder", "Status"]` on an HTTP-200 SAP response containing `"RETURN": [{"TYPE": "E", "MESSAGE": "Material blocked"}]`, the error table is parked in memory and hidden from the LLM.
- **Fix Recommendation:** Add an optional `always_include_keys` (or `preserve_error_keys=("errors", "error", "RETURN", "BAPIRET2")`) convenience parameter in `shape_input()`.

### [P2-3] `lint_static_blocks()` Misses Bare `YYYY-MM-DD` Dates & Flags Static Doc Examples
- **Location:** [src/wirepack/cache/prefix.py](../src/wirepack/cache/prefix.py#L20-L42), [tests/audit/test_audit_cache_sieve_budgets.py](../tests/audit/test_audit_cache_sieve_budgets.py#L46-L61)
- **Description:** `_ISO_TS_RE` requires `THH:MM:SS`, missing bare dates like `"Current date: 2026-12-12"`; meanwhile static documentation containing an example UUID triggers `STATIC_UUID`.
- **Fix Recommendation:** Add a `STATIC_DATE` check for `\b\d{4}-\d{2}-\d{2}\b` and allow per-block `lint=False` or `allow_lint_codes` for documentation blocks.

### [P2-4] `@table` Format Lacks Self-Describing Decoder Hint for Lightweight Models
- **Location:** [src/wirepack/codec/input.py](../src/wirepack/codec/input.py#L455-L491), [tests/audit/run_gemini_diag.py](../tests/audit/run_gemini_diag.py#L71-L108)
- **Description:** In `CHAOS REORDER`, `gemini-3.5-flash-lite` returned `[]` when given raw `@table` without a 1-line explanation of the pipe-delimited header format.
- **Fix Recommendation:** Emit an optional compact 1-line format hint in `ShapedPayload.legend` (or `build_output_instruction`) when `shape == "tabular"`.

---

### [P3-1] `sieve.filter_where()` Lacks Nested Dot-Path Support
- **Location:** [src/wirepack/sieve.py](../src/wirepack/sieve.py#L29-L41), [tests/audit/test_audit_cache_sieve_budgets.py](../tests/audit/test_audit_cache_sieve_budgets.py#L39-L44)
- **Description:** `filter_where(rows, where={"Customer.Country": "US"})` returns `[]` because `_matches_where` checks `field_name not in row` at top level only.
- **Fix Recommendation:** Resolve dotted keys recursively when `field_name not in row and "." in field_name`.

### [P3-2] REST Multi-List Envelope Leaves `PaginationInfo.truncated == "unknown"`
- **Location:** [src/wirepack/codec/input.py](../src/wirepack/codec/input.py#L254-L261), [tests/audit/test_audit_protocols.py](../tests/audit/test_audit_protocols.py#L97-L103)
- **Description:** When a REST dict contains two lists (e.g., `"items"` and `"facets"`) alongside `"total": 5`, `len(list_lens) == 1` is False, so `row_count` is `None` and `truncated` stays `"unknown"`.
- **Fix Recommendation:** Accept optional `items_key` or check primary data key candidates (`"items"`, `"data"`, `"results"`, `"records"`, `"orders"`).

---

## 3. Live Chaos Benchmark Evidence Summary

- **Gemini `gemini-3.5-flash-lite` (Live OpenAI-Compat):**
  - `OData V2 80-Col (Zero-Config)`: `9159 -> 4226` total tokens (`-53.9%`), `8544.6 -> 1207.4 ms` (`-85.9%`), Accuracy `98.8% vs 100.0%`
  - `OData V2 80-Col (Focus + Carry-Through)`: `9159 -> 306` total tokens (`-96.7%`), `7657.4 -> 542.1 ms` (`-92.9%`), Accuracy `98.8% vs 100.0%`
  - `CAP OData V4 ($expand)`: `1630 -> 422` (`-74.1%`), `1772.2 -> 792.4 ms` (`-55.3%`), Accuracy `100.0% vs 100.0%`
  - `Generic REST Order List`: `2041 -> 669` (`-67.2%`), `1798.9 -> 676.8 ms` (`-62.4%`), Accuracy `100.0% vs 100.0%`
- **Gemini `gemini-3.5-flash` (Live OpenAI-Compat):**
  - `OData V2 80-Col (Focus + Carry-Through)`: `13334 -> 681` tokens (`-94.9%`), `31832.1 -> 6935.1 ms` (`-78.2%`), Accuracy `97.6% vs 100.0%`
  - `CAP OData V4 ($expand)`: `3660 -> 878` (`-76.0%`), `14799.1 -> 3208.8 ms` (`-78.3%`), Accuracy `100.0% vs 100.0%`
  - `Generic REST Order List`: `3434 -> 1121` (`-67.4%`), `11538.8 -> 7768.6 ms` (`-32.7%`), Accuracy `100.0% vs 100.0%`
  - `OData V2 80-Col (Zero-Config)`: `13888 -> 4675` tokens, `wire_acc=0.0%` due to `bench.py` `max_tokens=512` thinking-token truncation (**P1-5**).

---

## 4. Coverage Blind Spots (Could Not Be Verified Here)

1. **Live Anthropic (`cache_control: ephemeral`) & OpenAI `cached_tokens > 0`:** Neither Anthropic nor paid OpenAI keys were tested; Groq `on_demand` and Gemini standard free tier both omitted `cached_tokens` / `cachedContentTokenCount` in live `usage` responses.
2. **Live `sap-ai-sdk-gen` (SAP AI Core):** Tested via mocks in [test_adapters_contract.py](../tests/test_adapters_contract.py); needs integration verification against a live SAP AI Core deployment.
3. **True Streaming Token-by-Token SSE Aggregation:** Only final streaming usage chunk parsing was verified; incremental SSE delta accumulation is not yet implemented in `adapters/openai_compat.py`.

---

## 5. Prioritized Roadmap

### `v0.1.1` (Immediate Patch — Data Correctness & Reliability)
1. Fix **P0-1** single-dict `id_field` delta unwrapping in `rehydrate_detailed()`.
2. Fix **P0-2** ID-keyed `_merge_parked_list()` in Focus + Carry-Through Mode.
3. Fix **P0-3** composite key (`Sequence[str]`) support in `_apply_delta_list()`.
4. Fix **P1-2** Gemini native `usageMetadata` coercion (`promptTokenCount`, `candidatesTokenCount`, `cachedContentTokenCount`).
5. Fix **P1-3** prose-wrapped JSON extraction & trailing-comma tolerance in `_strip_code_fence()`, plus optional unknown-key filtering.
6. Fix **P1-4** `bool`/`int` string coercion and `cleaned_payload`-assisted leading-zero/scale restoration in `_apply_field_contracts()`.
7. Fix **P1-5** `build_key_map(..., mode="delta")` break-even guard and `bench.py` thinking-model `max_tokens` headroom.

### `v0.2.0` (Next Minor — Nested Deltas, Schema Stability & Ergonomics)
1. Implement **P1-1** nested array key/index patching in `_apply_delta_dict()`.
2. Implement **P2-1** `pinned_key_map` for zero-cache-bust schema drift.
3. Implement **P2-2** `always_include_keys` for SAP `BAPIRET2` / GraphQL error preservation under `focus_fields`.
4. Implement **P2-3 / P2-4** bare-date cache linter + `@table` format hint.
5. Implement **P3-1 / P3-2** `sieve.py` dot-path filtering + `items_key` pagination hint.
