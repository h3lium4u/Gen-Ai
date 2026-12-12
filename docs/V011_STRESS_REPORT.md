# `wirepack` v0.1.1 Adversarial Stress & Chaos Audit Report

**Scope:** Current working tree containing the 10 `v0.1.1` remediations (no changes made to `src/wirepack/`, `pyproject.toml`, `tests/`, or `tests/audit/`). All new adversarial tests reside under `tests/stress/`.

---

## 1. Executive Scorecard

| Suite / Gate | Outcome | Notes |
| --- | --- | --- |
| Adversarial Stress Suite (`tests/stress/`) | **29 passed, 16 failed** (`45` collected) | 16 failed cases trace to **5 distinct root defects** (12 cases from wrong-root / wrong-ID type acceptance) |
| Category A (Multi-Feature "Possible" Flows) | **5 passed, 0 failed** | Enterprise 80-col combo, 3-level nested delta, mid-write exception invalidation + `shadow=True`, multi-provider usage/budgets, break-even + `prefix_hash` |
| Category B (Pathological / Hostile Data) | **19 passed, 15 failed** | B1 cross-type collisions pass; B3 `k1` collision, Hypothesis tabular cells, 5,000-row scale, and error envelopes pass |
| Category C (Concurrency, Lifecycle, Immutability) | **5 passed, 1 failed** | 24-thread + 48-async-task storm, `RLock` re-entrancy, and deep immutability pass; C5 negative token acceptance fails |
| Category D (Targeted Live Smoke Check) | **Skipped cleanly** | `GROQ_API_KEY` and `GEMINI_API_KEY` are unset (`GROQ_SET=False`, `GEMINI_SET=False`) |
| Existing Tests (`pytest --ignore=tests/stress -q`) | **72 passed, 2 xfailed** | All core + v0.1.1 remediation + audit tests preserved (`2 xfailed` are the deferred v0.2.0 audit items) |
| Static Typecheck (`mypy --strict src/wirepack`) | **Passed** | `Success: no issues found in 19 source files` |
| Linter (`ruff check src tests benchmarks`) | **Passed** | `All checks passed!` |

### Torture CPU & Scale Measurements
- **5,000-row uniform list (`shape_input`):** `228.31 ms` (`shape="tabular"`, `verification_skipped=True` via `DEFAULT_MAX_VERIFY_BYTES` `512 * 1024` cap).
- **2.5 MB leading prose + JSON (`rehydrate_detailed(..., mode="delta", strict=False)`):** `531.94 ms` standalone (`~558.7 ms` in `test_b2_dos_depth_size_and_broken_starts_bounds`, exceeding the `< 500 ms` bound).

---

## 2. New Bugs & Edge-Case Failures (Sorted `P0` -> `P3`)

### [P0-NEW-1] Wrong Root JSON Type or Wrong-ID Array Silently Replaces Base Payload Without Fallback
- **Location:** `src/wirepack/codec/output.py:354-358`, `src/wirepack/codec/output.py:1028-1070`
- **Reproducing Tests (12 failing cases):**
  - `tests/stress/test_category_b_identity_parser.py::test_b1_single_dict_collision_and_wrong_id_array_wrapper`
  - `tests/stress/test_category_b_identity_parser.py::test_b2_hostile_nonstandard_inputs_fail_open_and_strict[42]`
  - `tests/stress/test_category_b_types_tabular.py::test_b3_wrong_root_type_for_list_base` (`{}`, `"ok"`, `42`, `true`, `null`)
  - `tests/stress/test_category_b_types_tabular.py::test_b3_wrong_root_type_for_dict_base` (`[]`, `"ok"`, `42`, `true`, `null`)
- **Minimal Repro & Observed vs. Expected:**
  1. Single-dict base `{"SalesOrder": "0000012345", "Status": "B"}` with `mode="delta", id_field="SalesOrder"` receives `[{"SalesOrder": "9999999999", "Status": "C"}]`.
     - **Observed:** `RehydrateResult(value=[{'SalesOrder': '9999999999', 'Status': 'C'}], fallback_used=False, ...)` — returns a `list` replacing the `dict` base.
     - **Expected:** Record root-shape/ID mismatch (`ctx.problem`), keep/fail-open cleanly (`fallback_used=True` or raise `RehydrationError` when `strict=True`).
  2. List base (`mode="full"`) receives `"{}"`, `'"ok"'`, `"42"`, `"true"`, or `"null"`, or dict base (`mode="delta"`) receives `"[]"`, `'"ok"'`, `"42"`, `"true"`, or `"null"`.
     - **Observed:** `_parse_llm_json` fast path (`_loads_strict(stripped)` at `codec/output.py:356`) accepts JSON scalars (`42`, `True`, `None`, `'ok'`), and `rehydrate_detailed()` hits `else: restored = expanded` (`codec/output.py:1048`, `1068`, `1070`) returning the scalar or mismatched container with `fallback_used=False`.
     - **Expected:** Enforce root container compatibility against `shaped.cleaned_payload` / `shaped.payload_shape` (`dict` vs `list`) and reject bare non-container scalars so callers never pass `"null"`, `42`, or `{}` downstream to a backend expecting `list` or `dict`.
- **Production Impact:** Silent data-shape corruption in CAPM/ABAP/REST middleware when an LLM emits an explanatory scalar (`"ok"`, `null`), wraps a single-record delta in a wrong-ID list, or returns `{}` for a line-item table without triggering `fallback_used=True` or `strict=True` `RehydrationError`.
- **Release Decision:** **Blocks `v0.1.1`.** Directly violates the `Fail-Open` / `Strict Re-Hydration Guarantees` invariant.

---

### [P1-NEW-1] Uncaught `RecursionError` on Circular Python Containers in `shape_input()`
- **Location:** `src/wirepack/codec/input.py:192`, `src/wirepack/codec/input.py:702`
- **Reproducing Test:**
  - `tests/stress/test_category_b_identity_parser.py::test_b1_circular_structures_and_degenerate_collections`
- **Minimal Repro & Observed vs. Expected:**
  - `circ_dict = {"a": 1}; circ_dict["self"] = circ_dict; wirepack.shape_input(circ_dict)` (same for self-referential `list`).
  - **Observed:** Uncaught `RecursionError: maximum recursion depth exceeded` inside `_strip_node` at `src/wirepack/codec/input.py:192`, called at `src/wirepack/codec/input.py:702` *outside* a `try...except` fail-open block and without active-ancestor `seen` tracking.
  - **Expected:** Fail open cleanly (`ShapedPayload(shape="passthrough", fallback_used=True, ...)`) instead of crashing the caller process.
- **Production Impact:** Any caller passing Python ORM objects, partially serialized state, or accidentally self-referential dicts into `shape_input()` crashes the request handler instead of falling back to passthrough.
- **Release Decision:** **Blocks `v0.1.1`** (or immediate patch before tagging). Should track `seen: set[int]` during tree walks and catch/fail-open cleanly.

---

### [P2-NEW-1] Leading-Prose 2.5 MB Payload Exceeds `500 ms` Budget in `_parse_llm_json()`
- **Location:** `src/wirepack/codec/output.py:308-312`, `src/wirepack/codec/output.py:360-377`
- **Reproducing Test:**
  - `tests/stress/test_category_b_identity_parser.py::test_b2_dos_depth_size_and_broken_starts_bounds`
- **Minimal Repro & Observed vs. Expected:**
  - `rehydrate_detailed(("x" * 2_500_000) + '{"Status": "C"}', shaped, mode="delta", strict=False)`
  - **Observed:** `531.94 ms` standalone (`~558.7 ms` in pytest). Step 2 (`no_commas = _strip_trailing_commas(stripped)` at `codec/output.py:361`, line-by-line Python loop at `250-283`) scans all 2.5M chars unconditionally even when `stripped[0]` is not `{` or `[` (where JSON parsing will inevitably fail), and `_extract_balanced_spans(text)` (`308-312`) walks every leading `'x'` character looking for `{` or `[` without using `str.find` or bounding total prose prefix length.
  - **Expected:** Sub-`50 ms` handling (`< 200 ms` budget) — skip `_strip_trailing_commas(stripped)` when `stripped[0] not in ('{', '[')` and jump via `text.find("{")` / `text.find("[")` or cap scanned window in `_extract_balanced_spans()`.
- **Production Impact:** Latency spike / event-loop stall on pathological or oversized noisy text responses in async servers.
- **Release Decision:** **Recommended `v0.1.1` polish** (low-risk, ~6-line guard) or early `v0.1.2`.

---

### [P2-NEW-2] UTF-8 BOM (`\ufeff`) and Unescaped Control Characters Cause Unnecessary Fallback in `_parse_llm_json()`
- **Location:** `src/wirepack/codec/output.py:350`, `src/wirepack/codec/output.py:287`
- **Reproducing Test:**
  - `tests/stress/test_category_b_identity_parser.py::test_b2_bom_null_bytes_rtl_and_emoji_strings`
- **Minimal Repro & Observed vs. Expected:**
  - `bom_text = '\ufeff{"Status": "C", "Note": "hi\x00\u202e🚀"}'; rehydrate_detailed(bom_text, shaped, mode="delta")`
  - **Observed:** `res.value` falls back to the raw input `str` (causing `TypeError: string indices must be integers, not 'str'` when accessing `res.value["Status"]`).
  - **Root Causes:**
    1. `text.strip()` (`codec/output.py:350`) does not strip a leading UTF-8 BOM `\ufeff` if passed directly or via `utf-8` bytes rather than `utf-8-sig`.
    2. `_loads_strict()` (`codec/output.py:287`) uses `json.loads(..., strict=True)`, rejecting raw `\x00` inside JSON string literals.
- **Production Impact:** Gateway responses carrying a UTF-8 BOM or raw ASCII control characters (`\x00`) inside noisy text fail unnecessarily in fast-path parsing. (Note: `\ufeff` removal is lossless; raw `\x00` should only be escaped/repaired carefully inside string literals if desired, or documented as invalid JSON).
- **Release Decision:** **Recommended `v0.1.1` (`lstrip("\ufeff")`) / `v0.2.0` for control-char repair policy.**

---

### [P2-NEW-3] Negative Provider Token Counts Accepted Into `Run` Budget Without Rejection
- **Location:** `src/wirepack/run.py:64-67`, `src/wirepack/run.py:446-451`
- **Reproducing Test:**
  - `tests/stress/test_category_c_concurrency_budgets.py::test_c5_budget_boundary_torture`
- **Minimal Repro & Observed vs. Expected:**
  - `run = wirepack.Run(max_tokens=100); run.record_usage({"prompt_tokens": -100, "total_tokens": -100})`
  - **Observed:** `_as_int_nonbool` (`run.py:64-67`) returns `-100` (only rejecting `bool`, not `< 0`), and `record_usage()` (`run.py:446-451`) adds `-100` to `self._provider_total_tok`, crediting budget back instead of enforcing fail-closed integrity.
  - **Expected:** Treat negative token counts as invalid/unrecognized usage (or clamp/reject via `BudgetExceededError` when `max_tokens is not None` and increment `unrecognized_usage_calls`).
- **Production Impact:** Malformed or corrupted usage payloads returning negative integers can under-report total billed tokens or subvert `max_tokens` enforcement.
- **Release Decision:** **Fix in `v0.1.1` or `v0.1.2`** (simple `val < 0` check in `_as_int_nonbool` / `_coerce_usage_with_status`).

---

## 3. Confirmed Hardened Invariants (Passed Under Chaos)

- **Category A End-to-End Combos (`5/5` passed):**
  - Full 80-col OData V2 combo (`composite ("SalesOrder", "SalesOrderItem")` + `Decimal` `"12500.50"` / `"0.000"` + `/Date(1700000000000+0120)/` + non-empty `RETURN` envelope + `focus_fields` auto-injecting missing `SalesOrderItem` + `PromptBuilder(hint_placement="dynamic")` + prose/trailing-comma/hallucinated-`k99` LLM response + reordered rows).
  - 3-level nested hierarchy (`Header -> ToItems -> ToScheduleLines`) preserving sibling items/lines under `nested_id_fields` and blocking silent lossy overwrite when `nested_id_fields` is omitted.
  - Exception mid-`wrap_write()` still invalidates `_read_cache` in `finally`; `shadow=True` keeps inputs, prompts, and outputs byte-identical while still tracking telemetry.
  - Multi-provider usage parity (`OpenAI` dict + SDK object without double-counting `reasoning_tokens`, `Anthropic` dict excluding `cache_creation_input_tokens` from cached reads, `Gemini` REST camelCase + SDK snake_case adding `thoughtsTokenCount` onto `candidatesTokenCount`, `SAP AI Core` omitted `cached_tokens`, and fail-closed `BudgetExceededError` on unrecognized usage).
  - Prompt-cache `prefix_hash` invariance across randomized dict key order and mixed `tabular` / `compact_json` shapes under `hint_placement="dynamic"`.
- **Identity & Parser Edge Cases (Hardened Parts):**
  - Cross-type identity collisions (`"007"` vs `"7"`, `7` vs `Decimal("7.00")`, `True` vs `"true"`) are cleanly flagged as ambiguous duplicates by `index_rows()` without silent overwrite.
  - Unhashable/weird ID values (`None`, `""`, `Decimal("-0.00")`, `Decimal("1E+5")`, `Decimal("NaN")`, nested `dict`/`list`) never cause unhandled exceptions.
  - Single-dict real field named `"0000012345"` matching the ID value is NOT falsely unwrapped by `_maybe_unwrap_single_dict_delta`.
  - Tricky prose with tiny preceding `{}` / `{"hint": 1}`, unclosed leading `{`, broken first markdown fence before valid second fence, string escapes (`",}"`, `\\"`, `\\\\"`, literal ```` ```json ```` inside strings) + nested trailing commas, `NaN`/`Infinity` rejection, 300-level JSON nesting, and 100 broken `{` chars (`< 200 ms`) all passed.
- **Type-Contract & Tabular Torture (Hardened Parts):**
  - Real schema keys literally named `"k1"` / `"k2"` survive `unknown_keys="aliases"` alongside alias + full key mixing.
  - `bool` values never coerce to `int`/`str`, `"1"`/`"yes"` never coerce to `bool`, `Decimal("12500.505")` never rounds under `decimal_scale=2`, `fixed_width` pads `0 -> "0000000000"` without corrupting `-123` or truncating longer values, conflicting input widths/scales disable recovery safely, and `Int64 > 2^53` survives intact.
  - Hypothesis fuzzing of `@table` hostile cells (`\N`, `\A`, `\\N`, `|`, `\|`, `\n`, `\r\n`, `\t`, `@table ...`, `truncated=false`) passed 100% lossless round-trip.
  - Shape cliffs (`2` vs `3` rows, `15` vs `16` cols), break-even switch when `TABLE_FORMAT_HINT` erases table savings, empty vs non-empty protocol error envelopes (`P2-2`), `always_include_keys=[]` disable switch, and `5,000`-row verification skip (`228.31 ms`) all passed.
- **Concurrency, Lifecycle, Re-Entrancy & Immutability (`C1–C4, C6`):**
  - Use-after-close and cross-`Run` `ShapedPayload` handoff operate cleanly without state leakage or crashes.
  - 24 threads (`ThreadPoolExecutor`) + 48 concurrent `asyncio` tasks (`asyncio.gather` + `asyncio.to_thread`) with deliberate exceptions on half the runs achieved zero cross-run leakage and zero deadlocks.
  - Recursive `wrap_read` + nested `mark_write()` inside `wrap_read` succeeded with `RLock` re-entrancy (no deadlock), and unhashable/non-JSON args (`set`, custom objects) failed open cleanly to uncached calls.
  - Deep immutability invariant held across `strip_wire_clutter`, `sieve.*`, `shape_input`, `build_prompt`, and both success and failure paths of `rehydrate_detailed`.

---

## 4. Prioritized Pre-Release Action List

1. **`v0.1.1` Blockers (Fix Before Tagging):**
   - `P0-NEW-1`: Reject bare non-container JSON scalars (`int`, `bool`, `None`, `str`) in `_parse_llm_json` (or validate root type compatibility against `shaped.payload_shape` in `rehydrate_detailed`), and refuse `list` replacement of `dict` base (or vice versa) with `ctx.problem` + clean fail-open / `RehydrationError`.
   - `P1-NEW-1`: Add cycle detection (`seen: set[int]`) in `_strip_node` / `strip_wire_clutter` or wrap `strip_wire_clutter` + `collect_field_contracts` inside fail-open `try...except` in `shape_input()`.
2. **`v0.1.1` Recommended Polish (Low-Risk Fixes):**
   - `P2-NEW-1`: Guard `_strip_trailing_commas(stripped)` in `_parse_llm_json` on `stripped[0] in ("{", "[")` and bound/accelerate `_extract_balanced_spans` prefix search with `text.find`.
   - `P2-NEW-2`: Strip leading UTF-8 BOM (`lstrip("\ufeff")`) before JSON parsing.
   - `P2-NEW-3`: Reject negative token counts (`< 0`) in `_as_int_nonbool` / `_coerce_usage_with_status` so corrupted usage fails closed under `max_tokens`.
3. **Final Verification Commands & Observed Outputs:**
   - `uv run pytest tests/stress -v --tb=short` -> `16 failed, 29 passed`
   - `uv run pytest --ignore=tests/stress -q` -> `72 passed, 2 xfailed`
   - `uv run ruff check src tests benchmarks` -> `All checks passed!`
   - `uv run mypy --strict src/wirepack` -> `Success: no issues found in 19 source files`
   - `src/wirepack/` unmodified by this audit (`git diff` restricted to pre-existing uncommitted v0.1.1 working-tree changes; only `tests/stress/` and `docs/V011_STRESS_REPORT.md` added).
