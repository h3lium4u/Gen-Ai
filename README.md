# wirepack

**Zero-dependency GenAI wire compaction, deterministic output re-hydration, and prompt-cache optimization for structured APIs.**

`wirepack` cuts LLM input/output token overhead and end-to-end latency on a **single GenAI model API** across REST, GraphQL, OData V2/V4, SAP CAPM, FinTech, SaaS, and Logistics payloads—with **Python 3.10+ standard library only** in the core (`py3-none-any.whl`, zero C extensions, zero Redis/sidecar servers).

---

## Why `wirepack`?

Structured API responses (especially SAP OData V2/V4, CAP `$expand`, and HATEOAS REST) waste 60%–98% of LLM context and output tokens on protocol wrappers, repeated JSON keys, and untouched fields—while dynamic session IDs placed near the top of prompts silently break provider prompt caching.

`wirepack` solves this with four deterministic, flow-agnostic engines:

1. **Bidirectional Output Shrinker & Auto Re-Hydrator (`wirepack.codec.output`):**
   - Alphabetically sorted deterministic short-key mapping (`k1`, `k2`, ...) with a break-even guard.
   - **Focus + Carry-Through:** Parks untouched fields (including unexpected dynamic `ZZ_Custom*` fields) inside the explicit `Run` and merges them back seamlessly on `rehydrate()`.
   - **Delta Mode:** Lets the LLM emit only changed fields while restoring the full backend JSON contract (`Decimal` precision, leading-zero strings like `"0000012345"`, `Int64 > 2^53`, `null` vs absent keys).
2. **Automatic Prompt-Cache Architect (`wirepack.cache.prefix`):**
   - Strictly partitions prompts into a canonicalized **Frozen Static Prefix** (top) and **Dynamic Suffix** (bottom).
   - Built-in cache-break linter detects UUIDs, ISO timestamps, epoch integers, and session/trace IDs inside static blocks and emits `CacheLintWarning` diagnostics.
   - Provider formatting hooks for `"generic"`, `"openai"`, `"anthropic"` (`cache_control: {"type": "ephemeral"}`), and `"gemini"`.
3. **Adaptive Type-Safe Input Shaper & Pre-LLM Sieve (`wirepack.codec.input`, `wirepack.sieve`):**
   - Strips OData V2 (`__metadata`, `__deferred`, `d.results`), OData V4 (`@odata.*`), and REST `_links` clutter while extracting tri-state pagination (`truncated: "true" | "false" | "unknown"`).
   - Automatically encodes narrow uniform arrays (`<= 15` cols, `>= 3` rows) into a lossless header-once `@table` format, while falling back to compact JSON for wide (`> 15` cols) or nested structures.
   - CPU-capped round-trip verification (`max_verify_bytes = 512 KB` default) with automatic **fail-open** fallback.
   - Pre-LLM deterministic sieve (`filter_where`, `top_k`, `group_summary`, `project_fields`) executes before the LLM sees any data.
4. **Explicit-Scope `Run` / `AsyncRun` & `shadow=True` Profiler (`wirepack.run`, `wirepack.metrics`):**
   - Zero ambient globals, zero `contextvars`, zero thread-locals—100% isolated across `ThreadPoolExecutor`, `asyncio.gather`, and `asyncio.to_thread`.
   - Opt-in intra-run read deduplication (`run.wrap_read(..., volatile=False)`) with immediate invalidation on `run.mark_write()` / `run.wrap_write(...)`.
   - Hard budget caps (`max_turns`, `max_tool_calls`, `max_tokens`) fail **closed** with `BudgetExceededError`.
   - Honest separation between `estimated` token savings (`DefaultCharTokenizer`) and actual `provider_usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`, `cached_tokens`).

---

## Installation

```bash
pip install wirepack
```

Or install from source:

```bash
pip install git+https://github.com/h3lium4u/Gen-Ai.git
```

Source repository: https://github.com/h3lium4u/Gen-Ai

Optional extras (never required by core):

```bash
pip install "wirepack[openai]"
pip install "wirepack[sap]"
pip install "wirepack[httpx]"
```

---

## 5-Line Quickstart

```python
import wirepack

with wirepack.Run(session_id="cap-sess-101") as run:
    shaped = run.shape_input(raw_abap_payload, focus_fields=["OrderID", "Plant", "Qty", "Status"])
    prompt = run.build_prompt(
        static_blocks=[SYSTEM_PROMPT, shaped.legend],
        dynamic_blocks=[{"session_id": "cap-sess-101", "user_msg": msg, "data": shaped.payload}],
    )
    raw_llm_resp = call_my_single_llm(prompt.messages)  # keep your own SDK/auth
    run.record_usage(raw_llm_resp.usage)                # actual provider tokens
    full_backend_json = run.rehydrate(raw_llm_resp.text, shaped)

print(run.report().to_dict())
```

Async parity is identical with `async with wirepack.AsyncRun(...) as run:`.

---

## Key `v0.1.1` Controls & Adapters

- **Identity & Nested Delta (`IdField`, `nested_id_fields`, `unknown_delta`):** Pass a single field (`id_field="SalesOrder"`) or composite tuple (`id_field=("SalesOrder", "SalesOrderItem")`). Patch multi-level nested lists safely via `nested_id_fields={"ToItems": "SalesOrderItem"}`; without it, lossy partial list replacements are blocked automatically. Delta mode **never deletes keys or rows by omission**—omit unchanged fields/items, pass explicit `null` to clear a scalar, and set `unknown_delta="drop" | "insert"` as needed.
- **Re-Hydration Policies (`unknown_keys`, `missing_parked`):** Control hallucinated keys with `unknown_keys="aliases" | "drop" | "keep" | "raise"` (default `"aliases"` drops invented `k99`-style aliases while keeping real schema fields even if named `"k1"`), and control omitted Focus+Carry-Through rows with `missing_parked="reinsert" | "omit"`.
- **Protocol Error Envelopes (`always_include_keys`):** Under `focus_fields`, non-empty error envelopes (`return`, `bapiret2`, `error`, `errors`, `warnings`, `messages`) remain visible by default while empty envelopes (`[]`, `{}`, `None`) stay parked for zero token cost.
- **Shape Hints & Prefix Stability (`format_hint`, `hint_placement`):** `build_prompt(..., shaped=shaped, hint_placement="dynamic")` attaches concise `@table` hints in the dynamic suffix so `prefix_hash` stays stable across mixed `tabular` and `compact_json` payloads.
- **Gemini Adapter (`wirepack.adapters.gemini`):** Includes `extract_usage` and `extract_text` alongside native `usageMetadata` coercion (`thoughtsTokenCount`, `cachedContentTokenCount`) inside `Run.record_usage()`.

---

## Benchmark Results

### 1. Offline Deterministic Benchmark

Measured locally via `uv run python benchmarks/run_bench.py` (`wirepack v0.1.0`, `DefaultCharTokenizer` estimates, `100.0%` programmatic leaf-field & type match):

| Suite | Shape | Raw In -> Wire In (Chars / Est. Tok) | Raw Out -> Wire Out (Chars / Est. Tok) | Static Prefix % | Rehydrate Match | CPU (ms) |
|---|---|---|---|---|---|---|
| OData V2 80-Col (Zero-Config) | `compact_json` | 11712 -> 9705 (-17.1%) / 2928 -> 2427 | 9705 -> 51 (-99.5%) / 2427 -> 13 | 15.4% | 100.0% | 4.140 |
| OData V2 80-Col (Focus + Carry-Through) | `tabular` | 11712 -> 155 (-98.7%) / 2928 -> 39 | 9705 -> 49 (-99.5%) / 2427 -> 13 | 54.7% | 100.0% | 2.836 |
| CAP OData V4 ($expand) | `compact_json` | 1799 -> 601 (-66.6%) / 450 -> 151 | 1269 -> 59 (-95.4%) / 318 -> 15 | 30.5% | 100.0% | 0.860 |
| Generic REST Order List | `tabular` | 2317 -> 675 (-70.9%) / 580 -> 169 | 1485 -> 57 (-96.2%) / 372 -> 15 | 34.1% | 100.0% | 1.085 |

### 2. Live A/B Benchmark — Reasoning Model (`openai/gpt-oss-120b`, `reasoning_effort="low"`)

Measured live on Groq (`https://api.groq.com/openai/v1`) running unmodified **Raw JSON** and **Wirepack** back-to-back against the exact same model (`completion_tokens` on `gpt-oss-120b` includes model reasoning tokens):

| Suite | Shape | Prompt Tok (Raw -> Wire) | Completion Tok (Raw -> Wire) | Total Tok (Raw -> Wire) | Wall ms (Raw -> Wire) | Accuracy (Raw vs Wire) | Codec CPU (ms) |
|---|---|---|---|---|---|---|---|
| OData V2 80-Col (Zero-Config) | `compact_json` | 3434 -> 3305 (-3.8%) | 3761 -> 161 (-95.7%) | 7195 -> 3466 (-51.8%) | 8592.1 -> 843.8 (-90.2%) | 98.8% vs 100.0% | 6.888 |
| OData V2 80-Col (Focus + Carry-Through) | `tabular` | 3434 -> 261 (-92.4%) | 3757 -> 174 (-95.4%) | 7191 -> 435 (-94.0%) | 8440.3 -> 807.3 (-90.4%) | 98.8% vs 100.0% | 3.503 |
| CAP OData V4 ($expand) | `compact_json` | 768 -> 399 (-48.0%) | 729 -> 130 (-82.2%) | 1497 -> 529 (-64.7%) | 2179.2 -> 675.4 (-69.0%) | 100.0% vs 100.0% | 0.995 |
| Generic REST Order List | `tabular` | 882 -> 491 (-44.3%) | 724 -> 153 (-78.9%) | 1606 -> 644 (-59.9%) | 1873.1 -> 690.1 (-63.2%) | 100.0% vs 100.0% | 1.062 |

### 3. Live A/B Benchmark — Non-Reasoning Model (`qwen/qwen3.8-27b`)

Measured live on Groq (`https://api.groq.com/openai/v1`) with no reasoning-token overhead. On the 80-column OData V2 suites, the unmodified Raw JSON baseline exceeded Groq's 1,000 output-tokens-per-minute (OTPM) free-tier cap (`Limit (OTPM/TPM)`), while Wirepack completed cleanly in 54–67 output tokens:

| Suite | Shape | Prompt Tok (Raw -> Wire) | Completion Tok (Raw -> Wire) | Total Tok (Raw -> Wire) | Wall ms (Raw -> Wire) | Accuracy (Raw vs Wire) | Codec CPU (ms) |
|---|---|---|---|---|---|---|---|
| OData V2 80-Col (Zero-Config) | `compact_json` | Limit (OTPM/TPM) -> 4181 | Limit (OTPM/TPM) -> 67 | Limit (OTPM/TPM) -> 4248 | - -> 542.4 | Limit (OTPM/TPM) vs 100.0% | 5.125 |
| OData V2 80-Col (Focus + Carry-Through) | `tabular` | Limit (OTPM/TPM) -> 257 | Limit (OTPM/TPM) -> 58 | Limit (OTPM/TPM) -> 315 | - -> 246.7 | Limit (OTPM/TPM) vs 100.0% | 3.210 |
| CAP OData V4 ($expand) | `compact_json` | 798 -> 391 (-51.0%) | 840 -> 54 (-93.6%) | 1638 -> 445 (-72.8%) | 1858.3 -> 241.0 (-87.0%) | 100.0% vs 100.0% | 1.307 |
| Generic REST Order List | `tabular` | 1040 -> 600 (-42.3%) | 587 -> 55 (-90.6%) | 1627 -> 655 (-59.7%) | 1339.8 -> 258.7 (-80.7%) | 100.0% vs 100.0% | 1.305 |

### 4. 2-Call Prompt-Cache Sub-Benchmark (>1,200-token static prefix)

Measured across two consecutive calls comparing a naive dynamic-first prompt (`session_id` and `request_ts` placed before the static schema) against `wirepack.PromptBuilder` (`openai/gpt-oss-120b` on Groq `on_demand` tier; note that this tier omits `prompt_tokens_details.cached_tokens` in `usage`, so `wirepack` reports `N/A (omitted)` rather than fabricating cache-hit numbers):

| Strategy | Call | Prefix Hash | Static Ratio | Est. Tok | Provider Prompt Tok | Provider `cached_tokens` | Cache Hit % | Wall (ms) |
|---|---|---|---|---|---|---|---|---|
| Naive (Dynamic-First) | #1 | `naive-mutated-1` | 0.0% | 2785 | 2720 | N/A (omitted) | N/A | 872.7 |
| Naive (Dynamic-First) | #2 | `naive-mutated-2` | 0.0% | 2785 | 2720 | N/A (omitted) | N/A | 496.9 |
| wirepack.PromptBuilder (Static-First) | #1 | `99324634ad26` | 98.7% | 2797 | 2669 | N/A (omitted) | N/A | 793.7 |
| wirepack.PromptBuilder (Static-First) | #2 | `99324634ad26` | 98.7% | 2797 | 2669 | N/A (omitted) | N/A | 462.0 |

Run against any OpenAI-compatible endpoint (local Ollama, Groq, or OpenAI):

```bash
wirepack bench --live-openai-url http://localhost:11434/v1 --model llama3.1:8b
```

---

## CLI Utilities

```bash
# Run offline benchmark
wirepack bench

# Inspect compiled SAP CAP CSN JSON entities and Edm.* type mappings
wirepack inspect-csn path/to/csn.json --entity OrderService.Orders
```

---

## Architecture Limits & Design Boundaries

- **Single-model optimization only:** Does not perform multi-model routing, semantic response caching, auth/policy gating, or saga rollbacks.
- **No custom `.cds` parser:** Reads compiled CAP CSN JSON (`csn.json`) directly via `wirepack.adapters.odata` / `wirepack inspect-csn`.
- **Fail-open codecs vs. fail-closed budgets:** Encoding, verification, and `rehydrate(strict=False)` fail open to raw payloads (`fallback_count += 1`), while `max_turns`, `max_tool_calls`, and `max_tokens` fail closed (`BudgetExceededError`).
- **Verification byte cap:** Payloads exceeding `max_verify_bytes` (default `512 KB`) skip round-trip verification (`verification_skipped_count += 1`) to avoid stalling async event loops.
