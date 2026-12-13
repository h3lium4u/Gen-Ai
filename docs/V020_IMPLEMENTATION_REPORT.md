# `wirepack` v0.2.0 (`Lens`: Smart Vault + Probe + Decision Compiler) Implementation Report

**Status:** All implementation stages (Stage 0–4) and release verification suites are implemented and verified for `v0.2.0` (including nested `@subtable` `L0` compaction and live env key check skipping cleanly when `GROQ_API_KEY`/`GEMINI_API_KEY` are unset).

---

## 1. Final Verification Scorecard

| Gate / Suite | Command | Result |
|---|---|---|
| Full Test Suite (`tests/`, `tests/audit/`, `tests/stress/`, `tests/v020/`) | `uv run pytest -q` | **139 passed** (`0` xfailed, `0` skipped, `0` failed) |
| Optional Live Smoke Check | `GROQ_API_KEY` / `GEMINI_API_KEY` check | **Skipped cleanly** (`GROQ_SET=False`, `GEMINI_SET=False`) |
| Static Typecheck (`--strict`) | `uv run mypy --strict src/wirepack` | **Success: no issues found in 22 source files** |
| Linter | `uv run ruff check src tests benchmarks` | **All checks passed!** |
| Build & Packaging Audit | `uv build --no-sources` | Verified `wirepack-0.2.0-py3-none-any.whl`, `Requires-Python: >=3.10`, zero required third-party `Requires-Dist` |
| Isolated Wheel Smoke Check | `uv run --isolated --no-project --with dist/wirepack-0.2.0-py3-none-any.whl python -c ...` | Verified `0.2.0` import & exports cleanly |
| Secrets & `print()` Audit | `Select-String` scan across `src/`, `tests/`, `docs/` | **0 matches** (`gsk_`, `pypi-`, `AIza`, `\bprint(` in library modules) |

### Scale & Latency Measurements
- **500-Field Wide Record (`plan_exposure`, 20 subtrees x 25 heavy fields):** `1.88 ms`, `@vault` manifest collapsed to `21` lines (`<= 64` entry limit).
- **5,000-Row History (`plan_exposure` + `run_scouts`):** `77.26 ms`, exact `Decimal` sum `6250.00`, rare minority flag `history.flag` automatically promoted.

---

## 2. Counterfactual Pivotal-Split Scorecard (`60` Pairs = `120` Records)

Measured via `uv run wirepack bench --pivotal` across **E-commerce Refunds**, **ERP Order Exceptions**, and **Support Triage** (covering single descriptive scalars, opaque `ZZ_A12` scalars, two-field + 60-row `Decimal` aggregates, and heavy parked inspection notes) using a non-cheating oracle that sees only the actual prompt bytes emitted per arm:

| Arm | Pairs | Pivotal Recall % | Non-Heavy Recall % | Fidelity Viol | Avg In Tok | Avg Out Tok | Blended Cost (1x+4x) | Cost Cut vs A0 |
|---|---|---|---|---|---|---|---|---|
| A0_Raw_Prose | 60 | 100.0% | 100.0% | 0 | 838.2 | 76.0 | 1142.2 | +0.0% |
| A1_Raw_Decision | 60 | 100.0% | 100.0% | 0 | 933.6 | 12.0 | 981.6 | +14.1% |
| A2_Blind_Focus | 60 | 0.0% | 0.0% | 0 | 27.0 | 8.0 | 59.0 | +94.8% |
| A3_L0_Compact_Full | 60 | 100.0% | 100.0% | 0 | 451.5 | 12.0 | 499.5 | +56.3% |
| A4_L1_Vault_1Call | 60 | 75.0% | 100.0% | 0 | 240.5 | 12.0 | 288.5 | +74.7% |
| A5_L1_Probe_Lazy | 60 | 100.0% | 100.0% | 0 | 309.0 | 14.0 | 365.0 | +68.0% |

- **Negative Control (`A2_Blind_Focus`):** `0.0%` recall proves the pivotal splits cannot be guessed from baseline focused fields alone.
- **Distractor Robustness:** Injecting `+10`, `+30`, and `+100` irrelevant scalar distractor fields produces **0 decision flips** across `A3`, `A4`, and `A5`.
- **Wilson 95% Shadow Audit (`ShadowAuditTracker`):** `0/100` disagreements yield a 95% Wilson CI of `[0.00%, 3.70%]`, triggering alerts cleanly when threshold `< 3.70%` (e.g., `2%`) and passing when `>= 5%`.

---

## 3. Implemented Architecture & Summary of Public API Additions

### A. Deferred `v0.1.x` Backlog Completed (Stage 0)
- **`P2-1` Append-Only Key Pinning ([output.py](../src/wirepack/codec/output.py)):** Added `OutputKeyMap.snapshot()` and `previous` / `pinned_key_map` parameters on `build_key_map()` and `shape_input()` so existing aliases (`k1..kN`) stay pinned at the front of `KEYMAP:` while retired alias numbers remain reserved and newly introduced keys (`AA_NewField`, `ZZ_Custom*`) append at the tail.
- **`P2-3` Cache-Break Linter Precision ([prefix.py](../src/wirepack/cache/prefix.py)):** Added `datetime.date`-validated bare `YYYY-MM-DD` detection (`STATIC_CURRENT_DATE` vs `STATIC_DATE`, skipping ISO timestamps), suppressed fenced/inline code-span UUIDs and canonical RFC placeholder UUIDs, and added `lint_ignore` and `allow_patterns` to `lint_static_blocks()`, `assemble_prompt()`, `PromptBuilder`, and `Run.build_prompt()`.
- **`P3-1` Sieve Dot-Paths & List Indices ([sieve.py](../src/wirepack/sieve.py)):** Added `_resolve_path()` with exact-literal-key priority (`"a.b"`, `"@odata.type"`), nested mapping traversal, ASCII list indices (`"Items.0.Qty"`), and `_MISSING` sentinel across `filter_where()`, `top_k()`, and `group_summary()`.
- **`P3-2` Honest Multi-List REST Pagination ([input.py](../src/wirepack/codec/input.py), [types.py](../src/wirepack/types.py)):** Added `items_key` to `strip_wire_clutter()` / `shape_input()`, added `PaginationInfo.source_key`, resolved convention keys only when unambiguous, and kept `truncated="unknown"` when `row_count > total` or multiple lists conflict.

### B. New `wirepack` Lens Modules (`v0.2.0`)
- **Smart Vault ([vault.py](../src/wirepack/vault.py)):**
  - `DisclosurePolicy` (`deny_paths`, `allow_paths`, `max_probe_fields`, `max_probe_bytes`) + `DisclosureDeniedError` + `scrub_payload()` + `is_path_denied()` enforced across inline payloads, derived facts, scouts, `@vault` manifests, and `@probe`.
  - `plan_exposure()` (`L0` Compact-Full, `L1` Smart Vault scalar-inline policy, `L2` Strict Focus, caller `must_see`, and zero-cost deterministic `gate`).
  - `build_derived_facts()` (exact `Decimal` `sum`/`min`/`max`, min/max date ranges + explicit caller `now` relative windows, low-cardinality counts, custom `derive`, and `[PARTIAL_PAGE]` completeness propagation).
  - Hierarchical `@vault` manifest (`<= 64` entries with subtree collapsing) + `EvidenceItem` (`E1..En`) + immutable `ExposureLedger`.
- **Deterministic Scouts & Affinity ([scouts.py](../src/wirepack/scouts.py)):**
  - `run_scouts()`: Error envelope scout, Minority flag scout (`<= 15%`), Median/MAD numeric outlier scout (`MAD == 0`-safe), Null-density / missing-key scout, zero-dependency BM25 lexical policy-link scout, and caller `reveal_when` rules.
  - Built-in custom scout helpers: `CrossFieldRatioScout`, `ThresholdScout`, and `SequenceScout`.
  - Explicit caller-owned `AffinityStore` (`load`, `save`, `record_outcome`, `get_promoted`) + `schema_fingerprint()`.
- **Decision Compiler & `@probe` Protocol ([decision.py](../src/wirepack/decision.py)):**
  - `DecisionSpec`, `NumRange`, `DecisionResult`, `ProbeResult`, `TemplateRenderError`.
  - Compact `@decision` & `@probe` (`p1=<path>`, `p2=<prefix>.*`, `p3=r:<external_path>`) + hardened JSON fallback, `build_decision_instruction()`, `build_decision_prompt()`, `build_explanation_prompt()` (lazy prose sharing identical static `prefix_hash`), `fulfill_probe()`, `parse_decision()`, `render_decision_text()`, `decide_loop()`, `decide_loop_async()`, and `ShadowAuditTracker` (95% Wilson CI).
- **Explicit Scope Integration & CLI ([run.py](../src/wirepack/run.py), [__init__.py](../src/wirepack/__init__.py), [bench.py](../src/wirepack/bench.py)):**
  - Added `expose`, `build_decision_prompt`, `build_explanation_prompt`, `fulfill_probe`, `parse_decision`, and sync/async `decide_loop` onto `Run` / `AsyncRun` (clearing parked view RAM deterministically in `close()`).
  - Added `wirepack bench --pivotal` counterfactual benchmark runner.

---

## 4. Test Coverage Summary (`tests/v020/`)
- [test_deferred_backlog.py](../tests/v020/test_deferred_backlog.py): Deferred `P2-1`, `P2-3`, `P3-1`, `P3-2` regressions.
- [test_possible_flows_and_apis.py](../tests/v020/test_possible_flows_and_apis.py): Topologies A–E across 6 industries, sync/async `decide_loop`, OData V2/V4, GraphQL, multi-list REST, HTML passthrough, all LLM provider usage formats, custom scouts, BM25, and `AffinityStore`.
- [test_impossible_hostile_chaos.py](../tests/v020/test_impossible_hostile_chaos.py): `DisclosurePolicy` PII blocking, prompt injection, `@probe` cap enforcement, malformed/hostile LLM outputs, partial-pagination abstention, math/circular/resolver/affinity/template failure modes, 500-col & 5,000-row scale, and 24-thread + 48-async-task isolation.
- [test_pivotal_proof_harness.py](../tests/v020/test_pivotal_proof_harness.py): 60-pair counterfactual proof (`A0..A5`), distractor injection (`+10/+30/+100`), and Wilson 95% CI verification.
