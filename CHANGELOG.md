# Changelog

All notable changes to `wirepack` are documented in this file.

## [0.2.1] - 2026-12-13

### Fixed (Break-Even Guards & Short-Sentence Read Optimization)
- **Whole-manifest & per-field break-even guard (`wirepack.vault`):** `plan_exposure()` keeps short non-denied scalar strings inline when parking would add net manifest overhead, and rolls back small non-denied `@vault` manifests (`total_parked_chars <= len(manifest_text) + 32`) back inline while keeping `DisclosurePolicy.deny_paths` / `allow_paths` strictly withheld.
- **Read-only output mode & tighter `KEYMAP:` floor (`wirepack.codec.output`, `wirepack.codec.input`, `wirepack.run`):** Added `output_mode="read"` on `build_key_map()`, `shape_input()`, and `Run.shape_input()` to disable key shortening (`skipped_by_breakeven=True`, empty `KEYMAP:`) for 1-sentence / prose-only read calls, and raised the default `min_net_savings_chars` floor from `1` to `4`.
- **Cache-safe conditional `@probe` hints (`wirepack.decision`, `wirepack.run`):** Added `include_probe_hint: bool | None = None` on `build_decision_instruction()`, `build_decision_prompt()`, `build_explanation_prompt()`, `decide_loop*()`, and `Run*`. Default `None` omits `@probe` instructions on `L0` and `max_probe_rounds == 0` while preserving identical `prefix_hash` across all-inline vs. parked `L1` calls.
- **Skip unique ID columns in categorical counts (`wirepack.vault`):** `_summarize_list_collection()` emits `counts={...}` only when `1 <= len(counts) <= 8` and `len(counts) < len(col_vals)`, avoiding wasted metadata on single-row lists and all-unique identifier columns.

## [0.2.0] - 2026-12-13

### Added (`wirepack` Lens: Smart Vault + `@probe` + Decision Compiler)
- **Smart Vault (`wirepack.vault`):**
  - Exposure tiers (`L0` Compact-Full with nested `@subtable` array compaction, `L1` Smart Vault scalar-inline policy, `L2` Strict Focus), `must_see` overrides, and zero-cost deterministic `gate` short-circuits.
  - Strict `DisclosurePolicy` (`deny_paths`, `allow_paths`, `max_probe_fields`, `max_probe_bytes`) and `DisclosureDeniedError` enforced across inline fields, derived facts, scouts, `@vault` manifests/previews, templates, and `@probe` calls.
  - Exact `Decimal` `build_derived_facts()` (sums, min/max, explicit `now` date windows, categorical counts, custom `derive`) with `[PARTIAL_PAGE]` pagination-completeness propagation.
  - Hierarchical `@vault` manifest (`<= 64` entries with subtree collapsing), request-scoped `EvidenceItem` IDs (`E1..En`), and immutable `ExposureLedger`.
- **Deterministic Scouts & Affinity (`wirepack.scouts`):**
  - Schema-agnostic `run_scouts()` (Error envelope, Minority flag `<= 15%`, Median/MAD outlier with `MAD == 0` guard, Null-density/missing-key, zero-dependency BM25 policy linker, and `reveal_when` rules) plus `CrossFieldRatioScout`, `ThresholdScout`, and `SequenceScout`.
  - Caller-owned `AffinityStore` (`load`, `save`, `record_outcome`, `get_promoted`) with `schema_fingerprint()`.
- **Decision Compiler & `@probe` (`wirepack.decision`):**
  - `DecisionSpec`, `NumRange`, `DecisionResult`, `ProbeResult`, `TemplateRenderError`, compact `@decision` / `@probe` (`p1=<path>`, `p2=<prefix>.*`, `p3=r:<external>`) protocol with hardened JSON fallback, `build_decision_prompt()`, `build_explanation_prompt()` (lazy prose sharing identical static `prefix_hash`), `fulfill_probe()`, `parse_decision()` (`READY` | `NEEDS_CONTEXT` | `ABSTAIN`), fail-closed `render_decision_text()`, `decide_loop()` / `decide_loop_async()`, and `ShadowAuditTracker` (95% Wilson score CI).
- **`Run` / `AsyncRun` & Benchmark CLI:** Added `expose`, `build_decision_prompt`, `build_explanation_prompt`, `fulfill_probe`, `parse_decision`, and sync/async `decide_loop` methods, plus `wirepack bench --pivotal` (60-pair offline counterfactual harness).

### Completed Deferred Backlog (`P2-1`, `P2-3`, `P3-1`, `P3-2`)
- **Append-only `pinned_key_map`:** Added `OutputKeyMap.snapshot()` and `previous` / `pinned_key_map` to `build_key_map()` and `shape_input()` to keep aliases and legend prefixes stable across schema drift.
- **Precision cache-break linter:** Added `datetime.date`-validated bare `YYYY-MM-DD` detection (`STATIC_CURRENT_DATE` / `STATIC_DATE`), code-span & placeholder UUID suppression, and `lint_ignore` / `allow_patterns`.
- **Sieve dot-paths & list indices:** Added literal-key-first `_resolve_path()` and `_MISSING` sentinel across `filter_where()`, `top_k()`, and `group_summary()`.
- **Honest REST multi-list pagination:** Added `items_key` and `PaginationInfo.source_key` with unambiguous convention matching and `row_count > total` -> `"unknown"` safety.

## [0.1.1] - 2026-12-12

### Fixed (P0 / P1 / P2 Core & Stress-Audit Hardening)
- **Root-type & wrong-ID array validation (`P0-NEW-1`):** `rehydrate_detailed()` now validates root container compatibility against the shaped base payload (`dict` vs `list`, and single-key `id_field` mapping rules in delta mode) and rejects bare JSON scalars (`int`, `bool`, `str`, `None`) with `root_type_mismatch`. `_maybe_unwrap_single_dict_delta()` rejects 1-element list deltas with mismatched IDs (`delta_id_mismatch`) instead of replacing the base dict.
- **Single-dict delta framing & collision guard (`P0-1`):** `build_output_instruction(..., target_shape="dict")` emits flat JSON object instructions rather than ID-wrapped instructions, while defensively unwrapping accidental ID wrappers only when keys do not collide with real schema fields.
- **Focus + Carry-Through identity merge (`P0-2`):** Auto-includes missing `id_field` columns when `focus_fields` is set (recording an `AUTO_INCLUDED_ID_FIELD` warning), merges parked fields by row identity in base order rather than position, keeps parked fields authoritative over LLM keys, and adds `missing_parked="reinsert" | "omit"`.
- **Composite keys & nested array deltas (`P0-3`, `P1-1`):** Added composite `IdField = str | Sequence[str]` identity indexing across `shape_input`, `build_output_instruction`, and `rehydrate*`, plus explicit `nested_id_fields` patching and a lossy-replace guard when `nested_id_fields` is omitted. Ambiguous duplicate base IDs fail cleanly without silent overwrites (`ID_FIELD_NOT_UNIQUE` / `ambiguous_delta_target`).
- **Cycle-safe input shaping (`P1-NEW-1`):** Added active-ancestor cycle detection in `_strip_node()` and `collect_field_contracts()` (preserving shared DAG references while failing on cycles) and wrapped stripping/contract collection inside `shape_input()`'s fail-open boundary.
- **Usage coercion & Gemini support (`P1-2`, `P2-NEW-3`):** Added `wirepack.adapters.gemini` (`extract_usage`, `extract_text`), unified `usageMetadata` / `prompt_tokens_details.cached_tokens` / `cache_read_input_tokens` coercion without double-counting reasoning tokens or `cache_creation_input_tokens`, rejected negative provider token counts, and enforced `BudgetExceededError` when usage is unrecognized under `max_tokens`.
- **Resilient JSON parsing & unknown-key handling (`P1-3`, `P2-NEW-1`, `P2-NEW-2`):** Rejected `NaN` / `Infinity` / `-Infinity` constants, added O(n) string-aware trailing-comma repair, stripped leading UTF-8 BOM (`\ufeff`) with `bom_stripped` repair notes, skipped trailing-comma scans on oversized leading prose with `str.find` balanced-span jumping (`< 1 ms` on 2.5 MB prose), and added `unknown_keys="aliases" | "drop" | "keep" | "raise"`.
- **Deterministic contract recovery (`P1-4`):** Added lossless `fixed_width` zero-padding and non-rounding `decimal_scale` restoration (opt-out via `recover_contracts=False`) with strict `bool` vs `int` separation.
- **Delta break-even, error envelopes & tabular hint stability (`P1-5`, `P2-2`, `P2-4`):** Updated `build_key_map()` amortization for single-call deltas, preserved non-empty error envelopes under `focus_fields` (`always_include_keys`), and added decoupled `ShapedPayload.format_hint` with `PromptBuilder(..., hint_placement="dynamic" | "static")`.

## [0.1.0] - 2026-12-12

### Added
- Initial release of zero-dependency `wirepack` core (`Run` / `AsyncRun`, `shape_input`, `PromptBuilder`, `build_key_map`, `rehydrate`, `sieve`, CLI, and optional OpenAI-compatible, SAP AI Core, and OData CAP CSN helpers).
