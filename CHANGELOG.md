# Changelog

All notable changes to `wirepack` are documented in this file.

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
