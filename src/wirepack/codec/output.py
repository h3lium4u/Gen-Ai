"""Bidirectional output shrinker (deterministic short-keys, delta) and auto re-hydrator."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal

from wirepack.codec._identity import (
    Key,
    _RehydrateCtx,
    identity_str,
    index_rows,
    norm_id_fields,
    row_key,
)
from wirepack.codec.schema import (
    extract_fields_from_csn,
    extract_fields_from_json_schema,
    extract_fields_from_sample,
)
from wirepack.types import FieldContract, IdField, OutputMode, RehydrationError, ShapedPayload

_FENCE_BLOCK_RE = re.compile(
    r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL | re.IGNORECASE
)
_ALIAS_KEY_RE = re.compile(r"^k\d+$")
_INT_STR_RE = re.compile(r"^[+-]?\d+$")
UnknownKeyPolicy = Literal["aliases", "drop", "keep", "raise"]
MissingParkedPolicy = Literal["reinsert", "omit"]
UnknownDeltaPolicy = Literal["drop", "insert"]


@dataclass(frozen=True)
class OutputKeyMap:
    """Deterministic short-key mapping and break-even metadata."""

    key_map: dict[str, str] = field(default_factory=dict)
    reverse_key_map: dict[str, str] = field(default_factory=dict)
    legend: str = ""
    skipped_by_breakeven: bool = False
    estimated_savings_chars: int = 0
    legend_chars: int = 0

    def snapshot(self) -> dict[str, str]:
        """Return a copy of the forward key map suitable for append-only pinning."""
        return dict(self.key_map)


@dataclass(frozen=True)
class RehydrateResult:
    """Detailed re-hydration output including fail-open fallback status."""

    value: Any
    fallback_used: bool = False
    fallback_reason: str | None = None
    notes: tuple[str, ...] = ()
    dropped_keys: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()


def _extract_keys_any(schema_or_sample: Any) -> list[str]:
    """Extract sorted unique field keys from ShapedPayload, CSN, JSON Schema, or sample."""
    if isinstance(schema_or_sample, ShapedPayload):
        if schema_or_sample.focus_fields is not None:
            # Extract leaf names from focus_fields (including dotted paths)
            keys: set[str] = set()
            for f in schema_or_sample.focus_fields:
                for part in f.split("."):
                    if part:
                        keys.add(part)
            return sorted(keys)
        return extract_fields_from_sample(schema_or_sample.cleaned_payload)

    if isinstance(schema_or_sample, dict):
        if "definitions" in schema_or_sample and isinstance(
            schema_or_sample["definitions"], dict
        ):
            csn_entities = extract_fields_from_csn(schema_or_sample)
            if csn_entities:
                all_keys: set[str] = set()
                for ent_fields in csn_entities.values():
                    all_keys.update(ent_fields.keys())
                return sorted(all_keys)
        if "properties" in schema_or_sample or "$schema" in schema_or_sample:
            return sorted(extract_fields_from_json_schema(schema_or_sample).keys())
        return extract_fields_from_sample(schema_or_sample)

    if isinstance(schema_or_sample, (list, tuple, set)):
        if all(isinstance(x, str) for x in schema_or_sample):
            return sorted(set(schema_or_sample))
        return extract_fields_from_sample(list(schema_or_sample))

    return []


def build_key_map(
    schema_or_sample: Any,
    *,
    expected_rows: int = 1,
    output_weight: float = 3.0,
    min_net_savings_chars: int | None = None,
    force: bool = False,
    mode: OutputMode = "full",
    editable_fields: Sequence[str] | None = None,
    expected_changed_fields: int | None = None,
    expected_calls: int = 1,
    cached_read_factor: float = 1.0,
    previous: Mapping[str, str] | None = None,
    pinned_key_map: Mapping[str, str] | None = None,
) -> OutputKeyMap:
    """Build deterministic alphabetically sorted short keys with a break-even guard."""
    if mode == "read":
        return OutputKeyMap(skipped_by_breakeven=True)

    keys = _extract_keys_any(schema_or_sample)
    if not keys:
        return OutputKeyMap()

    existing_keys = set(keys)
    pinned = previous if previous is not None else pinned_key_map
    candidate_map: dict[str, str] = {}

    if pinned:
        reserved_nums: set[int] = set()
        used_aliases: set[str] = set()
        pinned_kept: list[tuple[int, str, str]] = []
        for orig, alias in pinned.items():
            if not _ALIAS_KEY_RE.fullmatch(alias):
                continue
            num = int(alias[1:])
            reserved_nums.add(num)
            used_aliases.add(alias)
            if orig in existing_keys and alias not in existing_keys and len(orig) > len(alias):
                pinned_kept.append((num, orig, alias))
        pinned_kept.sort(key=lambda item: item[0])
        for _, orig, alias in pinned_kept:
            candidate_map[orig] = alias

        alias_idx = (max(reserved_nums) + 1) if reserved_nums else 1
        for orig in keys:
            if orig in pinned:
                continue
            while True:
                alias = f"k{alias_idx}"
                alias_idx += 1
                if alias not in existing_keys and alias not in used_aliases:
                    break
            used_aliases.add(alias)
            if len(orig) > len(alias):
                candidate_map[orig] = alias
    else:
        alias_idx = 1
        for orig in keys:
            while True:
                alias = f"k{alias_idx}"
                alias_idx += 1
                if alias not in existing_keys:
                    break
            # Only shorten keys that are actually longer than their alias
            if len(orig) > len(alias):
                candidate_map[orig] = alias

    if not candidate_map:
        return OutputKeyMap(skipped_by_breakeven=True)

    reverse_map = {alias: orig for orig, alias in candidate_map.items()}
    # Sort legend by alias index deterministically
    legend_pairs = sorted(
        reverse_map.items(),
        key=lambda kv: int(kv[0][1:]) if kv[0][1:].isdigit() else 0,
    )
    legend = "KEYMAP: " + ",".join(f"{alias}={orig}" for alias, orig in legend_pairs)

    rows = max(1, expected_rows)
    editable_set = set(editable_fields) if editable_fields is not None else None
    pool = [
        orig for orig in candidate_map if editable_set is None or orig in editable_set
    ]
    if not pool:
        pool = list(candidate_map.keys())

    if mode == "delta":
        changed = min(
            len(pool),
            max(1, expected_changed_fields if expected_changed_fields is not None else 2),
        )
        mean_saved = sum(len(orig) - len(candidate_map[orig]) for orig in pool) / len(pool)
        occ = rows * changed
        est_savings = int(round(mean_saved * occ))
    else:
        est_savings = sum(len(orig) - len(alias) for orig, alias in candidate_map.items()) * rows

    legend_chars = len(legend)
    n_calls = max(1, expected_calls)
    amortized_legend = legend_chars * (1.0 + (n_calls - 1) * cached_read_factor) / n_calls
    net_savings = output_weight * est_savings - amortized_legend

    eff_min_savings = (
        min_net_savings_chars
        if min_net_savings_chars is not None
        else 4
    )
    if not force and net_savings < eff_min_savings:
        return OutputKeyMap(
            key_map={},
            reverse_key_map={},
            legend="",
            skipped_by_breakeven=True,
            estimated_savings_chars=est_savings,
            legend_chars=legend_chars,
        )

    return OutputKeyMap(
        key_map=candidate_map,
        reverse_key_map=reverse_map,
        legend=legend,
        skipped_by_breakeven=False,
        estimated_savings_chars=est_savings,
        legend_chars=legend_chars,
    )


def compact_keys(data: Any, key_map: dict[str, str]) -> Any:
    """Recursively replace dict keys with short aliases from ``key_map``."""
    if not key_map:
        return data
    if isinstance(data, list):
        return [compact_keys(item, key_map) for item in data]
    if isinstance(data, dict):
        return {key_map.get(k, k): compact_keys(v, key_map) for k, v in data.items()}
    return data


def expand_keys(data: Any, reverse_key_map: dict[str, str]) -> Any:
    """Recursively restore original keys from ``reverse_key_map``."""
    if not reverse_key_map:
        return data
    if isinstance(data, list):
        return [expand_keys(item, reverse_key_map) for item in data]
    if isinstance(data, dict):
        return {reverse_key_map.get(k, k): expand_keys(v, reverse_key_map) for k, v in data.items()}
    return data


def build_output_instruction(
    key_map_obj: OutputKeyMap,
    *,
    mode: OutputMode = "full",
    id_field: IdField | None = None,
    target_shape: Literal["dict", "list", "other"] = "other",
) -> str:
    """Build deterministic static prompt instructions for compact / delta LLM output."""
    parts: list[str] = []
    if key_map_obj.legend:
        parts.append(f"Use these exact short JSON keys in your response: {key_map_obj.legend}")
    id_cols = norm_id_fields(id_field)
    if mode == "delta":
        if target_shape == "dict":
            parts.append(
                "Return ONLY modified fields as a flat JSON object "
                "(omit unchanged fields; use null only to explicitly clear a value)."
            )
        elif id_cols and len(id_cols) == 1:
            parts.append(
                f"Return ONLY modified fields as a JSON delta keyed by {id_cols[0]} "
                "(omit unchanged fields; use null only to explicitly clear a value)."
            )
        elif id_cols and len(id_cols) > 1:
            cols_desc = ", ".join(id_cols)
            parts.append(
                "Return ONLY modified fields as a JSON array of partial objects, each including "
                f"all key fields ({cols_desc}) plus modified fields "
                "(omit unchanged fields; use null only to explicitly clear a value)."
            )
        else:
            parts.append(
                "Return ONLY modified fields as a JSON delta "
                "(omit unchanged fields; use null only to explicitly clear a value)."
            )
    elif mode == "read":
        parts.append("Respond concisely based on the provided data.")
    else:
        parts.append("Return valid JSON only.")
    return "\n".join(parts)


def _reject_constant(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {val!r} rejected")


def _strip_trailing_commas(text: str) -> str:
    """Remove trailing commas before '}' or ']' outside JSON strings in O(n)."""
    out: list[str] = []
    in_str = False
    escape = False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and text[j] in (" ", "\t", "\n", "\r"):
                j += 1
            if j < n and text[j] in ("}", "]"):
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _loads_strict(text: str) -> Any:
    return json.loads(text, parse_float=Decimal, parse_constant=_reject_constant)


def _strip_code_fence(text: str) -> str:
    """Backward-compatible helper returning stripped text or first fenced body."""
    match = _FENCE_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _extract_balanced_spans(
    text: str,
    *,
    max_starts: int = 32,
    max_len: int = 2_000_000,
) -> list[str]:
    n = len(text)
    if n > max_len:
        return []
    spans: list[str] = []
    starts_checked = 0
    i = 0
    while i < n and starts_checked < max_starts:
        next_brace = text.find("{", i)
        next_bracket = text.find("[", i)
        if next_brace == -1 and next_bracket == -1:
            break
        if next_brace == -1:
            i = next_bracket
        elif next_bracket == -1:
            i = next_brace
        else:
            i = min(next_brace, next_bracket)
        ch = text[i]
        starts_checked += 1
        stack: list[str] = ["}" if ch == "{" else "]"]
        in_str = False
        escape = False
        limit = min(n, i + max_len)
        j = i + 1
        while j < limit and stack:
            c = text[j]
            if in_str:
                if escape:
                    escape = False
                elif c == "\\":
                    escape = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "{":
                    stack.append("}")
                elif c == "[":
                    stack.append("]")
                elif c in ("}", "]"):
                    if stack[-1] == c:
                        stack.pop()
                    else:
                        break
            j += 1
        if not stack:
            spans.append(text[i:j])
            i = j
        else:
            i += 1
    return spans


def _parse_llm_json(text: str, ctx: _RehydrateCtx) -> Any:
    max_scan_len = 2_000_000
    no_bom = text.lstrip("\ufeff")
    stripped = no_bom.strip()
    if stripped.startswith("\ufeff"):
        no_bom = stripped.lstrip("\ufeff")
        stripped = no_bom.strip()
        ctx.repair("bom_stripped", "Removed leading UTF-8 BOM")
    elif len(no_bom) != len(text):
        ctx.repair("bom_stripped", "Removed leading UTF-8 BOM")
    if not stripped:
        raise ValueError("Empty LLM output")

    # 1. Fast path: exact JSON
    try:
        return _loads_strict(stripped)
    except Exception:
        pass

    # 2. Trailing comma repair on full text (only when JSON container-shaped and bounded)
    if len(stripped) <= max_scan_len and stripped[0] in ("{", "["):
        no_commas = _strip_trailing_commas(stripped)
        if no_commas != stripped:
            try:
                parsed = _loads_strict(no_commas)
                ctx.repair("stripped_trailing_commas", "Removed trailing comma(s)")
                return parsed
            except Exception:
                pass

    # 3. Fenced blocks + balanced container spans (pick largest valid container)
    candidates: list[tuple[str, str]] = []
    for m in _FENCE_BLOCK_RE.finditer(no_bom):
        inner = m.group(1).lstrip("\ufeff").strip()
        if inner:
            candidates.append((inner, "extracted_fenced_json"))
    for span in _extract_balanced_spans(no_bom, max_len=max_scan_len):
        candidates.append((span, "extracted_embedded_json"))

    best_obj: Any = None
    best_len = -1
    best_note = ""
    found = False
    for raw_cand, reason in candidates:
        attempts: list[tuple[str, bool]] = [(raw_cand, False)]
        if len(raw_cand) <= max_scan_len and raw_cand[0] in ("{", "["):
            attempts.append((_strip_trailing_commas(raw_cand), True))
        for cand, repaired_comma in attempts:
            try:
                obj = _loads_strict(cand)
                if isinstance(obj, (dict, list)) and len(cand) > best_len:
                    best_obj = obj
                    best_len = len(cand)
                    best_note = reason + ("+trailing_comma" if repaired_comma else "")
                    found = True
                break
            except Exception:
                continue

    if found:
        ctx.repair(best_note, f"Extracted JSON container ({best_len} chars)")
        return best_obj

    raise ValueError("No valid JSON payload found in LLM output")


def _filter_unknown_keys(
    node: Any,
    known_keys: set[str] | None,
    policy: UnknownKeyPolicy,
    ctx: _RehydrateCtx,
    *,
    top_is_id_map: bool = False,
) -> Any:
    if isinstance(node, list):
        return [
            _filter_unknown_keys(item, known_keys, policy, ctx, top_is_id_map=False)
            for item in node
        ]
    if not isinstance(node, dict):
        return node
    if top_is_id_map:
        return {
            k: _filter_unknown_keys(v, known_keys, policy, ctx, top_is_id_map=False)
            for k, v in node.items()
        }

    out: dict[str, Any] = {}
    for k, v in node.items():
        is_unknown = known_keys is not None and k not in known_keys
        is_alias = bool(_ALIAS_KEY_RE.fullmatch(k)) and (
            known_keys is None or k not in known_keys
        )
        if policy == "raise" and (is_unknown or (known_keys is None and is_alias)):
            raise RehydrationError(f"Unknown key in LLM output: {k!r}")
        if policy == "aliases":
            if is_alias:
                if ctx.strict:
                    ctx.problem("unknown_alias_key", f"Hallucinated alias key {k!r}")
                else:
                    ctx.drop_key(k)
                    ctx.repair("dropped_unknown_alias", k)
                continue
        elif policy == "drop" and is_unknown:
            ctx.drop_key(k)
            ctx.repair("dropped_unknown_key", k)
            continue

        out[k] = _filter_unknown_keys(v, known_keys, policy, ctx, top_is_id_map=False)
    return out


def _reverse_dates_tree(node: Any, date_reverse_map: dict[str, str]) -> Any:
    if not date_reverse_map:
        return node
    if isinstance(node, str):
        return date_reverse_map.get(node, node)
    if isinstance(node, list):
        return [_reverse_dates_tree(item, date_reverse_map) for item in node]
    if isinstance(node, dict):
        return {k: _reverse_dates_tree(v, date_reverse_map) for k, v in node.items()}
    return node


def _apply_field_contracts(
    node: Any,
    contracts: dict[str, FieldContract],
    ctx: _RehydrateCtx | None = None,
) -> Any:
    if not contracts:
        return node
    if isinstance(node, list):
        return [_apply_field_contracts(item, contracts, ctx) for item in node]
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if isinstance(v, (dict, list)):
                out[k] = _apply_field_contracts(v, contracts, ctx)
                continue
            contract = contracts.get(k)
            if contract is None or v is None:
                out[k] = v
                continue
            if contract.kind == "bool":
                if isinstance(v, bool):
                    out[k] = v
                elif isinstance(v, str):
                    lowered = v.strip().lower()
                    if lowered == "true":
                        out[k] = True
                        if ctx is not None:
                            ctx.repair("coerced_bool", k)
                    elif lowered == "false":
                        out[k] = False
                        if ctx is not None:
                            ctx.repair("coerced_bool", k)
                    else:
                        out[k] = v
                else:
                    out[k] = v
            elif contract.kind == "int":
                if isinstance(v, bool):
                    if ctx is not None:
                        ctx.repair("skipped_bool_to_int", k)
                    out[k] = v
                elif isinstance(v, int):
                    out[k] = v
                elif isinstance(v, Decimal) and v.is_finite() and v == v.to_integral_value():
                    out[k] = int(v)
                    if ctx is not None:
                        ctx.repair("coerced_decimal_to_int", k)
                elif isinstance(v, str):
                    stripped = v.strip()
                    if _INT_STR_RE.fullmatch(stripped):
                        out[k] = int(stripped)
                        if ctx is not None and not contract.int64_protected:
                            ctx.repair("coerced_str_to_int", k)
                    else:
                        out[k] = v
                else:
                    out[k] = v
            elif contract.kind == "dec_str":
                if isinstance(v, bool):
                    out[k] = v
                else:
                    raw_s = v if isinstance(v, str) else str(v)
                    if contract.decimal_scale is not None:
                        try:
                            dec_val = (
                                v if isinstance(v, Decimal) else Decimal(raw_s.strip())
                            )
                            if dec_val.is_finite():
                                exp = dec_val.as_tuple().exponent
                                frac_digits = -exp if isinstance(exp, int) and exp < 0 else 0
                                if frac_digits < contract.decimal_scale:
                                    q = Decimal(10) ** -contract.decimal_scale
                                    out[k] = format(dec_val.quantize(q), "f")
                                    if ctx is not None:
                                        ctx.repair("restored_decimal_scale", k)
                                else:
                                    out[k] = format(dec_val, "f")
                            else:
                                out[k] = raw_s
                        except Exception:
                            out[k] = raw_s
                    else:
                        out[k] = raw_s
            elif contract.kind == "str":
                if isinstance(v, bool):
                    out[k] = v
                else:
                    if isinstance(v, str):
                        s_val = v
                    elif isinstance(v, Decimal) and v.is_finite() and v == v.to_integral_value():
                        s_val = str(int(v))
                    else:
                        s_val = str(v)
                    if (
                        contract.leading_zeros
                        and contract.fixed_width is not None
                        and s_val.isascii()
                        and s_val.isdigit()
                        and len(s_val) < contract.fixed_width
                    ):
                        s_val = s_val.zfill(contract.fixed_width)
                        if ctx is not None:
                            ctx.repair("restored_leading_zeros", k)
                    out[k] = s_val
            else:
                out[k] = v
        return out
    return node


def _merge_parked_dict(base_parked: dict[str, Any], llm_dict: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base_parked)
    for k, v in llm_dict.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _merge_parked_dict(merged[k], v)
        elif k in merged and isinstance(merged[k], list) and isinstance(v, list):
            merged[k] = _merge_parked_list(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def _overlay_parked_row(merged_row: dict[str, Any], parked_row: Any) -> dict[str, Any]:
    """Ensure parked fields remain authoritative over LLM-supplied keys."""
    if not isinstance(parked_row, dict):
        return merged_row
    out = copy.deepcopy(merged_row)
    for k, pv in parked_row.items():
        if k in out and isinstance(out[k], dict) and isinstance(pv, dict):
            out[k] = _overlay_parked_row(out[k], pv)
        elif k in out and isinstance(out[k], list) and isinstance(pv, list):
            new_list: list[Any] = []
            for idx, item in enumerate(out[k]):
                p_item = pv[idx] if idx < len(pv) else None
                if isinstance(item, dict) and isinstance(p_item, dict):
                    new_list.append(_overlay_parked_row(item, p_item))
                else:
                    new_list.append(copy.deepcopy(p_item) if idx < len(pv) else copy.deepcopy(item))
            out[k] = new_list
        else:
            out[k] = copy.deepcopy(pv)
    return out


def _merge_parked_list(
    base_parked: list[Any],
    llm_list: list[Any],
    *,
    base_rows: list[Any] | None = None,
    id_field: IdField | None = None,
    missing_parked: MissingParkedPolicy = "reinsert",
    ctx: _RehydrateCtx | None = None,
) -> list[Any]:
    id_cols = norm_id_fields(id_field)
    ref_base = base_rows if base_rows is not None else base_parked

    if id_cols is not None:
        result = copy.deepcopy(ref_base)
        unique_idx, dup_keys = index_rows(result, id_cols)
        if dup_keys and ctx is not None:
            ctx.problem(
                "duplicate_base_id",
                f"Base rows have duplicate keys for id_field={id_cols}",
            )

        matched_indices: set[int] = set()
        seen_llm_keys: set[Key] = set()
        for llm_item in llm_list:
            if not isinstance(llm_item, dict):
                if ctx is not None:
                    ctx.problem("non_dict_llm_row", "Expected dict row in Focus+Carry-Through list")
                continue
            k = row_key(llm_item, id_cols)
            if k is None:
                if ctx is not None:
                    ctx.problem("missing_llm_id", f"LLM row missing id_field={id_cols}")
                continue
            if k in seen_llm_keys:
                if ctx is not None:
                    ctx.problem("duplicate_llm_row", f"Duplicate LLM row for key {k!r}")
                continue
            if k in dup_keys:
                if ctx is not None:
                    ctx.problem("ambiguous_base_id", f"Ambiguous base rows for key {k!r}")
                continue
            target_idx = unique_idx.get(k)
            if target_idx is None:
                if ctx is not None:
                    ctx.problem("unknown_llm_row", f"Unknown LLM row key {k!r}")
                continue

            seen_llm_keys.add(k)
            matched_indices.add(target_idx)
            base_row = result[target_idx]
            parked_item = base_parked[target_idx] if target_idx < len(base_parked) else None
            if isinstance(base_row, dict):
                merged = copy.deepcopy(base_row)
                for lk, lv in llm_item.items():
                    merged[lk] = copy.deepcopy(lv)
                result[target_idx] = _overlay_parked_row(merged, parked_item)

        if missing_parked == "omit":
            return [row for idx, row in enumerate(result) if idx in matched_indices]
        return result

    # Positional merge ONLY when lengths match
    if len(llm_list) != len(base_parked):
        if ctx is not None:
            ctx.problem(
                "positional_row_count_mismatch",
                f"Expected {len(base_parked)} rows, got {len(llm_list)}",
            )
        return copy.deepcopy(ref_base)

    out: list[Any] = []
    for idx, llm_item in enumerate(llm_list):
        base_item = ref_base[idx] if idx < len(ref_base) else None
        parked_item = base_parked[idx]
        if isinstance(llm_item, dict):
            base_dict = copy.deepcopy(base_item) if isinstance(base_item, dict) else {}
            for lk, lv in llm_item.items():
                base_dict[lk] = copy.deepcopy(lv)
            out.append(_overlay_parked_row(base_dict, parked_item))
        else:
            out.append(copy.deepcopy(llm_item))
    return out


def _apply_delta_dict(
    base: dict[str, Any],
    delta: dict[str, Any],
    *,
    nested_id_fields: Mapping[str, IdField] | None = None,
    unknown_delta: UnknownDeltaPolicy = "drop",
    ctx: _RehydrateCtx | None = None,
) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for k, v in delta.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _apply_delta_dict(
                result[k],
                v,
                nested_id_fields=nested_id_fields,
                unknown_delta=unknown_delta,
                ctx=ctx,
            )
        elif k in result and isinstance(result[k], list) and isinstance(v, list):
            if nested_id_fields and k in nested_id_fields:
                result[k] = _apply_delta_list(
                    result[k],
                    v,
                    id_field=nested_id_fields[k],
                    unknown_delta=unknown_delta,
                    nested_id_fields=nested_id_fields,
                    ctx=ctx,
                )
            else:
                old_list = result[k]
                old_has_dicts = any(isinstance(x, dict) for x in old_list)
                new_has_dicts = any(isinstance(x, dict) for x in v)
                if old_has_dicts and (not v or new_has_dicts):
                    old_keys = {
                        dk for item in old_list if isinstance(item, dict) for dk in item
                    }
                    new_keys = {dk for item in v if isinstance(item, dict) for dk in item}
                    if len(v) < len(old_list) or new_keys < old_keys:
                        if ctx is not None:
                            ctx.problem(
                                "nested_array_lossy_replace",
                                f"Blocked lossy replacement of list field {k!r} "
                                "without nested_id_fields",
                            )
                        continue
                result[k] = copy.deepcopy(v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def _apply_delta_list(
    base_list: list[Any],
    delta: Any,
    *,
    id_field: IdField | None = None,
    unknown_delta: UnknownDeltaPolicy = "drop",
    nested_id_fields: Mapping[str, IdField] | None = None,
    ctx: _RehydrateCtx | None = None,
) -> list[Any]:
    result = copy.deepcopy(base_list)
    id_cols = norm_id_fields(id_field)

    if id_cols is not None:
        unique_idx, dup_keys = index_rows(result, id_cols)
        if dup_keys and ctx is not None:
            ctx.problem(
                "duplicate_base_id",
                f"Base rows have duplicate keys for id_field={id_cols}",
            )

        if isinstance(delta, dict):
            if len(id_cols) > 1:
                if ctx is not None:
                    ctx.problem(
                        "dict_delta_with_composite_id",
                        f"Composite id_field={id_cols} requires list-of-dicts delta",
                    )
                return result
            for rec_id, patch in delta.items():
                if not isinstance(patch, dict):
                    continue
                k_id: Key = (identity_str(rec_id),)
                if k_id in dup_keys:
                    if ctx is not None:
                        ctx.problem("ambiguous_delta_target", f"Key {k_id!r} matches multiple rows")
                    continue
                target_idx = unique_idx.get(k_id)
                if target_idx is not None and isinstance(result[target_idx], dict):
                    result[target_idx] = _apply_delta_dict(
                        result[target_idx],
                        patch,
                        nested_id_fields=nested_id_fields,
                        unknown_delta=unknown_delta,
                        ctx=ctx,
                    )
                elif unknown_delta == "insert":
                    new_row = {id_cols[0]: rec_id, **copy.deepcopy(patch)}
                    result.append(new_row)
                    if ctx is not None:
                        ctx.repair("inserted_delta_row", str(rec_id))
                elif ctx is not None:
                    ctx.problem("unknown_delta_id", f"Unknown delta key {k_id!r}")
            return result

        if isinstance(delta, list):
            for patch in delta:
                if not isinstance(patch, dict):
                    continue
                k = row_key(patch, id_cols)
                if k is not None:
                    if k in dup_keys:
                        if ctx is not None:
                            ctx.problem(
                                "ambiguous_delta_target",
                                f"Key {k!r} matches multiple rows",
                            )
                        continue
                    target_idx = unique_idx.get(k)
                    if target_idx is not None and isinstance(result[target_idx], dict):
                        result[target_idx] = _apply_delta_dict(
                            result[target_idx],
                            patch,
                            nested_id_fields=nested_id_fields,
                            unknown_delta=unknown_delta,
                            ctx=ctx,
                        )
                    elif unknown_delta == "insert":
                        result.append(copy.deepcopy(patch))
                        if ctx is not None:
                            ctx.repair("inserted_delta_row", repr(k))
                    elif ctx is not None:
                        ctx.problem("unknown_delta_id", f"Unknown delta row key {k!r}")
                    continue

                if (
                    "_index" in patch
                    and isinstance(patch["_index"], int)
                    and not isinstance(patch["_index"], bool)
                ):
                    idx = patch["_index"]
                    if 0 <= idx < len(result) and isinstance(result[idx], dict):
                        cleaned_patch = {pk: pv for pk, pv in patch.items() if pk != "_index"}
                        result[idx] = _apply_delta_dict(
                            result[idx],
                            cleaned_patch,
                            nested_id_fields=nested_id_fields,
                            unknown_delta=unknown_delta,
                            ctx=ctx,
                        )
                    elif ctx is not None:
                        ctx.problem("out_of_range_index", f"Delta _index={idx} out of range")
                elif ctx is not None:
                    ctx.problem("missing_delta_key", f"Delta item missing id_field={id_cols}")
            return result

        return result

    # No id_field configured: index-based dict or positional list patching
    if isinstance(delta, dict):
        for key, patch in delta.items():
            if isinstance(patch, dict) and str(key).isdigit():
                idx = int(key)
                if 0 <= idx < len(result) and isinstance(result[idx], dict):
                    result[idx] = _apply_delta_dict(
                        result[idx],
                        patch,
                        nested_id_fields=nested_id_fields,
                        unknown_delta=unknown_delta,
                        ctx=ctx,
                    )
                elif ctx is not None:
                    ctx.problem("out_of_range_index", f"Delta index {idx} out of range")
            elif ctx is not None:
                ctx.problem("invalid_delta_key", f"Non-index delta key {key!r} without id_field")
        return result

    if isinstance(delta, list):
        for pos, patch in enumerate(delta):
            if not isinstance(patch, dict):
                continue
            if (
                "_index" in patch
                and isinstance(patch["_index"], int)
                and not isinstance(patch["_index"], bool)
            ):
                idx = patch["_index"]
                if 0 <= idx < len(result) and isinstance(result[idx], dict):
                    cleaned_patch = {pk: pv for pk, pv in patch.items() if pk != "_index"}
                    result[idx] = _apply_delta_dict(
                        result[idx],
                        cleaned_patch,
                        nested_id_fields=nested_id_fields,
                        unknown_delta=unknown_delta,
                        ctx=ctx,
                    )
                elif ctx is not None:
                    ctx.problem("out_of_range_index", f"Delta _index={idx} out of range")
                continue
            if pos < len(result) and isinstance(result[pos], dict):
                result[pos] = _apply_delta_dict(
                    result[pos],
                    patch,
                    nested_id_fields=nested_id_fields,
                    unknown_delta=unknown_delta,
                    ctx=ctx,
                )
            elif ctx is not None:
                ctx.problem("out_of_range_index", f"Positional delta {pos} out of range")
        return result

    return result


def _maybe_unwrap_single_dict_delta(
    expanded: Any,
    base: dict[str, Any],
    id_field: IdField | None,
    known_keys: set[str] | None,
    ctx: _RehydrateCtx,
) -> Any:
    id_cols = norm_id_fields(id_field)
    if id_cols is None:
        return expanded
    if (
        isinstance(expanded, dict)
        and len(expanded) == 1
        and len(id_cols) == 1
        and id_cols[0] in base
    ):
        only_k, only_v = next(iter(expanded.items()))
        if (
            isinstance(only_v, dict)
            and only_k not in base
            and (known_keys is None or only_k not in known_keys)
            and identity_str(only_k) == identity_str(base[id_cols[0]])
        ):
            ctx.repair("unwrapped_single_dict_id_delta", only_k)
            return only_v
    if (
        isinstance(expanded, list)
        and len(expanded) == 1
        and isinstance(expanded[0], dict)
    ):
        item = expanded[0]
        base_key = row_key(base, id_cols)
        item_key = row_key(item, id_cols)
        if base_key is not None and item_key is not None:
            if item_key == base_key:
                ctx.repair("unwrapped_single_dict_list_delta", repr(base_key))
                return {k: v for k, v in item.items() if k not in id_cols}
            ctx.problem(
                "delta_id_mismatch",
                f"Single-dict delta item key {item_key!r} does not match base key {base_key!r}",
            )
    return expanded


def rehydrate_detailed(
    llm_output: Any,
    shaped: ShapedPayload | None = None,
    *,
    reverse_key_map: dict[str, str] | None = None,
    mode: OutputMode = "full",
    id_field: IdField | None = None,
    strict: bool = False,
    unknown_keys: UnknownKeyPolicy = "aliases",
    recover_contracts: bool = True,
    missing_parked: MissingParkedPolicy = "reinsert",
    unknown_delta: UnknownDeltaPolicy = "drop",
    nested_id_fields: Mapping[str, IdField] | None = None,
) -> RehydrateResult:
    """Re-hydrate compact/delta LLM output back to the exact backend structure."""
    rev_map = (
        reverse_key_map
        if reverse_key_map is not None
        else (shaped.reverse_key_map if shaped is not None else {})
    )
    eff_id_field = id_field if id_field is not None else (shaped.id_field if shaped else None)
    ctx = _RehydrateCtx(strict=strict)

    parsed: Any
    if isinstance(llm_output, (str, bytes, bytearray)):
        raw_text = (
            llm_output.decode("utf-8")
            if isinstance(llm_output, (bytes, bytearray))
            else llm_output
        )
        try:
            parsed = _parse_llm_json(raw_text, ctx)
        except Exception as exc:
            if strict:
                raise RehydrationError(f"Failed to parse LLM JSON output: {exc}") from exc
            return RehydrateResult(
                value=llm_output,
                fallback_used=True,
                fallback_reason=f"json_parse_error: {exc}",
                notes=tuple(ctx.repairs),
                dropped_keys=tuple(ctx.dropped_keys),
                problems=tuple(ctx.problems),
            )
    else:
        parsed = copy.deepcopy(llm_output)

    try:
        expanded = expand_keys(parsed, rev_map)
        known_keys: set[str] | None = None
        if shaped is not None:
            known_keys = set(shaped.field_contracts.keys()) | set(shaped.reverse_key_map.values())
            if isinstance(shaped.cleaned_payload, (dict, list)):
                known_keys |= set(extract_fields_from_sample(shaped.cleaned_payload))
        elif rev_map:
            known_keys = set(rev_map.values())

        if (
            mode == "delta"
            and shaped is not None
            and isinstance(shaped.cleaned_payload, dict)
        ):
            expanded = _maybe_unwrap_single_dict_delta(
                expanded, shaped.cleaned_payload, eff_id_field, known_keys, ctx
            )

        is_id_map = (
            mode == "delta"
            and shaped is not None
            and isinstance(shaped.cleaned_payload, list)
            and isinstance(expanded, dict)
        )
        expanded = _filter_unknown_keys(
            expanded,
            known_keys,
            unknown_keys,
            ctx,
            top_is_id_map=is_id_map,
        )

        restored: Any
        if shaped is not None:
            if shaped.date_reverse_map:
                expanded = _reverse_dates_tree(expanded, shaped.date_reverse_map)
            if recover_contracts and shaped.field_contracts:
                expanded = _apply_field_contracts(expanded, shaped.field_contracts, ctx)

            base = shaped.cleaned_payload
            id_cols = norm_id_fields(eff_id_field)

            if isinstance(base, dict) and not isinstance(expanded, dict):
                ctx.problem(
                    "root_type_mismatch",
                    f"Expected dict root, got {type(expanded).__name__}",
                )
                restored = copy.deepcopy(base)
            elif isinstance(base, list):
                valid_list_root = isinstance(expanded, list) or (
                    mode == "delta"
                    and isinstance(expanded, dict)
                    and id_cols is not None
                    and len(id_cols) == 1
                    and all(isinstance(v, dict) for v in expanded.values())
                )
                if not valid_list_root:
                    ctx.problem(
                        "root_type_mismatch",
                        f"Expected compatible root for list payload in mode={mode!r}, "
                        f"got {type(expanded).__name__}",
                    )
                    restored = copy.deepcopy(base)
                elif mode == "delta":
                    restored = _apply_delta_list(
                        base,
                        expanded,
                        id_field=eff_id_field,
                        unknown_delta=unknown_delta,
                        nested_id_fields=nested_id_fields,
                        ctx=ctx,
                    )
                elif shaped.parked_fields is not None and isinstance(shaped.parked_fields, list):
                    restored = _merge_parked_list(
                        shaped.parked_fields,
                        expanded,
                        base_rows=base,
                        id_field=eff_id_field,
                        missing_parked=missing_parked,
                        ctx=ctx,
                    )
                else:
                    restored = expanded
            elif mode == "delta" and isinstance(base, dict):
                restored = _apply_delta_dict(
                    base,
                    expanded,
                    nested_id_fields=nested_id_fields,
                    unknown_delta=unknown_delta,
                    ctx=ctx,
                )
            elif (
                isinstance(base, dict)
                and shaped.parked_fields is not None
                and isinstance(shaped.parked_fields, dict)
            ):
                restored = _merge_parked_dict(shaped.parked_fields, expanded)
            else:
                restored = expanded

            # Re-apply contracts after merge to ensure parked + updated fields obey contracts
            if recover_contracts and shaped.field_contracts:
                restored = _apply_field_contracts(restored, shaped.field_contracts, ctx)
        else:
            restored = expanded
    except RehydrationError:
        raise
    except Exception as exc:
        if strict:
            raise RehydrationError(f"Failed to rehydrate LLM output: {exc}") from exc
        return RehydrateResult(
            value=llm_output,
            fallback_used=True,
            fallback_reason=f"rehydrate_error: {exc}",
            notes=tuple(ctx.repairs),
            dropped_keys=tuple(ctx.dropped_keys),
            problems=tuple(ctx.problems),
        )

    return RehydrateResult(
        value=restored,
        fallback_used=bool(ctx.problems),
        fallback_reason="; ".join(ctx.problems) if ctx.problems else None,
        notes=tuple(ctx.repairs),
        dropped_keys=tuple(ctx.dropped_keys),
        problems=tuple(ctx.problems),
    )


def rehydrate(
    llm_output: Any,
    shaped: ShapedPayload | None = None,
    *,
    reverse_key_map: dict[str, str] | None = None,
    mode: OutputMode = "full",
    id_field: IdField | None = None,
    strict: bool = False,
    unknown_keys: UnknownKeyPolicy = "aliases",
    recover_contracts: bool = True,
    missing_parked: MissingParkedPolicy = "reinsert",
    unknown_delta: UnknownDeltaPolicy = "drop",
    nested_id_fields: Mapping[str, IdField] | None = None,
) -> Any:
    """Ergonomic wrapper returning the re-hydrated object directly."""
    return rehydrate_detailed(
        llm_output,
        shaped,
        reverse_key_map=reverse_key_map,
        mode=mode,
        id_field=id_field,
        strict=strict,
        unknown_keys=unknown_keys,
        recover_contracts=recover_contracts,
        missing_parked=missing_parked,
        unknown_delta=unknown_delta,
        nested_id_fields=nested_id_fields,
    ).value
