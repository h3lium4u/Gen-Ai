"""Bidirectional output shrinker (deterministic short-keys, delta) and auto re-hydrator."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from wirepack.codec.schema import (
    extract_fields_from_csn,
    extract_fields_from_json_schema,
    extract_fields_from_sample,
)
from wirepack.types import FieldContract, OutputMode, RehydrationError, ShapedPayload

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class OutputKeyMap:
    """Deterministic short-key mapping and break-even metadata."""

    key_map: dict[str, str] = field(default_factory=dict)
    reverse_key_map: dict[str, str] = field(default_factory=dict)
    legend: str = ""
    skipped_by_breakeven: bool = False
    estimated_savings_chars: int = 0
    legend_chars: int = 0


@dataclass(frozen=True)
class RehydrateResult:
    """Detailed re-hydration output including fail-open fallback status."""

    value: Any
    fallback_used: bool = False
    fallback_reason: str | None = None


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
    min_net_savings_chars: int = 1,
    force: bool = False,
) -> OutputKeyMap:
    """Build deterministic alphabetically sorted short keys with a break-even guard."""
    keys = _extract_keys_any(schema_or_sample)
    if not keys:
        return OutputKeyMap()

    existing_keys = set(keys)
    candidate_map: dict[str, str] = {}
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
    per_row_saved = sum(len(orig) - len(alias) for orig, alias in candidate_map.items())
    est_savings = per_row_saved * rows
    weighted_savings = est_savings * output_weight
    legend_chars = len(legend)

    if not force and (weighted_savings - legend_chars) < min_net_savings_chars:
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
    id_field: str | None = None,
) -> str:
    """Build deterministic static prompt instructions for compact / delta LLM output."""
    parts: list[str] = []
    if key_map_obj.legend:
        parts.append(f"Use these exact short JSON keys in your response: {key_map_obj.legend}")
    if mode == "delta":
        if id_field:
            parts.append(
                f"Return ONLY modified fields as a JSON delta keyed by {id_field} "
                "(omit unchanged fields; use null only to explicitly clear a value)."
            )
        else:
            parts.append(
                "Return ONLY modified fields as a JSON delta "
                "(omit unchanged fields; use null only to explicitly clear a value)."
            )
    else:
        parts.append("Return valid JSON only.")
    return "\n".join(parts)


def _strip_code_fence(text: str) -> str:
    match = _FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text.strip()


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
) -> Any:
    if not contracts:
        return node
    if isinstance(node, list):
        return [_apply_field_contracts(item, contracts) for item in node]
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if isinstance(v, (dict, list)):
                out[k] = _apply_field_contracts(v, contracts)
                continue
            contract = contracts.get(k)
            if contract is None or v is None:
                out[k] = v
                continue
            if contract.kind in ("str", "dec_str"):
                # Keep strings as strings; coerce accidental int/Decimal back to str
                if isinstance(v, str):
                    out[k] = v
                elif not isinstance(v, bool):
                    out[k] = str(v)
                else:
                    out[k] = v
            elif (
                contract.kind == "int"
                and contract.int64_protected
                and isinstance(v, str)
                and v.lstrip("-").isdigit()
            ):
                out[k] = int(v)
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


def _merge_parked_list(base_parked: list[Any], llm_list: list[Any]) -> list[Any]:
    out: list[Any] = []
    for idx, llm_item in enumerate(llm_list):
        parked_item = base_parked[idx] if idx < len(base_parked) else None
        if isinstance(parked_item, dict) and isinstance(llm_item, dict):
            out.append(_merge_parked_dict(parked_item, llm_item))
        else:
            out.append(copy.deepcopy(llm_item))
    return out


def _apply_delta_dict(base: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for k, v in delta.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _apply_delta_dict(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def _apply_delta_list(
    base_list: list[Any],
    delta: Any,
    *,
    id_field: str | None = None,
) -> list[Any]:
    result = copy.deepcopy(base_list)
    if isinstance(delta, dict):
        # Mapping from ID (or stringified index) -> patch dict
        if id_field is not None:
            by_id: dict[str, int] = {}
            for idx, item in enumerate(result):
                if isinstance(item, dict) and id_field in item:
                    by_id[str(item[id_field])] = idx
            for rec_id, patch in delta.items():
                if not isinstance(patch, dict):
                    continue
                target_idx = by_id.get(str(rec_id))
                if target_idx is not None and isinstance(result[target_idx], dict):
                    result[target_idx] = _apply_delta_dict(result[target_idx], patch)
                elif str(rec_id).isdigit():
                    idx = int(rec_id)
                    if 0 <= idx < len(result) and isinstance(result[idx], dict):
                        result[idx] = _apply_delta_dict(result[idx], patch)
            return result

        # Fallback: string index keys "0", "1", ...
        for key, patch in delta.items():
            if isinstance(patch, dict) and str(key).isdigit():
                idx = int(key)
                if 0 <= idx < len(result) and isinstance(result[idx], dict):
                    result[idx] = _apply_delta_dict(result[idx], patch)
        return result

    if isinstance(delta, list):
        by_id_list: dict[str, int] = {}
        if id_field is not None:
            for idx, item in enumerate(result):
                if isinstance(item, dict) and id_field in item:
                    by_id_list[str(item[id_field])] = idx

        for pos, patch in enumerate(delta):
            if not isinstance(patch, dict):
                continue
            if id_field is not None and id_field in patch:
                rec_key = str(patch[id_field])
                if rec_key in by_id_list and isinstance(result[by_id_list[rec_key]], dict):
                    result[by_id_list[rec_key]] = _apply_delta_dict(
                        result[by_id_list[rec_key]], patch
                    )
                    continue
            if "_index" in patch and isinstance(patch["_index"], int):
                idx = patch["_index"]
                if 0 <= idx < len(result) and isinstance(result[idx], dict):
                    cleaned_patch = {k: v for k, v in patch.items() if k != "_index"}
                    result[idx] = _apply_delta_dict(result[idx], cleaned_patch)
                    continue
            if pos < len(result) and isinstance(result[pos], dict):
                result[pos] = _apply_delta_dict(result[pos], patch)
        return result

    return result


def rehydrate_detailed(
    llm_output: Any,
    shaped: ShapedPayload | None = None,
    *,
    reverse_key_map: dict[str, str] | None = None,
    mode: OutputMode = "full",
    id_field: str | None = None,
    strict: bool = False,
) -> RehydrateResult:
    """Re-hydrate compact/delta LLM output back to the exact backend structure."""
    rev_map = (
        reverse_key_map
        if reverse_key_map is not None
        else (shaped.reverse_key_map if shaped is not None else {})
    )
    eff_id_field = id_field if id_field is not None else (shaped.id_field if shaped else None)

    parsed: Any
    if isinstance(llm_output, (str, bytes, bytearray)):
        raw_text = (
            llm_output.decode("utf-8")
            if isinstance(llm_output, (bytes, bytearray))
            else llm_output
        )
        cleaned_text = _strip_code_fence(raw_text)
        try:
            parsed = json.loads(cleaned_text, parse_float=Decimal)
        except Exception as exc:
            if strict:
                raise RehydrationError(f"Failed to parse LLM JSON output: {exc}") from exc
            return RehydrateResult(
                value=llm_output,
                fallback_used=True,
                fallback_reason=f"json_parse_error: {exc}",
            )
    else:
        parsed = copy.deepcopy(llm_output)

    try:
        expanded = expand_keys(parsed, rev_map)
        restored: Any
        if shaped is not None:
            if shaped.date_reverse_map:
                expanded = _reverse_dates_tree(expanded, shaped.date_reverse_map)
            if shaped.field_contracts:
                expanded = _apply_field_contracts(expanded, shaped.field_contracts)

            if mode == "delta":
                base = shaped.cleaned_payload
                if isinstance(base, dict) and isinstance(expanded, dict):
                    restored = _apply_delta_dict(base, expanded)
                elif isinstance(base, list):
                    restored = _apply_delta_list(base, expanded, id_field=eff_id_field)
                else:
                    restored = expanded
            else:
                if shaped.parked_fields is not None:
                    if isinstance(shaped.parked_fields, dict) and isinstance(expanded, dict):
                        restored = _merge_parked_dict(shaped.parked_fields, expanded)
                    elif isinstance(shaped.parked_fields, list) and isinstance(expanded, list):
                        restored = _merge_parked_list(shaped.parked_fields, expanded)
                    else:
                        restored = expanded
                else:
                    restored = expanded

            # Re-apply contracts after merge to ensure parked + updated fields obey contracts
            if shaped.field_contracts:
                restored = _apply_field_contracts(restored, shaped.field_contracts)
        else:
            restored = expanded
    except Exception as exc:
        if strict:
            raise RehydrationError(f"Failed to rehydrate LLM output: {exc}") from exc
        return RehydrateResult(
            value=llm_output,
            fallback_used=True,
            fallback_reason=f"rehydrate_error: {exc}",
        )

    return RehydrateResult(value=restored, fallback_used=False)


def rehydrate(
    llm_output: Any,
    shaped: ShapedPayload | None = None,
    *,
    reverse_key_map: dict[str, str] | None = None,
    mode: OutputMode = "full",
    id_field: str | None = None,
    strict: bool = False,
) -> Any:
    """Ergonomic wrapper returning the re-hydrated object directly."""
    return rehydrate_detailed(
        llm_output,
        shaped,
        reverse_key_map=reverse_key_map,
        mode=mode,
        id_field=id_field,
        strict=strict,
    ).value
