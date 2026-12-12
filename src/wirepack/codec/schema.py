"""Runtime shape inspection and schema field extraction (JSON Schema, CAP CSN, samples)."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from wirepack.types import INT64_JS_MAX, FieldContract, ShapeKind

ScalarTypeTag = str  # "str", "int", "dec", "bool", "null", "i64"


@dataclass(frozen=True)
class ColumnSpec:
    """Inferred column metadata for uniform tabular arrays."""

    name: str
    type_tag: str  # e.g. "str", "str?", "int", "int?", "dec", "dec?", "bool", "bool?", "null"
    nullable: bool = False


@dataclass(frozen=True)
class ShapeAnalysis:
    """Runtime structural classification of a JSON business payload."""

    shape: ShapeKind
    row_count: int = 0
    col_count: int = 0
    columns: tuple[ColumnSpec, ...] = ()
    reason: str = ""


def _scalar_type_tag(value: Any) -> str | None:
    """Return canonical scalar type tag or None if value is non-scalar."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "i64" if abs(value) > INT64_JS_MAX else "int"
    if isinstance(value, Decimal):
        return "dec"
    if isinstance(value, float):
        return "dec"
    if isinstance(value, str):
        return "str"
    return None


def inspect_shape(
    data: Any,
    *,
    max_table_cols: int = 15,
    min_table_rows: int = 3,
) -> ShapeAnalysis:
    """Classify an arbitrary JSON payload into tabular, compact_json, or passthrough."""
    if isinstance(data, (str, bytes, bytearray)) or not isinstance(data, (dict, list)):
        return ShapeAnalysis(shape="passthrough", reason="non_container")

    if isinstance(data, dict):
        return ShapeAnalysis(
            shape="compact_json",
            row_count=1,
            col_count=len(data),
            reason="object_root",
        )

    # data is a list
    if len(data) < min_table_rows:
        return ShapeAnalysis(
            shape="compact_json",
            row_count=len(data),
            reason="below_min_table_rows",
        )

    if not all(isinstance(row, dict) for row in data):
        return ShapeAnalysis(
            shape="compact_json",
            row_count=len(data),
            reason="non_dict_rows",
        )

    col_names: list[str] = []
    seen_cols: set[str] = set()
    col_types: dict[str, set[str]] = {}

    for row in data:
        for k, v in row.items():
            if not isinstance(k, str):
                return ShapeAnalysis(
                    shape="compact_json",
                    row_count=len(data),
                    reason="non_string_key",
                )
            if k not in seen_cols:
                seen_cols.add(k)
                col_names.append(k)
                col_types[k] = set()
                if len(col_names) > max_table_cols:
                    return ShapeAnalysis(
                        shape="compact_json",
                        row_count=len(data),
                        col_count=len(col_names),
                        reason="exceeds_max_table_cols",
                    )
            tag = _scalar_type_tag(v)
            if tag is None:
                return ShapeAnalysis(
                    shape="compact_json",
                    row_count=len(data),
                    col_count=len(col_names),
                    reason="nested_value",
                )
            col_types[k].add(tag)

    if not col_names:
        return ShapeAnalysis(
            shape="compact_json",
            row_count=len(data),
            col_count=0,
            reason="empty_dicts",
        )

    specs: list[ColumnSpec] = []
    for name in col_names:
        tags = col_types[name]
        nullable = "null" in tags
        non_null = tags - {"null"}
        # Combine int + i64 into i64 if present
        if non_null == {"int", "i64"}:
            non_null = {"i64"}
        if len(non_null) > 1:
            return ShapeAnalysis(
                shape="compact_json",
                row_count=len(data),
                col_count=len(col_names),
                reason=f"heterogeneous_column:{name}",
            )
        base_tag = next(iter(non_null)) if non_null else "null"
        full_tag = f"{base_tag}?" if (nullable and base_tag != "null") else base_tag
        specs.append(ColumnSpec(name=name, type_tag=full_tag, nullable=nullable))

    return ShapeAnalysis(
        shape="tabular",
        row_count=len(data),
        col_count=len(col_names),
        columns=tuple(specs),
        reason="uniform_narrow_table",
    )


def _is_leading_zero_str(value: str) -> bool:
    return len(value) > 1 and value[0] == "0" and value.isascii() and value.isdigit()


def _is_decimal_str(value: str) -> bool:
    if not value:
        return False
    s = value[1:] if value[0] in ("+", "-") else value
    if "." not in s:
        return False
    parts = s.split(".")
    return (
        len(parts) == 2
        and parts[0].isascii()
        and parts[0].isdigit()
        and parts[1].isascii()
        and parts[1].isdigit()
    )


def collect_field_contracts(data: Any) -> dict[str, FieldContract]:
    """Infer FieldContract per field key across an arbitrary nested payload."""
    observed: dict[str, list[tuple[FieldContract, int | None, int | None]]] = {}
    active: set[int] = set()

    def _visit(node: Any) -> None:
        if isinstance(node, dict):
            obj_id = id(node)
            if obj_id in active:
                raise ValueError("Circular reference detected")
            active.add(obj_id)
            try:
                for k, v in node.items():
                    if isinstance(k, str):
                        digit_width: int | None = None
                        dec_scale: int | None = None
                        if v is None:
                            contract = FieldContract(kind="null")
                        elif isinstance(v, bool):
                            contract = FieldContract(kind="bool")
                        elif isinstance(v, int):
                            contract = FieldContract(
                                kind="int",
                                int64_protected=abs(v) > INT64_JS_MAX,
                            )
                        elif isinstance(v, (Decimal, float)):
                            contract = FieldContract(kind="dec")
                        elif isinstance(v, str):
                            lz = _is_leading_zero_str(v)
                            if _is_decimal_str(v):
                                contract = FieldContract(kind="dec_str", leading_zeros=lz)
                                frac = v.split(".", 1)[1]
                                if frac:
                                    dec_scale = len(frac)
                            else:
                                contract = FieldContract(kind="str", leading_zeros=lz)
                                if v.isascii() and v.isdigit():
                                    digit_width = len(v)
                        else:
                            contract = FieldContract(kind="any")
                        observed.setdefault(k, []).append((contract, digit_width, dec_scale))
                    _visit(v)
            finally:
                active.remove(obj_id)
        elif isinstance(node, list):
            obj_id = id(node)
            if obj_id in active:
                raise ValueError("Circular reference detected")
            active.add(obj_id)
            try:
                for item in node:
                    _visit(item)
            finally:
                active.remove(obj_id)

    _visit(data)

    merged: dict[str, FieldContract] = {}
    for key, entries in observed.items():
        non_null = [(c, dw, ds) for c, dw, ds in entries if c.kind != "null"]
        if not non_null:
            merged[key] = FieldContract(kind="null")
            continue
        kinds = {c.kind for c, _, _ in non_null}
        leading_zeros = any(c.leading_zeros for c, _, _ in non_null)
        int64_protected = any(c.int64_protected for c, _, _ in non_null)

        widths = [dw for _, dw, _ in non_null]
        fixed_width: int | None = None
        if leading_zeros and all(w is not None for w in widths):
            distinct_w = {w for w in widths if w is not None}
            if len(distinct_w) == 1:
                fixed_width = next(iter(distinct_w))

        scales = [ds for _, _, ds in non_null]
        decimal_scale: int | None = None
        if kinds == {"dec_str"} and all(s is not None and s > 0 for s in scales):
            distinct_s = {s for s in scales if s is not None}
            if len(distinct_s) == 1:
                decimal_scale = next(iter(distinct_s))

        if len(kinds) == 1:
            merged[key] = FieldContract(
                kind=next(iter(kinds)),
                leading_zeros=leading_zeros,
                int64_protected=int64_protected,
                fixed_width=fixed_width,
                decimal_scale=decimal_scale,
            )
        elif kinds <= {"str", "dec_str"}:
            merged[key] = FieldContract(
                kind="str",
                leading_zeros=leading_zeros,
                fixed_width=fixed_width,
            )
        else:
            merged[key] = FieldContract(
                kind="any",
                leading_zeros=leading_zeros,
                int64_protected=int64_protected,
            )
    return merged


def extract_fields_from_json_schema(schema: dict[str, Any]) -> dict[str, str]:
    """Extract sorted field_name -> type hints from JSON Schema or Pydantic model schema."""
    fields: dict[str, str] = {}

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        props = node.get("properties")
        if isinstance(props, dict):
            for prop_name, prop_schema in props.items():
                if isinstance(prop_name, str) and isinstance(prop_schema, dict):
                    raw_type = prop_schema.get("type", "any")
                    if isinstance(raw_type, list):
                        raw_type = "|".join(str(t) for t in raw_type)
                    fields.setdefault(prop_name, str(raw_type))
                    _walk(prop_schema)
        for subkey in ("items", "additionalProperties"):
            sub = node.get(subkey)
            if isinstance(sub, dict):
                _walk(sub)
        for comb in ("allOf", "anyOf", "oneOf"):
            items = node.get(comb)
            if isinstance(items, list):
                for item in items:
                    _walk(item)
        for defs_key in ("$defs", "definitions"):
            defs = node.get(defs_key)
            if isinstance(defs, dict):
                for d in defs.values():
                    _walk(d)

    _walk(schema)
    return dict(sorted(fields.items()))


def extract_fields_from_csn(
    csn: dict[str, Any],
    entity_name: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract field lists and CAP/Edm type metadata from a compiled CAP CSN JSON dict."""
    definitions = csn.get("definitions")
    if not isinstance(definitions, dict):
        return {}

    target_entities: list[tuple[str, dict[str, Any]]] = []
    if entity_name is not None:
        ent = definitions.get(entity_name)
        if isinstance(ent, dict):
            target_entities.append((entity_name, ent))
    else:
        for name, defn in sorted(definitions.items()):
            if isinstance(defn, dict) and defn.get("kind") == "entity":
                target_entities.append((name, defn))

    result: dict[str, dict[str, Any]] = {}
    for ent_name, defn in target_entities:
        elements = defn.get("elements")
        if not isinstance(elements, dict):
            continue
        ent_fields: dict[str, dict[str, Any]] = {}
        for elem_name, elem_meta in elements.items():
            if not isinstance(elem_name, str) or not isinstance(elem_meta, dict):
                continue
            ent_fields[elem_name] = {
                "type": elem_meta.get("type", "cds.String"),
                "key": bool(elem_meta.get("key", False)),
                "length": elem_meta.get("length"),
                "precision": elem_meta.get("precision"),
                "scale": elem_meta.get("scale"),
                "target": elem_meta.get("target"),
            }
        result[ent_name] = ent_fields
    return result


def extract_fields_from_sample(sample: Any) -> list[str]:
    """Extract sorted unique dict field names from an arbitrary sample JSON object."""
    keys: set[str] = set()

    def _visit(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(k, str):
                    keys.add(k)
                _visit(v)
        elif isinstance(node, list):
            for item in node:
                _visit(item)

    _visit(sample)
    return sorted(keys)
