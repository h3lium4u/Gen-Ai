"""Pre-LLM deterministic data sieve helpers (zero token cost)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from decimal import Decimal
from typing import Any

_MISSING = object()


def _resolve_path(row: Mapping[str, Any], path: str) -> Any:
    """Resolve field via exact key first, then dotted nested dict / ASCII list index."""
    if path in row:
        return row[path]
    if "." not in path:
        return _MISSING
    cur: Any = row
    for part in path.split("."):
        if isinstance(cur, Mapping):
            if part in cur:
                cur = cur[part]
            else:
                return _MISSING
        elif isinstance(cur, Sequence) and not isinstance(cur, (str, bytes, bytearray)):
            if part.isascii() and part.isdigit():
                idx = int(part)
                if 0 <= idx < len(cur):
                    cur = cur[idx]
                else:
                    return _MISSING
            else:
                return _MISSING
        else:
            return _MISSING
    return cur


def filter_where(
    rows: Iterable[Mapping[str, Any]],
    where: Mapping[str, Any] | None = None,
    *,
    predicate: Callable[[Mapping[str, Any]], bool] | None = None,
) -> list[dict[str, Any]]:
    """Filter row dicts by exact field matches and/or an optional callable predicate.

    Values in ``where`` may be exact match values or ``(op, operand)`` tuples where
    ``op`` is one of ``"eq"``, ``"ne"``, ``"gt"``, ``"gte"``, ``"lt"``, ``"lte"``,
    ``"in"``, ``"contains"``.
    """
    result: list[dict[str, Any]] = []
    for row in rows:
        if where is not None and not _matches_where(row, where):
            continue
        if predicate is not None and not predicate(row):
            continue
        result.append(dict(row))
    return result


def _matches_where(row: Mapping[str, Any], where: Mapping[str, Any]) -> bool:
    for field_name, cond in where.items():
        actual = _resolve_path(row, field_name)
        if actual is _MISSING:
            return False
        if isinstance(cond, tuple) and len(cond) == 2 and isinstance(cond[0], str):
            op, expected = cond
            if not _eval_op(actual, op, expected):
                return False
        elif actual != cond:
            return False
    return True


def _eval_op(actual: Any, op: str, expected: Any) -> bool:
    if op == "eq":
        return bool(actual == expected)
    if op == "ne":
        return bool(actual != expected)
    if op == "in":
        return actual in expected
    if op == "contains":
        return isinstance(actual, str) and isinstance(expected, str) and expected in actual
    if actual is None:
        return False
    if op == "gt":
        return bool(actual > expected)
    if op == "gte":
        return bool(actual >= expected)
    if op == "lt":
        return bool(actual < expected)
    if op == "lte":
        return bool(actual <= expected)
    raise ValueError(f"Unsupported filter operator: {op!r}")


def top_k(
    rows: Iterable[Mapping[str, Any]],
    k: int,
    *,
    key: str | Callable[[Mapping[str, Any]], Any],
    reverse: bool = False,
) -> list[dict[str, Any]]:
    """Return top ``k`` rows ordered by field name or key function."""
    if k <= 0:
        return []
    key_fn: Callable[[Mapping[str, Any]], Any]
    if isinstance(key, str):
        field_name = key

        def _by_field(row: Mapping[str, Any]) -> tuple[bool, Any]:
            val = _resolve_path(row, field_name)
            is_empty = val is _MISSING or val is None
            first_key = (not is_empty) if reverse else is_empty
            return (first_key, "" if is_empty else val)

        key_fn = _by_field
    else:
        key_fn = key

    sorted_rows = sorted((dict(r) for r in rows), key=key_fn, reverse=reverse)
    return sorted_rows[:k]


def _to_decimal(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, Decimal):
        return val
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        return Decimal(str(val))
    if isinstance(val, str):
        try:
            return Decimal(val)
        except Exception:
            return None
    return None


def group_summary(
    rows: Iterable[Mapping[str, Any]],
    group_by: str | Sequence[str],
    aggregations: Mapping[str, tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate rows deterministically by one or more fields using Decimal arithmetic.

    ``aggregations`` maps ``output_col -> (op, source_col)`` where ``op`` is one of
    ``"count"``, ``"sum"``, ``"min"``, ``"max"``, ``"avg"``.
    """
    group_fields = [group_by] if isinstance(group_by, str) else list(group_by)
    buckets: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}

    for row in rows:
        gkey = tuple(
            None if (v := _resolve_path(row, f)) is _MISSING else v
            for f in group_fields
        )
        buckets.setdefault(gkey, []).append(row)

    aggs = aggregations or {}
    summaries: list[dict[str, Any]] = []
    for gkey, items in buckets.items():
        record: dict[str, Any] = {
            field_name: gkey[idx] for idx, field_name in enumerate(group_fields)
        }
        record["_count"] = len(items)
        for out_col, (op, src_col) in aggs.items():
            if op == "count":
                record[out_col] = sum(
                    1
                    for r in items
                    if (v := _resolve_path(r, src_col)) is not _MISSING and v is not None
                )
                continue
            vals = [
                d
                for r in items
                if (raw_v := _resolve_path(r, src_col)) is not _MISSING
                and (d := _to_decimal(raw_v)) is not None
            ]
            if not vals:
                record[out_col] = None
                continue
            if op == "sum":
                record[out_col] = sum(vals, Decimal("0"))
            elif op == "min":
                record[out_col] = min(vals)
            elif op == "max":
                record[out_col] = max(vals)
            elif op == "avg":
                record[out_col] = sum(vals, Decimal("0")) / Decimal(len(vals))
            else:
                raise ValueError(f"Unsupported aggregation op: {op!r}")
        summaries.append(record)
    return summaries


def project_fields(
    data: Any,
    fields: Sequence[str],
    *,
    keep_missing: bool = False,
) -> Any:
    """Project only requested fields from a dict or list of dicts."""
    field_set = set(fields)
    if isinstance(data, list):
        return [
            project_fields(item, fields, keep_missing=keep_missing)
            if isinstance(item, Mapping)
            else item
            for item in data
        ]
    if isinstance(data, Mapping):
        ordered = {k: v for k, v in data.items() if k in field_set}
        if keep_missing:
            for f in fields:
                if f not in ordered:
                    ordered[f] = None
        return ordered
    return data
